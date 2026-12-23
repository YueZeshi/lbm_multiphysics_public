"""LBM_ax._flow — fused collide+stream with per-direction BC + separate macro.

Role:
    AxialFlowSolver: the D2Q9 volumetric flow worker -- strict Guo2009 kernels,
    axis/wall closures, body-force and IBM injection, macro recovery.  Holds the
    solver as a template field; owns no thermal or species state.
Callers:
    _evolution.py composes it as self.flow and drives ab_step_fluid / _step_aa;
    kernel-level probes import the module directly.
"""

import taichi as ti

from ..common._pressure_ledger import ledger_source_weight
from ..LBM2D._collision import (
    mrt_invtransform_D2Q9,
    mrt_transform_D2Q9,
)
from ..util.ax_swap_fold import AX_SWAP_FOLD
from ..util.constant import (
    EPS,
    INV_POROSITY_MAX,
    OMEGA_BGK_MAX,
    VELOCITY_LIMIT,
)
from ..util.flag import (
    BC_FLOW,
    COLLISION_MODEL,
    VISCOSITY_MODEL,
    ForceModel,
)
from ..util.gpu_block_config import GPU_BLOCK_DIM
from ._collision import limit_velocity_axial

# Floor for the pyrolysis projection's Poisson divisor: a fraction of the nominal
# lattice density, NOT EPS -- 1e-12 turns a slightly negative rho into a ~1e11
# potential (measured: phi 1.39e12 -> rho 3.3e13 -> NaN on step 0).
_PYRO_RHO_FLOOR = 0.05

# z faces whose VELOCITY the flow BC prescribes: the projection treats them as
# Dirichlet phi = 0 so the injected gas can leave (a Neumann phi there would fight
# the BC's own flux writer).
_Z_FACE_OPEN_PROJECTION = frozenset({
    int(BC_FLOW.inlet), int(BC_FLOW.inlet_flow), int(BC_FLOW.pressure_inlet),
    int(BC_FLOW.outlet), int(BC_FLOW.outlet_convective),
})


@ti.func
def pyro_lattice_increment(lbm: ti.template(), i, j, drho_phys):
    """Physical gas mass [kg/m3] -> the lattice density increment the injector adds.

    SINGLE DEFINITION shared by both injection kernels and the volume projection;
    a second copy that drifts by one factor makes the expulsion disagree with the
    mass book.  Without ``flowProperties.gasState`` this is the identity (``drho``
    is already lattice).  With it, ``drho`` is kg/m3 and the divisor is the gas
    density at (P0, T_local), i.e. OF's ``div(u) = mdot/rho_g(T)``.
    """
    if ti.static(lbm._gas_p0 > 0.0):
        if ti.static(lbm._p_source_density_fixed):
            # Plan D: CONSTANT reference density, so the injected lattice mass is
            # proportional to the physical mass alone.
            return drho_phys / lbm._p_rho_g_ref
        if ti.static(lbm._p_source_density_ref):
            # Diagnostic arm: divide by rho_g(T) only (no rho_lat factor), so the
            # injection is not throttled as the carrier fills up.
            return drho_phys / (lbm._rho_phys(i, j) / ti.max(lbm.rho[i, j], EPS))
        return drho_phys / lbm._rho_phys(i, j)
    return drho_phys


@ti.data_oriented
class AxialFlowSolver:
    def __init__(self, lb):
        self.LBM = lb
        # Directed z-face AA support, refreshed by AxialEvolution._step_aa before
        # the kernels compile: True => that face gets the Zou-He reconstruction.
        # Plain bools so ``ti.static`` can bake them into the kernels.
        self._aa_z_close_2 = False
        self._aa_z_close_3 = False

    @ti.func
    def _guo_displacement(self, k, rho_new, du, r, scale):
        """Post-projection Guo population displacement, same cs^2 book as `_geq`.

        Keeps the historical multiplication order (`r * rho * w9 * shift`): a
        re-associated f32 product is an ulp on every archived projection leg.
        """
        eu = self.LBM.e9[k].dot(du)
        return (r * rho_new * self.LBM.w9[k]
                * (3.0 * eu + (4.5 * eu * eu - 1.5 * du.dot(du)) * scale))

    @ti.func
    def _geq(self, k, rho, u, r, eps=1.0):
        eu = self.LBM.e9[k].dot(u)
        uu = u.dot(u)
        scale = 1.0
        if ti.static(not self.LBM.porous_eq_superficial):
            # Archived-parity form: the whole second-order term is divided by eps, so
            # Pi_eq carries rho*u*u/eps.  Cap 1e6 because the floor alone lets scale
            # reach 1/EPS; binds only for eps < 1e-6.
            scale = ti.min(1.0 / ti.max(eps, EPS), INV_POROSITY_MAX)
        # porous_eq_superficial: superficial-velocity equilibrium, no 1/eps
        # amplification (the amplified form drives the porous-advective blow-up).
        if ti.static(self.LBM._p_eq_split_pressure):
            # SPLIT (pressure) arm, Lei & Luo (2021) eq. 21 incompressible branch:
            #   Sigma f = r*Theta,  Sigma e f = r*rho0*u  (rho0 CONSTANT),
            #   Pi = r*[Theta/3 I + s*rho0*u u] -- only the convective flux is scaled.
            rho0 = self.LBM._p_eq_rho0
            return r * self.LBM.w9[k] * (rho + rho0 * (3.0 * eu
                                                       + (4.5 * eu * eu - 1.5 * uu) * scale))
        return r * self.LBM.w9[k] * rho * (1.0 + 3.0 * eu + (4.5 * eu * eu - 1.5 * uu) * scale)

    @ti.func
    def _mom_rho(self, rho):
        """The density that scales the MOMENTUM carrier -- ONE book per arm.

        Density arm: the caller's local ``rho`` (passed in, never re-read from the
        field).  Pressure arm: the CONSTANT ``_p_eq_rho0``, because the zeroth
        moment is then Theta, not a mass.  Every site that divides a force or a
        momentum by a density must divide by the SAME carrier (that mismatch is
        where the NaN came from).  Users: the IBM reaction force and the thermal
        pressure force.
        """
        if ti.static(self.LBM._p_eq_split_pressure):
            return self.LBM._p_eq_rho0
        return rho

    @ti.func
    def _mom_divisor(self, r, rho):
        """Denominator of ``u = Sigma_k e_k G / _mom_divisor`` (``G = r*f``).

        ``r*rho`` on the density arm, ``r*rho0`` on the pressure arm.
        """
        if ti.static(self.LBM._p_eq_split_pressure):
            return r * self.LBM._p_eq_rho0
        return r * rho

    @ti.func
    def _porosity(self, i, j):
        eps = 1.0
        if ti.static(self.LBM.poro):
            eps = ti.max(1.0 - self.LBM.solid[i, j], EPS)
        return eps

    @ti.func
    def _eucken_dynamic_mu(self, i, j):
        """Mass-fraction-weighted DYNAMIC viscosity [Pa s] for the Eucken kappa.

        Used by ``thermalPropertiesFluid.conductivity.type: eucken`` only, and it is
        independent of the momentum viscosity model (OF couples them via
        ``transport: sutherland``; here the two channels stay orthogonal).  Record
        kinds: 0 = constant kinematic nu [m2/s], 1 = Sutherland kinematic nu,
        2 = Sutherland dynamic mu [Pa s].  ``rho_mix = P0/(R_mix*T)`` is an explicit
        mass-weighted mean, NOT Wilke's dynamic mixing law.
        """
        T = self.LBM.TF_v_ref + self.LBM.TF_S[i, j] * self.LBM.TF_v_scale
        y_sum = 0.0
        mu_mix = 0.0
        for n in ti.static(range(len(self.LBM._nonfix_sp_idx))):
            y_sum += ti.max(self.LBM.sp_S[n][i, j], 0.0)
        if y_sum > EPS:
            R_mix = 0.0
            for n in ti.static(range(len(self.LBM._nonfix_sp_idx))):
                sp_idx = ti.static(self.LBM._nonfix_sp_idx[n])
                Y = ti.max(self.LBM.sp_S[n][i, j], 0.0) / y_sum
                R_mix += Y * ti.static(self.LBM._sp_gas_R[sp_idx])
            rho_mix = self.LBM._gas_p0 / (R_mix * ti.max(T, EPS))
            for n in ti.static(range(len(self.LBM._nonfix_sp_idx))):
                sp_idx = ti.static(self.LBM._nonfix_sp_idx[n])
                record = ti.static(self.LBM._sp_visco[sp_idx])
                kind = ti.static(record[0])
                Y = ti.max(self.LBM.sp_S[n][i, j], 0.0) / y_sum
                if ti.static(kind == 0):
                    # Constant config values are kinematic [m2/s].
                    nu = ti.static(record[1])
                    mu_mix += Y * nu * rho_mix
                elif ti.static(kind == 1):
                    # Sutherland coefficients are kinematic [m2/s].
                    As = ti.static(record[1])
                    Ts = ti.static(record[2])
                    nu = As * T ** 1.5 / (T + Ts)
                    mu_mix += Y * nu * rho_mix
                else:
                    # kind == 2: dynamic Sutherland [Pa s].
                    As = ti.static(record[1])
                    Ts = ti.static(record[2])
                    mu_mix += Y * As * T ** 1.5 / (T + Ts)
        return mu_mix

    @ti.func
    def _mu_lu(self, i, j):
        """KINEMATIC viscosity in lattice units at this cell (``nu_lu``).

        Single access point: no ax flow kernel may read ``LBM.visco`` directly
        (with ``flowProperties.viscosity: {type: sutherland}`` the run would proceed
        at the constructor default 1/6 LU).

        THE UNIT IS KINEMATIC AND MUST STAY THAT WAY: ``set_viscosity`` stores
        ``value*dt/dx**2``, so consumers form ``tau = 3*nu_lu + 0.5``.  Do NOT
        reintroduce ``3*visco/rho`` -- that divides a kinematic viscosity by the
        lattice density, is invisible only because rho ~ 1, and makes ax BGK
        disagree with ax MRT and with 2D/3D.  (The one correct division by rho is
        the thermal diffusivity ``alpha = nu/Pr`` in ``_step_sources.py``.)

        SUTHERLAND: ``mu = As T^1.5/(T + Ts)`` converted to LU, evaluated at the
        local temperature -- the same expression as LBM2D/_flow.py and
        LBM3D/_evolution.py.  MIXTURE: explicit MASS-weighted kinematic mean
        ``sum(Y_k nu_k(T))``, not Wilke; dynamic species entries (kind 2) convert
        with ``rho_g = P0/(R_mix T)``.
        """
        if ti.static(self.LBM.viscosity_model == VISCOSITY_MODEL.SUTHERLAND):
            T = (self.LBM.TF_v_ref
                 + self.LBM.TF_S[i, j] * self.LBM.TF_v_scale)
            # Two books for the same polynomial (OF transport parity): default As is
            # kinematic; basis 'dynamic' means As is the DYNAMIC viscosity [Pa s],
            # converted with rho_g = P0/(R_mix T).
            nu = (self.LBM.sutherland_coef[0] * T ** 1.5
                  / (T + self.LBM.sutherland_coef[1]))
            if ti.static(self.LBM._p_visc_basis_dynamic):
                nu = nu * (self.LBM._gas_R * T / ti.max(self.LBM._gas_p0, EPS))
            return nu * self.LBM.dt / self.LBM.dx ** 2
        elif ti.static(self.LBM.viscosity_model == VISCOSITY_MODEL.MIXTURE):
            nu_mix = 0.0
            y_sum = 0.0
            for n in ti.static(range(len(self.LBM._nonfix_sp_idx))):
                y_sum += ti.max(self.LBM.sp_S[n][i, j], 0.0)
            if y_sum > EPS:
                rho_mix = 1.0
                T = (self.LBM.TF_v_ref
                     + self.LBM.TF_S[i, j] * self.LBM.TF_v_scale)
                needs_dynamic = ti.static(self.LBM._viscosity_has_dynamic_species)
                if ti.static(needs_dynamic):
                    R_mix = 0.0
                    for n in ti.static(range(len(self.LBM._nonfix_sp_idx))):
                        sp_idx = ti.static(self.LBM._nonfix_sp_idx[n])
                        S_k = ti.max(self.LBM.sp_S[n][i, j], 0.0) / y_sum
                        R_mix += S_k * ti.static(self.LBM._sp_gas_R[sp_idx])
                    rho_mix = self.LBM._gas_p0 / (R_mix * ti.max(T, EPS))
                for n in ti.static(range(len(self.LBM._nonfix_sp_idx))):
                    sp_idx = ti.static(self.LBM._nonfix_sp_idx[n])
                    S_k = ti.max(self.LBM.sp_S[n][i, j], 0.0) / y_sum
                    viscosity_entry = ti.static(self.LBM._sp_visco[sp_idx])
                    kind = ti.static(viscosity_entry[0])
                    if ti.static(kind == 0):
                        nu_mix += (S_k * ti.static(viscosity_entry[1])
                                   * self.LBM.dt / self.LBM.dx ** 2)
                    else:
                        As = ti.static(viscosity_entry[1])
                        Ts = ti.static(viscosity_entry[2])
                        mu_or_nu = As * T ** 1.5 / (T + Ts)
                        if ti.static(kind == 2):
                            nu_mix += (S_k * mu_or_nu
                                       / ti.max(rho_mix, EPS)
                                       * self.LBM.dt / self.LBM.dx ** 2)
                        else:
                            nu_mix += (S_k * mu_or_nu
                                       * self.LBM.dt / self.LBM.dx ** 2)
            return nu_mix
        return self.LBM.visco

    @ti.func
    def _acceleration(self, i, j, u0, rho, tau_paper):
        """External plus implicit linear-Darcy acceleration.

        Two orthogonal closures dispatch here.  ``_drag_seed_compensation`` decides
        WHICH velocity the drag acts on: the DERIVED physical velocity
        ``ur = (u0r + 0.5*a_r + s)*f`` with ``s = 1/(6 r_lu)`` and
        ``f = r_lu/(r_lu + tau_paper/3)``, so ``tau_paper`` must be the SAME value
        the caller's reconstruction uses.  ``_drag_exact_expint`` decides HOW that
        drag is integrated in time: the exact exponential of ``du/dt = F - beta*u``
        instead of the algebraic implicit solve, whose one-step map is the Pade
        ``(1-beta/2)/(1+beta/2)`` -- NEGATIVE once ``beta > 2``, i.e. reflecting
        momentum instead of damping it.  The exact lane is OPT-IN (default OFF) and
        is not the knob that governs the high-Darcy wall.  A bare branch-order swap
        would let the integrator swallow the seed convention.  Inside the seed
        branch the exact integrator uses the RADIAL rate ``beta*f`` (the
        reconstruction only touches the radial component) and the axial rate
        ``beta``, so the Darcy fixed point ``u_r* = F_r/beta`` is unchanged.

        Otherwise, with ``poro`` and no hook, the strict porous force follows
        Rong2010 Eq.(5); velocity-squared (Forchheimer) drag has no scalar
        integrating factor, so those cells keep the quadratic on every path.
        """
        a = self._ext_acc()
        if ti.static(self.LBM._has_ibm):
            # IBM marker force density (kg/m3 * lu/step^2) -> acceleration for the
            # strict Guo channel (kernel momentum weight W = 1, matching
            # IBManager._kernel_force_weight's ax branch).
            a += self.LBM.ibm.f_ibm[i, j] / ti.max(self._mom_rho(rho), EPS)
        a += self._thermal_pressure_acc(i, j, rho)
        u = u0 + 0.5 * a
        if ti.static(self.LBM.poro):
            eps = ti.max(1.0 - self.LBM.solid[i, j], EPS)
            nu = self._mu_lu(i, j)
            dc = self.LBM.coefDarcy[i, j]
            fc = self.LBM.coefForchheimer[i, j]
            # Derivation arm PD (docs/audit/ax_reaudit_2026-10-23/porous_book.md §7.1): flowProperties.porousMomentumBook picks
            # the superficial book ("current": body drive and BOTH drag coefficients
            # carry eps) or the seepage book (none of the three does).  The
            # equilibrium's 1/eps is a DIFFERENT switch
            # (porousEquilibriumSuperficial).
            # Taichi 1.7.4: a ti.static branch may only REASSIGN a local that already
            # exists, so the seepage book pre-assigns beta/gamma/v here and the
            # archived current-book statements reassign them verbatim below.
            beta = nu * dc
            gamma = fc
            v = u0 + 0.5 * a
            if ti.static(not self.LBM._porous_momentum_seepage):
                # Rong2010 Eq.(5); ext_f stores external acceleration G.
                a *= eps
                beta = eps * nu * dc
                gamma = eps * fc
                v = u0 + 0.5 * a
            # Dispatch order keeps the two closures orthogonal: the integrator branch
            # steps aside when the derived velocity is armed (that combination has its
            # own leg inside the seed branch), and `_axis_drag_physical` is mutually
            # exclusive with the integrator at the setter level.
            if ti.static(self.LBM._drag_exact_expint
                         and not self.LBM._drag_seed_compensation):
                # Exact per-step exchange of du/dt = F - beta*u: a = w*(F - beta*u0)
                # with w = (1-exp(-beta))/beta, so damping stays in (0,1] and never
                # flips the momentum sign (same Darcy fixed point).
                if gamma == 0.0:
                    w = 1.0 - 0.5 * beta + beta * beta / 6.0
                    if beta > 1.0e-4:
                        w = (1.0 - ti.exp(-beta)) / beta
                    a = w * (a - beta * u0)
                    # Guo convention: the equilibrium is built on the HALF-shifted
                    # velocity, so the realized step is u1 = u0 + a = exp(-beta)*u0.
                    u = u0 + 0.5 * a
                else:
                    vmag = ti.sqrt(v.dot(v))
                    denom = 1.0 + 0.5 * beta
                    if vmag > EPS:
                        denom = 0.5 * (denom + ti.sqrt(denom * denom + 2.0 * gamma * vmag))
                    u = v / denom
                    a -= beta * u + gamma * ti.sqrt(u.dot(u)) * u
            elif ti.static(self.LBM._axis_drag_physical):
                v_eff = v
                u_masked = 0
                if i == 0 and (beta > 0.0 or gamma > 0.0):
                    v_eff = ti.Vector([0.0, v[1], 0.0])
                    u_masked = 1
                vmag = ti.sqrt(v_eff.dot(v_eff))
                denom = 1.0 + 0.5 * beta
                if gamma > 0.0 and vmag > EPS:
                    denom = 0.5 * (denom + ti.sqrt(denom * denom + 2.0 * gamma * vmag))
                if u_masked == 1:
                    u = ti.Vector([0.0, v[1] / denom, 0.0])
                    a -= beta * u + gamma * ti.sqrt(u.dot(u)) * u
                else:
                    u = v / denom
                    a -= beta * u + gamma * ti.sqrt(u.dot(u)) * u
            else:
                if ti.static(self.LBM._drag_seed_compensation):
                    # Derived drag velocity: the momentum reconstruction
                    # ur = (u0r + 0.5*a_r + s)*f defines the physical velocity the
                    # equilibrium is built on, and the Darcy drag acts on THAT.  Split
                    # a_r = eps*ext_r - beta*u_drag_r inside the reconstruction and
                    # solve the implicit linear Darcy:
                    #   u_drag_r = f*(u0r + 0.5*eps*ext_r + s)/(1 + beta*f/2)
                    # exactly zero at the symmetric steady state on every row.
                    r_lu = self.LBM.r_field[i] / self.LBM.dx
                    # Both are cs^2 geometry.  Returned from a helper as a PAIR
                    # because a local assigned inside a ti.static block does not reach
                    # the code after it (Taichi 1.7.4).
                    f_rec, s = self._radial_recon(i, j, r_lu, tau_paper)
                    v_phys = ti.Vector([(v[0] + s) * f_rec, v[1], 0.0])
                    if ti.static(self.LBM._drag_exact_expint):
                        # expint over the derived drag velocity: the reconstruction
                        # acts on the RADIAL component only, so the radial rate is
                        # beta*f while the axial keeps beta.  The exact exchange
                        # replaces the Pade factor by exp(-beta*f) on z, with the same
                        # fixed point u_r* = F_r/beta.  Forchheimer cells keep the
                        # shared-scalar quadratic solve.
                        if gamma == 0.0:
                            beta_r = beta * f_rec
                            w_r = 1.0 - 0.5 * beta_r + beta_r * beta_r / 6.0
                            if beta_r > 1.0e-4:
                                w_r = (1.0 - ti.exp(-beta_r)) / beta_r
                            w_z = 1.0 - 0.5 * beta + beta * beta / 6.0
                            if beta > 1.0e-4:
                                w_z = (1.0 - ti.exp(-beta)) / beta
                            # Pre-drag accelerations, read before `a` is overwritten.
                            f_r = a[0]
                            f_z = a[1]
                            a_r = w_r * (f_r - beta_r * (u0[0] + s))
                            a_z = w_z * (f_z - beta * u0[1])
                            a = ti.Vector([a_r, a_z, 0.0])
                            # Guo half-shift on the DRAGGED acceleration; substituting
                            # into f*(z + 0.5*a_r) reproduces f*(z + 0.5*F_r)/(1+beta*f/2).
                            u = ti.Vector([(u0[0] + s + 0.5 * a_r) * f_rec,
                                           u0[1] + 0.5 * a_z, 0.0])
                            if ti.static(self.LBM._p_eq_split_pressure):
                                # PRESSURE-ARM AXIAL DRAG BOOK: the exchange above damps
                                # only the velocity present at the start of the step, while
                                # this arm's drive arrives inside the step through
                                # grad(Theta), so the drag lanes saturate.  Fix: balance
                                # against the one-step pressure impulse
                                # c = -cs^2*grad(Theta)/n and integrate it implicitly,
                                # a_z = (F - beta*(u + c))/(1 + beta).  The radial
                                # component keeps the calibrated exchange (a radial Theta
                                # difference at the z face is a face artifact).
                                n_ref = ti.max(self.LBM._p_eq_rho0, EPS)
                                c_z = 0.0
                                if j > 0 and j < self.LBM.nz - 1:
                                    c_z = -(1.0 / 18.0) / n_ref * (
                                        self.LBM.rho[i, j + 1] - self.LBM.rho[i, j - 1])
                                a_z = (f_z - beta * (u0[1] + c_z)) / (1.0 + beta)
                                a = ti.Vector([a_r, a_z, 0.0])
                                u = ti.Vector([(u0[0] + s + 0.5 * a_r) * f_rec,
                                               u0[1] + c_z + a_z, 0.0])
                        else:
                            vmag = ti.sqrt(v_phys.dot(v_phys))
                            denom = 1.0 + 0.5 * beta
                            denom = 0.5 * (denom
                                           + ti.sqrt(denom * denom
                                                     + 2.0 * gamma * vmag))
                            u = v_phys / denom
                            a -= beta * u + gamma * ti.sqrt(u.dot(u)) * u
                    else:
                        vmag = ti.sqrt(v_phys.dot(v_phys))
                        if gamma > 0.0 and vmag > EPS:
                            # Forchheimer keeps the shared-scalar magnitude solve on the
                            # physical pre-drag velocity with the plain beta.
                            denom = 1.0 + 0.5 * beta
                            denom = 0.5 * (denom
                                           + ti.sqrt(denom * denom
                                                     + 2.0 * gamma * vmag))
                            u = v_phys / denom
                        else:
                            u = ti.Vector([v_phys[0] / (1.0 + 0.5 * beta * f_rec),
                                           v_phys[1] / (1.0 + 0.5 * beta), 0.0])
                        a -= beta * u + gamma * ti.sqrt(u.dot(u)) * u
                else:
                    vmag = ti.sqrt(v.dot(v))
                    denom = 1.0 + 0.5 * beta
                    if gamma > 0.0 and vmag > EPS:
                        denom = 0.5 * (denom + ti.sqrt(denom * denom + 2.0 * gamma * vmag))
                    u = v / denom
                    a -= beta * u + gamma * ti.sqrt(u.dot(u)) * u
        return a, u

    @ti.func
    def _ext_acc(self):
        """External acceleration, gated on ForceModel (NONE = zero drive).

        Without the gate ``ForceModel.NONE`` silently drives flow; GUO compiles to
        the identical load.
        """
        a = ti.Vector([0.0, 0.0, 0.0])
        if ti.static(self.LBM.force_term_model == ForceModel.GUO):
            a = ti.Vector([self.LBM.ext_f[None][0], self.LBM.ext_f[None][1], 0.0])
        return a

    @ti.func
    def _thermal_pressure_acc(self, i, j, rho):
        """Thermal ideal-gas pressure force as acceleration (LU), ax form.

        温度→压强→流动耦合（与 2D/3D thermal_pressure_force 同构）：
            cs²∇ρ − ∇(cs²ρθ) = Σ_α w_α e_α ρ_nb(1−θ_nb)，θ 由 Trange 线性映射给出。
        T ≡ TRef ⇒ 逐位零；均匀 T ≠ TRef ⇒ Σw e = 0 ⇒ 精确零。缺邻取本格值（零梯度
        外推，不 wrap）。开关 = thermalPressure.TRef（<=0 即 OFF）。
        """
        a = ti.Vector([0.0, 0.0, 0.0])
        if ti.static(self.LBM.temperature):
            T_ref = self.LBM._thermal_T_ref[None]
            if T_ref > 0.0:
                rho0 = self._mom_rho(rho)
                theta0 = ((self.LBM.TF_v_ref + self.LBM.TF_S[i, j] * self.LBM.TF_v_scale)
                          / T_ref)
                f0 = rho0 * (1.0 - theta0)
                for q in ti.static(range(1, 9)):
                    e = self.LBM.e9[q]
                    nb_i = i + e[0]
                    nb_j = j + e[1]
                    if (nb_i < 0 or nb_i >= self.LBM.nr
                            or nb_j < 0 or nb_j >= self.LBM.nz):
                        a += self.LBM.w9[q] * ti.Vector([e[0], e[1], 0.0]) * f0
                    else:
                        theta_nb = ((self.LBM.TF_v_ref
                                     + self.LBM.TF_S[nb_i, nb_j] * self.LBM.TF_v_scale)
                                    / T_ref)
                        a += (self.LBM.w9[q] * ti.Vector([e[0], e[1], 0.0])
                              * (self._mom_rho(self.LBM.rho[nb_i, nb_j])
                                 * (1.0 - theta_nb)))
        return a

    @ti.func
    def _acceleration_at_velocity(self, i, j, u, rho):
        """Acceleration for an ALREADY-PHYSICAL velocity (init / wall / seed path).

        The A22 reconstruction does not apply here -- adding it would double-count
        and flip the domain mass account.
        """
        a = self._ext_acc()
        if ti.static(self.LBM._has_ibm):
            # IBM acceleration on the already-physical-velocity paths.
            a += self.LBM.ibm.f_ibm[i, j] / ti.max(self._mom_rho(rho), EPS)
        a += self._thermal_pressure_acc(i, j, rho)
        if ti.static(self.LBM.poro):
            eps = ti.max(1.0 - self.LBM.solid[i, j], EPS)
            a *= eps
            beta = eps * self._mu_lu(i, j) * self.LBM.coefDarcy[i, j]
            gamma = eps * self.LBM.coefForchheimer[i, j]
            if ti.static(self.LBM._drag_exact_expint):
                # Same exact exchange as `_acceleration`; no early `return` (a
                # runtime-guarded return is a documented Taichi foot-gun here).
                w = 1.0 - 0.5 * beta + beta * beta / 6.0
                if beta > 1.0e-4:
                    w = (1.0 - ti.exp(-beta)) / beta
                if gamma == 0.0:
                    a = w * (a - beta * u)
                else:
                    a -= beta * u + gamma * ti.sqrt(u.dot(u)) * u
            elif ti.static(self.LBM._axis_drag_physical):
                u_drag = u
                if i == 0 and (beta > 0.0 or gamma > 0.0):
                    u_drag = ti.Vector([0.0, u[1], 0.0])
                a -= beta * u_drag + gamma * ti.sqrt(u_drag.dot(u_drag)) * u_drag
            else:
                # No seed correction here BY DERIVATION: the input is already a
                # physical velocity estimate, so the drag acts on it as-is.
                a -= beta * u + gamma * ti.sqrt(u.dot(u)) * u
        return a

    @ti.func
    def axis_geom_at_static(self, r_lu):
        """The static axis-row geometric polarisation ``(1/3)/r_lu`` -- ONE copy.

        Both the source seed (``_source``) and the read-side take-back
        (``_macro_local``) must take it from here.  ``r_lu = r/dx`` is the LATTICE
        radius, so the value is per lattice cell.
        """
        return (1.0 / 3.0) / r_lu

    @ti.func
    def axis_geom_seed_readback(self, carrier, r, r_lu):
        """Single source of truth for the axis-row geometric seed PAIR.

        Contract: inputs/outputs are in the STORED book units ``G = r*f``, and the
        return value corrects the first-moment book ``Sigma_k e_{k,r} G_k``.  The
        seed side adds it (``_source``), the read side removes it (``_macro_local``);
        neither may re-assemble the constant on its own.  ``r`` is the physical
        radius, ``r_lu = r/dx`` the lattice radius, so ``0.5*r*at_static`` is
        ``dx/6`` up to the f32 evaluation order, kept exactly as the call sites had
        it.
        """
        return (0.5 * r * self.axis_geom_at_static(r_lu)
                * (carrier - self.LBM._p_eq_rho0))

    @ti.func
    def _macro_local(self, G, r, tau_paper, i, j):
        sumG = 0.0
        mr = 0.0
        mz = 0.0
        for k in ti.static(range(9)):
            sumG += G[k]
            mr += self.LBM.e9[k][0] * G[k]
            mz += self.LBM.e9[k][1] * G[k]
        rho = ti.max(sumG / r, EPS)
        if ti.static(self.LBM._p_eq_split_pressure):
            # 8.19 (c): read half of the double book.  The split arm's first-moment
            # book is Sigma e G = r*rho0*u + 0.5 r (Theta - rho0) at_static, so the raw
            # first moment is short by exactly the carrier difference; at_static =
            # (1/3)/r_lu = 2 s sits on the LATTICE radius.
            mr += self.axis_geom_seed_readback(rho, r, r / self.LBM.dx)
        div = self._mom_divisor(r, rho)
        u0 = ti.Vector([mr / div, mz / div, 0.0])
        if ti.static(self.LBM._p_eq_split_pressure):
            if i == 0:
                # r = 0 symmetry: d u_z / d r = 0 on the axis, so the axis row's axial
                # velocity IS row 1's.  Reading the raw moment instead carries a fixed
                # O(r_1/r_0) excess (the diagonal pops arrive with r_1's volumetric
                # weight while the node divides by r_0), which the 8.19 seed/readback
                # pair does not own and which inflates the row ~6.4x.  Read row 1's own
                # macro book, not `v_raw[1, j]`: ab_macro_from_G writes v_raw in a
                # single parallel kernel, so a cross-cell read is a scheduling race.
                _mz1 = 0.0
                for _k in ti.static(range(9)):
                    _mz1 += self.LBM.e9[_k][1] * self.LBM.G_buffer[1, j][_k]
                u0 = ti.Vector([u0[0],
                                _mz1 / (self.LBM.r_field[1] * self.LBM._p_eq_rho0),
                                0.0])
        a, u_forced = self._acceleration(i, j, u0, rho, tau_paper)
        # Geometric terms are LATTICE expressions while the distribution carries the
        # PHYSICAL radius, so r_lu makes the transformed velocity dimensionally
        # consistent for any dx (bit-identical at dx = 1, as every validated fixture).
        r_lu = r / self.LBM.dx
        ur = (u0[0] + 0.5 * a[0] + 1.0 / (6.0 * r_lu)) * r_lu / (r_lu + tau_paper / 3.0)
        return rho, ti.Vector([ur, u_forced[1], 0.0]), a

    @ti.func
    def _radial_recon(self, i, j, r_lu, tau_paper):
        """The radial momentum reconstruction pair ``(f_rec, s)``.

        ``s = cs^2/(2 r_lu)`` and ``f_rec = r_lu/(r_lu + tau*cs^2)``, cs^2 = 1/3 on
        the fixed lattice.  Returned as a pair because the caller keeps using them.
        """
        return (r_lu / (r_lu + tau_paper / 3.0),
                self.LBM.dx / (6.0 * self.LBM.r_field[i]))

    @ti.func
    def _source(self, k, rho, u, r, tau_paper, acceleration):
        """Rong2010 Eq. (9) source used by the porous adaptation."""
        sf = tau_paper + 0.5
        r_lu = r / self.LBM.dx              # geometric term: lattice radius
        at_r = acceleration[0] + (1.0 / 3.0) / r_lu * (1.0 - 2.0 * sf * u[0] / r_lu)
        at_z = acceleration[1]
        rho0 = self.LBM._p_eq_rho0
        if ti.static(self.LBM._p_eq_split_pressure):
            # SPLIT arm: the momentum carrier is rho0, NOT the local Theta, so the
            # density-arm source would leave a per-step mass source into the pressure
            # carrier and inject r*Theta*at instead of r*rho0*at.  The Guo (2002) shape
            # with F = rho0*at is pressure-NEUTRAL and carries exactly rho0*a:
            #     S_k = r w_k [ 3 (e_k - u).F + 9 (e_k.u)(e_k.F) ]
            #     Sigma S = 0,   Sigma e S = r F.
            # The force half may carry ONLY the u_r-dependent part of the geometric
            # drive: the static polarisation has no finite axis-row limit and is booked
            # by the seed pair below.
            at_r_split = acceleration[0] - 2.0 * sf * (1.0 / 3.0) * u[0] / (r_lu * r_lu)
            force_r = rho0 * at_r_split
            force_z = rho0 * at_z
            eu = self.LBM.e9[k][0] * u[0] + self.LBM.e9[k][1] * u[1]
            ef = self.LBM.e9[k][0] * force_r + self.LBM.e9[k][1] * force_z
            # 8.19 (b): source half of the double book -- the static geometric seed at
            # the ZEROTH book's carrier Theta: no mass, and exactly the first moment the
            # read-side take-back removes.  at_static = 2 s.
            seed = (3.0 * self.LBM.e9[k][0] * self.axis_geom_at_static(r_lu)
                    * (r * self.LBM.w9[k] * rho))
            return (r * self.LBM.w9[k]
                    * (3.0 * ((self.LBM.e9[k][0] - u[0]) * force_r
                              + (self.LBM.e9[k][1] - u[1]) * force_z)
                       + 9.0 * eu * ef)) + seed
        geq_force = self._geq(k, rho, u, r, 1.0)
        K = 3.0 * ((self.LBM.e9[k][0] - u[0]) * at_r
                   + (self.LBM.e9[k][1] - u[1]) * at_z)
        return K * geq_force

    @ti.func
    def _mrt_axis_source_moments(self, Geq, u, acceleration):
        """Axis-row (i = 0) moment source -- the r -> 0 REGULAR content only.

        The interior source's effective radial drive is
            A_r = a_r + (cs^2/r_lu) (1 - 2 sf u_r / r_lu)
        and its geometric half has NO finite limit on the half-cell axis row, so under
        the reflection-symmetric closure only the Cartesian drive survives:
            Phi_3 = Phi_4 = 0,   Phi_5 = r0 rho a_z,   Phi_1 = 6 r0 rho u_z a_z
        MRT needs it because it injects through seven different (1 - s_q/2) margins
        rather than one weight, which reshapes the source channel by channel.  Armed
        by ``set_mrt_axis_closure`` alone, never by ``set_mrt_rates_wang``.
        """
        src = ti.Vector([0.0] * 9)
        for q in ti.static(range(9)):
            K = 3.0 * ((self.LBM.e9[q][0] - u[0]) * acceleration[0]
                       + (self.LBM.e9[q][1] - u[1]) * acceleration[1])
            src[q] = K * Geq[q]
        return mrt_transform_D2Q9(src, ti.f32)

    @ti.func
    def _mrt_source_moments(self, source, Geq, rho, u, r, tau_paper, acceleration,
                            eps, row):
        """Moment-space force source ``Phi`` for the MRT collision.

        Every branch lands in MOMENT space (see ``_collide_mrt``):
        NON-POROUS interior: ``Phi = M @ S``, the projection of the Guo2009 /
        Rong2010 Eq.(9) population source -- the exact finite sum, NOT the
        hand-simplified closed-form table (that table is falsified by
        tests/axisym/strict/test_ax_ab_mrt_moment_source.py).
        NON-POROUS axis row: the regular source above.
        POROUS: the exact Rong (2010) Eq.(24) moment source, the 1/eps generalization,
        which cannot be recovered by projecting the body-force population source.
        """
        phi = mrt_transform_D2Q9(source, ti.f32)
        # Single exit: a `return` inside a runtime branch is a TaichiSyntaxError.
        axis_row = 0
        if ti.static(self.LBM._mrt_axis_regular and not self.LBM.poro):
            if row == 0:
                axis_row = 1
        if axis_row == 1:
            # i == 0 is the symmetry axis; the interior projection has no limit there.
            phi = self._mrt_axis_source_moments(Geq, u, acceleration)
        elif ti.static(self.LBM.poro):
            sf = tau_paper + 0.5
            r_lu = r / self.LBM.dx          # geometric term: lattice radius
            at_r = acceleration[0] + (1.0 / 3.0) / r_lu * (1.0 - 2.0 * sf * u[0] / r_lu)
            at_z = acceleration[1]
            uF = u[0] * at_r + u[1] * at_z
            phi[0] = 0.0
            phi[1] = r * rho * 6.0 * uF / eps
            phi[2] = -phi[1]
            phi[3] = r * rho * at_r
            phi[4] = -phi[3]
            phi[5] = r * rho * at_z
            phi[6] = -phi[5]
            phi[7] = r * rho * 2.0 * (u[0] * at_r - u[1] * at_z) / eps
            phi[8] = r * rho * (u[0] * at_z + u[1] * at_r) / eps
        return phi

    @ti.func
    def _collide_mrt(self, G, Geq, source, rho, u, r, tau_paper, acceleration,
                     eps, row):
        """Wang MRT collision: moment-space relaxation AND moment-space forcing.

            m+ = m - S (m - m^eq) + (I - S/2) Phi,        post = M^-1 m+

        THE FORCING MUST LIVE IN MOMENT SPACE.  BGK recovers the ``omega/2`` of a
        velocity-space source from its own relaxation term, because ``meq`` is built
        on the half-shifted velocity; MRT relaxes the conserved moments at rate 0, so
        that channel is off and the source must carry the FULL force
        (``(1 - s/2) = 1`` on m0/m3/m5).  A velocity-space ``(1 - omega/2)`` with
        rate-0 conserved moments gives ``(1 - omega/2) rho a`` per step -- measured at
        0.52 of the correct value for omega = 0.8, which is why the degenerate
        all-omega rate set was the only stable one.  The CE requirement is that ONE
        matrix appear in relaxation and source; it does NOT fix its entries.  The
        momentum rows keep ``s = omega`` here (rate 0 leaves the geometric axis mode
        undamped and it diverges for nu > 1/6); what MRT buys is the ghost block.
        ALL-OMEGA PARITY: ``M^-1 (I - omega/2) M S == (1 - omega/2) S``, so the
        degenerate rate set is still the BGK branch.
        """
        m = mrt_transform_D2Q9(G, ti.f32)
        meq = mrt_transform_D2Q9(Geq, ti.f32)
        phi = self._mrt_source_moments(source, Geq, rho, u, r, tau_paper,
                                       acceleration, eps, row)
        for q in ti.static(range(9)):
            rate = self.LBM.s_mrt[q]
            m[q] -= rate * (m[q] - meq[q])
            m[q] += (1.0 - 0.5 * rate) * phi[q]
        return mrt_invtransform_D2Q9(m, ti.f32)

    @ti.func
    def _wall_mrt(self, Geq_w, neq_w, source_w, rho, u, r, tau_paper,
                  acceleration, eps, row):
        """Paper MRT NEES postcollision wall state, moment-space forcing.

        Same convention as the bulk ``_collide_mrt``: the non-equilibrium moment
        relaxes at rate ``s`` and the source enters with ``(1 - 0.5 s)``, so the
        conserved moments receive the FULL force.  At all-omega this reduces to the
        BGK wall stamp exactly.
        """
        mneq = mrt_transform_D2Q9(neq_w, ti.f32)
        phi = self._mrt_source_moments(source_w, Geq_w, rho, u, r, tau_paper,
                                       acceleration, eps, row)
        for q in ti.static(range(9)):
            rate = self.LBM.s_mrt[q]
            mneq[q] = (1.0 - rate) * mneq[q] + (1.0 - 0.5 * rate) * phi[q]
        corr = mrt_invtransform_D2Q9(mneq, ti.f32)
        out = ti.Vector([0.0] * 9)
        for q in ti.static(range(9)):
            out[q] = Geq_w[q] + corr[q]
        return out

    @ti.kernel
    def init_flow_strict(self):
        for i, j in self.LBM.rho:
            r = self.LBM.r_field[i]
            rho = ti.max(self.LBM.rho[i, j], EPS)
            u = self.LBM.v_raw[i, j]
            tau_paper = 3.0 * self._mu_lu(i, j)
            acceleration = self._acceleration_at_velocity(i, j, u, rho)
            for k in ti.static(range(9)):
                geq = self._geq(k, rho, u, r, self._porosity(i, j))
                source = 0.0
                source = self._source(
                    k, rho, u, r, tau_paper, acceleration)
                self.LBM.G_comp[i, j][k] = geq - 0.5 * source
            if ti.static(not self.LBM._single_buffer_aa):
                self.LBM.G_buffer[i, j] = self.LBM.G_comp[i, j]

    @ti.kernel
    def ab_step_fluid(self):
        if ti.static(GPU_BLOCK_DIM > 0):
            ti.loop_config(block_dim=GPU_BLOCK_DIM)
        for i, j in self.LBM.rho:
            if self.LBM.solid[i, j] >= 1:
                # Fully solid cell: dead water.  Without the gate rho collapses to EPS
                # and v_raw = mr/1e-12 explodes into NaN by step 3.
                continue
            r = self.LBM.r_field[i]
            G = self.LBM.G_comp[i, j]
            tau_paper = 3.0 * self._mu_lu(i, j)
            rho, u, acceleration = self._macro_local(G, r, tau_paper, i, j)
            tau_paper = 3.0 * self._mu_lu(i, j)
            omega = ti.min(1.0 / (tau_paper + 0.5), OMEGA_BGK_MAX)
            post = ti.Vector([0.0] * 9)
            Geq = ti.Vector([0.0] * 9)
            source_vec = ti.Vector([0.0] * 9)
            for k in ti.static(range(9)):
                Geq[k] = self._geq(k, rho, u, r, self._porosity(i, j))
                source_vec[k] = self._source(
                    k, rho, u, r, tau_paper, acceleration)
            if ti.static(self.LBM._source_mass_projection):
                # Make the source exactly mass-neutral (Sigma S = 0): the Eq.(9) porous
                # source carries a dc-proportional rest-state mass moment that drains the
                # domain H-total.  Sigma w9 = 1, so subtracting sum(S)*w9 zeroes the mass
                # moment and keeps the momentum moment to first order.
                s_mass = 0.0
                for k in ti.static(range(9)):
                    s_mass += source_vec[k]
                for k in ti.static(range(9)):
                    source_vec[k] -= s_mass * self.LBM.w9[k]
            if ti.static(self.LBM.collision_model == COLLISION_MODEL.MRT):
                post = self._collide_mrt(G, Geq, source_vec, rho, u, r, tau_paper, acceleration, self._porosity(i, j), i)
                if ti.static(self.LBM._has_psc):
                    psc_b = self.LBM.psc.b[i, j]
                    if psc_b > 0.0:
                        psc_us = self.LBM.psc.u_s[i, j]
                        psc_bid = self.LBM.psc.body_id[i, j]
                        us2 = ti.Vector([psc_us[0], psc_us[1], 0.0])
                        d_f = ti.Vector([0.0, 0.0, 0.0])
                        for k in ti.static(range(9)):
                            geq_s = self._geq(k, rho, us2, r, self._porosity(i, j))
                            om_s = self.LBM.psc.omega_s(G[k], geq_s, tau_paper + 0.5)
                            post[k] += psc_b * (om_s - (post[k] - G[k]))
                            d_f += -(2.0 * ti.math.pi / self.LBM.dx) * psc_b * om_s * self.LBM.e9[k]
                        for c in ti.static(range(2)):
                            ti.atomic_add(self.LBM.psc.force[psc_bid][c], d_f[c])
            else:
                psc_b = 0.0
                psc_bid = -1
                psc_us = ti.Vector([0.0, 0.0, 0.0])
                d_f = ti.Vector([0.0, 0.0, 0.0])
                if ti.static(self.LBM._has_psc):
                    psc_b = self.LBM.psc.b[i, j]
                    if psc_b > 0.0:
                        psc_us = self.LBM.psc.u_s[i, j]
                        psc_bid = self.LBM.psc.body_id[i, j]
                for k in ti.static(range(9)):
                    if ti.static(self.LBM._has_psc):
                        post_coll = (1.0 - omega) * G[k] + omega * Geq[k]
                        if psc_b > 0.0:
                            us2 = ti.Vector([psc_us[0], psc_us[1], 0.0])
                            geq_s = self._geq(k, rho, us2, r, self._porosity(i, j))
                            om_s = self.LBM.psc.omega_s(G[k], geq_s, tau_paper + 0.5)
                            post_coll += psc_b * (om_s - (post_coll - G[k]))
                            d_f += -(2.0 * ti.math.pi / self.LBM.dx) * psc_b * om_s * self.LBM.e9[k]
                        post[k] = post_coll + (1.0 - 0.5 * omega) * source_vec[k]
                    else:
                        post[k] = (1.0 - omega) * G[k] + omega * Geq[k] + (1.0 - 0.5 * omega) * source_vec[k]
                if ti.static(self.LBM._has_psc):
                    if psc_bid >= 0:
                        for c in ti.static(range(2)):
                            ti.atomic_add(self.LBM.psc.force[psc_bid][c], d_f[c])

            # The r*drho*w9 injection belongs post-stream: see `ab_inject_pyro_mass`.
            for k in ti.static(range(9)):
                ni = i + self.LBM.e9[k][0]
                nj = j + self.LBM.e9[k][1]
                if nj < 0:
                    nj += self.LBM.nz
                if nj >= self.LBM.nz:
                    nj -= self.LBM.nz
                if ni < 0:
                    if ti.static(self.LBM._axis_bc_mode == 1):
                        # Control experiment: full reversal (WRONG symmetry).
                        if k == 3:
                            self.LBM.G_buffer[0, nj][1] = post[k]
                        elif k == 6:
                            self.LBM.G_buffer[0, nj][8] = post[k]
                        elif k == 7:
                            self.LBM.G_buffer[0, nj][5] = post[k]
                    else:
                        # Specular reflection: the exact symmetry map at r=0.
                        if k == 3:
                            self.LBM.G_buffer[0, nj][1] = post[k]
                        elif k == 6:
                            self.LBM.G_buffer[0, nj][5] = post[k]
                        elif k == 7:
                            self.LBM.G_buffer[0, nj][8] = post[k]
                elif ni < self.LBM.nr:
                    if self.LBM.solid[ni, nj] >= 1:
                        # Interior fully-solid neighbour: pure halfway
                        # Interior fully-solid neighbour: pure halfway bounce-back
                        # (f_opp = f_in, no rescale); each slot keeps one writer.
                        self.LBM.G_buffer[i, j][ti.static(self.LBM.opp[k])] = post[k]
                    else:
                        self.LBM.G_buffer[ni, nj][k] = post[k]

        # Halfway outer wall Eq.(48)-(50), periodic axial direction.
        iw = self.LBM.nr - 1
        i2 = self.LBM.nr - 2
        rw = self.LBM.r_field[iw] + self.LBM.dx
        delta = 0.5
        for j in range(self.LBM.nz):
            G1 = self.LBM.G_comp[iw, j]
            G2 = self.LBM.G_comp[i2, j]
            tau1 = 3.0 * self._mu_lu(iw, j)
            tau2 = 3.0 * self._mu_lu(i2, j)
            rho1, u1, acc1_macro = self._macro_local(G1, self.LBM.r_field[iw], tau1, iw, j)
            rho2, u2, _ = self._macro_local(G2, self.LBM.r_field[i2], tau2, i2, j)
            tau1 = 3.0 * self._mu_lu(iw, j)
            omega = ti.min(1.0 / (tau1 + 0.5), OMEGA_BGK_MAX)
            uw = ti.Vector([0.0, 0.0, 0.0])
            wall_u = ((3.0 - delta) * uw + (delta * delta - 1.0) * u1 - (1.0 - delta) * (1.0 - delta) * u2) / (1.0 + delta)
            if ti.static(self.LBM._wall_bc_mode == 0):
                # NEES closure (paper Eq.(48)-(50)) kept VERBATIM for bit-identity.
                wall_acceleration = self._acceleration_at_velocity(iw, j, wall_u, rho1)
                wall_geq = ti.Vector([0.0] * 9)
                wall_neq = ti.Vector([0.0] * 9)
                wall_source = ti.Vector([0.0] * 9)
                for q in ti.static(range(9)):
                    eq1 = self._geq(q, rho1, u1, self.LBM.r_field[iw], self._porosity(iw, j))
                    eq2 = self._geq(q, rho2, u2, self.LBM.r_field[i2], self._porosity(i2, j))
                    wall_geq[q] = self._geq(q, rho1, wall_u, rw, self._porosity(iw, j))
                    wall_neq[q] = delta * (G1[q] - eq1) + (1.0 - delta) * (G2[q] - eq2)
                    wall_source[q] = self._source(
                        q, rho1, wall_u, rw, tau1, wall_acceleration)
                if ti.static(self.LBM.collision_model == COLLISION_MODEL.MRT):
                    wall_post = self._wall_mrt(wall_geq, wall_neq, wall_source, rho1, wall_u, rw, tau1, wall_acceleration, self._porosity(iw, j), iw)
                    if ti.static(self.LBM._wall_mass_projection):
                        # Same reflection constraint as the BGK branch: scale the three
                        # incoming stamps to the wall cell's own outward trio.
                        eq1_mrt = ti.Vector([0.0] * 9)
                        src1_mrt = ti.Vector([0.0] * 9)
                        for q in ti.static(range(9)):
                            eq1_mrt[q] = self._geq(q, rho1, u1, self.LBM.r_field[iw], self._porosity(iw, j))
                            src1_mrt[q] = self._source(
                                q, rho1, u1, self.LBM.r_field[iw], tau1, acc1_macro)
                        post1_mrt = self._collide_mrt(G1, eq1_mrt, src1_mrt, rho1, u1, self.LBM.r_field[iw], tau1, acc1_macro, self._porosity(iw, j), iw)
                        m_out_mrt = post1_mrt[1] + post1_mrt[5] + post1_mrt[8]
                        m_in_mrt = wall_post[3] + wall_post[7] + wall_post[6]
                        scale_mrt = 1.0
                        if ti.abs(m_in_mrt) > EPS:
                            scale_mrt = m_out_mrt / m_in_mrt
                        wall_post[3] *= scale_mrt
                        wall_post[7] *= scale_mrt
                        wall_post[6] *= scale_mrt
                    for qi in ti.static([3, 7, 6]):
                        self.LBM.G_buffer[iw, j][qi] = wall_post[qi]
                else:
                    stamp3 = wall_geq[3] + (1.0 - omega) * wall_neq[3] + (1.0 - 0.5 * omega) * wall_source[3]
                    stamp7 = wall_geq[7] + (1.0 - omega) * wall_neq[7] + (1.0 - 0.5 * omega) * wall_source[7]
                    stamp6 = wall_geq[6] + (1.0 - omega) * wall_neq[6] + (1.0 - 0.5 * omega) * wall_source[6]
                    if ti.static(self.LBM._wall_mass_projection):
                        # Conservation reference: the wall cell's own outward
                        # post-collision mass, built with the SAME ingredients as the
                        # interior formula (u1/acc1 from _macro_local).
                        m_out = 0.0
                        for q in ti.static([1, 5, 8]):
                            eq1q = self._geq(q, rho1, u1, self.LBM.r_field[iw], self._porosity(iw, j))
                            src1q = self._source(q, rho1, u1, self.LBM.r_field[iw], tau1, acc1_macro)
                            m_out += (1.0 - omega) * G1[q] + omega * eq1q + (1.0 - 0.5 * omega) * src1q
                        m_in = stamp3 + stamp7 + stamp6
                        scale = 1.0
                        if ti.abs(m_in) > EPS:
                            scale = m_out / m_in
                        stamp3 *= scale
                        stamp7 *= scale
                        stamp6 *= scale
                    self.LBM.G_buffer[iw, j][3] = stamp3
                    self.LBM.G_buffer[iw, j][7] = stamp7
                    self.LBM.G_buffer[iw, j][6] = stamp6
            else:
                # Research closures (bb / nee / neeb): rebuild node 1's postcollision
                # state, then the three incoming links streaming cannot fill.
                acc1 = self._acceleration_at_velocity(iw, j, u1, rho1)
                eq1_vec = ti.Vector([0.0] * 9)
                src1_vec = ti.Vector([0.0] * 9)
                for q in ti.static(range(9)):
                    eq1_vec[q] = self._geq(q, rho1, u1, self.LBM.r_field[iw], self._porosity(iw, j))
                    src1_vec[q] = self._source(
                        q, rho1, u1, self.LBM.r_field[iw], tau1, acc1)
                post1 = ti.Vector([0.0] * 9)
                if ti.static(self.LBM.collision_model == COLLISION_MODEL.MRT):
                    post1 = self._collide_mrt(G1, eq1_vec, src1_vec, rho1, u1, self.LBM.r_field[iw], tau1, acc1, self._porosity(iw, j), iw)
                else:
                    for q in ti.static(range(9)):
                        post1[q] = (1.0 - omega) * G1[q] + omega * eq1_vec[q] + (1.0 - 0.5 * omega) * src1_vec[q]
                geqw = ti.Vector([0.0] * 9)
                for q in ti.static(range(9)):
                    # Node-radius wall equilibrium (G = r*f carries the node radius;
                    # mixing an rw-weighted wall eq with r_iw-weighted neq injects mass).
                    geqw[q] = self._geq(q, rho1, wall_u, self.LBM.r_field[iw], self._porosity(iw, j))
                if ti.static(self.LBM._wall_bc_mode == 1):
                    # Halfway bounce-back: full reversal (1->3, 5->7, 8->6).
                    self.LBM.G_buffer[iw, j][3] = post1[1]
                    self.LBM.G_buffer[iw, j][7] = post1[5]
                    self.LBM.G_buffer[iw, j][6] = post1[8]
                elif ti.static(self.LBM._wall_bc_mode == 4):
                    # NEE-n: wall equilibrium + the node's PRE-collision non-eq part.
                    self.LBM.G_buffer[iw, j][3] = geqw[3] + G1[3] - eq1_vec[3]
                    self.LBM.G_buffer[iw, j][7] = geqw[7] + G1[7] - eq1_vec[7]
                    self.LBM.G_buffer[iw, j][6] = geqw[6] + G1[6] - eq1_vec[6]
                else:
                    # NEEB-n: wall equilibrium + the bounced POSTCOLLISION non-eq part.
                    self.LBM.G_buffer[iw, j][3] = geqw[3] + post1[1] - eq1_vec[1]
                    self.LBM.G_buffer[iw, j][7] = geqw[7] + post1[5] - eq1_vec[5]
                    self.LBM.G_buffer[iw, j][6] = geqw[6] + post1[8] - eq1_vec[8]

    @ti.kernel
    def ab_inject_pyro_mass(self):
        """Deliver the chemistry gas mass source into the post-streamed ``G_buffer``.

        MUST run after collide+stream (and the z-face stamps) and before
        ``ab_macro_from_G`` reads the buffer: an isotropic rest-mass source adds
        ``r_i*drho`` and the readout divides by the SAME ``r_i``.  Pre-stream
        placement lets the same step advect the newborn mass, and on ``G = r*f`` a
        population keeps its SOURCE node's radius while the readout divides by the
        RECEIVING node's (axis cell 4/3 drho, wall cell ~0.82 drho).  Ring totals
        were unaffected -- this is local delivery, not a leak.
        ``Sigma_k e_k w9_k = 0`` ⇒ no momentum is created.
        """
        for i, j in self.LBM.rho:
            drho_local = self.LBM.drho[i, j]
            self.LBM.drho[i, j] = 0.0
            if drho_local != 0.0:
                r = self.LBM.r_field[i]
                drho_local = pyro_lattice_increment(self.LBM, i, j, drho_local)
                if ti.static(self.LBM._p_eq_split_pressure):
                    # SPLIT arm: the zeroth moment is Theta, so a mass source sigma
                    # must enter as Sigma G = rho0*drho_lat to reproduce OF's
                    # div u = sigma/rho_phys with NO pressure ramp (Yuan et al. 2019).
                    drho_local *= self.LBM._p_eq_rho0
                for k in ti.static(range(9)):
                    w_k = self.LBM.w9[k]
                    if ti.static(self.LBM._pres_on and self.LBM._pres_source_momentum):
                        # Twin of the fused injector's momentum book: w (1 + 3 e.u)
                        # keeps the mass increment at drho and adds exactly drho*u.
                        u_l = self.LBM.v[i, j]
                        eu = self.LBM.e9[k][0] * u_l[0] + self.LBM.e9[k][1] * u_l[1]
                        # shared with LBM2D (common/_pressure_ledger.py)
                        w_k *= ledger_source_weight(1.0, eu, 1.0)
                    self.LBM.G_buffer[i, j][k] += r * drho_local * w_k

    # 产气体积源投影：注入后把本步注入体积以 Guo 二阶速度位移写进 G_buffer，使
    # div(ρu) 逐步携带源体积。全部为新增内核，现有核语句序列零接触。

    @ti.kernel
    def ab_pyro_projection_prepare(self):
        """需求场 d = drho - div(rho*u)  [密度 / 格子步]。

        d 的第一项就是注入核写入的 `drho` 本身，不是 `(sum(G)/r - rho_prev)`：宏恢复
        跑在注入之后，`rho`/`v` 仍是上一步碰撞前的量。必须跑在 `ab_inject_pyro_mass`
        **之前**（该核读 `drho` 后清零），步进顺序 prepare -> inject -> solve/apply。
        第二项是当前种群已携带的出流；投影只补缺口，已发育的出流不会被二次加速。
        """
        for i, j in self.LBM.rho:
            # Face radii (i+1) on purpose: the cell radius would be a third divergence
            # book (tests/misc/test_divergence_books_are_not_the_same.py).
            im = ti.max(i - 1, 0)
            ip = ti.min(i + 1, self.LBM.nr - 1)
            jm = ti.max(j - 1, 0)
            jp = ti.min(j + 1, self.LBM.nz - 1)
            ru_r = self.LBM.rho[ip, j] * self.LBM.v[ip, j][0]
            ru_l = self.LBM.rho[im, j] * self.LBM.v[im, j][0]
            ru_t = self.LBM.rho[i, jp] * self.LBM.v[i, jp][1]
            ru_b = self.LBM.rho[i, jm] * self.LBM.v[i, jm][1]
            div = 0.5 * ((ru_r - ru_l) + (ru_t - ru_b))
            self.LBM._pyro_demand[i, j] = self.LBM.drho[i, j] - div

    @ti.kernel
    def ab_pyro_projection_prepare_source(self):
        """SOURCE-ONLY demand: d = 本步注入体积(+ thermal expansion)。

        残差形式要求投影消除整个已发育场的散度，而驱动管流中该残差远大于气源
        （峰 |div| 9.5e-3 vs 注入 2.0e-5），全 Neumann du 改不了造成它的边界通量
        ⇒ 边界 stamp 与投影以增益 >1 互相抵消（|d| 增长 198×/步，腿 NaN）。源形式
        断开此反馈：每步只给新生气体(及热膨胀)恰好其体积所需的速度，其余交给弱可压
        压力载体。thermal expansion 放此处而非密度源：等压理想气 rho 是演化方程非
        源项，局部质量汇会抽走 81.3% 局部气体却无流补位。
        """
        for i, j in self.LBM.rho:
            d = pyro_lattice_increment(self.LBM, i, j, self.LBM.drho[i, j])
            if ti.static(self.LBM._pyro_expansion):
                T = self.LBM.TF_v_ref + self.LBM.TF_S[i, j] * self.LBM.TF_v_scale
                dT = (self.LBM.TF_S[i, j] - self.LBM._pyro_T_prev[i, j]) \
                    * self.LBM.TF_v_scale
                # rho * (1/T) DT/Dt over one lattice step; heating => outflow.  EPS is
                # a divide-by-zero guard only, NOT a clamp (transport ops never clamp).
                d += self.LBM.rho[i, j] * dT / ti.max(T, EPS)
                self.LBM._pyro_T_prev[i, j] = self.LBM.TF_S[i, j]
            # Drag capacity: ask only for the volume the local Darcy drag can carry.
            if ti.static(self.LBM._pyro_projection_mobility):
                d *= self.pyro_darcy_capacity(i, j)
            self.LBM._pyro_demand[i, j] = d

    @ti.func
    def pyro_darcy_capacity(self, i: ti.i32, j: ti.i32):
        """Fraction of a demanded divergence the local Darcy drag can carry in one step.

        ``1 / (1 + beta/2)`` is THIS solver's own one-step velocity map under a
        linear drag, used here as a CAPACITY, not as a derived projection: beta -> 0
        gives 1 (ask for the whole volume), large beta gives ~2/beta (near-frozen
        pore).  Volume the drag cannot carry does not disappear -- it stays as
        density, which is what the weakly-compressible carrier is for.

        KNOWN SIMPLIFICATION: ``beta`` is the LINEAR Darcy rate only, so with
        Forchheimer armed this OVER-estimates the capacity, and the exact-exponential
        lane maps momentum by ``exp(-beta)`` instead (agrees to O(beta^3/12)).

        The ``beta`` expression is a THIRD copy of ``eps * mu_lu * coefDarcy``
        (with ``_acceleration`` and ``_acceleration_at_velocity``).  Folding it into a
        shared func would put a call into the production collision path for a knob
        that is OFF by default; instead
        ``tests/axisym/test_ax_pyro_projection_source_demand.py`` AST-compares the
        three copies.
        """
        cap = 1.0   # pre-declare + plain-expression RHS: the documented-safe static-if form
        # (AGENTS Taichi-pitfalls: only `x = ti.static(...)` swallows the value out of the
        # block; a normal RHS propagates).  No `return` inside a static-if either.
        if ti.static(self.LBM.poro):
            eps = ti.max(1.0 - self.LBM.solid[i, j], EPS)
            beta = eps * self._mu_lu(i, j) * self.LBM.coefDarcy[i, j]
            cap = 1.0 / (1.0 + 0.5 * beta)
        return cap

    @ti.kernel
    def ab_pyro_projection_jacobi_cyl(self):
        """Weighted Jacobi for the CONSERVATIVE CYLINDRICAL operator (source mode).

        Solves, per cell (dr = dz = dx, lattice units):
            [ f_{i+1/2} rho_{i+1/2} (phi_{i+1}-phi_i)
              - f_{i-1/2} rho_{i-1/2} (phi_i-phi_{i-1}) ] / r_i
              + [ rho_{j+1/2}(phi_{i,j+1}-phi_{i,j}) - ... ] = d_i
        with FACE radii ``f = (i+1)dx`` and CELL radius ``r_i = (i+0.5)dx`` -- the
        same split the scalar closure and the mass book use.  A Cartesian operator
        would deliver the wrong expulsion by exactly a factor 2 for radial outflow.
        The axis face has ``f_{-1/2} = 0`` (no mask needed) and the OPEN z faces are
        Dirichlet ``phi = 0``, which is what makes the operator non-singular.
        """
        for i, j in self.LBM.rho:
            r_i = ti.max(self.LBM.r_field[i], EPS)
            # radial coefficients: face radius x face density, divided by cell radius
            c_e = 0.0
            c_w = 0.0
            phi_e = self.LBM._pyro_phi[i, j]
            phi_w = self.LBM._pyro_phi[i, j]
            if i < self.LBM.nr - 1:
                c_e = (i + 1.0) * 0.5 * (self.LBM.rho[i, j] + self.LBM.rho[i + 1, j]) / r_i
                phi_e = self.LBM._pyro_phi[i + 1, j]
            if i > 0:
                c_w = i * 0.5 * (self.LBM.rho[i, j] + self.LBM.rho[i - 1, j]) / r_i
                phi_w = self.LBM._pyro_phi[i - 1, j]
            # axial coefficients: no face radius in z, clamped = Neumann walls
            c_n = 0.5 * (self.LBM.rho[i, j] + self.LBM.rho[i, ti.min(j + 1, self.LBM.nz - 1)])
            c_s = 0.5 * (self.LBM.rho[i, j] + self.LBM.rho[i, ti.max(j - 1, 0)])
            phi_n = self.LBM._pyro_phi[i, ti.min(j + 1, self.LBM.nz - 1)]
            phi_s = self.LBM._pyro_phi[i, ti.max(j - 1, 0)]
            # Nested `if` (not ruff SIM102's flattening): `ti.static(...) and <runtime>`
            # silently does not execute (AGENTS Taichi Pitfalls).
            if ti.static(self.LBM._pyro_open_zmax):  # noqa: SIM102
                if j == self.LBM.nz - 1:
                    phi_n = 0.0
            if ti.static(self.LBM._pyro_open_zmin):  # noqa: SIM102
                if j == 0:
                    phi_s = 0.0
            diag = c_e + c_w + c_n + c_s
            new_phi = (c_e * phi_e + c_w * phi_w + c_n * phi_n + c_s * phi_s
                       - self.LBM._pyro_demand[i, j]) / ti.max(diag, EPS)
            if ti.static(self.LBM._pyro_open_zmin):  # noqa: SIM102
                if j == 0:
                    new_phi = 0.0
            if ti.static(self.LBM._pyro_open_zmax):  # noqa: SIM102
                if j == self.LBM.nz - 1:
                    new_phi = 0.0
            self.LBM._pyro_phi_new[i, j] = new_phi

    @ti.kernel
    def ab_pyro_projection_drop_mode(self):
        """Leave the volume-averaged demand to the pressure carrier (closed domains).

        With no open face, ``div(rho grad phi) = d`` has a solution only if
        ``sum(r_i d_i) = 0``, and a gas source has sum > 0, so the iterate drifts
        (measured: phi growing linearly per step).  The uniform part of the injected
        volume raises the pressure and lets the DENSITY rise; only the spatially
        varying part needs a velocity.
        """
        num = 0.0
        den = 0.0
        for i, j in self.LBM.rho:
            num += self.LBM.r_field[i] * self.LBM._pyro_demand[i, j]
            den += self.LBM.r_field[i]
        c = num / ti.max(den, EPS)
        for i, j in self.LBM.rho:
            self.LBM._pyro_demand[i, j] -= c

    @ti.kernel
    def ab_pyro_projection_apply_cyl(self):
        """Write du = grad(phi) with the SAME face-to-cell averaging the solve assumed.

        On the axis row the west face carries no radial flux, so the cell value is ONE
        face gradient averaged over two faces -> ``0.5*(phi_1 - phi_0)``.  The
        Cartesian apply uses the full one-sided difference, which is right for ITS
        operator: keep the two apply kernels paired with their own solve.
        """
        for i, j in self.LBM.rho:
            ip = ti.min(i + 1, self.LBM.nr - 1)
            im = ti.max(i - 1, 0)
            jp = ti.min(j + 1, self.LBM.nz - 1)
            jm = ti.max(j - 1, 0)
            du_r = 0.5 * (self.LBM._pyro_phi[ip, j] - self.LBM._pyro_phi[im, j])
            if i == 0:
                du_r = 0.5 * (self.LBM._pyro_phi[1, j] - self.LBM._pyro_phi[0, j])
            du_z = 0.5 * (self.LBM._pyro_phi[i, jp] - self.LBM._pyro_phi[i, jm])
            # UNDER-RELAXATION applies here too: `pyroVolumeProjectionRelaxation` must
            # not be silently ignored on this arm (default 1.0, bit-exact).
            _alpha = self.LBM._pyro_projection_alpha
            du = ti.Vector([_alpha * du_r, _alpha * du_z, 0.0])
            Gsum = 0.0
            for k in ti.static(range(9)):
                Gsum += self.LBM.G_buffer[i, j][k]
            rho_new = ti.max(Gsum / self.LBM.r_field[i], EPS)
            scale = self._porosity(i, j)
            r = self.LBM.r_field[i]
            for k in ti.static(range(9)):
                self.LBM.G_buffer[i, j][k] += self._guo_displacement(
                    k, rho_new, du, r, scale)


    @ti.kernel
    def ab_pyro_projection_jacobi(self):
        """∇·(ρ∇φ) = d 的一步加权 Jacobi（全 Neumann）。

        分母下限必须是**名义密度的一个分数**，不能是机器 epsilon：EPS 只是把「除零」
        换成「巨势」（实测 rho ~ 1e-12 时 phi max = 1.39e12 → rho 3.3e13 → 第 0 步
        NaN）。故取名义单位密度的 5%。
        """
        for i, j in self.LBM.rho:
            ip = ti.min(i + 1, self.LBM.nr - 1)
            im = ti.max(i - 1, 0)
            jp = ti.min(j + 1, self.LBM.nz - 1)
            jm = ti.max(j - 1, 0)
            rr = ti.max(self.LBM.rho[i, j], _PYRO_RHO_FLOOR)
            p_im = self.LBM._pyro_phi[im, j]
            p_ip = self.LBM._pyro_phi[ip, j]
            p_jm = self.LBM._pyro_phi[i, jm]
            p_jp = self.LBM._pyro_phi[i, jp]
            # Dirichlet phi = 0 on the flow-OPEN faces (see `set_pyro_projection`): the
            # injected volume leaves through them.  Nested `ti.select` keeps this
            # branch-free (a ti.static block does not propagate a Python local here).
            # Faces: 0 = left/axis, 1 = right/wall, 2 = down, 3 = up.
            p_im = ti.select(self.LBM._pyro_open[0] == 1, ti.select(i == 0, 0.0, p_im), p_im)
            p_ip = ti.select(self.LBM._pyro_open[1] == 1,
                             ti.select(i == self.LBM.nr - 1, 0.0, p_ip), p_ip)
            p_jm = ti.select(self.LBM._pyro_open[2] == 1, ti.select(j == 0, 0.0, p_jm), p_jm)
            p_jp = ti.select(self.LBM._pyro_open[3] == 1,
                             ti.select(j == self.LBM.nz - 1, 0.0, p_jp), p_jp)
            s = rr * (p_ip + p_im + p_jp + p_jm)
            self.LBM._pyro_phi_new[i, j] = (s - self.LBM._pyro_demand[i, j]) / (4.0 * rr)

    @ti.kernel
    def ab_pyro_projection_swap(self):
        for i, j in self.LBM.rho:
            self.LBM._pyro_phi[i, j] = self.LBM._pyro_phi_new[i, j]

    @ti.kernel
    def ab_pyro_projection_zeromean(self):
        """全 Neumann 的常量零空间：扣均值固定 φ 的零模。"""
        m = 0.0
        for i, j in self.LBM.rho:
            m += self.LBM._pyro_phi[i, j]
        n = self.LBM.nr * self.LBM.nz
        for i, j in self.LBM.rho:
            self.LBM._pyro_phi[i, j] -= m / n

    @ti.kernel
    def ab_pyro_projection_apply(self):
        """δu = ∇φ 以 Guo 二阶形式写回 G_buffer（质量守恒位移）。

        一阶项 ΣδG = 0 精确（Σw e = 0）；二阶项带 _porosity 尺度，与 _geq 同构。
        """
        for i, j in self.LBM.rho:
            ip = ti.min(i + 1, self.LBM.nr - 1)
            im = ti.max(i - 1, 0)
            jp = ti.min(j + 1, self.LBM.nz - 1)
            jm = ti.max(j - 1, 0)
            # δu_r must match the OPERATOR's own axis BC: the solve and
            # `_radial_substep_flux_pass` both index the ghost as `im = max(i-1, 0)`,
            # i.e. a ONE-SIDED stencil, so the matching gradient is `phi[1] - phi[0]`,
            # not the symmetric half-difference (that discarded the radial correction
            # the solve produced, so `d = drho - div_old` stopped self-limiting and phi
            # grew without bound on the axis row within 100 steps).
            du_r = 0.0   # pre-declare: a variable assigned only inside an `if` branch is
            # registered in the enclosing Taichi scope.
            if i == 0:
                du_r = self.LBM._pyro_phi[1, j] - self.LBM._pyro_phi[0, j]
            else:
                du_r = 0.5 * (self.LBM._pyro_phi[ip, j] - self.LBM._pyro_phi[im, j])
            du_z = 0.5 * (self.LBM._pyro_phi[i, jp] - self.LBM._pyro_phi[i, jm])
            # MUST be 3-component: ax carries e9 as ti.Vector([.., .., 0]), so
            # `e9[k].dot(du)` with a 2-vector raises.  UNDER-RELAXATION: the feedback
            # d = drho - div_old followed by du = grad(phi) is a FULL correction, and a
            # non-adjoint operator pair has loop gain > 1 (measured: u_max 0.03934 ->
            # 0.08669 -> NaN inside 200 steps, with drho == 0).  Default 1.0 is exact.
            _alpha = self.LBM._pyro_projection_alpha
            du = ti.Vector([_alpha * du_r, _alpha * du_z, 0.0])
            Gsum = 0.0
            for k in ti.static(range(9)):
                Gsum += self.LBM.G_buffer[i, j][k]
            rho_new = ti.max(Gsum / self.LBM.r_field[i], EPS)
            scale = self._porosity(i, j)
            r = self.LBM.r_field[i]
            for k in ti.static(range(9)):
                self.LBM.G_buffer[i, j][k] += self._guo_displacement(
                    k, rho_new, du, r, scale)

    def ab_pyro_projection_solve_apply(self, iters: int = 300):
        """Jacobi -> (zero-mean only if the domain is closed) -> the Guo displacement.

        TWO DEMANDS, TWO OPERATORS, chosen by ``_pyro_projection_demand``:
          ``"residual"`` d = drho - div(rho*u), Dirichlet phi = 0 on the open faces,
                         mean removed only when every face is closed.  THE ARCHIVED
                         FORM, over-constrained on a driven domain: the through-flow's
                         own divergence dominates the demand ~470x, and an all-Neumann
                         correction cannot change the boundary flux causing it.
          ``"source"``   d = this step's injected volume (+ expansion), conservative
                         CYLINDRICAL operator, phi = 0 on the open z faces.

        The zero-mean step pins the CONSTANT null space of the all-Neumann operator;
        with a Dirichlet face it would move the interior solution while the ghost
        stayed at zero, i.e. put a spurious source on the boundary rows.
        The flags are refreshed HERE, not in the setter, because the loader arms
        ``set_pyro_projection`` BEFORE installing the flow BCs -- every flag would
        come out 0 and the first Dirichlet fix would be a silent no-op.
        ``_refresh_pyro_open_faces()`` is the SINGLE derivation of the book.
        """
        lb = self.LBM
        if not getattr(lb, "_pyro_flags_ready", False):
            lb._refresh_pyro_open_faces()
        if lb._pyro_projection_demand == "source":
            if not lb._pyro_any_open:
                # Nowhere for the net volume to go: the uniform part is the carrier's.
                self.ab_pyro_projection_drop_mode()
            for _ in range(int(iters)):
                self.ab_pyro_projection_jacobi_cyl()
                self.ab_pyro_projection_swap()
            if not lb._pyro_any_open:
                # Fully-Neumann: the operator keeps its constant null space, so pin it.
                self.ab_pyro_projection_zeromean()
            self.ab_pyro_projection_apply_cyl()
            return
        for _ in range(int(iters)):
            self.ab_pyro_projection_jacobi()
            self.ab_pyro_projection_swap()
        if not lb._pyro_any_open:
            self.ab_pyro_projection_zeromean()
        self.ab_pyro_projection_apply()

    def ab_pyro_projection(self, iters: int = 300):
        """宿主方法：prepare → iters 步 Jacobi → (扣均值) → Guo 位移。

        仅供独立驱动/测试；真实接线拆成 ``prepare`` + ``solve_apply`` 两段（prepare
        必须在 ``ab_inject_pyro_mass`` 之前），见 _evolution.py。
        """
        if self.LBM._pyro_projection_demand == "source":
            self.ab_pyro_projection_prepare_source()
        else:
            self.ab_pyro_projection_prepare()
        self.ab_pyro_projection_solve_apply(iters)

    @ti.kernel
    def wall_pair_probe(self):
        """Population-level outer-wall momentum pair (V&V instrument).

        Run AFTER step() on the AB strict path: slots (3,7,6) are the stamped NEES
        incoming links, and the outward trio (1,5,8) is re-derived from the stored
        pre-collision input.  Read-only: an in-kernel capture was rejected because the
        extra stores shift LLVM fp-contraction by 1 ulp field-wide, which the
        cancellation-sensitive axis readout amplifies to permille level.
        """
        iw = self.LBM.nr - 1
        for j in range(self.LBM.nz):
            G = self.LBM.G_comp[iw, j]
            r = self.LBM.r_field[iw]
            tau_paper = 3.0 * self._mu_lu(iw, j)
            rho, u, acceleration = self._macro_local(G, r, tau_paper, iw, j)
            tau_paper = 3.0 * self._mu_lu(iw, j)
            omega = ti.min(1.0 / (tau_paper + 0.5), OMEGA_BGK_MAX)
            Geq = ti.Vector([0.0] * 9)
            source_vec = ti.Vector([0.0] * 9)
            for k in ti.static(range(9)):
                Geq[k] = self._geq(k, rho, u, r, self._porosity(iw, j))
                source_vec[k] = self._source(
                    k, rho, u, r, tau_paper, acceleration)
            post1 = 0.0
            post5 = 0.0
            post8 = 0.0
            if ti.static(self.LBM.collision_model == COLLISION_MODEL.MRT):
                post = self._collide_mrt(G, Geq, source_vec, rho, u, r, tau_paper, acceleration, self._porosity(iw, j), iw)
                post1 = post[1]
                post5 = post[5]
                post8 = post[8]
            else:
                for k in ti.static([1, 5, 8]):
                    val = (1.0 - omega) * G[k] + omega * Geq[k] + (1.0 - 0.5 * omega) * source_vec[k]
                    if ti.static(k == 1):
                        post1 = val
                    elif ti.static(k == 5):
                        post5 = val
                    else:
                        post8 = val
            self.LBM.wall_pair_out[j] = ti.Vector([post1, post5, post8])
            # Stamped incoming links of the LAST step, in ref-slot order (3,7,6).
            self.LBM.wall_pair_ref[j] = ti.Vector([G[3], G[7], G[6]])

    @ti.func
    def _aa_wall_m_out(self, G1, rho1, u1, acc1, tau1, iw, j):
        """The wall cell's own outward post-collision trio (q=1,5,8).

        Phase B overwrites those inward slots with the NEES stamp, so the stamp
        projection scales to this reference to keep the inventory continuous."""
        omega = ti.min(1.0 / (tau1 + 0.5), OMEGA_BGK_MAX)
        Geq1 = ti.Vector([0.0] * 9)
        src1 = ti.Vector([0.0] * 9)
        for q in ti.static(range(9)):
            Geq1[q] = self._geq(q, rho1, u1, self.LBM.r_field[iw], self._porosity(iw, j))
            src1[q] = self._source(
                q, rho1, u1, self.LBM.r_field[iw], tau1, acc1)
        post1 = ti.Vector([0.0] * 9)
        if ti.static(self.LBM.collision_model == COLLISION_MODEL.MRT):
            post1 = self._collide_mrt(G1, Geq1, src1, rho1, u1, self.LBM.r_field[iw], tau1, acc1, self._porosity(iw, j), iw)
        else:
            for q in ti.static(range(9)):
                post1[q] = (1.0 - omega) * G1[q] + omega * Geq1[q] + (1.0 - 0.5 * omega) * src1[q]
        return post1[1] + post1[5] + post1[8]

    @ti.kernel
    def aa_prepare_wall(self):
        """Compute the NEES stamp from the canonical phase-A input state.

        Written into ``_aa_wall_post``, the CONSUMPTION stamp: phase B's wall-row
        collision reads its inward trio here, so it sees the stamp emitted from the
        previous phase's input -- the AB halfway one-step delay.  Processes only the
        wall row (nz iterations, so launch overhead dominates on small grids).
        """
        iw = self.LBM.nr - 1
        i2 = self.LBM.nr - 2
        rw = self.LBM.r_field[iw] + self.LBM.dx
        delta = 0.5
        for j in range(self.LBM.nz):
            G1 = self.LBM.G_comp[iw, j]
            G2 = self.LBM.G_comp[i2, j]
            tau1 = 3.0 * self._mu_lu(iw, j)
            tau2 = 3.0 * self._mu_lu(i2, j)
            rho1, u1, acc1 = self._macro_local(G1, self.LBM.r_field[iw], tau1, iw, j)
            rho2, u2, _ = self._macro_local(G2, self.LBM.r_field[i2], tau2, i2, j)
            tau1 = 3.0 * self._mu_lu(iw, j)
            omega = ti.min(1.0 / (tau1 + 0.5), OMEGA_BGK_MAX)
            wall_u = ((delta * delta - 1.0) * u1 - (1.0 - delta) * (1.0 - delta) * u2) / (1.0 + delta)
            wall_acceleration = self._acceleration_at_velocity(iw, j, wall_u, rho1)
            geq_w = ti.Vector([0.0] * 9)
            neq_w = ti.Vector([0.0] * 9)
            src_w = ti.Vector([0.0] * 9)
            for q in ti.static(range(9)):
                eq1 = self._geq(q, rho1, u1, self.LBM.r_field[iw], self._porosity(iw, j))
                eq2 = self._geq(q, rho2, u2, self.LBM.r_field[i2], self._porosity(i2, j))
                geq_w[q] = self._geq(q, rho1, wall_u, rw, self._porosity(iw, j))
                neq_w[q] = delta * (G1[q] - eq1) + (1.0 - delta) * (G2[q] - eq2)
                src_w[q] = self._source(
                    q, rho1, wall_u, rw, tau1, wall_acceleration)
            wall_post = ti.Vector([0.0] * 9)
            if ti.static(self.LBM.collision_model == COLLISION_MODEL.MRT):
                wall_post = self._wall_mrt(geq_w, neq_w, src_w, rho1, wall_u, rw, tau1, wall_acceleration, self._porosity(iw, j), iw)
            else:
                for q in ti.static(range(9)):
                    wall_post[q] = geq_w[q] + (1.0 - omega) * neq_w[q] + (1.0 - 0.5 * omega) * src_w[q]
            if ti.static(self.LBM._wall_mass_projection):
                # AA twin of the AB stamp projection: scale the incoming links to the
                # wall cell's own outward trio (interior collision ingredients).
                m_out = self._aa_wall_m_out(G1, rho1, u1, acc1, tau1, iw, j)
                m_in = wall_post[3] + wall_post[7] + wall_post[6]
                scale = 1.0
                if ti.abs(m_in) > EPS:
                    scale = m_out / m_in
                wall_post[3] *= scale
                wall_post[7] *= scale
                wall_post[6] *= scale
            self.LBM._aa_wall_post[j] = wall_post

    @ti.func
    def _aa_inject_pyro_mass(self, post, drho_local, r, i, j):
        """Consume the chemistry mass source into AA's post-collision populations.

        Same conversion and moment book as the AB injectors: ``pyro_lattice_increment``
        (kg/m3 -> lattice under ``flowProperties.gasState``), the pressure-arm
        Theta -> rho0 factor, and the momentum-carrying Guo weight when
        ``pressureSourceMomentum`` is armed.  The one deliberate difference is the
        PHASE: AA injects in phase A (the cell's own canonical collision) and only
        there, because phase B's collision leaves the zeroth moment unrelaxed; the
        drho a phase-B step produces is carried to the next phase A.

        RETURNS the updated vector: Taichi @ti.func arguments are by value, so an
        in-place ``post[k] += ...`` here would never reach the caller (measured:
        drho consumed, flow mass unchanged).
        """
        lbm = self.LBM
        drho_local = pyro_lattice_increment(lbm, i, j, drho_local)
        if ti.static(lbm._p_eq_split_pressure):
            drho_local *= lbm._p_eq_rho0
        for k in ti.static(range(9)):
            w_k = lbm.w9[k]
            if ti.static(lbm._pres_on and lbm._pres_source_momentum):
                u_l = lbm.v[i, j]
                eu = lbm.e9[k][0] * u_l[0] + lbm.e9[k][1] * u_l[1]
                w_k *= ledger_source_weight(1.0, eu, 1.0)
            post[k] += r * drho_local * w_k
        return post

    @ti.kernel
    def aa_fused_wall_and_collide(self):
        """Fused aa_prepare_wall + full-grid AA collision (one kernel launch).

        Keeps bit-identical results while eliminating one launch; the gain is largest
        on small axial grids (< 1e4 cells) where launch overhead dominates.
        """
        # WALL PREPARATION STAGE (from aa_prepare_wall)
        iw = self.LBM.nr - 1
        i2 = self.LBM.nr - 2
        rw = self.LBM.r_field[iw] + self.LBM.dx
        delta = 0.5

        for j in range(self.LBM.nz):
            G1 = self.LBM.G_comp[iw, j]
            G2 = self.LBM.G_comp[i2, j]
            tau1 = 3.0 * self._mu_lu(iw, j)
            tau2 = 3.0 * self._mu_lu(i2, j)
            rho1, u1, acc1 = self._macro_local(G1, self.LBM.r_field[iw], tau1, iw, j)
            rho2, u2, _ = self._macro_local(G2, self.LBM.r_field[i2], tau2, i2, j)
            tau1 = 3.0 * self._mu_lu(iw, j)
            omega = ti.min(1.0 / (tau1 + 0.5), OMEGA_BGK_MAX)
            wall_u = ((delta * delta - 1.0) * u1 - (1.0 - delta) * (1.0 - delta) * u2) / (1.0 + delta)
            wall_acceleration = self._acceleration_at_velocity(iw, j, wall_u, rho1)
            geq_w = ti.Vector([0.0] * 9)
            neq_w = ti.Vector([0.0] * 9)
            src_w = ti.Vector([0.0] * 9)
            for q in ti.static(range(9)):
                eq1 = self._geq(q, rho1, u1, self.LBM.r_field[iw], self._porosity(iw, j))
                eq2 = self._geq(q, rho2, u2, self.LBM.r_field[i2], self._porosity(i2, j))
                geq_w[q] = self._geq(q, rho1, wall_u, rw, self._porosity(iw, j))
                neq_w[q] = delta * (G1[q] - eq1) + (1.0 - delta) * (G2[q] - eq2)
                src_w[q] = self._source(
                    q, rho1, wall_u, rw, tau1, wall_acceleration)
            wall_post = ti.Vector([0.0] * 9)
            if ti.static(self.LBM.collision_model == COLLISION_MODEL.MRT):
                wall_post = self._wall_mrt(geq_w, neq_w, src_w, rho1, wall_u, rw, tau1, wall_acceleration, self._porosity(iw, j), iw)
            else:
                for q in ti.static(range(9)):
                    wall_post[q] = geq_w[q] + (1.0 - omega) * neq_w[q] + (1.0 - 0.5 * omega) * src_w[q]
            if ti.static(self.LBM._wall_mass_projection):
                m_out = self._aa_wall_m_out(G1, rho1, u1, acc1, tau1, iw, j)
                m_in = wall_post[3] + wall_post[7] + wall_post[6]
                scale = 1.0
                if ti.abs(m_in) > EPS:
                    scale = m_out / m_in
                wall_post[3] *= scale
                wall_post[7] *= scale
                wall_post[6] *= scale
            self.LBM._aa_wall_post[j] = wall_post

        # FULL GRID COLLISION STAGE (from aa_step_local_reverse).
        for i, j in self.LBM.rho:
            r = self.LBM.r_field[i]
            G = self.LBM.G_comp[i, j]
            tau_paper = 3.0 * self._mu_lu(i, j)
            rho, u, acceleration = self._macro_local(G, r, tau_paper, i, j)
            tau_paper = 3.0 * self._mu_lu(i, j)
            omega = ti.min(1.0 / (tau_paper + 0.5), OMEGA_BGK_MAX)
            Geq = ti.Vector([0.0] * 9)
            source = ti.Vector([0.0] * 9)
            post = ti.Vector([0.0] * 9)
            for q in ti.static(range(9)):
                Geq[q] = self._geq(q, rho, u, r, self._porosity(i, j))
                source[q] = self._source(
                    q, rho, u, r, tau_paper, acceleration)
            if ti.static(self.LBM.collision_model == COLLISION_MODEL.MRT):
                post = self._collide_mrt(G, Geq, source, rho, u, r, tau_paper, acceleration, self._porosity(i, j), i)
            else:
                for q in ti.static(range(9)):
                    post[q] = (1.0 - omega) * G[q] + omega * Geq[q] + (1.0 - 0.5 * omega) * source[q]
            # Same contract as the AB injector: a strict run consumes drho whether or
            # not chemistry is enabled (chemistry is its only writer in practice).
            if ti.static(self.LBM.strict_flow):
                drho_local = self.LBM.drho[i, j]
                self.LBM.drho[i, j] = 0.0
                if drho_local != 0.0:
                    post = self._aa_inject_pyro_mass(post, drho_local, r, i, j)
            for q in ti.static(range(9)):
                self.LBM.G_comp[i, j][self.LBM.opp[q]] = post[q]

    @ti.kernel
    def aa_step_local_reverse(self):
        """Strict AA phase A: collide canonical state, write local LR slots."""
        for i, j in self.LBM.rho:
            r = self.LBM.r_field[i]
            G = self.LBM.G_comp[i, j]
            tau_paper = 3.0 * self._mu_lu(i, j)
            rho, u, acceleration = self._macro_local(G, r, tau_paper, i, j)
            tau_paper = 3.0 * self._mu_lu(i, j)
            omega = ti.min(1.0 / (tau_paper + 0.5), OMEGA_BGK_MAX)
            Geq = ti.Vector([0.0] * 9)
            source = ti.Vector([0.0] * 9)
            post = ti.Vector([0.0] * 9)
            for q in ti.static(range(9)):
                Geq[q] = self._geq(q, rho, u, r, self._porosity(i, j))
                source[q] = self._source(
                    q, rho, u, r, tau_paper, acceleration)
            if ti.static(self.LBM.collision_model == COLLISION_MODEL.MRT):
                post = self._collide_mrt(G, Geq, source, rho, u, r, tau_paper, acceleration, self._porosity(i, j), i)
            else:
                for q in ti.static(range(9)):
                    post[q] = (1.0 - omega) * G[q] + omega * Geq[q] + (1.0 - 0.5 * omega) * source[q]
            # Mass source once per user step (phase A = the cell's own canonical
            # collision); phase B's collision leaves the zeroth moment unrelaxed, so the
            # injected r*drho survives.  The drho a phase-B step produces is carried to
            # the next phase A.
            # Same contract as the AB injector: a strict run consumes drho whether or
            # not chemistry is enabled (chemistry is its only writer in practice).
            if ti.static(self.LBM.strict_flow):
                drho_local = self.LBM.drho[i, j]
                self.LBM.drho[i, j] = 0.0
                if drho_local != 0.0:
                    post = self._aa_inject_pyro_mass(post, drho_local, r, i, j)
            for q in ti.static(range(9)):
                self.LBM.G_comp[i, j][self.LBM.opp[q]] = post[q]

    @ti.func
    def _aa_twisted_read(self, i, j, q):
        """Read one physical incoming population from AA twisted storage."""
        si = i - self.LBM.e9[q][0]
        sj = j - self.LBM.e9[q][1]
        if sj < 0:
            sj += self.LBM.nz
        if sj >= self.LBM.nz:
            sj -= self.LBM.nz
        value = 0.0
        if si < 0:
            # Radial reflection table, expanded for compile-time indices.
            slot = q
            if q == 1:
                slot = 1
            elif q == 3:
                slot = 3
            elif q == 5:
                slot = 8
            elif q == 6:
                slot = 7
            elif q == 7:
                slot = 6
            elif q == 8:
                slot = 5
            value = self.LBM.G_comp[0, sj][slot]
        elif si >= self.LBM.nr:
            value = self.LBM._aa_wall_post[sj][q]
        else:
            slot = q
            if q == 1:
                slot = 3
            elif q == 2:
                slot = 4
            elif q == 3:
                slot = 1
            elif q == 4:
                slot = 2
            elif q == 5:
                slot = 7
            elif q == 6:
                slot = 8
            elif q == 7:
                slot = 5
            elif q == 8:
                slot = 6
            value = self.LBM.G_comp[si, sj][slot]
        return value

    @ti.func
    def _aa_z_face_closure(self, face: ti.template(), i, H, u_phys):
        """Zou & He (1997) open axial face on a 9-vector ``H`` (strict H = r*g book).

        AA twin of ``open_z_missing_pop_bc``: the same Zou-He algebra on a 9-vector.
        It is applied to the populations GATHERED for the boundary cell in phase B
        (the collision input) and to the canonical state by ``aa_z_face_stamp``.
        Kept as its own copy because routing AB through a shared function perturbs
        AB's compiled FP contraction (1-ulp field differences); the parity gate
        ``tests/axisym/strict/test_ax_aa_z_closure_parity.py`` pins the two copies
        to the same numbers.  Returns ``(H_out, rho_out, u_out)``.  ``H_out`` differs from
        ``H`` only in the trio that streams in from outside -- except on the
        pressure arm's outlet, which rebuilds the whole row.

        Only the populations that would have streamed INTO the domain are rebuilt, and
        the three unknowns follow from the three exact moment constraints, closed by
        the equilibrium-consistent (2/3, 1/6, 1/6) split.  Everything is homogeneous in
        the distribution, so the volumetric factor only multiplies the plain-f algebra
        (``rho -> rrho = r*rho``).

        velocity inlet -- u prescribed, rho extrapolated:
            rrho = [H0+H1+H3 + 2(H4+H7+H8)] / (1 - u0z)
            H2 = H4 + (2/3) rrho u0z ; H5 = H7 - (H1-H3)/2 + rrho u0r/2 + rrho u0z/6
            H6 = H8 + (H1-H3)/2 - rrho u0r/2 + rrho u0z/6
        pressure outlet -- rho prescribed, u_z solved (C1 = rrho - A - 2B):
            H4 = H2 + (2/3)C1 ; H7 = H5 + C1/6 - D/2 ; H8 = H6 + C1/6 + D/2
            D  = rrho u0r - (H1 - H3)
        u_phys is the PHYSICAL boundary velocity; the moment targets come from
        strict_raw_velocity() at this face's own density.
        """
        lbm = self.LBM
        nz = lbm.nz
        j = 0 if ti.static(face == 2) else nz - 1
        r = lbm.r_field[i]
        u0z_bc = u_phys[1]
        H_out = H
        rho_out = 1.0
        u_out = u_phys
        # PRESSURE ARM: the zeroth moment carries Theta while the FIRST moment carries
        # rho0*u, so the closures need TWO scales -- ``rrho = r*rho_bc`` for the zeroth
        # and ``mrho = _mom_divisor(...)`` for the first (identical to ``r*rho`` on the
        # density arm, so every expression keeps its old bit pattern).
        # THE TRIO IS KEYED ON THE FACE; THE PRESCRIBED QUANTITY IS KEYED ON THE BC
        # TYPE.  Keying both on the BC type reconstructed a directed face placed at the
        # other end of the domain against the WRONG trio (measured: the reversed inlet
        # read rho = 1/(1+|u|) where the mirror demands 1/(1-|u|)).  Each of the four
        # (face, BC type) combinations gets its own closure; the two original ones are
        # textually unchanged.
        if ti.static(face == 2):
            # j = 0: the trio streaming in from outside is {2,5,6} (e_z = +1).
            if ti.static(lbm.bc[face] == BC_FLOW.inlet
                         or lbm.bc[face] == BC_FLOW.inlet_flow):
                H0 = H[0]
                H1 = H[1]
                H3 = H[3]
                H4 = H[4]
                H7 = H[7]
                H8 = H[8]
                rrho = 0.0
                mrho = 0.0
                if ti.static(lbm._p_eq_split_pressure):
                    mrho = r * ti.cast(lbm._p_eq_rho0, ti.f32)
                    rrho = (H0 + H1 + H3 + 2.0 * (H4 + H7 + H8)) + mrho * u0z_bc
                else:
                    rrho = (H0 + H1 + H3 + 2.0 * (H4 + H7 + H8)) / ti.max(1.0 - u0z_bc, EPS)
                    mrho = rrho
                u0r_bc = self.strict_raw_velocity(
                    u_phys, ti.max(rrho / r, EPS), r, i, j)[0]
                mz = mrho * u0z_bc
                mr = self._raw_moment_r(
                    mrho, u0r_bc, ti.max(rrho / r, EPS), r, i, j)
                H_out[2] = H4 + (2.0 / 3.0) * mz
                H_out[5] = H7 - 0.5 * (H1 - H3) + 0.5 * mr + mz / 6.0
                H_out[6] = H8 + 0.5 * (H1 - H3) - 0.5 * mr + mz / 6.0
                rho_out = ti.max(rrho / r, EPS)
                u_out = u_phys
            else:
                # outlet (rho prescribed) at j = 0: the mirror of the j = nz-1 outlet,
                # so u0z = +C1/rrho here versus -C1/rrho there.  The (2/3, 1/6, 1/6)
                # split gives the unknown sum; Sum(e_r H) = rrho u0r fixes the rest with
                # D = rrho u0r - (H1 - H3).
                rho_bc = ti.max(lbm.bc_rho[face], EPS)
                rrho = r * rho_bc
                mrho = self._mom_divisor(r, rho_bc)
                u0r_bc = self.strict_raw_velocity(u_phys, rho_bc, r, i, j)[0]
                A = H[0] + H[1] + H[3]
                B = H[4] + H[7] + H[8]
                H1 = H[1]
                H3 = H[3]
                C1 = rrho - A - 2.0 * B
                D = self._raw_moment_r(mrho, u0r_bc, rho_bc, r, i, j) - (H1 - H3)
                X = self._outlet_trio_scale(C1, rho_bc)
                u_face_z = C1 / self._outlet_speed_divisor(mrho, rrho)
                if ti.static(lbm._p_eq_split_pressure):
                    # PRESSURE-OUTLET BOOK: rebuild the WHOLE row as the compensated
                    # equilibrium at (Theta_bc, u_face) -- the same book init_flow_strict
                    # writes for the interior (geq - source/2). Two measured rules:
                    # C1 = r*(Theta_bc - Theta_in) is a pressure deficit, not a mass flux
                    # (reading u out of it pumped every z face at 1.9659e-4 at step 1),
                    # and dumping the remainder C1 - X into G[0] turns that deficit into
                    # axial momentum at the next collision.
                    u_face_z = u0z_bc
                    u_face = ti.Vector([u_phys[0], u_face_z, 0.0])
                    tau_f = 3.0 * self._mu_lu(i, j)
                    acc_f = self._acceleration_at_velocity(i, j, u_face, rho_bc)
                    for k in ti.static(range(9)):
                        geq_f = self._geq(k, rho_bc, u_face, r, self._porosity(i, j))
                        src_f = self._source(k, rho_bc, u_face, r, tau_f, acc_f)
                        H_out[k] = geq_f - 0.5 * src_f
                    rho_out = rho_bc
                    u_out = u_face
                else:
                    H_out[2] = H[4] + (2.0 / 3.0) * X
                    H_out[5] = H[7] + X / 6.0 + 0.5 * D
                    H_out[6] = H[8] + X / 6.0 - 0.5 * D
                    rho_out = rho_bc
                    u_out = ti.Vector([u_phys[0], u_face_z, 0.0])
        else:
            # j = nz-1: the trio streaming in from outside is {4,7,8} (e_z = -1).
            if ti.static(lbm.bc[face] == BC_FLOW.inlet
                         or lbm.bc[face] == BC_FLOW.inlet_flow):
                # velocity inlet (u prescribed) at j = nz-1: the mirror of the j = 0
                # inlet, so rrho = (H0+H1+H3+2K)/(1 + u0z) and every mz term flips sign
                # with it: H4 = H2 - (2/3) mz, H7 = H5 + (H1-H3)/2 - mr/2 - mz/6,
                # H8 = H6 - (H1-H3)/2 + mr/2 - mz/6.
                H0 = H[0]
                H1 = H[1]
                H3 = H[3]
                H2 = H[2]
                H5 = H[5]
                H6 = H[6]
                rrho = 0.0
                mrho = 0.0
                if ti.static(lbm._p_eq_split_pressure):
                    mrho = r * ti.cast(lbm._p_eq_rho0, ti.f32)
                    rrho = (H0 + H1 + H3 + 2.0 * (H2 + H5 + H6)) - mrho * u0z_bc
                else:
                    rrho = (H0 + H1 + H3 + 2.0 * (H2 + H5 + H6)) / ti.max(1.0 + u0z_bc, EPS)
                    mrho = rrho
                u0r_bc = self.strict_raw_velocity(
                    u_phys, ti.max(rrho / r, EPS), r, i, j)[0]
                mz = mrho * u0z_bc
                mr = self._raw_moment_r(
                    mrho, u0r_bc, ti.max(rrho / r, EPS), r, i, j)
                H_out[4] = H2 - (2.0 / 3.0) * mz
                H_out[7] = H5 + 0.5 * (H1 - H3) - 0.5 * mr - mz / 6.0
                H_out[8] = H6 - 0.5 * (H1 - H3) + 0.5 * mr - mz / 6.0
                rho_out = ti.max(rrho / r, EPS)
                u_out = u_phys
            else:
                rho_bc = ti.max(lbm.bc_rho[face], EPS)
                rrho = r * rho_bc
                mrho = self._mom_divisor(r, rho_bc)
                u0r_bc = self.strict_raw_velocity(u_phys, rho_bc, r, i, j)[0]
                A = H[0] + H[1] + H[3]
                B = H[2] + H[5] + H[6]
                H1 = H[1]
                H3 = H[3]
                C1 = rrho - A - 2.0 * B
                D = self._raw_moment_r(mrho, u0r_bc, rho_bc, r, i, j) - (H1 - H3)
                X = self._outlet_trio_scale(C1, rho_bc)
                u_face_z = -C1 / self._outlet_speed_divisor(mrho, rrho)
                if ti.static(lbm._p_eq_split_pressure):
                    # Same pressure-outlet book as the j = 0 branch (see there).
                    u_face_z = u0z_bc
                    u_face = ti.Vector([u_phys[0], u_face_z, 0.0])
                    tau_f = 3.0 * self._mu_lu(i, j)
                    acc_f = self._acceleration_at_velocity(i, j, u_face, rho_bc)
                    for k in ti.static(range(9)):
                        geq_f = self._geq(k, rho_bc, u_face, r, self._porosity(i, j))
                        src_f = self._source(k, rho_bc, u_face, r, tau_f, acc_f)
                        H_out[k] = geq_f - 0.5 * src_f
                    rho_out = rho_bc
                    u_out = u_face
                else:
                    H_out[4] = H[2] + (2.0 / 3.0) * X
                    H_out[7] = H[5] + X / 6.0 - 0.5 * D
                    H_out[8] = H[6] + X / 6.0 + 0.5 * D
                    rho_out = rho_bc
                    u_out = ti.Vector([u_phys[0], u_face_z, 0.0])
        return H_out, rho_out, u_out

    @ti.func
    def _aa_z_u_bc(self, face: ti.template(), i, j):
        """Boundary velocity fed to the AA z-face closure.

        Mirrors ``_z_flow_bc_point``: inlet carries the prescribed (or profiled)
        velocity; outlet types carry the boundary cell's own velocity (read
        before that cell writes it, so it is race-free even inside the macro
        kernels).
        """
        lbm = self.LBM
        u = lbm.v[i, j]
        if ti.static(lbm.bc[face] == BC_FLOW.inlet
                     or lbm.bc[face] == BC_FLOW.inlet_flow):
            if lbm.v_bc_profile_active[face] != 0:
                u = lbm.v_bc_profile[face][i]
            else:
                u = ti.Vector([lbm.bc_v[face][0], lbm.bc_v[face][1], 0.0])
        return u

    @ti.func
    def _aa_z_closed_gather(self, i, j):
        """Gather the physical incoming populations, closing a directed z face.

        The gather is this phase's stream, so the populations arriving from
        outside the domain must be the Zou-He reconstruction (the AA twin of the
        AB stamp), not the wrapped opposite-face values.
        """
        G = ti.Vector([0.0] * 9)
        for q in ti.static(range(9)):
            G[q] = self._aa_twisted_read(i, j, q)
        if ti.static(self._aa_z_close_2 or self._aa_z_close_3):
            face = 0
            if i < self.LBM.nr - 1 and self.LBM.solid[i, j] <= 0:
                if j == 0 and ti.static(self._aa_z_close_2):
                    face = 2
                elif j == self.LBM.nz - 1 and ti.static(self._aa_z_close_3):
                    face = 3
            if face == 2:
                G, _rho_z, _u_z = self._aa_z_face_closure(
                    2, i, G, self._aa_z_u_bc(2, i, j))
            elif face == 3:
                G, _rho_z, _u_z = self._aa_z_face_closure(
                    3, i, G, self._aa_z_u_bc(3, i, j))
        return G

    @ti.kernel
    def aa_prepare_wall_twisted(self):
        """Compute the NEES stamp from the twisted phase-B input state.

        Writes the EMISSION stamp ``_aa_wall_post_emit`` (only phase B's scatter
        consumes it) and leaves the CONSUMPTION stamp untouched: recomputing it would
        hand phase B a one-phase-early stamp.  The twin field also removes the
        read/write overlap between neighbouring j threads.
        """
        iw = self.LBM.nr - 1
        i2 = self.LBM.nr - 2
        rw = self.LBM.r_field[iw] + self.LBM.dx
        delta = 0.5
        for j in range(self.LBM.nz):
            G1 = ti.Vector([0.0] * 9)
            G2 = ti.Vector([0.0] * 9)
            for q in ti.static(range(9)):
                G1[q] = self._aa_twisted_read(iw, j, q)
                G2[q] = self._aa_twisted_read(i2, j, q)
            rho1, u1, acc1 = self._macro_local(G1, self.LBM.r_field[iw], 3.0 * self._mu_lu(iw, j), iw, j)
            rho2, u2, _ = self._macro_local(G2, self.LBM.r_field[i2], 3.0 * self._mu_lu(i2, j), i2, j)
            tau1 = 3.0 * self._mu_lu(iw, j)
            omega = ti.min(1.0 / (tau1 + 0.5), OMEGA_BGK_MAX)
            wall_u = ((delta * delta - 1.0) * u1 - (1.0 - delta) * (1.0 - delta) * u2) / (1.0 + delta)
            wall_acceleration = self._acceleration_at_velocity(iw, j, wall_u, rho1)
            geq_w = ti.Vector([0.0] * 9)
            neq_w = ti.Vector([0.0] * 9)
            src_w = ti.Vector([0.0] * 9)
            for q in ti.static(range(9)):
                eq1 = self._geq(q, rho1, u1, self.LBM.r_field[iw], self._porosity(iw, j))
                eq2 = self._geq(q, rho2, u2, self.LBM.r_field[i2], self._porosity(i2, j))
                geq_w[q] = self._geq(q, rho1, wall_u, rw, self._porosity(iw, j))
                neq_w[q] = delta * (G1[q] - eq1) + (1.0 - delta) * (G2[q] - eq2)
                src_w[q] = self._source(
                    q, rho1, wall_u, rw, tau1, wall_acceleration)
            wall_post = ti.Vector([0.0] * 9)
            if ti.static(self.LBM.collision_model == COLLISION_MODEL.MRT):
                wall_post = self._wall_mrt(geq_w, neq_w, src_w, rho1, wall_u, rw, tau1, wall_acceleration, self._porosity(iw, j), iw)
            else:
                for q in ti.static(range(9)):
                    wall_post[q] = geq_w[q] + (1.0 - omega) * neq_w[q] + (1.0 - 0.5 * omega) * src_w[q]
            if ti.static(self.LBM._wall_mass_projection):
                # Twisted twin of the canonical AA stamp projection (same m_out).
                m_out = self._aa_wall_m_out(G1, rho1, u1, acc1, tau1, iw, j)
                m_in = wall_post[3] + wall_post[7] + wall_post[6]
                scale = 1.0
                if ti.abs(m_in) > EPS:
                    scale = m_out / m_in
                wall_post[3] *= scale
                wall_post[7] *= scale
                wall_post[6] *= scale
            self.LBM._aa_wall_post_emit[j] = wall_post

    @ti.kernel
    def aa_fused_wall_and_scatter(self):
        """Fused aa_prepare_wall_twisted + neighbor-scatter collision (one launch).

        Preserves strict phase B semantics (read PREVIOUS stamp, write EMISSION stamp)
        and bit-identical results; the gain is largest where AA launch overhead
        dominates.
        """
        # WALL PREPARATION STAGE (from aa_prepare_wall_twisted) - writes _aa_wall_post_emit
        iw = self.LBM.nr - 1
        i2 = self.LBM.nr - 2
        rw = self.LBM.r_field[iw] + self.LBM.dx
        delta = 0.5

        for j in range(self.LBM.nz):
            G1 = ti.Vector([0.0] * 9)
            G2 = ti.Vector([0.0] * 9)
            for q in ti.static(range(9)):
                G1[q] = self._aa_twisted_read(iw, j, q)
                G2[q] = self._aa_twisted_read(i2, j, q)
            rho1, u1, acc1 = self._macro_local(G1, self.LBM.r_field[iw], 3.0 * self._mu_lu(iw, j), iw, j)
            rho2, u2, _ = self._macro_local(G2, self.LBM.r_field[i2], 3.0 * self._mu_lu(i2, j), i2, j)
            tau1 = 3.0 * self._mu_lu(iw, j)
            omega = ti.min(1.0 / (tau1 + 0.5), OMEGA_BGK_MAX)
            wall_u = ((delta * delta - 1.0) * u1 - (1.0 - delta) * (1.0 - delta) * u2) / (1.0 + delta)
            wall_acceleration = self._acceleration_at_velocity(iw, j, wall_u, rho1)
            geq_w = ti.Vector([0.0] * 9)
            neq_w = ti.Vector([0.0] * 9)
            src_w = ti.Vector([0.0] * 9)
            for q in ti.static(range(9)):
                eq1 = self._geq(q, rho1, u1, self.LBM.r_field[iw], self._porosity(iw, j))
                eq2 = self._geq(q, rho2, u2, self.LBM.r_field[i2], self._porosity(i2, j))
                geq_w[q] = self._geq(q, rho1, wall_u, rw, self._porosity(iw, j))
                neq_w[q] = delta * (G1[q] - eq1) + (1.0 - delta) * (G2[q] - eq2)
                src_w[q] = self._source(
                    q, rho1, wall_u, rw, tau1, wall_acceleration)
            wall_post = ti.Vector([0.0] * 9)
            if ti.static(self.LBM.collision_model == COLLISION_MODEL.MRT):
                wall_post = self._wall_mrt(geq_w, neq_w, src_w, rho1, wall_u, rw, tau1, wall_acceleration, self._porosity(iw, j), iw)
            else:
                for q in ti.static(range(9)):
                    wall_post[q] = geq_w[q] + (1.0 - omega) * neq_w[q] + (1.0 - 0.5 * omega) * src_w[q]
            if ti.static(self.LBM._wall_mass_projection):
                m_out = self._aa_wall_m_out(G1, rho1, u1, acc1, tau1, iw, j)
                m_in = wall_post[3] + wall_post[7] + wall_post[6]
                scale = 1.0
                if ti.abs(m_in) > EPS:
                    scale = m_out / m_in
                wall_post[3] *= scale
                wall_post[7] *= scale
                wall_post[6] *= scale
            self.LBM._aa_wall_post_emit[j] = wall_post

        # FULL GRID SCATTER STAGE (from aa_step_neighbor_scatter - merged with wall prep)
        for i, j in self.LBM.rho:
            G = self._aa_z_closed_gather(i, j)
            r = self.LBM.r_field[i]
            rho, u, acceleration = self._macro_local(G, r, 3.0 * self._mu_lu(i, j), i, j)
            tau = 3.0 * self._mu_lu(i, j)
            omega = ti.min(1.0 / (tau + 0.5), OMEGA_BGK_MAX)
            geq = ti.Vector([0.0] * 9)
            source = ti.Vector([0.0] * 9)
            post = ti.Vector([0.0] * 9)
            for q in ti.static(range(9)):
                geq[q] = self._geq(q, rho, u, r, self._porosity(i, j))
                source[q] = self._source(
                    q, rho, u, r, tau, acceleration)
            if ti.static(self.LBM.collision_model == COLLISION_MODEL.MRT):
                post = self._collide_mrt(G, geq, source, rho, u, r, tau, acceleration, self._porosity(i, j), i)
            else:
                for q in ti.static(range(9)):
                    post[q] = (1.0 - omega) * G[q] + omega * geq[q] + (1.0 - 0.5 * omega) * source[q]
            # Consume the pending chemistry source on phase B as well. Chemistry
            # ASSIGNS drho every step, so a value written after a phase-A step was
            # overwritten before the next phase A could inject it (half the source
            # lost).  The phase-B collision leaves the zeroth moment unrelaxed, so
            # the injected r*drho survives the collision.
            if ti.static(self.LBM.strict_flow):
                drho_local = self.LBM.drho[i, j]
                self.LBM.drho[i, j] = 0.0
                if drho_local != 0.0:
                    post = self._aa_inject_pyro_mass(post, drho_local, r, i, j)
            # Scatter outputs to neighbor cells (phase B direction)
            for q in ti.static(range(9)):
                di = i + self.LBM.e9[q][0]
                dj = j + self.LBM.e9[q][1]
                write = True
                if dj < 0:
                    if ti.static(self._aa_z_close_3) and i < self.LBM.nr - 1:
                        # The destination face is a stamped directed face: a wrapped
                        # write would land exactly in its reconstructed trio and race
                        # with the stamp.  The population leaves the domain instead.
                        write = False
                    else:
                        dj += self.LBM.nz
                elif dj >= self.LBM.nz:
                    if ti.static(self._aa_z_close_2) and i < self.LBM.nr - 1:
                        write = False
                    else:
                        dj -= self.LBM.nz
                if write:
                    if di < 0:
                        self.LBM.G_comp[0, dj][self.LBM.spec_r[q]] = post[q]
                    elif di < self.LBM.nr:
                        self.LBM.G_comp[di, dj][q] = post[q]
            # Wall row receives emission stamp from THIS phase's input
            if i == self.LBM.nr - 1:
                for q in ti.static([3, 6, 7]):
                    self.LBM.G_comp[i, j][q] = self.LBM._aa_wall_post_emit[j][q]

    @ti.kernel
    def aa_z_face_stamp(self):
        """Directed z faces: AB-equivalent stamp on the CANONICAL AA state.

        Runs right after phase B's scatter (the canonical layout is the same
        physical incoming-population layout AB stamps in ``G_buffer``) and right
        before the macro recovery, so the reconstructed trio is both what the
        next phase-A collision consumes and what the boundary row reports.
        Exclusions mirror ``apply_flow_BC``: the wall row is owned by the radial
        closure, and solid face cells are not stamped.
        """
        for i in range(self.LBM.nr - 1):
            if ti.static(self._aa_z_close_2):
                if self.LBM.solid[i, 0] <= 0:
                    H = self.LBM.G_comp[i, 0]
                    H_out, _rho_z, _u_z = self._aa_z_face_closure(
                        2, i, H, self._aa_z_u_bc(2, i, 0))
                    for q in ti.static([2, 5, 6]):
                        self.LBM.G_comp[i, 0][q] = H_out[q]
            if ti.static(self._aa_z_close_3):
                if self.LBM.solid[i, self.LBM.nz - 1] <= 0:
                    H = self.LBM.G_comp[i, self.LBM.nz - 1]
                    H_out, _rho_z, _u_z = self._aa_z_face_closure(
                        3, i, H, self._aa_z_u_bc(3, i, self.LBM.nz - 1))
                    for q in ti.static([4, 7, 8]):
                        self.LBM.G_comp[i, self.LBM.nz - 1][q] = H_out[q]

    @ti.kernel
    def aa_macro_from_twisted(self):
        for i, j in self.LBM.rho:
            # Same closed gather as the phase-B collision: the twisted layout wraps
            # at a directed z face, and the macro readout must not see that wrap.
            G = self._aa_z_closed_gather(i, j)
            r = self.LBM.r_field[i]
            tau = 3.0 * self._mu_lu(i, j)
            rho, u, _ = self._macro_local(G, r, tau, i, j)
            self.LBM.rho[i, j] = rho
            self.LBM.v_raw[i, j] = u
            self.LBM.v[i, j] = u

    @ti.kernel
    def aa_macro_from_comp(self):
        for i, j in self.LBM.rho:
            r = self.LBM.r_field[i]
            tau = 3.0 * self._mu_lu(i, j)
            rho, u, _ = self._macro_local(self.LBM.G_comp[i, j], r, tau, i, j)
            self.LBM.rho[i, j] = rho
            self.LBM.v_raw[i, j] = u
            self.LBM.v[i, j] = u

    @ti.kernel
    def ab_macro_from_G(self):
        for i, j in self.LBM.rho:
            r = self.LBM.r_field[i]
            tau_paper = 3.0 * self._mu_lu(i, j)
            rho, u, acceleration = self._macro_local(self.LBM.G_buffer[i, j], r, tau_paper, i, j)
            self.LBM.rho[i, j] = rho
            # 3D-parity BGK stability guard: clamping the REPORTED velocity bounds the
            # omega > 1 D2Q9 collision the same way the LBM3D baseline does.
            u = limit_velocity_axial(u, VELOCITY_LIMIT)
            self.LBM.v_raw[i, j] = u
            self.LBM.v[i, j] = u
            # Rollover fold (LBM_AX_SWAP_FOLD, default ON): the flow D2Q9 G_buffer ->
            # G_comp copy that swap_flow_and_scalar_G used to perform is done here, per
            # cell, on the SAME g_stream just consumed by the macro recovery -- no
            # cross-cell dependency. Population bit-identical to the separate swap; the
            # f64 rho/v readout can shift <=1 ulp via fp-contraction (R34). LBM_AX_SWAP_FOLD=0
            # restores the pre-change path.
            if ti.static(AX_SWAP_FOLD):
                self.LBM.G_comp[i, j] = self.LBM.G_buffer[i, j]

    # Independent plain-f Zhou (2008) AB-BGK format (research switch): populations
    # stored WITHOUT the volumetric r factor -- a native second scheme, not
    # "Guo2009 + corrections".  Equations are transcribed in
    # tests/axisym/strict/native_zhou2008_axisym.py.  Boundaries mirror Zhou's own
    # arrangement (axis specular, halfway bounce-back wall, periodic axial faces).
    # RESEARCH switch only: the default stays Guo2009; the legacy G=r*f hooks are gone.

    @ti.func
    def strict_raw_velocity(self, u_phys, rho, r, i, j):
        """Physical velocity -> the RAW moment velocity the strict recovery wants.

        ``_macro_local`` reconstructs with the PAPER tau = 3*nu_lu, so a boundary stamp
        must carry the inverse image of ``ur = (u0r + a/2 + 1/(6 r_lu)) *
        r_lu/(r_lu + tau/3)``, else the cell reads back a spurious +1/(6 r_lu) radial
        seed (0.25 LU at the axis row).  Assumes ``a = ext_f = 0``.
        """
        r_lu = r / self.LBM.dx
        tau_paper = 3.0 * self._mu_lu(i, j)
        return ti.Vector(
            [u_phys[0] * (r_lu + tau_paper / 3.0) / r_lu - 1.0 / (6.0 * r_lu),
             u_phys[1], 0.0])

    @ti.func
    def _raw_moment_r(self, mr_scale, u0r_bc, theta_bc, r, i, j):
        """Radial FIRST-moment target of a boundary stamp, in THIS arm's book.

        ``strict_raw_velocity`` gives the raw *velocity* a stamp must carry; the
        *moment* that carries it is arm dependent:
        * density arm -- ``mr = (r*rho) * u0r``, with ``mr_scale`` the caller's own
          ``r*rho`` and the expression textually the old ``mrho * u0r_bc``.
        * pressure arm -- the interior stores ``r*[rho0*u0 - at_static*(Theta -
          rho0)/2]``, so a face stamp must reproduce BOTH halves; stamping only
          ``r*rho0*u0`` leaves the geometric half unrecovered (O(Theta/rho0) ~ 1.6e3
          here), i.e. a step source at every directed face.  The factor 1/2 is the
          seed's own first-moment coefficient ``s = (1/3)/(2 r_lu)``, not a knob.
        At ``Theta == rho0`` this returns ``(r*rho0)*u0r`` bit-exactly (pinned by
        tests/axisym/test_ax_pressure_format.py::test_p2_face_moment_book).
        """
        if ti.static(self.LBM._p_eq_split_pressure):
            r_lu = r / self.LBM.dx
            at_static = (1.0 / 3.0) / r_lu
            n = ti.cast(self.LBM._p_eq_rho0, ti.f32)
            return r * (n * u0r_bc - 0.5 * at_static * (theta_bc - n))
        return mr_scale * u0r_bc

    @ti.func
    def _outlet_trio_scale(self, C1, rho_bc):
        """Convected part of the z-outlet trio, in THIS arm's book.

        An outlet prescribes ``Theta_bc`` and must let the axial velocity follow from
        continuity; the *populations* it writes are the CONVECTED part of the first
        moment, which on the pressure arm is the n-book momentum ``r*n*u_z``, so the
        trio carries ``X = C1 * n/Theta_bc`` and the mass residual ``dtheta = C1 - X``
        belongs to the ``e_z = 0`` population.  Building the trio from ``C1`` alone
        puts mass and axial momentum on one degree of freedom (measured: u_z read
        back 16.04 where the physical value is 3.33e-3).  At ``Theta_bc == n`` this
        returns ``C1`` unchanged, so the density arm is bit-identical.
        """
        if ti.static(self.LBM._p_eq_split_pressure):
            return C1 * (ti.cast(self.LBM._p_eq_rho0, ti.f32) / rho_bc)
        return C1

    @ti.func
    def _outlet_speed_divisor(self, mrho, rrho):
        """Divisor that turns the outlet mass residual ``C1`` into a velocity.

        The face row must report the velocity the whole arm reads back, so the
        denominator is the arm's zero-order carrier: ``r*Theta_bc`` on the pressure
        arm, ``_mom_divisor(r, rho_bc)`` on the density arm.
        """
        if ti.static(self.LBM._p_eq_split_pressure):
            return rrho
        return mrho

    @ti.func
    def open_z_missing_pop_bc(self, face: ti.template(), i: ti.i32, u_phys):
        """Zou & He (1997) open axial face for the strict H = r*g format.

        Only the populations that would have streamed INTO the domain are rebuilt, and
        the three unknowns follow from the three exact moment constraints, closed by
        the equilibrium-consistent (2/3, 1/6, 1/6) split.  Everything is homogeneous in
        the distribution, so the volumetric factor only multiplies the plain-f algebra
        (``rho -> rrho = r*rho``).

        velocity inlet -- u prescribed, rho extrapolated:
            rrho = [H0+H1+H3 + 2(H4+H7+H8)] / (1 - u0z)
            H2 = H4 + (2/3) rrho u0z ; H5 = H7 - (H1-H3)/2 + rrho u0r/2 + rrho u0z/6
            H6 = H8 + (H1-H3)/2 - rrho u0r/2 + rrho u0z/6
        pressure outlet -- rho prescribed, u_z solved (C1 = rrho - A - 2B):
            H4 = H2 + (2/3)C1 ; H7 = H5 + C1/6 - D/2 ; H8 = H6 + C1/6 + D/2
            D  = rrho u0r - (H1 - H3)
        u_phys is the PHYSICAL boundary velocity; the moment targets come from
        strict_raw_velocity() at this face's own density.
        """
        lbm = self.LBM
        nz = lbm.nz
        j = 0 if ti.static(face == 2) else nz - 1
        r = lbm.r_field[i]
        u0z_bc = u_phys[1]
        # PRESSURE ARM: the zeroth moment carries Theta while the FIRST moment carries
        # rho0*u, so the closures need TWO scales -- ``rrho = r*rho_bc`` for the zeroth
        # and ``mrho = _mom_divisor(...)`` for the first (identical to ``r*rho`` on the
        # density arm, so every expression keeps its old bit pattern).
        # THE TRIO IS KEYED ON THE FACE; THE PRESCRIBED QUANTITY IS KEYED ON THE BC
        # TYPE.  Keying both on the BC type reconstructed a directed face placed at the
        # other end of the domain against the WRONG trio (measured: the reversed inlet
        # read rho = 1/(1+|u|) where the mirror demands 1/(1-|u|)).  Each of the four
        # (face, BC type) combinations gets its own closure; the two original ones are
        # textually unchanged.
        if ti.static(face == 2):
            # j = 0: the trio streaming in from outside is {2,5,6} (e_z = +1).
            if ti.static(lbm.bc[face] == BC_FLOW.inlet
                         or lbm.bc[face] == BC_FLOW.inlet_flow):
                H0 = lbm.G_buffer[i, j][0]
                H1 = lbm.G_buffer[i, j][1]
                H3 = lbm.G_buffer[i, j][3]
                H4 = lbm.G_buffer[i, j][4]
                H7 = lbm.G_buffer[i, j][7]
                H8 = lbm.G_buffer[i, j][8]
                rrho = 0.0
                mrho = 0.0
                if ti.static(lbm._p_eq_split_pressure):
                    mrho = r * ti.cast(lbm._p_eq_rho0, ti.f32)
                    rrho = (H0 + H1 + H3 + 2.0 * (H4 + H7 + H8)) + mrho * u0z_bc
                else:
                    rrho = (H0 + H1 + H3 + 2.0 * (H4 + H7 + H8)) / ti.max(1.0 - u0z_bc, EPS)
                    mrho = rrho
                u0r_bc = self.strict_raw_velocity(
                    u_phys, ti.max(rrho / r, EPS), r, i, j)[0]
                mz = mrho * u0z_bc
                mr = self._raw_moment_r(
                    mrho, u0r_bc, ti.max(rrho / r, EPS), r, i, j)
                lbm.G_buffer[i, j][2] = H4 + (2.0 / 3.0) * mz
                lbm.G_buffer[i, j][5] = H7 - 0.5 * (H1 - H3) + 0.5 * mr + mz / 6.0
                lbm.G_buffer[i, j][6] = H8 + 0.5 * (H1 - H3) - 0.5 * mr + mz / 6.0
                lbm.rho[i, j] = ti.max(rrho / r, EPS)
                lbm.v_raw[i, j] = u_phys
                lbm.v[i, j] = u_phys
            else:
                # outlet (rho prescribed) at j = 0: the mirror of the j = nz-1 outlet,
                # so u0z = +C1/rrho here versus -C1/rrho there.  The (2/3, 1/6, 1/6)
                # split gives the unknown sum; Sum(e_r H) = rrho u0r fixes the rest with
                # D = rrho u0r - (H1 - H3).
                rho_bc = ti.max(lbm.bc_rho[face], EPS)
                rrho = r * rho_bc
                mrho = self._mom_divisor(r, rho_bc)
                u0r_bc = self.strict_raw_velocity(u_phys, rho_bc, r, i, j)[0]
                A = lbm.G_buffer[i, j][0] + lbm.G_buffer[i, j][1] + lbm.G_buffer[i, j][3]
                B = (lbm.G_buffer[i, j][4] + lbm.G_buffer[i, j][7]
                     + lbm.G_buffer[i, j][8])
                H1 = lbm.G_buffer[i, j][1]
                H3 = lbm.G_buffer[i, j][3]
                C1 = rrho - A - 2.0 * B
                D = self._raw_moment_r(mrho, u0r_bc, rho_bc, r, i, j) - (H1 - H3)
                X = self._outlet_trio_scale(C1, rho_bc)
                u_face_z = C1 / self._outlet_speed_divisor(mrho, rrho)
                if ti.static(lbm._p_eq_split_pressure):
                    # PRESSURE-OUTLET BOOK: rebuild the WHOLE row as the compensated
                    # equilibrium at (Theta_bc, u_face) -- the same book init_flow_strict
                    # writes for the interior (geq - source/2).  Two measured rules:
                    # C1 = r*(Theta_bc - Theta_in) is a pressure deficit, not a mass flux
                    # (reading u out of it pumped every z face at 1.9659e-4 at step 1),
                    # and dumping the remainder C1 - X into G[0] turns that deficit into
                    # axial momentum at the next collision.
                    u_face_z = u0z_bc
                    u_face = ti.Vector([u_phys[0], u_face_z, 0.0])
                    tau_f = 3.0 * self._mu_lu(i, j)
                    acc_f = self._acceleration_at_velocity(i, j, u_face, rho_bc)
                    for k in ti.static(range(9)):
                        geq_f = self._geq(k, rho_bc, u_face, r, self._porosity(i, j))
                        src_f = self._source(k, rho_bc, u_face, r, tau_f, acc_f)
                        lbm.G_buffer[i, j][k] = geq_f - 0.5 * src_f
                    lbm.rho[i, j] = rho_bc
                    lbm.v_raw[i, j] = u_face
                    lbm.v[i, j] = u_face
                else:
                    lbm.G_buffer[i, j][2] = lbm.G_buffer[i, j][4] + (2.0 / 3.0) * X
                    lbm.G_buffer[i, j][5] = lbm.G_buffer[i, j][7] + X / 6.0 + 0.5 * D
                    lbm.G_buffer[i, j][6] = lbm.G_buffer[i, j][8] + X / 6.0 - 0.5 * D
                    lbm.rho[i, j] = rho_bc
                    u_face = ti.Vector([u_phys[0], u_face_z, 0.0])
                    lbm.v_raw[i, j] = u_face
                    lbm.v[i, j] = u_face
        else:
            # j = nz-1: the trio streaming in from outside is {4,7,8} (e_z = -1).
            if ti.static(lbm.bc[face] == BC_FLOW.inlet
                         or lbm.bc[face] == BC_FLOW.inlet_flow):
                # velocity inlet (u prescribed) at j = nz-1: the mirror of the j = 0
                # inlet, so rrho = (H0+H1+H3+2K)/(1 + u0z) and every mz term flips sign
                # with it: H4 = H2 - (2/3) mz, H7 = H5 + (H1-H3)/2 - mr/2 - mz/6,
                # H8 = H6 - (H1-H3)/2 + mr/2 - mz/6.
                H0 = lbm.G_buffer[i, j][0]
                H1 = lbm.G_buffer[i, j][1]
                H3 = lbm.G_buffer[i, j][3]
                H2 = lbm.G_buffer[i, j][2]
                H5 = lbm.G_buffer[i, j][5]
                H6 = lbm.G_buffer[i, j][6]
                rrho = 0.0
                mrho = 0.0
                if ti.static(lbm._p_eq_split_pressure):
                    mrho = r * ti.cast(lbm._p_eq_rho0, ti.f32)
                    rrho = (H0 + H1 + H3 + 2.0 * (H2 + H5 + H6)) - mrho * u0z_bc
                else:
                    rrho = (H0 + H1 + H3 + 2.0 * (H2 + H5 + H6)) / ti.max(1.0 + u0z_bc, EPS)
                    mrho = rrho
                u0r_bc = self.strict_raw_velocity(
                    u_phys, ti.max(rrho / r, EPS), r, i, j)[0]
                mz = mrho * u0z_bc
                mr = self._raw_moment_r(
                    mrho, u0r_bc, ti.max(rrho / r, EPS), r, i, j)
                lbm.G_buffer[i, j][4] = H2 - (2.0 / 3.0) * mz
                lbm.G_buffer[i, j][7] = H5 + 0.5 * (H1 - H3) - 0.5 * mr - mz / 6.0
                lbm.G_buffer[i, j][8] = H6 - 0.5 * (H1 - H3) + 0.5 * mr - mz / 6.0
                lbm.rho[i, j] = ti.max(rrho / r, EPS)
                lbm.v_raw[i, j] = u_phys
                lbm.v[i, j] = u_phys
            else:
                rho_bc = ti.max(lbm.bc_rho[face], EPS)
                rrho = r * rho_bc
                mrho = self._mom_divisor(r, rho_bc)
                u0r_bc = self.strict_raw_velocity(u_phys, rho_bc, r, i, j)[0]
                A = lbm.G_buffer[i, j][0] + lbm.G_buffer[i, j][1] + lbm.G_buffer[i, j][3]
                B = (lbm.G_buffer[i, j][2] + lbm.G_buffer[i, j][5]
                     + lbm.G_buffer[i, j][6])
                H1 = lbm.G_buffer[i, j][1]
                H3 = lbm.G_buffer[i, j][3]
                C1 = rrho - A - 2.0 * B
                D = self._raw_moment_r(mrho, u0r_bc, rho_bc, r, i, j) - (H1 - H3)
                X = self._outlet_trio_scale(C1, rho_bc)
                u_face_z = -C1 / self._outlet_speed_divisor(mrho, rrho)
                if ti.static(lbm._p_eq_split_pressure):
                    # Same pressure-outlet book as the j = 0 branch (see there).
                    u_face_z = u0z_bc
                    u_face = ti.Vector([u_phys[0], u_face_z, 0.0])
                    tau_f = 3.0 * self._mu_lu(i, j)
                    acc_f = self._acceleration_at_velocity(i, j, u_face, rho_bc)
                    for k in ti.static(range(9)):
                        geq_f = self._geq(k, rho_bc, u_face, r, self._porosity(i, j))
                        src_f = self._source(k, rho_bc, u_face, r, tau_f, acc_f)
                        lbm.G_buffer[i, j][k] = geq_f - 0.5 * src_f
                    lbm.rho[i, j] = rho_bc
                    lbm.v_raw[i, j] = u_face
                    lbm.v[i, j] = u_face
                else:
                    lbm.G_buffer[i, j][4] = lbm.G_buffer[i, j][2] + (2.0 / 3.0) * X
                    lbm.G_buffer[i, j][7] = lbm.G_buffer[i, j][5] + X / 6.0 - 0.5 * D
                    lbm.G_buffer[i, j][8] = lbm.G_buffer[i, j][6] + X / 6.0 + 0.5 * D
                    lbm.rho[i, j] = rho_bc
                    u_face = ti.Vector([u_phys[0], u_face_z, 0.0])
                    lbm.v_raw[i, j] = u_face
                    lbm.v[i, j] = u_face

    @ti.func
    def _z_flow_bc_point(self, face: ti.template(), i: ti.i32):
        """Enforce one axial (z-face) flow BC point (AB strict).

        Sets macroscopic (ρ,u) from the BC type.  On directed faces the missing-
        population Zou-He reconstruction writes the populations; on wall/axis faces
        streaming reflection plus the NEES wall stamps do, so only the readout is
        stamped here.
        """
        lbm = self.LBM
        nz = lbm.nz
        j = 0 if ti.static(face == 2) else nz - 1
        nj = ti.min(1, nz - 1) if ti.static(face == 2) else ti.max(0, nz - 2)
        if ti.static(lbm.bc[face] == BC_FLOW.periodic):
            return
        rho_bc = lbm.rho[i, j]
        u_bc = lbm.v_raw[i, j]
        if ti.static(lbm.bc[face] == BC_FLOW.wall):
            u_bc = ti.Vector([lbm.bc_v[face][0], lbm.bc_v[face][1], 0.0])
            rho_bc = lbm.rho[i, nj]
        elif ti.static(lbm.bc[face] == BC_FLOW.axis):
            rho_bc = lbm.rho[i, nj]
            u_bc = lbm.v[i, nj]
            u_bc = ti.Vector([u_bc[0], 0.0, 0.0])
        elif ti.static(lbm.bc[face] == BC_FLOW.inlet or lbm.bc[face] == BC_FLOW.inlet_flow):
            rho_bc = lbm.bc_rho[face]
            # velocityProfile: a loader-installed per-cell profile overrides bc_v.
            if lbm.v_bc_profile_active[face] != 0:
                u_bc = lbm.v_bc_profile[face][i]
            else:
                u_bc = ti.Vector([lbm.bc_v[face][0], lbm.bc_v[face][1], 0.0])
        elif ti.static(lbm.bc[face] == BC_FLOW.outlet):
            rho_bc = lbm.bc_rho[face]
            u_bc = lbm.v[i, nj]
        elif ti.static(lbm.bc[face] == BC_FLOW.outlet_convective):
            rho_bc = lbm.rho[i, nj]
            u_bc = lbm.v[i, nj]
        lbm.rho[i, j] = ti.max(rho_bc, EPS)
        lbm.v_raw[i, j] = u_bc
        lbm.v[i, j] = u_bc
        # Directed faces: the three incoming populations are rebuilt from the exact
        # mass + both momentum constraints (a naive equilibrium stamp reads back a
        # spurious seed). This is the only closure; there is no selector.
        # outlet_convective historically stamped ONLY the macroscopic rho/u:
        # no population closure, no density anchor. On a strong-Darcy channel
        # that pumped the domain mass 1 -> 16.14x in 10000 steps while |u|
        # froze (2D's convective outlet converges instead). Opt-in
        # `basic.outletConvectiveMassConserving` routes it through the same
        # Zou-He pressure closure as `outlet` (measured: converges to the
        # pressure leg bit for bit). OFF by default because the jet family
        # relies on the anchor-free outlet to keep the jet alive.
        if ti.static(self.LBM.strict_flow
                     and (lbm.bc[face] == BC_FLOW.inlet
                          or lbm.bc[face] == BC_FLOW.inlet_flow
                          or lbm.bc[face] == BC_FLOW.outlet
                          or (lbm.bc[face] == BC_FLOW.outlet_convective
                              and lbm._outlet_convective_mass_conserving))):
            self.open_z_missing_pop_bc(face, i, u_bc)

    @ti.kernel
    def apply_flow_BC(self):
        """Enforce axial (z-face) flow BC for AB mode — inlet / outlet.

        Runs after macro_from_G and before swap_G.  Each non-periodic z-boundary cell
        takes (ρ,u) from the BC type and, on directed faces, the missing-population
        reconstruction; wall/axis faces are owned by the radial closure.
        """
        # i = 0 is the first cell (the axis is its LEFT FACE, so row 0 is real) and
        # i = nr-1 is the WALL ROW, owned by the radial closure: stamping an axial BC
        # there forces u_z on a no-slip row and injects mass with nowhere to go.
        for i in range(self.LBM.nr - 1):
            for face in ti.static([2, 3]):
                # Do not stamp inlet/outlet equilibrium into solid-bearing face cells:
                # doing so pumps sealed porous wall/plate cells.
                j = 0 if ti.static(face == 2) else self.LBM.nz - 1
                if self.LBM.solid[i, j] <= 0:
                    self._z_flow_bc_point(face, i)

    @ti.kernel
    def swap_G(self):
        """Copy G_buffer back to G_comp for next step."""
        for _c_ in ti.grouped(self.LBM.G_comp):
            self.LBM.G_comp[_c_[0], _c_[1]] = self.LBM.G_buffer[_c_[0], _c_[1]]

    # D2Q5 scalar transport (temperature + species)
