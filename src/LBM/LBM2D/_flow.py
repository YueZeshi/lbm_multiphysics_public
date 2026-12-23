"""
FlowSolver2D — D2Q9 flow kernel module for LBM2D.
SlbmSolver2D — Simplified flow kernel module (no distribution function).

Role:
    The two flow workers: FlowSolver2D (D2Q9 collision, streaming, macro
    recovery, force channels) and SlbmSolver2D (distribution-free). Both
    hold the solver as a template field; neither owns scalar transport.
Callers:
    __init__.py composes them as self.flow / self.slbm; _evolution.py calls
    their step kernels.

FlowSolver2D: f/F D2Q9 collide + stream + macro recovery, BGK and MRT (inlined
transforms), AB (f→F push, F→f swap) and AA (in-place f_comp) streaming, Guo
force, porous drag. SlbmSolver2D: no f storage, only ρ,u (~10-15× faster when
GPU bandwidth-bound).
"""

import warnings

import taichi as ti

from ..common._pressure_ledger import ledger_source_weight
from ..util.ab_pingpong import FORCE_COPY, PINGPONG_ENABLED
from ..util.constant import (
    EPS,
    INV_POROSITY_MAX,
    OMEGA_BGK_MAX,
    SLBM_TAU_FLOOR,
    SLBM_W_PULL_CEIL,
    SLBM_W_PULL_SLOPE,
    VDW_COVOLUME_FLOOR,
)
from ..util.flag import (
    BC_FLOW,
    BC_MODEL,
    COLLISION_MODEL,
    FLUID_STATE_EQUATION,
    PORO_MODEL,
    STREAMING_MODEL,
    VISCOSITY_MODEL,
)
from ..util.gpu_block_config import GPU_BLOCK_DIM, auto_block_dim
from . import _collision as collision

ERGUN_E = 1.75  # Ergun equation inertial coefficient
ERGUN_C = 150.0  # Ergun equation viscous coefficient
EPS_SAFE = 1e-6  # Porosity division-by-zero protection

# Measured per-kernel launch default (see util/gpu_block_config.py): the 2D AB
# collide+stream kernel is 24 % faster at 1024 threads than at Taichi's auto
# value.  Only used when LBM_GPU_BLOCK_DIM is unset and the kernel compiles small
# (pure flow: 44 registers; thermal/chemistry variants read 72 and would spill).
_AB_FLOW_AUTO_BLOCK_DIM = auto_block_dim("2d_ab_flow")


@ti.data_oriented
class FlowSolver2D:
    """D2Q9 flow kernel module (BGK/MRT collision, AB/AA streaming, viscosity, force).
    """

    def __init__(self, lb):
        self.LBM = lb  # LBM2DSolver reference


    @ti.func
    def tau(self, i):
        """Flow relaxation time (lattice units)."""
        return 3.0 * self.kinetic_viscosity(i) + 0.5

    @ti.func
    def viscosity(self, i):
        """**Kinematic** viscosity ν in LU — the value `tau` is built from.

        `set_viscosity` stores ``ν_phys*dt/dx²`` (`ν_phys` in m²/s, the YAML unit),
        so every arm here is kinematic; the MIXTURE arm sums
        ``specie_viscosity`` (same kinematic conversion). It is NOT a dynamic μ:
        the only place a dynamic μ exists is ``basis: dynamic`` Sutherland, and
        `kinetic_viscosity` divides it by ρ_g to get back to ν.
        """
        visco = 0.0
        if ti.static(self.LBM.viscosity_model == VISCOSITY_MODEL.NONE):
            visco = self.LBM.visco[None] * self.LBM.dt / self.LBM.dx**2
        elif ti.static(self.LBM.viscosity_model == VISCOSITY_MODEL.CONSTANT):
            visco = self.LBM.visco[None]  # pre-converted at set_viscosity()
        elif ti.static(self.LBM.viscosity_model == VISCOSITY_MODEL.SUTHERLAND):
            T = self.LBM.get_TF(i)
            visco = (
                self.LBM.sutherland_coef[0]
                * T**1.5
                / (T + self.LBM.sutherland_coef[1])
                * self.LBM.dt
                / self.LBM.dx**2
            )
        elif ti.static(self.LBM.viscosity_model == VISCOSITY_MODEL.MIXTURE):
            if ti.static(self.LBM.chemistry):
                for sp in ti.static(self.LBM.species):
                    if ti.static(not sp.fix):
                        visco += sp.S[i] * sp.viscosity(i)
        return visco

    @ti.func
    def kinetic_viscosity(self, i):
        """Kinematic viscosity ν in LU — the **single** source of ``tau``.

        No EOS branch divides by ρ. `viscosity()` already returns ν_LU, so
        ``nu /= rho`` would divide a kinematic quantity by the lattice density: it
        is invisible while ρ≈1 and costs ``1/ρ`` (up to −23 % at the ρ=1.3 peak of
        a pyrolysis leg) once the gas actually compresses. `LBM_ax/_flow.py::_mu_lu`
        forbids exactly this ("Do NOT reintroduce 3*visco/rho"); 2D/3D carried it
        and therefore disagreed with ax by ``rho_lat``.

        The ONE division that stays is ``basis: dynamic``: there `viscosity()`
        returns ``μ_phys*dt/dx²`` and only ρ_g turns it into ν.
        """
        nu = self.viscosity(i)
        if ti.static(self.LBM._p_visc_basis_dynamic):
            # `viscosity.basis: dynamic` -- the Sutherland polynomial is a physical
            # mu [Pa s], so nu = mu/rho_g with the gas-state density (rho_lat is ~1
            # and would be rho_g times too large a viscosity). Same book as LBM_ax
            # `_flow.py:210-214` and LBM3D `_evolution.py::kinetic_viscosity`.
            nu /= ti.max(self.LBM._rho_phys(i), EPS)
        return nu

    @ti.func
    def force(self, i):
        """Total force (per unit mass, LU).

        The porous drag is added LAST so the DARCY_HIGH implicit solve can read the
        complete *non-drag* force as its trapezoidal midpoint driver: the closure is
        ``F_drag = -rate*(v + F_out/2)/(1 + rate/2)`` with ``F_out`` = every other
        channel (body force + thermal pressure + DPM + IBM + EOS). Passing only
        ``volume_force`` leaves an O(F_other) steady offset on any leg that couples
        the drag to a second force (measured form: ``u = F_out/rate +
        (F_out - F_ext)/2`` instead of ``F_out/rate``). With only the body force
        armed, ``F_out == F_ext`` and this is bit-for-bit the old summation.
        """
        F = self.volume_force()
        F += self.thermal_pressure_force(i)
        F += self.dpm_force(i)
        F += self.dem_force(i)
        F += self.ibm_force(i)
        F += self.eos_force(i)
        F += self.darcy_force(i, F)
        return F

    @ti.func
    def thermal_pressure_force(self, i):
        """Thermal ideal-gas pressure force: p = rho*cs^2*theta(T), LU.
        有效压力路线（eos_force 同构）：动量方程要的 −∇p(ρ,T) 与本征 LBM 携带的
        −cs²∇ρ 之差即力项：Σ_α w_α e_α ρ_nb(1−θ_nb)。T ≡ TRef ⇒ 逐位零；均匀
        T ≠ TRef ⇒ Σw e = 0 ⇒ 精确零（只有温度梯度驱动流动）。固体邻居取本格。
        开关 = flowProperties.thermalPressure.TRef（<=0 即 OFF，默认，不读任何场）。
        SLBM 2D 路径未含本项（已登记）。"""
        F = ti.Vector([0.0, 0.0, 0.0])
        if ti.static(self.LBM.temperature):
            T_ref = self.LBM._thermal_T_ref[None]
            if T_ref > 0.0:
                rho0 = self.LBM.rho[i]
                theta0 = self.LBM.TF.physical_value(self.LBM.TF.S[i]) / T_ref
                for q in ti.static(range(1, 9)):
                    nb = self._pbc(i + self.LBM.e9[q])
                    if self.LBM.solid[nb] >= 1:
                        F += self.LBM.w9[q] * self.LBM.e9[q] * (rho0 * (1.0 - theta0))
                    else:
                        theta_nb = (self.LBM.TF.physical_value(self.LBM.TF.S[nb])
                                    / T_ref)
                        F += self.LBM.w9[q] * self.LBM.e9[q] * (
                            self.LBM.rho[nb] * (1.0 - theta_nb))
        return F

    @ti.func
    def eos_force(self, i):
        """Non-ideal EOS pressure force (van der Waals, isothermal, LU).
        有效压力路线：平衡态保持理想形式，−∇p(ρ) 与 −cs²∇ρ 之差作为力项注入：
        F = Σ w_α e_α (ρ_nb − 3·p(ρ_nb))，p(ρ) = ρ/(3(1−bρ)) − aρ²。a=b=0 时逐位
        等于 COMPRESSIBLE；均匀场 Σw e=0 ⇒ 精确保持；固体邻居取本格 ρ。1−bρ 有
        VDW_COVOLUME_FLOOR 地板防奇点 NaN。SLBM 路径未接。
        """
        F = ti.Vector([0.0, 0.0, 0.0])
        if ti.static(self.LBM.eos == FLUID_STATE_EQUATION.VANDERWAALS):
            A = self.LBM.vdw_a[None]
            B = self.LBM.vdw_b[None]
            # a=b=0 → 不进累加：f32 里 ρ − 3·(ρ/3) 未必逐位为 0，跳过累加
            # 保证与 COMPRESSIBLE 逐位一致（也是关闭 vdW 的运行期开关）。
            if A != 0.0 or B != 0.0:
                rho0 = self.LBM.rho[i]
                for q in ti.static(range(1, 9)):
                    nb = self._pbc(i + self.LBM.e9[q])
                    rho_nb = rho0 if self.LBM.solid[nb] >= 1 else self.LBM.rho[nb]
                    denom = ti.max(1.0 - B * rho_nb, VDW_COVOLUME_FLOOR)
                    p_nb = rho_nb / (3.0 * denom) - A * rho_nb * rho_nb
                    F += self.LBM.w9[q] * self.LBM.e9[q] * (rho_nb - 3.0 * p_nb)
        return F

    @ti.func
    def ibm_force(self, i):
        F = ti.Vector([0.0, 0.0, 0.0])
        if ti.static(self.LBM._has_ibm):
            F += self.LBM.ibm.f_ibm[i]
        return F

    @ti.func
    def volume_force(self):
        return self.LBM.ext_f[None]

    @ti.func
    def darcy_force(self, i, F_ext):
        """Porous drag.

        ``F_ext`` is the **non-drag** force at this cell (body force + thermal
        pressure + DPM + IBM + EOS, i.e. ``force(i)`` minus this term) and is
        consumed by the DARCY_HIGH branch alone: it builds the Guo trapezoidal
        midpoint velocity ``u* = v + F_ext/2`` of the implicit solve. The explicit
        lanes ignore it.
        """
        F = ti.Vector([0.0, 0.0, 0.0])
        if ti.static(self.LBM.poro):
            solid = self.LBM.solid[i]
            if solid != 0 and solid != 1:
                eps = 1.0 - solid
                nu = self.kinetic_viscosity(i)
                if ti.static(self.LBM.poro_model == PORO_MODEL.SPHERICAL or self.LBM.poro_model == PORO_MODEL.ERGUN):
                    perm = eps**3 / ((1.0 + EPS_SAFE - eps) ** 2 * 1**2)
                    beta = ERGUN_E / ti.sqrt(ERGUN_C * eps * perm)
                    F += (-nu / perm * eps - beta * ti.math.length(self.LBM.v[i])) * self.LBM.v[i]
                elif ti.static(self.LBM.poro_model == PORO_MODEL.DARCY):
                    F += -eps * nu * self.LBM.coefDarcy[i] * self.LBM.v[i]
                elif ti.static(self.LBM.poro_model == PORO_MODEL.DARCY_HIGH):
                    # 隐式大 Darcy（2D AB 专属，无条件稳定，与 3D 同一份算术）：
                    # uⁿ⁺¹ = v + F_ext + F_drag 与 F_drag = −rate·uⁿ⁺¹ 联立，经 Guo 梯形力
                    # 通道注入（中点速度 u* = v + F_ext·0.5）：F_drag = −rate·u*/(1 + rate/2)，
                    # rate = eps·ν·coef；放大因子 (1−rate/2)/(1+rate/2) ≤ 1（任意 rate 稳定），
                    # 稳态 u = F_ext/rate 精确。显式 −rate·v 不参与（防双计数 + 防发散）。
                    rate = eps * nu * self.LBM.coefDarcy[i]
                    F += -rate * (self.LBM.v[i] + F_ext * 0.5) / (1.0 + rate * 0.5)
                elif ti.static(self.LBM.poro_model == PORO_MODEL.DARCYFORCHHEIMER):
                    Dc = self.LBM.coefDarcy[i]
                    Fc = self.LBM.coefForchheimer[i]
                    F += (-eps * nu * Dc - eps * Fc * ti.math.length(self.LBM.v[i])) * self.LBM.v[i]
        return F

    @ti.func
    def dpm_force(self, i):
        F = ti.Vector([0.0, 0.0, 0.0])
        if ti.static(self.LBM._has_dpm):
            ds = ti.static(self.LBM.dpm.momentum_src)
            F += ds[i]
        return F

    @ti.func
    def dem_force(self, i):
        """DEM two-way coupling — granular momentum source, same LU slot as DPM.

        The granular package writes ``momentum_src`` in the unit of the ``force``
        slot (lattice acceleration), not in N/m^3: ``LbmCoupler`` converts the
        physical impulse before scattering it.
        """
        F = ti.Vector([0.0, 0.0, 0.0])
        if ti.static(self.LBM._has_dem):
            ds = ti.static(self.LBM.dem.momentum_src)
            F += ds[i]
        return F


    @ti.func
    def feq9_no_poro(self, s, rho, i, j, k):
        u = self.LBM.v[i, j, k]
        return collision.feq9_D2Q9(s, rho, u, self.LBM.w9, self.LBM.e9, self.LBM.eos)


    @ti.func
    def _ab_collide_mrt(self, f, rho, ux, uy, tau, eps=1.0, drho=0.0):
        """MRT collision: delegates to collision.mrt_collide_D2Q9 (inlined sparse
        M/invM transforms, no global memory reads). Precision dispatches at trace
        time via use_f64_mrt: ti.f64 removes float32 accumulation drift (use with
        mrt_reset_interval=0 for pure MRT); ti.f32 keeps the historical path.
        """
        return collision.mrt_collide_D2Q9(
            f, rho, ux, uy, tau, eps, drho, self.LBM.s_mrt, self.LBM.eos,
            self.LBM.e9, self.LBM.w9,
            ti.f64 if self.LBM.use_f64_mrt else ti.f32,
        )


    @ti.func
    def _pbc(self, i):
        iout = i
        if iout[0] < 0:
            iout[0] = self.LBM.nx - 1
        if iout[0] >= self.LBM.nx:
            iout[0] = 0
        if iout[1] < 0:
            iout[1] = self.LBM.ny - 1
        if iout[1] >= self.LBM.ny:
            iout[1] = 0
        return iout

    @ti.func
    def _aa_read_nb(self, idx, e, nx, ny):
        """AA boundary-aware neighbor read: out-of-bounds clamps to the interior
        (1 or nx-2) instead of wrapping, preserving the interior non-equilibrium.
        """
        nb = idx - e
        if nb[0] < 0:
            nb[0] = 1
        elif nb[0] >= nx:
            nb[0] = nx - 2
        if nb[1] < 0:
            nb[1] = 1
        elif nb[1] >= ny:
            nb[1] = ny - 2
        return nb

    def _ab_pingpong_active(self):
        """True when this step alternates the two population buffers.

        Opt-in via ``LBM_AB_PINGPONG=1`` and restricted to the plain flow path:
        temperature, chemistry and IBM keep per-step state in ``f_comp`` by
        name, so they pin the copy-mode structure.
        """
        if not PINGPONG_ENABLED or FORCE_COPY:
            return False
        if self.LBM.temperature or self.LBM.chemistry:
            return False
        if getattr(self.LBM, "_has_ibm", False):
            return False
        return self.LBM.boundary_condition_model in (BC_MODEL.NEE, BC_MODEL.NEBB)

    def ab_buffers(self):
        """(collision input, streaming target) population buffers for AB.

        The AB step is two passes: the first reads one buffer and pushes into
        the other, the second reads the streamed buffer and writes macros.
        Copy mode always uses (f_comp, F_comp); ping-pong alternates them, so
        the streamed buffer becomes the next step's input and the copy goes away.
        """
        if self._ab_pingpong_active() and self.LBM._ab_parity:
            return self.LBM._buf_F, self.LBM._buf_f
        return self.LBM._buf_f, self.LBM._buf_F

    def ab_previous_buffer(self):
        """Buffer the previous step's boundary values live in.

        Copy mode keeps every population in one canonical buffer, so previous
        == current. In ping-pong mode the previous step wrote the other one.
        """
        if self._ab_pingpong_active():
            return self.ab_buffers()[0]
        return self.LBM._buf_f

    def ab_current_buffer(self):
        """Buffer holding the populations a following boundary pass must edit."""
        if self._ab_pingpong_active():
            return self.ab_buffers()[1]
        return self.LBM._buf_f

    @ti.kernel
    def _ab_normalize_kernel(self, src: ti.template()):
        """Copy ``src`` into ``f_comp`` so exports see the copy-mode state."""
        for i in ti.grouped(self.LBM._sparse_iter):
            if i[0] >= self.LBM.nx or i[1] >= self.LBM.ny or i[2] >= self.LBM.nz:
                continue
            for s in ti.static(range(9)):
                self.LBM.f_comp[s][i[0], i[1]] = ti.static(src[s])[i[0], i[1]]

    def ab_normalize(self):
        """Make ``f_comp`` canonical again (ping-pong mode only; no-op otherwise)."""
        if not self._ab_pingpong_active():
            return
        self._ab_normalize_kernel(self.ab_buffers()[0])
        self.LBM._ab_parity = 0

    def ab_step_fluid(self):
        """Python-level BGK/MRT dispatch for the AB flow kernel.
        """
        f_in, f_out = self.ab_buffers()
        if self.LBM.collision_model == COLLISION_MODEL.MRT:
            self.ab_step_fluid_mrt(f_in, f_out)
        else:
            self.ab_step_fluid_bgk(f_in, f_out)

    def apply_boundary_model(self):
        """Python-level BC-model dispatch: launch the boundary kernel selected by
        boundary_condition_model, syncing macro fields for models whose corrections
        must be reflected into rho/v (Taichi cannot pass enum params)."""
        LBM = self.LBM
        if LBM.boundary_condition_model == BC_MODEL.NEE:
            f_cur = self.ab_current_buffer()
            # The NEE kernel refreshes the boundary macros itself (same launch).
            LBM._apply_boundary_NEE(self.ab_previous_buffer(), f_cur)
        elif LBM.boundary_condition_model == BC_MODEL.NEBB:
            LBM._apply_boundary_NEBB()
        elif LBM.boundary_condition_model == BC_MODEL.ES:
            LBM._apply_boundary_ES()
        elif LBM.boundary_condition_model == BC_MODEL.REGULARIZED:
            LBM._apply_boundary_Regularized()
            self.sync_macro_from_f(self.LBM._buf_f)
        elif LBM.boundary_condition_model == BC_MODEL.BOUZIDI:
            LBM._apply_boundary_BOUZIDI()
            self.sync_macro_from_f(self.LBM._buf_f)

    @ti.kernel
    def ab_step_fluid_bgk(self, f_in: ti.template(), f_out: ti.template()):
        if ti.static(GPU_BLOCK_DIM > 0):
            ti.loop_config(block_dim=GPU_BLOCK_DIM)
        elif ti.static(
            _AB_FLOW_AUTO_BLOCK_DIM > 0
            and not (self.LBM.temperature or self.LBM.chemistry)
        ):
            ti.loop_config(block_dim=_AB_FLOW_AUTO_BLOCK_DIM)
        for i in ti.grouped(self.LBM._sparse_iter):
            if i[0] >= self.LBM.nx or i[1] >= self.LBM.ny or i[2] >= self.LBM.nz:
                continue
            if self.LBM.wall_mask[i] >= 1 or self.LBM.solid[i] >= 1:
                self.LBM.drho[i] = 0.0
                continue
            F_body = self.force(i)
            tau = self.tau(i)
            eps = 1.0 - self.LBM.solid[i]
            drho = 0.0
            if ti.static(self.LBM.chemistry):
                if self.LBM._chem_active[None]:
                    drho = self.LBM.drho[i]
                    self.LBM.drho[i] = 0.0
            else:
                # 无化学时的密度源 = 外部注入通道：drho 由 checkpoint 持久化，
                # _step_sources 把「外部 drho ≠ 0」当用户注入，故非化学路径也必须
                # 每步消费并清零。
                drho = self.LBM.drho[i]
                self.LBM.drho[i] = 0.0
            rho_local = self.LBM.rho[i]
            u_local = self.LBM.v[i]
            u_local = u_local + F_body * 0.5  # 教科书 Guo 偏移速度 u* = v + F/2
            uu = u_local.dot(u_local)
            omega = 1.0 / tau
            # 最后防线钳制：CONSTANT 粘度的参数校验已前移到 set_viscosity；运行时
            # 钳制保留，因为 Sutherland/MIXTURE 粘度随温度变化，前端只覆盖初值。
            omega = ti.min(omega, OMEGA_BGK_MAX)
            scale = ti.min(1.0 / (eps + EPS), INV_POROSITY_MAX)
            uF = F_body.dot(u_local)
            # Guo trapezoidal force weight (1 − ω/2)
            force_weight = 1.0 - 0.5 * omega
            psc_b = 0.0
            psc_bid = -1
            psc_us = ti.Vector([0.0, 0.0, 0.0])
            psc_uu_s = 0.0
            psc_rx = 0.0
            psc_ry = 0.0
            d_f = ti.Vector([0.0, 0.0, 0.0])
            d_t = ti.Vector([0.0, 0.0, 0.0])
            if ti.static(self.LBM._has_psc):
                psc_b = self.LBM.psc.b[i[0], i[1]]
                if psc_b > 0.0:
                    psc_us = self.LBM.psc.u_s[i[0], i[1]]
                    psc_bid = self.LBM.psc.body_id[i[0], i[1]]
                    psc_uu_s = psc_us.dot(psc_us)
                    psc_rx = ti.cast(i[0], ti.f32) - self.LBM.psc.pos[psc_bid][0]
                    psc_ry = ti.cast(i[1], ti.f32) - self.LBM.psc.pos[psc_bid][1]
            for k in ti.static(range(9)):
                f_ik = ti.static(f_in[k])[i[0], i[1]]
                eu = self.LBM.e9[k].dot(u_local)
                eF = self.LBM.e9[k].dot(F_body)
                feq = 0.0
                guo_term = 0.0
                if ti.static(self.LBM.eos == FLUID_STATE_EQUATION.INCOMPRESSIBLE):
                    feq = self.LBM.w9[k] * (
                        rho_local + 3.0 * eu + 4.5 * eu * eu * scale - 1.5 * uu * scale
                    )
                    guo_term = (
                        force_weight
                        * self.LBM.w9[k]
                        * (3.0 * eF + 9.0 * eu * eF * scale - 3.0 * uF * scale)
                    )
                else:
                    feq = (
                        self.LBM.w9[k]
                        * rho_local
                        * (1.0 + 3.0 * eu + 4.5 * eu * eu * scale - 1.5 * uu * scale)
                    )
                    guo_term = (
                        force_weight
                        * rho_local
                        * self.LBM.w9[k]
                        * (3.0 * eF + 9.0 * eu * eF * scale - 3.0 * uF * scale)
                    )
                f_q = f_ik - omega * (f_ik - feq)
                if ti.static(self.LBM._has_psc):
                    if psc_b > 0.0:
                        eu_s = self.LBM.e9[k].dot(psc_us)
                        feq_s = 0.0
                        if ti.static(self.LBM.eos == FLUID_STATE_EQUATION.INCOMPRESSIBLE):
                            feq_s = self.LBM.w9[k] * (
                                rho_local + 3.0 * eu_s + 4.5 * eu_s * eu_s * scale
                                - 1.5 * psc_uu_s * scale
                            )
                        else:
                            feq_s = (
                                self.LBM.w9[k]
                                * rho_local
                                * (1.0 + 3.0 * eu_s + 4.5 * eu_s * eu_s * scale
                                   - 1.5 * psc_uu_s * scale)
                            )
                        om_s = self.LBM.psc.omega_s(f_ik, feq_s, tau)
                        f_q += psc_b * (om_s - (f_q - f_ik))
                        d_f += -psc_b * om_s * self.LBM.e9[k]
                        d_t[2] += -psc_b * om_s * (
                            psc_rx * self.LBM.e9[k][1] - psc_ry * self.LBM.e9[k][0]
                        )
                f_q += guo_term
                if ti.static(self.LBM._pres_on and self.LBM._pres_source_momentum):
                    # pressureEvolution: newborn gas carries the local velocity (the
                    # momentum half of the mass source); the weight book is the
                    # equilibrium's first-order term, so injected mass does not
                    # dilute the flow.
                    f_q += drho * ledger_source_weight(self.LBM.w9[k], eu, 1.0)
                else:
                    # Archived isotropic book: sum_q w e = 0 -> pure mass.
                    f_q += drho * self.LBM.w9[k]
                ip = i + self.LBM.e9[k]
                if ti.static(
                    self.LBM.bc[0] == BC_FLOW.periodic and self.LBM.bc[1] == BC_FLOW.periodic
                ):
                    if ip[0] < 0:
                        ip[0] += self.LBM.nx
                    if ip[0] >= self.LBM.nx:
                        ip[0] -= self.LBM.nx
                if ti.static(
                    self.LBM.bc[2] == BC_FLOW.periodic and self.LBM.bc[3] == BC_FLOW.periodic
                ):
                    if ip[1] < 0:
                        ip[1] += self.LBM.ny
                    if ip[1] >= self.LBM.ny:
                        ip[1] -= self.LBM.ny
                if ip[0] >= 0 and ip[0] < self.LBM.nx and ip[1] >= 0 and ip[1] < self.LBM.ny:
                    if self.LBM.wall_mask[ip] < 1 and self.LBM.solid[ip] < 1:

                        ti.static(f_out[k])[ip[0], ip[1]] = f_q
                    else:
                        ti.static(f_out[self.LBM.LR[k]])[i[0], i[1]] = f_q
            if ti.static(self.LBM._has_psc):
                if psc_bid >= 0:
                    for c in ti.static(range(3)):
                        ti.atomic_add(self.LBM.psc.force[psc_bid][c], d_f[c])
                        ti.atomic_add(self.LBM.psc.torque[psc_bid][c], d_t[c])

    @ti.func
    def _mrt_periodic_feq_reset(self, rho_i, u_local, scale, drho):
        f_collided = ti.Vector([0.0] * 9)
        uu = u_local.dot(u_local)
        for q in ti.static(range(9)):
            eu = self.LBM.e9[q].dot(u_local)
            if ti.static(self.LBM.eos == FLUID_STATE_EQUATION.INCOMPRESSIBLE):
                f_collided[q] = self.LBM.w9[q] * (
                    rho_i + 3.0 * eu + 4.5 * eu * eu * scale - 1.5 * uu * scale
                )
            else:
                f_collided[q] = (
                    self.LBM.w9[q]
                    * rho_i
                    * (1.0 + 3.0 * eu + 4.5 * eu * eu * scale - 1.5 * uu * scale)
                )
        if ti.static(self.LBM.eos != FLUID_STATE_EQUATION.INCOMPRESSIBLE):
            for q in ti.static(range(9)):
                f_collided[q] += drho * self.LBM.w9[q]
        return f_collided

    @ti.kernel
    def ab_step_fluid_mrt(self, f_in: ti.template(), f_out: ti.template()):
        if ti.static(GPU_BLOCK_DIM > 0):
            ti.loop_config(block_dim=GPU_BLOCK_DIM)
        elif ti.static(
            _AB_FLOW_AUTO_BLOCK_DIM > 0
            and not (self.LBM.temperature or self.LBM.chemistry)
        ):
            ti.loop_config(block_dim=_AB_FLOW_AUTO_BLOCK_DIM)
        for i in ti.grouped(self.LBM._sparse_iter):
            if i[0] >= self.LBM.nx or i[1] >= self.LBM.ny or i[2] >= self.LBM.nz:
                continue
            if self.LBM.wall_mask[i] >= 1 or self.LBM.solid[i] >= 1:
                self.LBM.drho[i] = 0.0
                continue
            F_body = self.force(i)
            tau = self.tau(i)
            eps = 1.0 - self.LBM.solid[i]
            drho = self.LBM.drho[i]
            self.LBM.drho[i] = 0.0
            f_i = ti.Vector([0.0] * 9)
            for k in ti.static(range(9)):
                f_i[k] = ti.static(f_in[k])[i[0], i[1]]
            rho_i = self.LBM.rho[i]
            # MRT-Guo: momentum moments are conserved (s1=s2=0), so the BGK
            # feq-shift channel (ωF/2) cannot inject momentum — the textbook MRT
            # source carries the FULL force (weight 1.0, unshifted). Full weight is
            # mandatory (R21/R86); the legacy trapezoid (measured slope/g 0.1837)
            # escape hatch was removed.
            u_local = self.LBM.v[i]
            scale = 1.0 / (
                eps + EPS
            )  # hoisted: shared between reset feq and Guo force (saves 1 div per cell)
            scale = ti.min(scale, INV_POROSITY_MAX)
            do_reset = False
            if ti.static(self.LBM.mrt_reset_interval > 0):
                do_reset = self.LBM.mrt_reset_counter[None] == 0
            # Pre-declared: Taichi hides vars first assigned inside a branch.
            f_collided = ti.Vector([0.0] * 9)
            # pressureEvolution: withhold the archived isotropic source inside
            # `mrt_collide_D2Q9` when the momentum book is armed, and add the
            # velocity-carrying weight after the Guo term below.
            drho_coll = drho
            if ti.static(self.LBM._pres_on and self.LBM._pres_source_momentum):
                drho_coll = 0.0
            if do_reset:
                f_collided = self._mrt_periodic_feq_reset(rho_i, u_local, scale, drho_coll)
            else:
                f_collided = self._ab_collide_mrt(
                    f_i, rho_i, u_local[0], u_local[1], tau, drho=drho_coll
                )
            # Full-weight source is mandatory (R21/R86); the legacy trapezoid
            # escape hatch was removed.
            force_weight_mrt = 1.0
            uF_mrt = u_local.dot(F_body)
            psc_b = 0.0
            psc_bid = -1
            psc_us = ti.Vector([0.0, 0.0, 0.0])
            psc_uu_s = 0.0
            psc_rx = 0.0
            psc_ry = 0.0
            d_f = ti.Vector([0.0, 0.0, 0.0])
            d_t = ti.Vector([0.0, 0.0, 0.0])
            if ti.static(self.LBM._has_psc):
                psc_b = self.LBM.psc.b[i[0], i[1]]
                if psc_b > 0.0:
                    psc_us = self.LBM.psc.u_s[i[0], i[1]]
                    psc_bid = self.LBM.psc.body_id[i[0], i[1]]
                    psc_uu_s = psc_us.dot(psc_us)
                    psc_rx = ti.cast(i[0], ti.f32) - self.LBM.psc.pos[psc_bid][0]
                    psc_ry = ti.cast(i[1], ti.f32) - self.LBM.psc.pos[psc_bid][1]
            for k in ti.static(range(9)):
                eu = self.LBM.e9[k].dot(u_local)
                eF = self.LBM.e9[k].dot(F_body)
                guo_term = 0.0
                if ti.static(self.LBM.eos == FLUID_STATE_EQUATION.INCOMPRESSIBLE):
                    guo_term = (
                        force_weight_mrt
                        * self.LBM.w9[k]
                        * (3.0 * eF + 9.0 * eu * eF * scale - 3.0 * uF_mrt * scale)
                    )
                else:
                    guo_term = (
                        force_weight_mrt
                        * rho_i
                        * self.LBM.w9[k]
                        * (3.0 * eF + 9.0 * eu * eF * scale - 3.0 * uF_mrt * scale)
                    )
                if ti.static(self.LBM._has_psc):
                    if psc_b > 0.0:
                        eu_s = self.LBM.e9[k].dot(psc_us)
                        feq_s = 0.0
                        if ti.static(self.LBM.eos == FLUID_STATE_EQUATION.INCOMPRESSIBLE):
                            feq_s = self.LBM.w9[k] * (
                                rho_i + 3.0 * eu_s + 4.5 * eu_s * eu_s * scale
                                - 1.5 * psc_uu_s * scale
                            )
                        else:
                            feq_s = (
                                self.LBM.w9[k]
                                * rho_i
                                * (1.0 + 3.0 * eu_s + 4.5 * eu_s * eu_s * scale
                                   - 1.5 * psc_uu_s * scale)
                            )
                        om_s = self.LBM.psc.omega_s(
                            f_i[k], feq_s, tau
                        )
                        f_collided[k] += psc_b * (om_s - (f_collided[k] - f_i[k]))
                        d_f += -psc_b * om_s * self.LBM.e9[k]
                        d_t[2] += -psc_b * om_s * (
                            psc_rx * self.LBM.e9[k][1] - psc_ry * self.LBM.e9[k][0]
                        )
                f_q = f_collided[k] + guo_term
                if ti.static(self.LBM._pres_on and self.LBM._pres_source_momentum):
                    # withheld from the MRT collision above — re-add carrying u
                    f_q += drho * ledger_source_weight(self.LBM.w9[k], eu, 1.0)
                ip = i + self.LBM.e9[k]
                if ti.static(
                    self.LBM.bc[0] == BC_FLOW.periodic and self.LBM.bc[1] == BC_FLOW.periodic
                ):
                    if ip[0] < 0:
                        ip[0] += self.LBM.nx
                    if ip[0] >= self.LBM.nx:
                        ip[0] -= self.LBM.nx
                if ti.static(
                    self.LBM.bc[2] == BC_FLOW.periodic and self.LBM.bc[3] == BC_FLOW.periodic
                ):
                    if ip[1] < 0:
                        ip[1] += self.LBM.ny
                    if ip[1] >= self.LBM.ny:
                        ip[1] -= self.LBM.ny
                if ip[0] >= 0 and ip[0] < self.LBM.nx and ip[1] >= 0 and ip[1] < self.LBM.ny:
                    if self.LBM.wall_mask[ip] < 1 and self.LBM.solid[ip] < 1:

                        ti.static(f_out[k])[ip[0], ip[1]] = f_q
                    else:
                        ti.static(f_out[self.LBM.LR[k]])[i[0], i[1]] = f_q
            if ti.static(self.LBM._has_psc):
                if psc_bid >= 0:
                    for c in ti.static(range(3)):
                        ti.atomic_add(self.LBM.psc.force[psc_bid][c], d_f[c])
                        ti.atomic_add(self.LBM.psc.torque[psc_bid][c], d_t[c])

    @ti.kernel
    def sync_f_mirrors(self):
        """导出前把 SOA 分布同步到稠密 AOS 镜像（仅 export_checkpoint 前调用）。
        运行期镜像 f/F 从不更新，不同步时 checkpoint 的 f_k/F_k 恒为零
        （「分布级 restart」名存实亡）。"""
        for i in ti.grouped(self.LBM._sparse_iter):
            if i[0] >= self.LBM.nx or i[1] >= self.LBM.ny or i[2] >= self.LBM.nz:
                continue
            for k in ti.static(range(9)):
                self.LBM.f[i[0], i[1], i[2]][k] = self.LBM.f_comp[k][i[0], i[1]]
                if ti.static(self.LBM.streaming_model == STREAMING_MODEL.AB):
                    self.LBM.F[i[0], i[1], i[2]][k] = self.LBM.F_comp[k][i[0], i[1]]

    def ab_macro_flow(self):
        """AB kernel 3 (Python wrapper): macros + the next input buffer."""
        f_in, f_out = self.ab_buffers()
        # The streamed buffer is the *target* of the step that just ran; the
        # next collision reads it, so the copy below lands in the other one.
        if not PINGPONG_ENABLED:
            # Default structure: one fused kernel (macro sum + copy back).
            self.ab_macro_flow_kernel(f_out, f_in)
            return
        # Experiment mode: the macro sum runs on identical code in both arms
        # (f_out, f_out), so their arithmetic is bitwise comparable; only the
        # copy is mode-specific. Without this split the copy's presence changes
        # LLVM's re-association of the rho/v sums and the two arms differ by
        # ~1 ulp -- an artefact of codegen, not of the ping-pong itself.
        self._ab_macro_sum_kernel(f_out)
        if not self._ab_pingpong_active():
            self._ab_copy_back_kernel(f_out, f_in)

    @ti.kernel
    def _ab_copy_back_kernel(self, src: ti.template(), dst: ti.template()):
        """Copy the streamed buffer back into the canonical one (copy mode)."""
        for i in ti.grouped(self.LBM._sparse_iter):
            if i[0] >= self.LBM.nx or i[1] >= self.LBM.ny or i[2] >= self.LBM.nz:
                continue
            for s in ti.static(range(9)):
                ti.static(dst[s])[i[0], i[1]] = ti.static(src[s])[i[0], i[1]]

    @ti.kernel
    def _ab_macro_sum_kernel(self, f_stream: ti.template()):
        """Macro recovery only (experiment mode).

        Byte-for-byte the arithmetic of ``ab_macro_flow_kernel`` minus the
        write-back, so the copy and ping-pong arms run *the same* kernel here
        and their rho/v are bitwise comparable (the copy, when needed, runs
        in ``_ab_copy_back_kernel``).
        """
        for i in ti.grouped(self.LBM._sparse_iter):
            if i[0] >= self.LBM.nx or i[1] >= self.LBM.ny or i[2] >= self.LBM.nz:
                continue
            if self.LBM.wall_mask[i] < 1 and self.LBM.solid[i] < 1:
                v = ti.Vector([0.0, 0.0, 0.0])
                rho = 0.0
                for s in ti.static(range(9)):
                    F_is = ti.static(f_stream[s])[i[0], i[1]]
                    v += self.LBM.e9[s] * F_is
                    rho += F_is
                if ti.static(self.LBM.eos != FLUID_STATE_EQUATION.INCOMPRESSIBLE):
                    v = v / ti.max(rho, EPS)
                self.LBM.v[i] = v
                self.LBM.rho[i] = rho

                # Porous drag lives SOLELY in the collision's Guo force
                # (darcy_force in force(i)): shift+trapezoid injects F_d = −β·v
                # exactly, so the steady closure is u = F/β with β = eps·ν·K (Darcy
                # ladder AB/NEE −0.04%). A macroscopic v-division here was a SECOND
                # drag application (−45% vs theory) and is gone. The collision force
                # is explicit: β·Δt ≳ 1 can oscillate, keep eps·ν·K moderate.

                # Reset other modules' sources but keep dS: macro_species needs the
                # same dS[N] for FIX and non-FIX species within one step.
                if ti.static(self.LBM.temperature):
                    self.LBM.TS.dS[i] = 0.0
                    self.LBM.TF.dS[i] = 0.0
                if ti.static(self.LBM.chemistry):
                    if ti.static(self.LBM.poro):
                        self.LBM.rhos[i] = 0.0


    @ti.kernel
    def ab_macro_flow_kernel(self, f_stream: ti.template(), f_next: ti.template()):
        """AB kernel 3: rho/v recovery + dS reset + write-back into f_next.

        Reads ``f_stream`` (the buffer the collision just streamed into):
        Σf = ρ, Σe·f = ρu → ``rho[i]``, ``v[i]``; also copies the populations
        into ``f_next`` so the next collision finds them there. 温度/化学的 dS
        源在此清零。稀疏模式：遍历 _sparse_iter。
        """
        if ti.static(GPU_BLOCK_DIM > 0):
            ti.loop_config(block_dim=GPU_BLOCK_DIM)
        for i in ti.grouped(self.LBM._sparse_iter):
            if i[0] >= self.LBM.nx or i[1] >= self.LBM.ny or i[2] >= self.LBM.nz:
                continue
            if self.LBM.wall_mask[i] < 1 and self.LBM.solid[i] < 1:
                v = ti.Vector([0.0, 0.0, 0.0])
                rho = 0.0
                for s in ti.static(range(9)):
                    F_is = ti.static(f_stream[s])[i[0], i[1]]
                    ti.static(f_next[s])[i[0], i[1]] = F_is
                    v += self.LBM.e9[s] * F_is
                    rho += F_is
                if ti.static(self.LBM.eos != FLUID_STATE_EQUATION.INCOMPRESSIBLE):
                    v = v / ti.max(rho, EPS)
                self.LBM.v[i] = v
                self.LBM.rho[i] = rho

                # Porous drag lives SOLELY in the collision's Guo force
                # (darcy_force in force(i)): shift+trapezoid injects F_d = −β·v
                # exactly, so the steady closure is u = F/β with β = eps·ν·K (Darcy
                # ladder AB/NEE −0.04%). A macroscopic v-division here was a SECOND
                # drag application (−45% vs theory) and is gone. The collision force
                # is explicit: β·Δt ≳ 1 can oscillate, keep eps·ν·K moderate.

                # Reset other modules' sources but keep dS: macro_species needs the
                # same dS[N] for FIX and non-FIX species within one step.
                if ti.static(self.LBM.temperature):
                    self.LBM.TS.dS[i] = 0.0
                    self.LBM.TF.dS[i] = 0.0
                if ti.static(self.LBM.chemistry):
                    if ti.static(self.LBM.poro):
                        self.LBM.rhos[i] = 0.0

    @ti.func
    def _sync_macro_cell(self, i, f_cur: ti.template()):
        """Recompute rho/v at ONE cell from f_comp.

        Same arithmetic and same s=0..8 accumulation order as the pre-2026-12-05
        full-domain sweep (rho = Σ f, v = Σ e f, optional v/rho for non-
        incompressible EOS), so a face cell gets the same value the old sweep
        gave it.
        """
        if self.LBM.wall_mask[i] < 1 and self.LBM.solid[i] < 1:
            rho = 0.0
            v = ti.Vector([0.0, 0.0, 0.0])
            for s in ti.static(range(9)):
                f_s = ti.static(f_cur[s])[i[0], i[1]]
                rho += f_s
                v += self.LBM.e9[s] * f_s
            if ti.static(self.LBM.eos != FLUID_STATE_EQUATION.INCOMPRESSIBLE):
                v /= ti.max(rho, EPS)
            self.LBM.v[i] = v
            self.LBM.rho[i] = rho

    @ti.func
    def _sync_macro_faces(self, f_cur: ti.template()):
        """Refresh rho/v on the boundary planes (inlined form of the sync kernel).

        Same loops and same arithmetic as ``sync_macro_from_f``; it exists as a
        ti.func so a BC kernel can refresh the macros inside its own launch
        instead of paying a second one.
        """
        # The inlet density reset (x=0, all j, rho = 1.0) used to be a separate
        # one-row kernel launched right after this pass; it stamps the same plane,
        # so it rides here and saves one launch per step. OLD ORDER: refresh rho/v
        # from f_comp first, then rho = 1.0 -- kept per cell below.
        for j in ti.ndrange(self.LBM.ny):
            if ti.static(self.LBM.bc[0] != BC_FLOW.periodic):
                self._sync_macro_cell(ti.Vector([0, j, 0]), f_cur)
                if ti.static(self.LBM.streaming_model == STREAMING_MODEL.AB):
                    if ti.static(self.LBM.bc[0] == BC_FLOW.inlet):
                        if ti.static(self.LBM.bc[2] == BC_FLOW.periodic):
                            self.LBM.rho[0, j, 0] = 1.0
                        if ti.static(self.LBM.bc[3] == BC_FLOW.periodic):
                            self.LBM.rho[0, j, 0] = 1.0
            if ti.static(self.LBM.bc[1] != BC_FLOW.periodic):
                self._sync_macro_cell(ti.Vector([self.LBM.nx - 1, j, 0]), f_cur)
        for i in ti.ndrange(self.LBM.nx):
            if ti.static(self.LBM.bc[2] != BC_FLOW.periodic):
                self._sync_macro_cell(ti.Vector([i, 0, 0]), f_cur)
            if ti.static(self.LBM.bc[3] != BC_FLOW.periodic):
                self._sync_macro_cell(ti.Vector([i, self.LBM.ny - 1, 0]), f_cur)

    # AA/ET streaming kernels — flow portion. _flow_point_{bgk,mrt} are thin
    # orchestrators over the shared _fp_* sections (read → macro override → collide
    # → write), so every AA/ET read/write variant is single-sourced. Bitwise
    # equivalence with the pre-merge kernels: tests/flow/test_r4_kernel_merge_bitwise.py.

    @ti.kernel
    def sync_macro_from_f(self, f_cur: ti.template()):
        """Recompute rho/v from f_comp (post-BC) — **boundary planes only**.

        ab_macro_flow recovers rho/v from F_comp (pre-BC, _pbc-wrapped); the flow
        BC kernel then rewrites f_comp at the face cells without updating rho/v,
        so the next collision would read stale macros there — a one-step
        inconsistency MRT amplifies (BGK self-damps).

        Every BC model that reaches this sync (NEE / REGULARIZED / BOUZIDI, AB and
        AA) reconstructs populations ONLY at the four face planes plus the corner
        cells that lie on them: boundary_condition_nee / _regularized /
        _bouzidi write i=0, i=nx-1 (all j) and j=0, j=ny-1 (all i) and nothing
        else (periodic faces are skipped by the BC kernel, so they stay skipped
        here). The old implementation swept `_sparse_iter`, i.e. all 524288
        cells at 1024x512, to refresh O(nx+ny) of them — 20 % of a 2D AB step on
        the RTX 4060.

        NOT bitwise vs the old sweep: the old sweep also overwrote every interior
        macro with its own recomputation, and `ab_macro_flow` and this kernel
        differ by ≤1 ulp on a handful of cells (different register/FMA pressure),
        so dropping the interior writes changes ~1 ulp on those cells — measured
        by `scripts/experiments/sync_macro_boundary_bitwise_ab.py` (100 steps on
        the slot-jet case: max|Δrho| 4.8e-7, max|Δv| 3.7e-8). Face coverage is
        guarded by tests/flow/test_sync_macro_boundary_only.py.
        """
        self._sync_macro_faces(f_cur)

    @ti.func
    def _fp_wall_flag(self, x, y):
        """Face-wall flag for an out-of-domain point (x, y).
        """
        lbm = self.LBM
        is_wall = 0
        if x < 0:
            is_wall = lbm._wall_flag[0]
        elif x >= lbm.nx:
            is_wall = lbm._wall_flag[1]
        elif y < 0:
            is_wall = lbm._wall_flag[2]
        else:
            is_wall = lbm._wall_flag[3]
        return is_wall

    @ti.func
    def _fp_aa_clamp_read(self, q: ti.template(), ip_x, ip_y):
        """AA non-wall out-of-domain read: periodic wrap or interior clamp.
        """
        lbm = self.LBM
        _nx, _ny = lbm.nx, lbm.ny
        if ip_x < 0:
            if ti.static(lbm.bc[0] == BC_FLOW.periodic):
                ip_x += _nx
            else:
                # The boundary cell's own slot q holds the face BC value
                # written on the previous (odd) substep; clamping to the
                # interior cell would skip it and alternate the inlet value
                # between substeps (x checkerboard).
                ip_x = 0
        elif ip_x >= _nx:
            if ti.static(lbm.bc[1] == BC_FLOW.periodic):
                ip_x -= _nx
            else:
                ip_x = _nx - 1
        if ip_y < 0:
            if ti.static(lbm.bc[2] == BC_FLOW.periodic):
                ip_y += _ny
            else:
                ip_y = 0
        elif ip_y >= _ny:
            if ti.static(lbm.bc[3] == BC_FLOW.periodic):
                ip_y -= _ny
            else:
                ip_y = _ny - 1
        return ti.static(lbm.f_comp[q])[ip_x, ip_y]

    @ti.func
    def _fp_read_aa(self, idx, even_step):
        """AA distribution read with runtime BC dispatch (pull pattern).
        Even step: pull f_comp[q] from the upstream neighbour, wall faces bounce
        back from the reversed slot at idx, other out-of-domain reads wrap or clamp
        (_fp_aa_clamp_read). Odd step: own reversed slot (in-place AA parity).
        """
        lbm = self.LBM
        _nx, _ny = lbm.nx, lbm.ny
        f_local = ti.Vector([0.0] * 9)
        for q in ti.static(range(9)):
            fi = 0.0
            if even_step:
                ip_x = idx[0] - lbm.e9[q][0]
                ip_y = idx[1] - lbm.e9[q][1]
                if 0 <= ip_x < _nx and 0 <= ip_y < _ny:
                    fi = ti.static(lbm.f_comp[q])[ip_x, ip_y]
                elif self._fp_wall_flag(ip_x, ip_y):
                    fi = ti.static(lbm.f_comp[lbm.LR[q]])[idx[0], idx[1]]
                else:
                    fi = self._fp_aa_clamp_read(q, ip_x, ip_y)
            else:
                fi = ti.static(lbm.f_comp[lbm.LR[q]])[idx[0], idx[1]]
            f_local[q] = fi
        return f_local

    @ti.func
    def _fp_et_clamp_read(self, jx, jy, p: ti.template(), q: ti.template(), et_even):
        """ET non-wall out-of-domain q-DDF read.
        Wrap periodic faces; otherwise clamp to the first interior layer and read
        the start-of-half strip snapshot (_et_strip_*). The live slot would race
        with interior cells streaming into that column inside this same in-place
        kernel, corrupting the boundary collision output and accumulating mass.
        """
        lbm = self.LBM
        _nx, _ny = lbm.nx, lbm.ny
        read_strip = -1
        val = 0.0
        if jx < 0:
            if ti.static(lbm.bc[0] == BC_FLOW.periodic):
                jx += _nx
            else:
                jx = 1
                read_strip = 0
        elif jx >= _nx:
            if ti.static(lbm.bc[1] == BC_FLOW.periodic):
                jx -= _nx
            else:
                jx = _nx - 2
                read_strip = 1
        if jy < 0:
            if ti.static(lbm.bc[2] == BC_FLOW.periodic):
                jy += _ny
            else:
                jy = 1
                if read_strip < 0:
                    read_strip = 2
        elif jy >= _ny:
            if ti.static(lbm.bc[3] == BC_FLOW.periodic):
                jy -= _ny
            else:
                jy = _ny - 2
                if read_strip < 0:
                    read_strip = 3
        comp = p if et_even else q
        if read_strip == 0:
            val = lbm._et_strip_x0[comp, jy]
        elif read_strip == 1:
            val = lbm._et_strip_x1[comp, jy]
        elif read_strip == 2:
            val = lbm._et_strip_y0[comp, jx]
        elif read_strip == 3:
            val = lbm._et_strip_y1[comp, jx]
        else:
            if et_even:
                val = ti.static(lbm.f_comp[p])[jx, jy]
            else:
                val = ti.static(lbm.f_comp[q])[jx, jy]
        return val

    @ti.func
    def _fp_read_et(self, idx, et_even):
        """Esoteric Pull distribution read with runtime BC dispatch.
        q-DDF: neighbour j = idx + e_p (even: slot p at j, odd: slot q at j); wall
        faces use implicit bounce-back (the incoming q-DDF equals the reflected
        outgoing p-DDF at idx). p-DDF: own slot (even q, odd p), but arriving from a
        WALL face it reflects the incoming q-DDF instead — otherwise the bottom-wall
        p-DDFs read the previous phase's COLLIDED q-DDF → delayed bounce-back → ~1%
        profile error.
        """
        lbm = self.LBM
        _nx, _ny = lbm.nx, lbm.ny
        f_local = ti.Vector([0.0] * 9)
        f_local[0] = ti.static(lbm.f_comp[0])[idx[0], idx[1]]
        for p, q in ti.static([(1, 3), (2, 4), (5, 7), (6, 8)]):
            jx = idx[0] + lbm.e9[p][0]
            jy = idx[1] + lbm.e9[p][1]
            if 0 <= jx < _nx and 0 <= jy < _ny:
                if et_even:
                    f_local[q] = ti.static(lbm.f_comp[p])[jx, jy]
                else:
                    f_local[q] = ti.static(lbm.f_comp[q])[jx, jy]
            elif self._fp_wall_flag(jx, jy):
                if et_even:
                    f_local[q] = ti.static(lbm.f_comp[q])[idx[0], idx[1]]
                else:
                    f_local[q] = ti.static(lbm.f_comp[p])[idx[0], idx[1]]
            else:
                f_local[q] = self._fp_et_clamp_read(jx, jy, p, q, et_even)
            sx = idx[0] - lbm.e9[p][0]
            sy = idx[1] - lbm.e9[p][1]
            if 0 <= sx < _nx and 0 <= sy < _ny:
                if et_even:
                    f_local[p] = ti.static(lbm.f_comp[q])[idx[0], idx[1]]
                else:
                    f_local[p] = ti.static(lbm.f_comp[p])[idx[0], idx[1]]
            elif self._fp_wall_flag(sx, sy):
                f_local[p] = f_local[q]  # bounce-back: reflect incoming q-DDF
            else:
                if et_even:
                    f_local[p] = ti.static(lbm.f_comp[q])[idx[0], idx[1]]
                else:
                    f_local[p] = ti.static(lbm.f_comp[p])[idx[0], idx[1]]
        return f_local

    @ti.func
    def _fp_read(self, idx, even_step):
        f_local = ti.Vector([0.0] * 9)
        if ti.static(self.LBM.streaming_model == STREAMING_MODEL.ET):
            f_local = self._fp_read_et(idx, not even_step)
        else:
            f_local = self._fp_read_aa(idx, even_step)
        return f_local

    @ti.func
    def _fp_macro_override(self, idx, f_local):
        """Macro recovery + boundary velocity/density override; stores rho/v.
        AA single-buffer note: the wall/inlet v_BC override is SKIPPED for AA. AB
        injects boundary velocity solely through the post-kernel NEBB reconstruction
        and always collides on the recovered macro v; AA applied v_BC in the
        collision feq AND again in NEBB — double injection that accumulated mass
        (moving-lid Couette: mean_rho +10%/20k steps). ET keeps the override.
        """
        lbm = self.LBM
        rho = 0.0
        v = ti.Vector([0.0, 0.0, 0.0])
        for q in ti.static(range(9)):
            fi = f_local[q]
            rho += fi
            v += lbm.e9[q] * fi
        if ti.static(lbm.eos != FLUID_STATE_EQUATION.INCOMPRESSIBLE):
            v /= ti.max(rho, EPS)
        if ti.static(lbm.streaming_model != STREAMING_MODEL.AA):
            if ti.static(lbm.bc[0] == BC_FLOW.wall):
                if idx[0] == 0:
                    v = lbm.v_BC[0]
            if ti.static(lbm.bc[1] == BC_FLOW.wall):
                if idx[0] == lbm.nx - 1:
                    v = lbm.v_BC[1]
            if ti.static(lbm.bc[2] == BC_FLOW.wall):
                if idx[1] == 0:
                    v = lbm.v_BC[2]
            if ti.static(lbm.bc[3] == BC_FLOW.wall):
                if idx[1] == lbm.ny - 1:
                    v = lbm.v_BC[3]
            if ti.static(lbm.bc[0] == BC_FLOW.inlet):
                if idx[0] == 0:
                    v = lbm.v_BC[0]
            if ti.static(lbm.bc[1] == BC_FLOW.inlet):
                if idx[0] == lbm.nx - 1:
                    v = lbm.v_BC[1]
            if ti.static(lbm.bc[2] == BC_FLOW.inlet):
                if idx[1] == 0:
                    v = lbm.v_BC[2]
            if ti.static(lbm.bc[3] == BC_FLOW.inlet):
                if idx[1] == lbm.ny - 1:
                    v = lbm.v_BC[3]
        if ti.static(lbm.bc[0] == BC_FLOW.outlet):
            if idx[0] == 0:
                v = lbm.v[idx]
                rho = lbm.rho[idx]
        if ti.static(lbm.bc[1] == BC_FLOW.outlet):
            if idx[0] == lbm.nx - 1:
                v = lbm.v[idx]
                rho = lbm.rho[idx]
        if ti.static(lbm.bc[2] == BC_FLOW.outlet):
            if idx[1] == 0:
                v = lbm.v[idx]
                rho = lbm.rho[idx]
        if ti.static(lbm.bc[3] == BC_FLOW.outlet):
            if idx[1] == lbm.ny - 1:
                v = lbm.v[idx]
                rho = lbm.rho[idx]
        self.LBM.v[idx] = v
        self.LBM.rho[idx] = rho
        return rho, v

    @ti.func
    def _fp_collide_bgk(self, idx, f_local, rho, v, solid_local, chem_active):
        """BGK collision with Guo force + drho source (physical DDF order).
        """
        F_body = self.force(idx)
        v = v + F_body * 0.5  # 教科书 Guo 偏移速度
        drho = 0.0
        if ti.static(self.LBM.chemistry):
            if chem_active:
                drho = self.LBM.drho[idx]
                self.LBM.drho[idx] = 0.0
        else:
            drho = self.LBM.drho[idx]
            self.LBM.drho[idx] = 0.0
        tau = self.tau(idx)
        eps = 1.0 - solid_local
        omega = 1.0 / tau
        omega = ti.min(omega, OMEGA_BGK_MAX)  # cap for BGK stability (consistent with D2Q5 scalar)
        uu = v.dot(v)
        scale = 1.0 / (eps + EPS)
        scale = ti.min(scale, INV_POROSITY_MAX)
        uF = F_body.dot(v)
        force_weight = 1.0 - 0.5 * omega
        psc_b = 0.0
        psc_bid = -1
        psc_us = ti.Vector([0.0, 0.0, 0.0])
        psc_uu_s = 0.0
        psc_rx = 0.0
        psc_ry = 0.0
        d_f = ti.Vector([0.0, 0.0, 0.0])
        d_t = ti.Vector([0.0, 0.0, 0.0])
        if ti.static(self.LBM._has_psc):
            psc_b = self.LBM.psc.b[idx[0], idx[1]]
            if psc_b > 0.0:
                psc_us = self.LBM.psc.u_s[idx[0], idx[1]]
                psc_bid = self.LBM.psc.body_id[idx[0], idx[1]]
                psc_uu_s = psc_us.dot(psc_us)
                psc_rx = ti.cast(idx[0], ti.f32) - self.LBM.psc.pos[psc_bid][0]
                psc_ry = ti.cast(idx[1], ti.f32) - self.LBM.psc.pos[psc_bid][1]
        f_collided = ti.Vector([0.0] * 9)
        for q in ti.static(range(9)):
            eu = self.LBM.e9[q].dot(v)
            eF = self.LBM.e9[q].dot(F_body)
            feq = 0.0
            guo_term = 0.0
            if ti.static(self.LBM.eos == FLUID_STATE_EQUATION.INCOMPRESSIBLE):
                feq = self.LBM.w9[q] * (rho + 3.0 * eu + 4.5 * eu * eu * scale - 1.5 * uu * scale)
                guo_term = (
                    force_weight
                    * self.LBM.w9[q]
                    * (3.0 * eF + 9.0 * eu * eF * scale - 3.0 * uF * scale)
                )
            else:
                feq = (
                    self.LBM.w9[q]
                    * rho
                    * (1.0 + 3.0 * eu + 4.5 * eu * eu * scale - 1.5 * uu * scale)
                )
                guo_term = (
                    force_weight
                    * rho
                    * self.LBM.w9[q]
                    * (3.0 * eF + 9.0 * eu * eF * scale - 3.0 * uF * scale)
                )
            f_collided[q] = f_local[q] - omega * (f_local[q] - feq)
            if ti.static(self.LBM._has_psc):
                if psc_b > 0.0:
                    eu_s = self.LBM.e9[q].dot(psc_us)
                    feq_s = 0.0
                    if ti.static(self.LBM.eos == FLUID_STATE_EQUATION.INCOMPRESSIBLE):
                        feq_s = self.LBM.w9[q] * (
                            rho + 3.0 * eu_s + 4.5 * eu_s * eu_s * scale
                            - 1.5 * psc_uu_s * scale
                        )
                    else:
                        feq_s = (
                            self.LBM.w9[q]
                            * rho
                            * (1.0 + 3.0 * eu_s + 4.5 * eu_s * eu_s * scale
                               - 1.5 * psc_uu_s * scale)
                        )
                    om_s = self.LBM.psc.omega_s(f_local[q], feq_s, tau)
                    f_collided[q] += psc_b * (
                        om_s - (f_collided[q] - f_local[q])
                    )
                    d_f += -psc_b * om_s * self.LBM.e9[q]
                    d_t[2] += -psc_b * om_s * (
                        psc_rx * self.LBM.e9[q][1] - psc_ry * self.LBM.e9[q][0]
                    )
            f_collided[q] += guo_term
            if ti.static(self.LBM._pres_on and self.LBM._pres_source_momentum):
                # pressureEvolution: velocity-carrying source (see ledger_source_weight)
                f_collided[q] += drho * ledger_source_weight(self.LBM.w9[q], eu, 1.0)
            else:
                # Archived isotropic book: sum_q w e = 0 -> pure mass.
                f_collided[q] += drho * self.LBM.w9[q]
        if ti.static(self.LBM._has_psc):
            if psc_bid >= 0:
                for c in ti.static(range(3)):
                    ti.atomic_add(self.LBM.psc.force[psc_bid][c], d_f[c])
                    ti.atomic_add(self.LBM.psc.torque[psc_bid][c], d_t[c])
        return f_collided

    @ti.func
    def _fp_collide_mrt(self, idx, f_local, rho, v, solid_local, chem_active, do_reset):
        """MRT collision (with periodic feq reset) + Guo force + drho source.
        """
        F_body = self.force(idx)
        # MRT-Guo: no velocity shift (momentum moments are conserved, so the BGK
        # ωF/2 shift channel cannot inject momentum); the source weight below
        # carries the full force (weight 1.0, mandatory per R21/R86). Pending
        # chemistry mass is retained during delay/subcycle skips (mirrors AB).
        drho = 0.0
        if ti.static(self.LBM.chemistry):
            if chem_active:
                drho = self.LBM.drho[idx]
                self.LBM.drho[idx] = 0.0
        else:
            drho = self.LBM.drho[idx]
            self.LBM.drho[idx] = 0.0
        tau = self.tau(idx)
        eps = 1.0 - solid_local
        scale = 1.0 / (
            eps + EPS
        )  # hoisted: used in reset feq + Guo force, saves 1 division per cell
        scale = ti.min(scale, INV_POROSITY_MAX)
        f_collided = ti.Vector([0.0] * 9)
        # pressureEvolution: withhold the archived isotropic source from the MRT
        # collision and re-add the velocity-carrying book after the Guo term.
        drho_coll = drho
        if ti.static(self.LBM._pres_on and self.LBM._pres_source_momentum):
            drho_coll = 0.0
        if do_reset:
            uu = v.dot(v)  # hoisted: saves 8 redundant dot products vs in-loop computation
            for q in ti.static(range(9)):
                eu = self.LBM.e9[q].dot(v)
                if ti.static(self.LBM.eos == FLUID_STATE_EQUATION.INCOMPRESSIBLE):
                    f_collided[q] = self.LBM.w9[q] * (
                        rho + 3.0 * eu + 4.5 * eu * eu * scale - 1.5 * uu * scale
                    )
                else:
                    f_collided[q] = (
                        self.LBM.w9[q]
                        * rho
                        * (1.0 + 3.0 * eu + 4.5 * eu * eu * scale - 1.5 * uu * scale)
                    )
            if ti.static(self.LBM.eos != FLUID_STATE_EQUATION.INCOMPRESSIBLE):
                for q in ti.static(range(9)):
                    f_collided[q] += drho_coll * self.LBM.w9[q]
        else:
            f_collided = self._ab_collide_mrt(f_local, rho, v[0], v[1], tau, eps, drho=drho_coll)
        # Guo force on top of MRT output (scale already hoisted). MRT-Guo:
        # momentum moments are conserved, so the BGK ωF/2 shift channel cannot
        # inject momentum and the source must carry the FULL force (weight 1.0,
        # mandatory per R21/R86); the legacy trapezoid escape hatch was removed.
        force_weight_mrt = 1.0
        uF_mrt = F_body.dot(v)
        psc_b = 0.0
        psc_bid = -1
        psc_us = ti.Vector([0.0, 0.0, 0.0])
        psc_uu_s = 0.0
        psc_rx = 0.0
        psc_ry = 0.0
        d_f = ti.Vector([0.0, 0.0, 0.0])
        d_t = ti.Vector([0.0, 0.0, 0.0])
        if ti.static(self.LBM._has_psc):
            psc_b = self.LBM.psc.b[idx[0], idx[1]]
            if psc_b > 0.0:
                psc_us = self.LBM.psc.u_s[idx[0], idx[1]]
                psc_bid = self.LBM.psc.body_id[idx[0], idx[1]]
                psc_uu_s = psc_us.dot(psc_us)
                psc_rx = ti.cast(idx[0], ti.f32) - self.LBM.psc.pos[psc_bid][0]
                psc_ry = ti.cast(idx[1], ti.f32) - self.LBM.psc.pos[psc_bid][1]
        for q in ti.static(range(9)):
            eu = self.LBM.e9[q].dot(v)
            eF = self.LBM.e9[q].dot(F_body)
            guo_term = 0.0
            if ti.static(self.LBM.eos == FLUID_STATE_EQUATION.INCOMPRESSIBLE):
                guo_term = (
                    force_weight_mrt
                    * self.LBM.w9[q]
                    * (3.0 * eF + 9.0 * eu * eF * scale - 3.0 * uF_mrt * scale)
                )
            else:
                guo_term = (
                    force_weight_mrt
                    * rho
                    * self.LBM.w9[q]
                    * (3.0 * eF + 9.0 * eu * eF * scale - 3.0 * uF_mrt * scale)
                )
            if ti.static(self.LBM._has_psc):
                if psc_b > 0.0:
                    eu_s = self.LBM.e9[q].dot(psc_us)
                    feq_s = 0.0
                    if ti.static(self.LBM.eos == FLUID_STATE_EQUATION.INCOMPRESSIBLE):
                        feq_s = self.LBM.w9[q] * (
                            rho + 3.0 * eu_s + 4.5 * eu_s * eu_s * scale
                            - 1.5 * psc_uu_s * scale
                        )
                    else:
                        feq_s = (
                            self.LBM.w9[q]
                            * rho
                            * (1.0 + 3.0 * eu_s + 4.5 * eu_s * eu_s * scale
                               - 1.5 * psc_uu_s * scale)
                        )
                    om_s = self.LBM.psc.omega_s(
                        f_local[q], feq_s, tau
                    )
                    f_collided[q] += psc_b * (om_s - (f_collided[q] - f_local[q]))
                    d_f += -psc_b * om_s * self.LBM.e9[q]
                    d_t[2] += -psc_b * om_s * (
                        psc_rx * self.LBM.e9[q][1] - psc_ry * self.LBM.e9[q][0]
                    )
            f_collided[q] += guo_term
            if ti.static(self.LBM._pres_on and self.LBM._pres_source_momentum):
                # withheld from the MRT collision above — re-add carrying u
                f_collided[q] += drho * ledger_source_weight(self.LBM.w9[q], eu, 1.0)
        if ti.static(self.LBM._has_psc):
            if psc_bid >= 0:
                for c in ti.static(range(3)):
                    ti.atomic_add(self.LBM.psc.force[psc_bid][c], d_f[c])
                    ti.atomic_add(self.LBM.psc.torque[psc_bid][c], d_t[c])
        return f_collided

    @ti.func
    def _fp_write_et(self, idx, f_collided, et_even):
        """Esoteric Pull write: p-DDF pushed to j (wrap at periodic faces, DROP
        out-of-domain writes so outflow leaves the domain); q-DDF stored in place.
        """
        lbm = self.LBM
        _nx, _ny = lbm.nx, lbm.ny
        ti.static(lbm.f_comp[0])[idx[0], idx[1]] = f_collided[0]
        for p, q in ti.static([(1, 3), (2, 4), (5, 7), (6, 8)]):
            jx = idx[0] + lbm.e9[p][0]
            jy = idx[1] + lbm.e9[p][1]
            if 0 <= jx < _nx and 0 <= jy < _ny:
                if et_even:
                    ti.static(lbm.f_comp[p])[jx, jy] = f_collided[p]
                else:
                    ti.static(lbm.f_comp[q])[jx, jy] = f_collided[p]
            else:
                write_ok = 1
                if jx < 0:
                    if ti.static(lbm.bc[0] == BC_FLOW.periodic):
                        jx += _nx
                    else:
                        write_ok = 0
                elif jx >= _nx:
                    if ti.static(lbm.bc[1] == BC_FLOW.periodic):
                        jx -= _nx
                    else:
                        write_ok = 0
                if jy < 0:
                    if ti.static(lbm.bc[2] == BC_FLOW.periodic):
                        jy += _ny
                    else:
                        write_ok = 0
                elif jy >= _ny:
                    if ti.static(lbm.bc[3] == BC_FLOW.periodic):
                        jy -= _ny
                    else:
                        write_ok = 0
                if write_ok:
                    if et_even:
                        ti.static(lbm.f_comp[p])[jx, jy] = f_collided[p]
                    else:
                        ti.static(lbm.f_comp[q])[jx, jy] = f_collided[p]
            if et_even:
                ti.static(lbm.f_comp[q])[idx[0], idx[1]] = f_collided[q]
            else:
                ti.static(lbm.f_comp[p])[idx[0], idx[1]] = f_collided[q]

    @ti.func
    def _fp_write_aa(self, idx, f_collided, even_step):
        """AA write with boundary-aware write dropping.
        _pbc (periodic wrap) contaminates outlet→inlet on even steps for
        non-periodic BCs: direction-1 written from i=nx-1 into i=0 was read as
        inflow next odd step → x checkerboard → NaN. So: wrap at periodic faces,
        DROP out-of-domain writes otherwise; wall cells are reconstructed by the
        BC kernel after streaming. Mirrors the LBM3D AA kernel.
        """
        lbm = self.LBM
        _nx, _ny = lbm.nx, lbm.ny
        for q in ti.static(range(9)):
            fq = f_collided[q]
            if even_step:
                ip_x = idx[0] + lbm.e9[q][0]
                ip_y = idx[1] + lbm.e9[q][1]
                if 0 <= ip_x < _nx and 0 <= ip_y < _ny:
                    ti.static(lbm.f_comp[lbm.LR[q]])[ip_x, ip_y] = fq
                else:
                    write_ok = 1
                    if ip_x < 0:
                        if ti.static(lbm.bc[0] == BC_FLOW.periodic):
                            ip_x += _nx
                        else:
                            write_ok = 0
                    elif ip_x >= _nx:
                        if ti.static(lbm.bc[1] == BC_FLOW.periodic):
                            ip_x -= _nx
                        else:
                            write_ok = 0
                    if ip_y < 0:
                        if ti.static(lbm.bc[2] == BC_FLOW.periodic):
                            ip_y += _ny
                        else:
                            write_ok = 0
                    elif ip_y >= _ny:
                        if ti.static(lbm.bc[3] == BC_FLOW.periodic):
                            ip_y -= _ny
                        else:
                            write_ok = 0
                    if write_ok:
                        ti.static(lbm.f_comp[lbm.LR[q]])[ip_x, ip_y] = fq
            else:
                ti.static(lbm.f_comp[q])[idx[0], idx[1]] = fq

    @ti.func
    def _fp_write(self, idx, f_collided, even_step):
        if ti.static(self.LBM.streaming_model == STREAMING_MODEL.ET):
            self._fp_write_et(idx, f_collided, not even_step)
        else:
            self._fp_write_aa(idx, f_collided, even_step)

    @ti.func
    def _feq_q(self, lbm, q: ti.template(), rho_local, u_local):
        eu = lbm.e9[q].dot(u_local)
        uu = u_local.dot(u_local)
        if ti.static(lbm.eos == FLUID_STATE_EQUATION.INCOMPRESSIBLE):
            return lbm.w9[q] * rho_local + lbm.w9[q] * (
                3.0 * eu + 4.5 * eu * eu - 1.5 * uu
            )
        else:
            return lbm.w9[q] * rho_local * (
                1.0 + 3.0 * eu + 4.5 * eu * eu - 1.5 * uu
            )

    @ti.func
    def _fp_nee_wall_collide(self, idx, f_collided, rho, v):
        """NEE-ize the collided output of an AA even-substep wall cell.
        """
        lbm = self.LBM
        face = -1
        if ti.static(lbm.bc[0] == BC_FLOW.wall):
            if idx[0] == 0:
                face = 0
        if face < 0 and ti.static(lbm.bc[1] == BC_FLOW.wall):
            if idx[0] == lbm.nx - 1:
                face = 1
        if face < 0 and ti.static(lbm.bc[2] == BC_FLOW.wall):
            if idx[1] == 0:
                face = 2
        if face < 0 and ti.static(lbm.bc[3] == BC_FLOW.wall):
            if idx[1] == lbm.ny - 1:
                face = 3
        if face >= 0:
            u_bc = lbm.v_BC[face]
            out = ti.Vector([0.0] * 9)
            for q in ti.static(range(9)):
                feq_b = self._feq_q(lbm, q, rho, v)
                feq_bc = self._feq_q(lbm, q, rho, u_bc)
                out[q] = feq_bc + (f_collided[q] - feq_b)
            f_collided = out
        return f_collided

    @ti.func
    def _fp_nee_wall_oob(self, idx, f_collided, even_step):
        """Even substep: write NEE-ized out-of-domain wall directions.
        _fp_write_aa drops out-of-domain writes, so the inline NEE must write them
        here (f_collided is already NEE-ized) for the next odd substep to read a
        proper boundary input. No write race: any writer of B's LR[q] slot would sit
        at B − c_q, outside the domain.
        """
        lbm = self.LBM
        _nx, _ny = lbm.nx, lbm.ny
        x, y = idx[0], idx[1]
        face = -1
        if ti.static(lbm.bc[0] == BC_FLOW.wall):
            if x == 0:
                face = 0
        if face < 0 and ti.static(lbm.bc[1] == BC_FLOW.wall):
            if x == _nx - 1:
                face = 1
        if face < 0 and ti.static(lbm.bc[2] == BC_FLOW.wall):
            if y == 0:
                face = 2
        if face < 0 and ti.static(lbm.bc[3] == BC_FLOW.wall):
            if y == _ny - 1:
                face = 3
        if face >= 0:
            for q in ti.static(range(9)):
                ip_x = x + lbm.e9[q][0]
                ip_y = y + lbm.e9[q][1]
                if not (0 <= ip_x < _nx and 0 <= ip_y < _ny):
                    # periodic faces wrap inside _fp_write_aa (not OOB); only
                    # non-periodic OOB directions land here
                    if not (
                        (ip_x < 0 and ti.static(lbm.bc[0] == BC_FLOW.periodic))
                        or (ip_x >= _nx and ti.static(lbm.bc[1] == BC_FLOW.periodic))
                        or (ip_y < 0 and ti.static(lbm.bc[2] == BC_FLOW.periodic))
                        or (ip_y >= _ny and ti.static(lbm.bc[3] == BC_FLOW.periodic))
                    ):
                        ti.static(lbm.f_comp[lbm.LR[q]])[x, y] = f_collided[q]

    @ti.func
    def _flow_point_bgk(self, idx, even_step, chem_active, aa_inline_nee):
        """AA/ET flow single point (BGK): read → macro → BC override → BGK collision → write.
        Single AA/ET implementation: streaming-model differences live in
        _fp_read/_fp_write, the middle sections (_fp_macro_override,
        _fp_collide_bgk) are shared verbatim. even_step/chem_active/aa_inline_nee
        are hoisted once per KERNEL by the caller."""
        f_local = self._fp_read(idx, even_step)
        rho, v = self._fp_macro_override(idx, f_local)
        solid_local = self.LBM.solid[idx]
        f_collided = self._fp_collide_bgk(idx, f_local, rho, v, solid_local, chem_active)
        # Write-side inlined NEE for the AA even substep (wall cells) — the
        # orchestrator skips the post-kernel even-substep wall NEE.
        if ti.static(self.LBM.streaming_model == STREAMING_MODEL.AA):
            if aa_inline_nee and even_step:
                f_collided = self._fp_nee_wall_collide(idx, f_collided, rho, v)
        self._fp_write(idx, f_collided, even_step)
        if ti.static(self.LBM.streaming_model == STREAMING_MODEL.AA):
            if aa_inline_nee and even_step:
                self._fp_nee_wall_oob(idx, f_collided, even_step)
        # (Porous drag lives in the collision Guo force — _fp_porous was the
        # second drag application and was removed .)

    @ti.func
    def _flow_point_mrt(self, idx, even_step, chem_active, do_reset, aa_inline_nee):
        """AA/ET flow single point (MRT): read → macro → BC override → MRT collision → write.
        Same layout as _flow_point_bgk; only the collision section differs
        (_fp_collide_mrt, with periodic feq reset for float32 drift). even_step/
        chem_active/do_reset/aa_inline_nee are hoisted once per KERNEL."""
        f_local = self._fp_read(idx, even_step)
        rho, v = self._fp_macro_override(idx, f_local)
        solid_local = self.LBM.solid[idx]
        f_collided = self._fp_collide_mrt(idx, f_local, rho, v, solid_local,
                                          chem_active, do_reset)
        # Write-side inlined NEE for the AA even substep (wall cells), as above.
        if ti.static(self.LBM.streaming_model == STREAMING_MODEL.AA):
            if aa_inline_nee and even_step:
                f_collided = self._fp_nee_wall_collide(idx, f_collided, rho, v)
        self._fp_write(idx, f_collided, even_step)
        if ti.static(self.LBM.streaming_model == STREAMING_MODEL.AA):
            if aa_inline_nee and even_step:
                self._fp_nee_wall_oob(idx, f_collided, even_step)

    @ti.func
    def perm(self, eps):
        """Kozeny-Carman permeability."""
        return eps**3 / ((1.0 + EPS_SAFE - eps) ** 2 * 1**2)

@ti.data_oriented
class SlbmSolver2D:
    """SLBM solver module: simplified flow + BC + step.
    **Call order:** LBM2DSolver(streaming_model=SLBM) → set_BC() → init_slbm()
    (must be AFTER set_BC: the BC compiles into the kernel inline code) →
    init_simulation() → solve()/step().
    """

    def __init__(self, lbm):
        self.LBM = lbm  # LBM2DSolver reference

    @ti.func
    def _slbm_force(self, idx):
        """SLBM total body force: volume (ext_f) + DPM + IBM.
        """
        lbm = self.LBM
        F = lbm.ext_f[None]
        if ti.static(lbm._has_dpm):
            F += ti.static(lbm.dpm.momentum_src)[idx]
        if ti.static(lbm._has_ibm):
            F += lbm.ibm.f_ibm[idx]
        return F

    @ti.func
    def _slbm_flow_point_BGK(self, idx, solid_local, nu):
        """SLBM flow for one cell (BGK-only) — upwind-relaxation form.
        Reconstructing pure neighbour equilibria gave a fixed truncation diffusivity
        (~0.10 LU) untunable by ν — not a Navier-Stokes solver. This form relaxes
        toward the pulled neighbour-equilibrium momentum with the DIFFUSION NUMBER
        w = 2·ν_lu (ν_scheme = w/2), making the momentum equation τ-free:
        u_new = (1−w)·u_recon + w·ū_nb + F (force weight 1.0). Explicit diffusion
        number: unstable at ν_lu > ~0.5 (init_slbm warns). No MRT branch; nu is
        hoisted once per KERNEL by the caller."""
        lbm = self.LBM
        # Calibration (race-free, channel-aligned): w = 5.98·ν_lu → channel
        # amplitude within ~1% of AB; TG decay +6%; stability ν_lu ≲ 0.16.
        w_pull = ti.min(SLBM_W_PULL_SLOPE * nu, SLBM_W_PULL_CEIL)
        rho_local = lbm.rho[idx]
        ul = lbm.v[idx]
        drho_local = lbm.drho[idx]
        lbm.drho[idx] = 0.0
        rho_new = 0.0
        rho_u_new = ti.Vector([0.0, 0.0, 0.0])
        uv_bgk = ul.dot(ul)
        psc_b = 0.0
        psc_bid = -1
        psc_us = ti.Vector([0.0, 0.0, 0.0])
        psc_rel = ti.Vector([0.0, 0.0, 0.0])
        if ti.static(lbm._has_psc):
            psc_b = lbm.psc.b[idx[0], idx[1]]
            if psc_b > 0.0:
                psc_us = lbm.psc.u_s[idx[0], idx[1]]
                psc_bid = lbm.psc.body_id[idx[0], idx[1]]
                psc_rel = ti.Vector([
                    ti.cast(idx[0], ti.f32) - lbm.psc.pos[psc_bid][0],
                    ti.cast(idx[1], ti.f32) - lbm.psc.pos[psc_bid][1],
                    0.0,
                ])
        for q in ti.static(range(9)):
            eu = lbm.e9[q].dot(ul)
            invar_local = lbm.w9[q] * (1.0 + 3.0 * eu + 4.5 * eu * eu - 1.5 * uv_bgk)
            nb_i = idx[0] - lbm.e9[q][0]
            nb_j = idx[1] - lbm.e9[q][1]
            nb = ti.Vector([nb_i, nb_j, idx[2]])
            rho_nb = rho_local
            invar_nb = invar_local
            if nb_i >= 0 and nb_i < lbm.nx and nb_j >= 0 and nb_j < lbm.ny:
                rho_nb = lbm.rho[nb]
                # Pull from u_slbm = LAST step's velocity: race-free (v is written
                # in-place by this same kernel) and a true start-of-half pull.
                un = lbm.u_slbm[nb]
                eun = lbm.e9[q].dot(un)
                uvn = un.dot(un)
                invar_nb = lbm.w9[q] * (1.0 + 3.0 * eun + 4.5 * eun * eun - 1.5 * uvn)
            f_local = invar_local * rho_local
            f_nb = invar_nb * rho_nb
            f_total = (1.0 - w_pull) * f_local + w_pull * f_nb
            rho_new += f_total
            rho_u_new += ti.cast(lbm.e9[q], ti.f32) * f_total
        if ti.static(lbm.eos != FLUID_STATE_EQUATION.INCOMPRESSIBLE):
            if drho_local != 0.0:
                rho_new += drho_local
                rho_u_new += drho_local * ul
        d_mom = ti.Vector([0.0, 0.0, 0.0])
        if ti.static(lbm._has_psc):
            # SLBM stores no populations: the solid term is realised at the
            # momentum level, Omega_S^mom = rho (u_s - u_pull)/tau.  It is the
            # moment of the Noble-Torczynski operator, not a per-direction blend.
            if psc_b > 0.0:
                u_pull = rho_u_new / ti.max(rho_new, EPS)
                us2 = ti.Vector([psc_us[0], psc_us[1], 0.0])
                d_mom = psc_b * rho_new * (us2 - u_pull) / (3.0 * nu + 0.5)
                rho_u_new += d_mom
        # Guo force — velocity-level integration: the upwind relaxation carries no
        # momentum (uniform field → f_new = feq(u)·ρ), so Newton requires the FULL
        # force. Weight 1.0 with no velocity shift is mandatory (R21/R86): the invar
        # evaluation is the equilibrium the relaxation targets and stays force-free;
        # the legacy trapezoid escape hatch was removed.
        F_body = self._slbm_force(idx)
        force_weight = 1.0
        eps = 1.0 - solid_local
        scale = 1.0 / (eps + EPS)
        scale = ti.min(scale, INV_POROSITY_MAX)
        uF = F_body.dot(ul)
        for q in ti.static(range(9)):
            eu = lbm.e9[q].dot(ul)
            eF = lbm.e9[q].dot(F_body)
            guo_term = 0.0
            if ti.static(lbm.eos == FLUID_STATE_EQUATION.INCOMPRESSIBLE):
                guo_term = (
                    force_weight
                    * lbm.w9[q]
                    * (3.0 * eF + 9.0 * eu * eF * scale - 3.0 * uF * scale)
                )
            else:
                guo_term = (
                    force_weight
                    * rho_new
                    * lbm.w9[q]
                    * (3.0 * eF + 9.0 * eu * eF * scale - 3.0 * uF * scale)
                )
            rho_u_new += ti.cast(lbm.e9[q], ti.f32) * guo_term
        if ti.static(lbm._has_psc):
            if psc_bid >= 0:
                for c in ti.static(range(3)):
                    ti.atomic_add(lbm.psc.force[psc_bid][c], -d_mom[c])
                ti.atomic_add(
                    lbm.psc.torque[psc_bid][2],
                    -(psc_rel[0] * d_mom[1] - psc_rel[1] * d_mom[0]),
                )
        lbm.rho[idx] = rho_new
        u_new = rho_u_new / ti.max(rho_new, EPS)
        u_new = self._slbm_porous_correction(idx, nu, solid_local, u_new)
        # u_slbm is the PULL SOURCE (previous step's velocity), synced by
        # _slbm_sync_u AFTER the kernel; an in-place write here would race with
        # other cells' neighbour reads (measured force-gain bias +13%).
        lbm.v[idx] = ti.Vector([u_new[0], u_new[1], 0.0])

    @ti.func
    def _slbm_flow_point_MRT(self, idx, solid_local, nu):
        """SLBM flow for one cell (MRT-only): rebuild f^eq from neighbours, apply
        MRT collision, write ρ, v. nu is hoisted once per KERNEL by the caller."""
        lbm = self.LBM
        rho_local = lbm.rho[idx]
        ul = lbm.v[idx]
        drho_local = lbm.drho[idx]
        lbm.drho[idx] = 0.0
        rho_new = 0.0
        rho_u_new = ti.Vector([0.0, 0.0, 0.0])
        feq_nb_vec = ti.Vector([0.0] * 9)
        feq_local_vec = ti.Vector([0.0] * 9)
        uv_mrt = ul.dot(ul)
        for q in ti.static(range(9)):
            eu = lbm.e9[q].dot(ul)
            invar = lbm.w9[q] * (1.0 + 3.0 * eu + 4.5 * eu * eu - 1.5 * uv_mrt)
            feq_local_vec[q] = invar * rho_local
            nb_i = idx[0] - lbm.e9[q][0]
            nb_j = idx[1] - lbm.e9[q][1]
            nb = ti.Vector([nb_i, nb_j, idx[2]])
            if nb_i >= 0 and nb_i < lbm.nx and nb_j >= 0 and nb_j < lbm.ny:
                # Race-free pull: u_slbm is the previous step's velocity, synced by
                # _slbm_sync_u AFTER the kernel (in-place reads biased the gain).
                un = lbm.u_slbm[nb]
                eun = lbm.e9[q].dot(un)
                uvn = un.dot(un)
                invar_nb = lbm.w9[q] * (1.0 + 3.0 * eun + 4.5 * eun * eun - 1.5 * uvn)
                feq_nb_vec[q] = invar_nb * lbm.rho[nb]
            else:
                feq_nb_vec[q] = feq_local_vec[q]
        f_collided = collision.slbm_collide_mrt(feq_nb_vec, feq_local_vec, lbm.s_mrt)
        psc_b = 0.0
        psc_bid = -1
        psc_us = ti.Vector([0.0, 0.0, 0.0])
        psc_rel = ti.Vector([0.0, 0.0, 0.0])
        if ti.static(lbm._has_psc):
            psc_b = lbm.psc.b[idx[0], idx[1]]
            if psc_b > 0.0:
                psc_us = lbm.psc.u_s[idx[0], idx[1]]
                psc_bid = lbm.psc.body_id[idx[0], idx[1]]
                psc_rel = ti.Vector([
                    ti.cast(idx[0], ti.f32) - lbm.psc.pos[psc_bid][0],
                    ti.cast(idx[1], ti.f32) - lbm.psc.pos[psc_bid][1],
                    0.0,
                ])
        for q in ti.static(range(9)):
            rho_new += f_collided[q]
            rho_u_new += ti.cast(lbm.e9[q], ti.f32) * f_collided[q]
        if ti.static(lbm.eos != FLUID_STATE_EQUATION.INCOMPRESSIBLE):
            if drho_local != 0.0:
                rho_new += drho_local
                rho_u_new += drho_local * ul
        d_mom = ti.Vector([0.0, 0.0, 0.0])
        if ti.static(lbm._has_psc):
            # Momentum-level solid term, same book as the SLBM BGK branch.
            if psc_b > 0.0:
                u_pull = rho_u_new / ti.max(rho_new, EPS)
                us2 = ti.Vector([psc_us[0], psc_us[1], 0.0])
                d_mom = psc_b * rho_new * (us2 - u_pull) / (3.0 * nu + 0.5)
                rho_u_new += d_mom
        # Guo force — velocity-level integration (mirrors BGK): the pull-collision
        # blend carries no momentum, so the FULL force (weight 1.0, no shift) is
        # mandatory (R21/R86); the legacy trapezoid escape hatch was removed.
        F_body = self._slbm_force(idx)
        force_weight = 1.0
        eps = 1.0 - solid_local
        scale = 1.0 / (eps + EPS)
        scale = ti.min(scale, INV_POROSITY_MAX)
        uF = F_body.dot(ul)
        for q in ti.static(range(9)):
            eu = lbm.e9[q].dot(ul)
            eF = lbm.e9[q].dot(F_body)
            guo_term = 0.0
            if ti.static(lbm.eos == FLUID_STATE_EQUATION.INCOMPRESSIBLE):
                guo_term = (
                    force_weight
                    * lbm.w9[q]
                    * (3.0 * eF + 9.0 * eu * eF * scale - 3.0 * uF * scale)
                )
            else:
                guo_term = (
                    force_weight
                    * rho_new
                    * lbm.w9[q]
                    * (3.0 * eF + 9.0 * eu * eF * scale - 3.0 * uF * scale)
                )
            rho_u_new += ti.cast(lbm.e9[q], ti.f32) * guo_term
        if ti.static(lbm._has_psc):
            if psc_bid >= 0:
                for c in ti.static(range(3)):
                    ti.atomic_add(lbm.psc.force[psc_bid][c], -d_mom[c])
                ti.atomic_add(
                    lbm.psc.torque[psc_bid][2],
                    -(psc_rel[0] * d_mom[1] - psc_rel[1] * d_mom[0]),
                )
        lbm.rho[idx] = rho_new
        u_new = rho_u_new / ti.max(rho_new, EPS)
        u_new = self._slbm_porous_correction(idx, nu, solid_local, u_new)
        # u_slbm is the PULL SOURCE (previous step's velocity), synced by
        # _slbm_sync_u after the kernel; writing it here races with other cells'
        # neighbour reads and biased the force gain by +13%.
        lbm.v[idx] = ti.Vector([u_new[0], u_new[1], 0.0])

    @ti.func
    def _slbm_porous_correction(self, idx, nu, solid_frac, u_in):
        """Porous media velocity correction for SLBM.
        """
        u_out = u_in  # pre-declare default return value (Taichi scope: no return inside if)
        lbm = self.LBM
        if ti.static(lbm.poro):
            if solid_frac > 0.0 and solid_frac < 1.0:
                eps = 1.0 - solid_frac
                u = u_in
                vmag = ti.math.length(u)
                if ti.static(lbm.poro_model == PORO_MODEL.SPHERICAL or lbm.poro_model == PORO_MODEL.ERGUN):
                    perm = eps**3 / ((1.0 + EPS_SAFE - eps) ** 2)
                    Dc = 1.0 / perm
                    Fc = ERGUN_E / ti.sqrt(ERGUN_C * ti.pow(eps, 3))
                    c0 = 0.5 * (1 + eps * nu / 2 * Dc)
                    c1 = 0.5 * eps * Fc
                    u /= c0 + ti.sqrt(c0**2 + c1 * vmag)
                elif ti.static(lbm.poro_model == PORO_MODEL.DARCY):
                    Dc = lbm.coefDarcy[idx]
                    # SLBM has NO darcy force in _slbm_force (by design), so this
                    # division is the ONLY drag channel and must carry the full
                    # implicit drag: steady u = (u+F)/(1+β) ⇒ u = F/β with
                    # β = eps·ν·K. A former /4 divisor left u at 4× theory (+300%).
                    u /= 1 + eps * nu * Dc
                elif ti.static(lbm.poro_model == PORO_MODEL.DARCYFORCHHEIMER):
                    Dc = lbm.coefDarcy[idx]
                    Fc = lbm.coefForchheimer[idx]
                    c0 = 0.5 * (1 + eps * nu / 2 * Dc)
                    c1 = 0.5 * eps * Fc
                    u /= c0 + ti.sqrt(c0**2 + c1 * vmag)
                u_out = u
        return u_out


    @ti.func
    def _slbm_bc_point(self, face: ti.template(), idx, nb):
        lbm = self.LBM
        # Compile-time BC dispatch via ti.static(lbm.bc[face]): lbm.bc is a Python
        # list fixed before kernel compilation, so the branch vanishes at trace
        # time. Boundary values come from the standard fields rho_BC / v_BC.
        # INLET / INLET_FLOW: prescribed ρ and v
        if ti.static(lbm.bc[face] == BC_FLOW.inlet or lbm.bc[face] == BC_FLOW.inlet_flow):
            lbm.v[idx] = lbm.v_BC[face]
            lbm.rho[idx] = lbm.rho_BC[face]
            lbm.u_slbm[idx] = lbm.v_BC[face]
        elif ti.static(lbm.bc[face] == BC_FLOW.wall):
            lbm.v[idx] = lbm.v_BC[face]
            lbm.rho[idx] = lbm.rho[nb]
            lbm.u_slbm[idx] = lbm.v_BC[face]
        elif ti.static(lbm.bc[face] == BC_FLOW.outlet):
            lbm.rho[idx] = lbm.rho_BC[face]
            lbm.u_slbm[idx] = lbm.u_slbm[nb]
            lbm.v[idx] = lbm.u_slbm[idx]
        elif ti.static(lbm.bc[face] == BC_FLOW.outlet_convective):
            lbm.u_slbm[idx] = lbm.u_slbm[nb]
            lbm.v[idx] = lbm.u_slbm[idx]
            lbm.rho[idx] = lbm.rho[nb]
        elif ti.static(lbm.bc[face] == BC_FLOW.symmetric):
            lbm.u_slbm[idx] = lbm.u_slbm[nb]
            lbm.v[idx] = lbm.v[nb]
            if ti.static(face <= 1):
                lbm.v[idx][0] = 0.0
                lbm.u_slbm[idx][0] = 0.0
            else:
                lbm.v[idx][1] = 0.0
                lbm.u_slbm[idx][1] = 0.0
            lbm.rho[idx] = lbm.rho[nb]

    @ti.kernel
    def _slbm_apply_bc(self):
        lbm = self.LBM
        # Detect periodic pairs at compile time from current bc[] values
        # (not from stale _slbm_periodic_x/y flags set by init_slbm_bc)
        if ti.static(lbm.bc[0] == BC_FLOW.periodic and lbm.bc[1] == BC_FLOW.periodic):
            for j, k in ti.ndrange(lbm.ny, lbm.nz):
                lbm.rho[0, j, k] = lbm.rho[lbm.nx - 2, j, k]
                lbm.v[0, j, k] = lbm.v[lbm.nx - 2, j, k]
                lbm.u_slbm[0, j, k] = lbm.u_slbm[lbm.nx - 2, j, k]
                lbm.rho[lbm.nx - 1, j, k] = lbm.rho[1, j, k]
                lbm.v[lbm.nx - 1, j, k] = lbm.v[1, j, k]
                lbm.u_slbm[lbm.nx - 1, j, k] = lbm.u_slbm[1, j, k]
        else:
            for j, k in ti.ndrange(lbm.ny, lbm.nz):
                self._slbm_bc_point(0, ti.Vector([0, j, k]), ti.Vector([1, j, k]))
                self._slbm_bc_point(1, ti.Vector([lbm.nx - 1, j, k]), ti.Vector([lbm.nx - 2, j, k]))
        if ti.static(lbm.bc[2] == BC_FLOW.periodic and lbm.bc[3] == BC_FLOW.periodic):
            for i in range(1, lbm.nx - 1):
                for k in ti.ndrange(lbm.nz):
                    lbm.rho[i, 0, k] = lbm.rho[i, lbm.ny - 2, k]
                    lbm.v[i, 0, k] = lbm.v[i, lbm.ny - 2, k]
                    lbm.u_slbm[i, 0, k] = lbm.u_slbm[i, lbm.ny - 2, k]
                    lbm.rho[i, lbm.ny - 1, k] = lbm.rho[i, 1, k]
                    lbm.v[i, lbm.ny - 1, k] = lbm.v[i, 1, k]
                    lbm.u_slbm[i, lbm.ny - 1, k] = lbm.u_slbm[i, 1, k]
        else:
            for i in range(1, lbm.nx - 1):
                for k in ti.ndrange(lbm.nz):
                    self._slbm_bc_point(2, ti.Vector([i, 0, k]), ti.Vector([i, 1, k]))
                    self._slbm_bc_point(
                        3, ti.Vector([i, lbm.ny - 1, k]), ti.Vector([i, lbm.ny - 2, k])
                    )

    @ti.kernel
    def _slbm_apply_scalar_bc(self):
        """Apply scalar BC (species + temperature) at all 4 faces.

        Also refreshes ``u_slbm`` from ``v`` for the next step's pull source.
        This used to be a separate ``_slbm_sync_u`` kernel launched immediately
        before this one; folding it here saves one launch. It must stay AFTER
        the flow kernel (``v`` is final) and BEFORE the next step's pull -- this
        call site is the only one and satisfies both.
        """
        lbm = self.LBM
        for idx in ti.grouped(lbm.rho):
            lbm.u_slbm[idx] = ti.Vector([lbm.v[idx][0], lbm.v[idx][1], 0.0])
        if ti.static(lbm.nz == 1):
            for j in range(lbm.ny):
                lbm._apply_scalar_AA_bc(0, 0, j, 0)
                lbm._apply_scalar_AA_bc(1, lbm.nx - 1, j, 0)
        else:
            for j, k in ti.ndrange(lbm.ny, lbm.nz):
                lbm._apply_scalar_AA_bc(0, 0, j, k)
                lbm._apply_scalar_AA_bc(1, lbm.nx - 1, j, k)
        for i in range(1, lbm.nx - 1):
            for k in ti.ndrange(lbm.nz):
                lbm._apply_scalar_AA_bc(2, i, 0, k)
                lbm._apply_scalar_AA_bc(3, i, lbm.ny - 1, k)


    def _slbm_setup_mrt(self):
        """Set MRT relaxation rates from current _slbm_nu.
        Overrides ALL moment rates with BGK-style omega mixing: standard MRT rates
        diverge for SLBM (s=0 on conserved moments copies 100% neighbour density →
        feedback loop; s=1.5 on non-conserved moments extrapolates and amplifies
        gradients). The blend rate IS the diffusion number, s_mrt[i] = 1 − w with
        w = 5.98·ν_lu (clamped 0.95), giving the same pull-collision interpolation
        as the BGK variant (channel-aligned to AB ±0.04%; envelope ν_lu ≲ 0.16).
        The old omega_slbm = 1/max(τ,1.05) clamp inflated the effective viscosity
        (−88% force amplitude at ν_lu=0.0375).
        """
        lbm = self.LBM
        if lbm.collision_model == COLLISION_MODEL.MRT:
            # Not setup_mrt_rates: s=0 (conserved) and s_magic=1.5 (non-conserved)
            # are both unsuitable for SLBM. All moments get the blend weight:
            w_pull = min(SLBM_W_PULL_SLOPE * lbm._slbm_nu[None], SLBM_W_PULL_CEIL)
            for i in range(9):
                lbm.s_mrt[i] = 1.0 - w_pull
            # D2Q5 scalar MRT: used by _aa_scalar_point → mrt_collide_D2Q5. Scalar
            # transport keeps the historical flow-τ-based rate (outside the BGK flow
            # realignment scope). `LBM_ax/_slbm.py` calls this floor "a different
            # scheme": the number is shared by provenance, not by derivation, but it
            # is still ONE number and must not be re-spelled locally.
            tau_scalar = 3.0 * lbm._slbm_nu[None] + 0.5
            omega_scalar = 1.0 / max(tau_scalar, SLBM_TAU_FLOOR)
            for i in range(5):
                lbm.s_mrt_q5[i] = omega_scalar
            lbm.s_mrt_q5[0] = 0.0  # m0 = conserved moment MUST stay 0

    def set_slbm_viscosity(self, nu_lu):
        """Set SLBM viscosity (lattice units) and update MRT rates."""
        self.LBM._slbm_nu[None] = nu_lu
        self._slbm_setup_mrt()


    def init_slbm_bc(self):
        """Sync boundary values from LBM fields to SLBM BC fields.
        """
        lbm = self.LBM
        lbm._slbm_periodic_x = lbm.bc[0] == BC_FLOW.periodic and lbm.bc[1] == BC_FLOW.periodic
        lbm._slbm_periodic_y = lbm.bc[2] == BC_FLOW.periodic and lbm.bc[3] == BC_FLOW.periodic
        # inlet_flow: translate flow rate Q [m³/s] to velocity
        # v_BC is set to the computed velocity so _slbm_bc_point reads it directly
        for i in range(4):
            if lbm.bc[i] == BC_FLOW.inlet_flow:
                area = lbm.ny * lbm.nz if i < 2 else lbm.nx * lbm.nz
                v_mag = lbm.flow_BC[i] / max(area, 1)
                vx = v_mag if i == 0 else (-v_mag if i == 1 else 0.0)
                vy = v_mag if i == 2 else (-v_mag if i == 3 else 0.0)
                lbm.v_BC[i] = ti.Vector([vx, vy, 0.0])

    def init_slbm(self):
        """Initialize SLBM-specific fields: BC and viscosity.
        """
        lbm = self.LBM
        self.init_slbm_bc()
        lbm._slbm_nu[None] = lbm.visco[None]  # nu_lu = nu_phys*dt/dx^2, pre-converted
        # Stability clamp disclosure (no silent degradation): the velocity-level
        # reconstruction is unstable at omega>1 (negative eff_rho weights, measured
        # NaN), so _slbm_flow_point_* clamps omega<=0.952. Below tau=1.05 the clamp
        # inflates the effective viscosity and the force amplitude collapses (−88%
        # at nu_lu=0.0375); inside the envelope the SLBM-vs-AB bias is ≈−10%.
        nu_lu = lbm._slbm_nu[None]
        # Both variants use the diffusion-number blend (w=5.98ν, clamped 0.95):
        # explicit stability limit ν_lu ≲ 0.16 (NaN beyond).
        if nu_lu > 0.16:
            warnings.warn(
                f"SLBM {lbm.collision_model.name}: nu_lu={nu_lu:.4f} exceeds "
                "the diffusion-number stability limit (~0.16 for w=5.98ν, "
                "clamped at w=0.95) — the run will go NaN. Lower ν or use the "
                "AB/AA/ET streaming formats.",
                RuntimeWarning,
            )
        self._slbm_setup_mrt()

    def step_bgk(self):
        lbm = self.LBM
        self._slbm_apply_bc()  # Apply BC first so interior cells read correct boundary ρ,u
        self._slbm_step_bgk()
        self._slbm_apply_scalar_bc()
        lbm._advance_even_step()
        lbm._advance_time()
        lbm.tLattice += 1

    def step_mrt(self):
        lbm = self.LBM
        self._slbm_apply_bc()  # Apply BC first so interior cells read correct boundary ρ,u
        self._slbm_step_mrt()
        self._slbm_apply_scalar_bc()
        lbm._advance_even_step()
        lbm._advance_time()
        lbm.tLattice += 1

    @ti.kernel
    def _slbm_step_bgk(self):
        lbm = self.LBM
        nu = lbm._slbm_nu[None]
        even_step = lbm.even_step[None]
        t_phys = lbm.t[None]
        tf_delay = 0.0
        ts_delay = 0.0
        chem_delay = 0.0
        chem_active = 0
        if ti.static(lbm.temperature):
            tf_delay = lbm.TF_delay[None]
            ts_delay = lbm.TS_delay[None]
        if ti.static(lbm.chemistry):
            chem_delay = lbm.chemistry_field_delay[None]
            chem_active = lbm._chem_active[None]
        if ti.static(GPU_BLOCK_DIM > 0):
            ti.loop_config(block_dim=GPU_BLOCK_DIM)
        for idx in ti.grouped(lbm.rho):
            if idx[0] < 1 or idx[0] >= lbm.nx - 1:
                continue
            if idx[1] < 1 or idx[1] >= lbm.ny - 1:
                continue
            solid_local = lbm.solid[idx]
            if lbm.wall_mask[idx] >= 1 or solid_local >= 1:
                continue
            self._slbm_flow_point_BGK(idx, solid_local, nu)
            v_local = lbm.v[idx]
            rho_local = lbm.rho[idx]
            lbm._aa_scalar_point(idx, v_local, rho_local, solid_local,
                                 even_step, t_phys, tf_delay, ts_delay, chem_delay, chem_active)

    @ti.kernel
    def _slbm_step_mrt(self):
        lbm = self.LBM
        nu = lbm._slbm_nu[None]
        even_step = lbm.even_step[None]
        t_phys = lbm.t[None]
        tf_delay = 0.0
        ts_delay = 0.0
        chem_delay = 0.0
        chem_active = 0
        if ti.static(lbm.temperature):
            tf_delay = lbm.TF_delay[None]
            ts_delay = lbm.TS_delay[None]
        if ti.static(lbm.chemistry):
            chem_delay = lbm.chemistry_field_delay[None]
            chem_active = lbm._chem_active[None]
        if ti.static(GPU_BLOCK_DIM > 0):
            ti.loop_config(block_dim=GPU_BLOCK_DIM)
        for idx in ti.grouped(lbm.rho):
            if idx[0] < 1 or idx[0] >= lbm.nx - 1:
                continue
            if idx[1] < 1 or idx[1] >= lbm.ny - 1:
                continue
            solid_local = lbm.solid[idx]
            if lbm.wall_mask[idx] >= 1 or solid_local >= 1:
                continue
            self._slbm_flow_point_MRT(idx, solid_local, nu)
            v_local = lbm.v[idx]
            rho_local = lbm.rho[idx]
            lbm._aa_scalar_point(idx, v_local, rho_local, solid_local,
                                 even_step, t_phys, tf_delay, ts_delay, chem_delay, chem_active)
