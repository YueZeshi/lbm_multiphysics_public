"""LBM_ax._step_sources - D2Q5 scalar transport (temperature + species).

Role:
    AxialScalarSolver: collide / stream with the per-face flux closure (mode
    20), radial sub-cycling, boundary reseeding for TF, TS and species.
Callers:
    _evolution.py composes it as self.scalar and calls step_ab_scalar_sources
    / step_ab_macro_scalar from its step sequence.

'rhos' (solid reference density) is refreshed from the solid FIX species sum
every 'evo_refresh_interval' steps; three solid-side heat books divide by it,
so it must track the burning solid; gate:
'tests/axisym/test_ax_rhos_refresh_reach.py'.

Species kernels carry no omega cap: callers floor tau at TAU_MIN, so
``OMEGA_SCALAR_MAX = 1/TAU_MIN`` would make ``ti.min(1/tau, cap)`` an identity.
The real bound is the load-time ValueError in ``_io._scalar_tau_omega``.
"""

import taichi as ti

from ..common._thermal_base import (
    analytic_exchange_heat,
    analytic_wall_heat,
    quartic_exchange,
    series_interface_factor,
)
from ..LBM2D._collision import mrt_collide_D2Q5
from ..util.constant import (
    D2Q5_LR,
    EPS,
    EUCKEN_C1,
    EUCKEN_C2,
    TAU_MIN,
)
from ..util.flag import (
    BC,
    BC_FLOW,
    COLLISION_MODEL,
    CONDUCTIVITY_MODEL,
    STREAMING_MODEL,
    THERMAL_DIFF_MODEL,
)
from ._collision import (
    bgk_collide_D2Q5_axial,
    fix_mass_weighted,
    fluid_capacity_model,
    mrt_collide_D2Q5_axial,
    solid_capacity_model,
)

# The Eucken kappa needs the flow worker's `_eucken_dynamic_mu`; species
# records live on the solver, so the arithmetic is shared, not copied (R13/R19).
from ._flow import AxialFlowSolver

# Flow BCs on a z face that are OPEN to a transported scalar.  ``outlet`` and
# ``outlet_pressure`` are the same IntEnum value, so the second name is covered.
_Z_FACE_OUTLET = frozenset({int(BC_FLOW.outlet), int(BC_FLOW.outlet_convective)})
# ... and those that PRESCRIBE the state entering from outside.
_Z_FACE_INLET = frozenset({int(BC_FLOW.inlet), int(BC_FLOW.inlet_flow),
                           int(BC_FLOW.pressure_inlet)})
_Z_FACE_DIRECTED = _Z_FACE_OUTLET | _Z_FACE_INLET


@ti.func
def fluid_capacity(lbm, T_phys, i, j):
    """Fluid heat capacity on the LATTICE book: cp_f(T) [J/(kg K)] * rho_lattice.

    The lattice density is a DIMENSIONLESS normalisation (= 1 in a resting
    cell), so this is NOT the SI volumetric capacity J/(m3 K) and carries no
    cell-VOLUME factor -- dividing by the volume is wrong by 1/dx^3.
    ONE definition, two callers (LTNE gas side, gas reaction heat); the
    birth-enthalpy companion and the fluid diffusivity read the PHYSICAL
    ``_rho_phys`` instead.  ``_fluid_capacity_volumetric`` (default ON)
    multiplies by ``eps = 1 - solid`` -- inert in fluid cells, and OF builds the
    exchange capacity as ``rho_g*Cp_g*phi``.  The ``tol`` floor is load-bearing:
    this value is a divisor and ``rho`` may dip slightly negative.
    ``thermalPropertiesFluid.capacityDensity``: ``lattice`` (default) reads
    ``lbm.rho``, ``physical`` reads ``_rho_phys(i, j)``.

    Taichi: a local first ASSIGNED inside a ``ti.static`` branch and read after
    it trips ``TaichiNameError``, so the lattice statement stays outside.
    """
    cap = fluid_capacity_model(lbm, T_phys) * ti.max(lbm.rho[i, j], lbm.tol)
    if ti.static(lbm._fluid_capacity_density_physical):
        cap = fluid_capacity_model(lbm, T_phys) * ti.max(lbm._rho_phys(i, j), lbm.tol)
    if ti.static(lbm._fluid_capacity_volumetric):
        cap = cap * ti.max(1.0 - lbm.solid[i, j], 0.0)
    return cap

# D2Q5 opposite-direction mapping: rest, west, south, east, north.
# Shared lattice constant (util/constant.py), aliased to keep call sites short.
_D2Q5_LR = D2Q5_LR


@ti.data_oriented
class AxialScalarSolver:
    """TF / TS / species: source stamping, per-link radial closure,
    streaming, macro recovery and boundary reseeding."""

    def __init__(self, lb):
        self.LBM = lb
        # Flow-worker instance used ONLY as a kernel-func host for the Eucken
        # dynamic viscosity (see `_fluid_diffusivity`); it owns no state.
        self._flow_for_eucken = AxialFlowSolver(lb)

    @ti.func
    def _nb_exchange_q1(self, ni, nj, S_nb, u_nb, tau_nb, dS_nb,
                        field_g: ti.template(), r_nb,
                        use_rho: ti.template(), rho,
                        uncapped: ti.template(), s_mrt: ti.template()):
        """Replica of the q1 post-collision population the LEFT neighbour cell
        (ni,nj) produces from the shared pre-collision buffer, so the per-link
        exchange correction is exact without cross-cell coupling.

        The fold is gated on ``ti.static(not uncapped)``: TF/TS pass uncapped=True
        and never fold; species fold a negative q1 into q0.  The MRT branch is
        not audited (ax MRT is WIP; the supported lane is AB + BGK).
        """
        H1 = ti.static(field_g[1])[ni, nj]
        if ti.static(self.LBM.collision_model == COLLISION_MODEL.MRT):
            Hrow = ti.Vector([0.0] * 5)
            for q in ti.static(range(5)):
                Hrow[q] = ti.static(field_g[q])[ni, nj]
            g_std = Hrow * (1.0 / r_nb)
            gc = mrt_collide_D2Q5(g_std, S_nb, u_nb, tau_nb, dS_nb,
                                  self.LBM.w5, self.LBM.e5, self.LBM.M5,
                                  self.LBM.invM5, s_mrt, False)
            H1 = gc[1] * r_nb
        else:
            omega = 1.0 / tau_nb
            eu = self.LBM.e5[1].dot(u_nb)
            uv = u_nb.dot(u_nb)
            invar = self.LBM.w5[1] * (1.0 + 3.0 * eu + 4.5 * eu * eu - 1.5 * uv)
            Heq = r_nb * S_nb * invar
            if use_rho:
                Heq = Heq * rho
            H1 = H1 - omega * (H1 - Heq) + r_nb * invar * dS_nb
        # Same fold gate as the real collide (see the docstring above).
        if ti.static(not uncapped):
            if H1 < 0.0:
                H1 = 0.0
        return H1

    @ti.func
    def _ab_scalar_read(self, i, j, g_comp: ti.template()):
        """Read volumetric scalar H = r·g from one field's g_comp list."""
        H_local = ti.Vector([0.0] * 5)
        for q in ti.static(range(5)):
            H_local[q] = ti.static(g_comp[q])[i, j]
        return H_local

    @ti.func
    def _species_density_gradient(self, i, j):
        """∇ρ (flow density) for the mass_fraction species flux, lattice units.

        Central in the interior, one-sided at the wall (i=nr-1) and the z edges,
        exact 0 in r on the axis row.  The porous region has no impermeable
        solids, so no neighbour masking is needed (contrast with the 2D form).
        """
        dr = ti.Vector([0.0, 0.0, 0.0])
        rho_c = self.LBM.rho[i, j]
        if i == 0:
            dr[0] = 0.0
        elif i == self.LBM.nr - 1:
            dr[0] = (rho_c - self.LBM.rho[i - 1, j]) / self.LBM.dx
        else:
            dr[0] = 0.5 * (self.LBM.rho[i + 1, j] - self.LBM.rho[i - 1, j]) / self.LBM.dx
        if j == 0:
            dr[1] = (self.LBM.rho[i, 1] - rho_c) / self.LBM.dx
        elif j == self.LBM.nz - 1:
            dr[1] = (rho_c - self.LBM.rho[i, j - 1]) / self.LBM.dx
        else:
            dr[1] = 0.5 * (self.LBM.rho[i, j + 1] - self.LBM.rho[i, j - 1]) / self.LBM.dx
        return dr

    @ti.func
    def _ab_scalar_sum_H(self, H_local):
        """Σq H_local[q] -- the D2Q5 total of a volumetric distribution.

        Hoisted so the three per-cell-species uses (equilibrium, f32 rounding
        compensation, per-link ``phi_here20``) share one sum; ``H_local`` is
        never mutated by the collide, so hoisting changes no value.
        """
        s = 0.0
        for q in ti.static(range(5)):
            s += H_local[q]
        return s

    @ti.func
    def _ab_scalar_sum_at(self, g_comp: ti.template(), i, j):
        """Σq g_comp[q][i, j] -- the same total read straight from a field.

        TF, TS and species all divide by the neighbour's ``r_field`` themselves,
        so this deliberately does NOT divide.
        """
        s = 0.0
        for q in ti.static(range(5)):
            s += ti.static(g_comp[q])[i, j]
        return s

    @ti.func
    def _ab_scalar_collide(self, H_local, S_local, u, tau, dS, r, rho,
                           is_specie: ti.template(), s_mrt: ti.template()):
        """D2Q5-axial collision (BGK/MRT) for volumetric scalar H = r*g.

        Species collide toward the ABSOLUTE concentration phi = sum(H)/r, not the
        mass fraction (a floor on sp_S would drift the absolute mass); negative
        species populations fold into q0 before streaming.  No omega cap: tau is
        floored at TAU_MIN upstream, so a cap is an algebraic identity.
        """
        # Absolute concentration from the distribution itself: sum(H) = r*phi.
        # Hoisted here (see _ab_scalar_sum_H); in_sum below needs the same value.
        in_sum = self._ab_scalar_sum_H(H_local)
        if ti.static(is_specie):
            S_local = in_sum / r
        H_collided = ti.Vector([0.0] * 5)
        if ti.static(self.LBM.collision_model == COLLISION_MODEL.MRT):
            H_collided = mrt_collide_D2Q5_axial(
                H_local, S_local, u, tau, dS, r,
                self.LBM.w5, self.LBM.e5, self.LBM.M5, self.LBM.invM5,
                s_mrt, False, rho,
            )
        else:
            H_collided = bgk_collide_D2Q5_axial(
                H_local, S_local, u, tau, dS, r,
                self.LBM.w5, self.LBM.e5, False, rho,
                # no `uncapped_omega` argument: the species cap was an algebraic
                # identity (tau is already floored at TAU_MIN).
            )
        # f32 舍入补偿：D2Q5 权重在精确 f32 下和为 1+2.98e-8，碰撞零阶矩固定点为
        # A*(1+omega*2.98e-8)，production omega=1.990 下约 +5.9e-8/步；残量记入 q0 使
        # sum(H_out)=in_sum+r*dS 精确成立。反应源 r*dS 必须保留（补偿会吃掉反应源）。
        col_sum = 0.0
        for q in ti.static(range(5)):
            col_sum += H_collided[q]
        H_collided[0] += (in_sum + r * dS) - col_sum
        # 负分布折叠仅对物种（浓度非负）；温度符号无约束，折叠会把冷异常整流成净加热。
        if ti.static(is_specie):
            for q in ti.static(range(5)):
                if H_collided[q] < 0.0:
                    H_collided[0] += H_collided[q]
                    H_collided[q] = 0.0
        return H_collided

    @ti.func
    def _ab_scalar_stream(self, i, j, H_collided, dest: ti.template()):
        """Stream volumetric D2Q5 scalar (pure shift, conservative).

        All scalars stream PURE SHIFT (H_dst = H_src): H = r*g carries the ring
        volume, so sum(H)*2pi*dr*dz is conserved exactly; the cylindrical
        diffusion correction lives in the per-link exchange booking.  Out-of-domain
        populations fold into q0 of the SAME cell BEFORE q0 streams (conservative
        no-flux; the old fold-after-stream was a wall sink), except on an
        outlet-like FLOW z face, where they leave (free outflow).
        ``dest``: -1 -> TF, -2 -> TS, >=0 -> species index; TS is confined to
        solid cells (bounce-back to the LR slot of the same cell, UNSCALED H).
        """
        # Open-outflow z faces: when the FLOW BC on a z face is outlet-like, scalar
        # populations leave instead of reflecting (the old unconditional reflection
        # sealed the domain and piled enthalpy on the outlet rows).
        open_zmin = ti.static(
            self.LBM.bc[2] == BC_FLOW.outlet
            or self.LBM.bc[2] == BC_FLOW.outlet_convective)
        open_zmax = ti.static(
            self.LBM.bc[3] == BC_FLOW.outlet
            or self.LBM.bc[3] == BC_FLOW.outlet_convective)
        # 0) 内边界气固界面（标准路径，无开关，2026-11-15 折入）：全固格里没有气相，所以
        # **气相标量**（TF 与物种）既不携带也不穿过这些格。出流全部丢弃、
        # 入流由邻居侧的反弹拦下（loop 1 的 iface_block / sp_iface_block），
        # 于是 quartz 锥壁内部既没有「幽灵气相」和跨壁的赝扩散，也不会攒出
        # 一个物种赝储层（用户 2026-11-01：「物种能扩散进 solid>=1，这个不合理」）。
        # 与 `_flow.ab_step_fluid` 的 `solid>=1` half-way bounce-back 同款
        # 语义；那里早就有这条分支，标量侧一直没有。
        # TS 例外（dest == -2）：固相温度本来就以 solid 为域，置零等于关掉固相
        # 导热，由 loop 2 的 `solid[ni,nj] > 0` 门管。
        # 置零而不是提前 return：Taichi 不允许非 static 分支里的 return，
        # 而全部置零后下面每个分支都退化成 `+= 0.0`（逐位无效），效果与
        # 「不参与串流」等价。
        if ti.static(dest != -2):
            if self.LBM.solid[i, j] >= 1.0:
                for q in ti.static(range(5)):
                    H_collided[q] = 0.0
        # 1) Boundary handling before q0 streams. Species uses periodic axial
        # wrap and opposite-link no-flux reflection; folding directional mass
        # into rest destroys a uniform D2Q5 equilibrium at axis/walls.
        for q in ti.static(range(1, 5)):
            ni = i + self.LBM.e5[q][0]
            nj = j + self.LBM.e5[q][1]
            if ti.static(dest >= 0):
                # NOTE: single expressions, NOT an assignment inside
                # `if ti.static(...)` -- Taichi 1.7.4 does not propagate a
                # Python-local assignment out of a static-if block.
                periodic_zmin = ti.static(
                    dest < len(self.LBM._sp_BC_map)
                    and self.LBM._sp_BC_map[dest].BC[2] == BC.periodic
                )
                periodic_zmax = ti.static(
                    dest < len(self.LBM._sp_BC_map)
                    and self.LBM._sp_BC_map[dest].BC[3] == BC.periodic
                )
                if nj < 0 and periodic_zmin:
                    nj += self.LBM.nz
                if nj >= self.LBM.nz and periodic_zmax:
                    nj -= self.LBM.nz
                # 内边界壁面（标准路径，无开关）对物种同款：solid>=1 格里
                # 没有气相，所以气→固方向的 link 也是墙面。不挡的话物种会以
                # 气相扩散系数渗进石英（TF 修之前同一条缺陷），t≳100 s 时
                # sqrt(D·t) 超过环隙宽度，整块环隙饱和成 17% 域体积的赝储层。
                # 走与其它壁面分支完全相同的动作（弹回本格对向槽、清掉行程项），
                # 因此守恒，且不需要在 loop 2 再加判断。
                sp_iface_block = False
                if (0 <= ni < self.LBM.nr and 0 <= nj < self.LBM.nz
                        and self.LBM.solid[i, j] < 1.0
                        and self.LBM.solid[ni, nj] >= 1.0):
                    sp_iface_block = True
                if ni < 0 or ni >= self.LBM.nr or sp_iface_block:
                    self._stream_H_sp(ti.static(_D2Q5_LR[q]), i, j, H_collided[q], dest)
                    H_collided[q] = 0.0
                elif nj < 0:
                    if ti.static(open_zmin):
                        H_collided[q] = 0.0  # population leaves the domain
                    else:
                        self._stream_H_sp(ti.static(_D2Q5_LR[q]), i, j, H_collided[q], dest)
                        H_collided[q] = 0.0
                elif nj >= self.LBM.nz:
                    if ti.static(open_zmax):
                        H_collided[q] = 0.0  # population leaves the domain
                    else:
                        self._stream_H_sp(ti.static(_D2Q5_LR[q]), i, j, H_collided[q], dest)
                        H_collided[q] = 0.0
            else:
                # Temperature periodic faces wrap exactly like species: folding
                # traveling populations into q0 destroys the Fourier eigenmode.
                if nj < 0 and ti.static(
                    (dest == -1 and self.LBM.bc_TF[2] == BC.periodic)
                    or (dest == -2 and self.LBM.bc_TS[2] == BC.periodic)
                ):
                    nj += self.LBM.nz
                if nj >= self.LBM.nz and ti.static(
                    (dest == -1 and self.LBM.bc_TF[3] == BC.periodic)
                    or (dest == -2 and self.LBM.bc_TS[3] == BC.periodic)
                ):
                    nj -= self.LBM.nz
                # 内边界壁面（标准路径，无开关）：气格 → solid>=1 邻居的
                # 链就是墙面，populations 不出本格、反弹进对向槽（守恒绝热）。
                # 与流场 ab_step_fluid 的 `solid[ni,nj] >= 1 → opp[k]` 同款。
                # 只对 TF 生效：TS 的固相域由 loop 2 的 `solid>0` 门管。
                iface_block = False
                if ti.static(dest == -1):
                    if (0 <= ni < self.LBM.nr and 0 <= nj < self.LBM.nz
                            and self.LBM.solid[i, j] < 1.0
                            and self.LBM.solid[ni, nj] >= 1.0):
                        iface_block = True
                if not (0 <= ni < self.LBM.nr and 0 <= nj < self.LBM.nz) or iface_block:
                    # Conservative no-flux reflection: keep the traveling
                    # population in the opposite slot (folding into q0 destroys
                    # directional equilibrium); an outlet-like FLOW z face is
                    # open, so the population leaves instead.
                    if ni < 0 or ni >= self.LBM.nr:
                        if ti.static(dest == -1):
                            self._stream_H_TF(ti.static(_D2Q5_LR[q]), i, j, H_collided[q])
                        else:
                            self._stream_H_TS(ti.static(_D2Q5_LR[q]), i, j, H_collided[q])
                        H_collided[q] = 0.0
                    elif nj < 0 and ti.static(open_zmin):
                        H_collided[q] = 0.0  # population leaves the domain
                    elif nj >= self.LBM.nz and ti.static(open_zmax):
                        H_collided[q] = 0.0  # population leaves the domain
                    else:
                        if ti.static(dest == -1):
                            self._stream_H_TF(ti.static(_D2Q5_LR[q]), i, j, H_collided[q])
                        else:
                            self._stream_H_TS(ti.static(_D2Q5_LR[q]), i, j, H_collided[q])
                        H_collided[q] = 0.0
        # 2) Stream all five directions (q0 now carries the folded mass).
        for q in ti.static(range(5)):
            ni = i + self.LBM.e5[q][0]
            nj = j + self.LBM.e5[q][1]
            if ti.static(dest >= 0):
                # Single expressions again, NOT assignments inside
                # `if ti.static(...)`: a static-RHS assignment inside a static-if
                # block is discarded at block end (create_variable scopes to the
                # innermost block), which would wrap EVERY face.
                periodic_zmin = ti.static(
                    dest < len(self.LBM._sp_BC_map)
                    and self.LBM._sp_BC_map[dest].BC[2] == BC.periodic
                )
                periodic_zmax = ti.static(
                    dest < len(self.LBM._sp_BC_map)
                    and self.LBM._sp_BC_map[dest].BC[3] == BC.periodic
                )
                if nj < 0 and periodic_zmin:
                    nj += self.LBM.nz
                if nj >= self.LBM.nz and periodic_zmax:
                    nj -= self.LBM.nz
            else:
                if nj < 0 and ti.static(
                    (dest == -1 and self.LBM.bc_TF[2] == BC.periodic)
                    or (dest == -2 and self.LBM.bc_TS[2] == BC.periodic)
                ):
                    nj += self.LBM.nz
                if nj >= self.LBM.nz and ti.static(
                    (dest == -1 and self.LBM.bc_TF[3] == BC.periodic)
                    or (dest == -2 and self.LBM.bc_TS[3] == BC.periodic)
                ):
                    nj -= self.LBM.nz
            if 0 <= ni < self.LBM.nr and 0 <= nj < self.LBM.nz:
                # PURE SHIFT: H_dst = H_src, so the 2pi*r-weighted scalar mass is
                # conserved exactly; the cylindrical correction is in the booking.
                h_val = H_collided[q]
                if ti.static(dest == -1):
                    self._stream_H_TF(q, ni, nj, h_val)
                elif ti.static(dest == -2):
                    if self.LBM.solid[ni, nj] > 0.0:
                        self._stream_H_TS(q, ni, nj, h_val)
                    else:
                        # TS is confined to solid cells: bounce back to the
                        # opposite slot of the same cell, keeping the UNSCALED H.
                        ti.static(self.LBM.TS_G_comp[_D2Q5_LR[q]])[i, j] += H_collided[q]
                else:
                    self._stream_H_sp(q, ni, nj, h_val, dest)

    @ti.func
    def _effective_solid_k(self, i, j):
        """Per-cell solid thermal conductivity (W/mK), composition-weighted.

        Weighted by the FIX-species apparent masses exactly as
        ``_chemical._effective_solid_cp`` does (rhos = sum solid FIX, so mass
        fractions ARE volume fractions):
        ``k_eff = (k_wood*S_w + k_inter*S_i + k_char*S_c) / sum(S)`` -- one shared
        k leaves the char shell too conductive.  Reached only when
        ``thermalPropertiesSolid.solidK`` is configured.
        """
        lbm = self.LBM
        # Resolve FIX species by name (Python-time, unrolled by ti.static), so the
        # registration order does not matter.
        iw = ti.static(lbm._fix_name_idx.get("wood", -1))
        ii = ti.static(lbm._fix_name_idx.get("intermediate", -1))
        ic = ti.static(lbm._fix_name_idx.get("char", -1))
        k = lbm.TS_conductivity
        if ti.static(lbm.TS_k_species_active and iw >= 0 and ii >= 0 and ic >= 0):
            s_w = ti.max(ti.static(lbm.sp_FIX_S[iw])[i, j], 0.0)
            s_i = ti.max(ti.static(lbm.sp_FIX_S[ii])[i, j], 0.0)
            s_c = ti.max(ti.static(lbm.sp_FIX_S[ic])[i, j], 0.0)
            s_total = s_w + s_i + s_c
            # Taichi forbids `return` inside a non-static if: assign via a local.
            if s_total > EPS:
                k = (lbm.TS_k_wood * s_w + lbm.TS_k_inter * s_i
                     + lbm.TS_k_char * s_c) / s_total
        return k

    @ti.func
    def _solid_conductivity(self, T_phys, i, j):
        """Solid k [W/(m K)] — the ONE selector both solid-conduction operators read.

        Branches mirror the 3D `_thermal.conductivity`: constant / polynomial / mixture
        (mass-fraction weighted over the solid FIX species, `_fix_cond`), then the
        `thermalPropertiesSolid.solidK` table wins when armed (the loader rejects
        POLYNOMIAL+solidK), then Rosseland radiative conduction.

        Why this exists: `_effective_solid_k` is the solidK-only path.  The face-flux
        adapter used to call it directly, so every case that configured
        `conductivity.type: mixture` through the per-species table (park6: `solidCond`)
        and left `solidK` unset ran the FV conductor with k == 0 -- an insulating solid
        that still conserved enthalpy, so the ledger closed and only a shell budget could
        see it (audit 5.93).
        """
        lbm = self.LBM
        k = lbm.TS_conductivity
        if ti.static(lbm.TS_cond_model == CONDUCTIVITY_MODEL.POLYNOMIAL):
            k = lbm.TS_cond_poly[0] + T_phys * (
                lbm.TS_cond_poly[1]
                + T_phys * (
                    lbm.TS_cond_poly[2]
                    + T_phys * (lbm.TS_cond_poly[3] + T_phys * lbm.TS_cond_poly[4])
                )
            )
        elif ti.static(lbm.TS_cond_model == CONDUCTIVITY_MODEL.MIXTURE):
            # Solid kappa weighted by phase mass (Zuk Table 5/6, `solidCond` + `_fix_cond`).
            k_w = fix_mass_weighted(lbm, i, j, True)
            if k_w > 0.0:
                k = k_w
        if ti.static(lbm.TS_k_species_active):
            # Matrix k from the solid composition (char shell insulating); applied after
            # MIXTURE so solidK wins.
            k = self._effective_solid_k(i, j)
        if ti.static(lbm.TS_rosseland_model):
            # Rosseland: k_rad = 32*sigma*dp*T^3/(9*(1-eps_bed)); (1-eps_bed) is the bed
            # solid volume fraction lbm.solid, NOT TS_emissivity.  ti.max guards solid -> 0
            # (f32 would otherwise fold a +1e-12 back to 0 under LLVM reassociation).
            k += 32.0 * 5.67e-8 * lbm.TS_rosseland_particle_dp * T_phys**3 / (
                9.0 * ti.max(lbm.solid[i, j], 1e-12)
            )
        return k

    @ti.func
    def _solid_diffusivity(self, T_phys, i, j):
        """Solid thermal diffusivity (m²/s) — CONSTANT / DERIVED (k(T)/ρ·cp)
        with CONSTANT / POLYNOMIAL / MIXTURE conductivity and optional
        Rosseland radiative conduction (3D parity)."""
        lbm = self.LBM
        D = lbm.TS_thermal_diff
        if ti.static(lbm.TS_diff_model == THERMAL_DIFF_MODEL.DERIVED):
            k = self._solid_conductivity(T_phys, i, j)
            if ti.static(lbm.TS_derived_k_solid_fraction):
                # OBSOLETE no-op kept for config compatibility (see
                # `set_derived_k_solid_fraction`): the DENOMINATOR already delivers
                # that contract, so arming the scaling would double count.
                pass
            cp_s = solid_capacity_model(lbm, T_phys, i, j)
            # alpha = k/(cp*rhos_ref) -- deliberately NOT the live `rhos` the sources
            # divide by.  STORAGE uses rhos (the APPARENT density (1-eps)*rho_int, i.e.
            # OF's rhoCp = rho*Cp*(1-phi)); FLUX uses the FROZEN t=0 density, which makes
            # alpha_s the intrinsic constant K_/(rho_int*Cp) (wood: 1.804e-7 m2/s).  That
            # 1/(1-phi) difference on purpose is what reproduces OF's conservative form
            # `rho_int*Cp*(1-phi)*dT/dt = div(K_*(1-phi)*grad T)`; the live rhos instead
            # makes alpha track 1/rhos (8.5x drift over the 150->200 s burn) and turns the
            # particle thermally thin.  The host-side d_lu guard divides by the same
            # rhos (_io._reference_runtime_dlu).  OPEN ITEM: the uniform-alpha0 form
            # cannot express OF's extra alpha0*grad[ln(1-phi)].grad(T) term; that needs a
            # per-face capacity in the solid diffusion kernel.
            # `thermalPropertiesSolid.diffusivityDensity`: `reference` (default) = the
            # frozen rhos_ref, `instantaneous` = rhos[i, j] (the three solid sources'
            # book).  Both branches assign D in full: Taichi prunes only the untaken
            # branch's statements, not a temp read after the block.
            if ti.static(lbm._solid_diffusivity_density_instantaneous):
                D = k / (cp_s * ti.max(lbm.rhos[i, j], EPS))
            else:
                D = k / (cp_s * ti.max(lbm.rhos_ref[i, j], EPS))
        return ti.max(D, 1e-12)

    @ti.func
    def _fluid_diffusivity(self, T_phys, i, j):
        """Fluid thermal diffusivity (m²/s, lattice) — CONSTANT / PRANDTL
        (ν/Pr) / DERIVED (k(T)/ρ·cp), shared 2D/3D parity."""
        lbm = self.LBM
        D = lbm.TF_thermal_diff
        if ti.static(lbm.TF_diff_model == THERMAL_DIFF_MODEL.PRANDTL):
            # nu/Pr.  NOTE the deliberate `rho` (lattice) read, not `_rho_phys`:
            # see the gas-state scope note in `LBM_ax._rho_phys`.
            D = lbm.visco / (ti.max(lbm.rho[i, j], EPS) * lbm.TF_Pr)
        elif ti.static(lbm.TF_diff_model == THERMAL_DIFF_MODEL.DERIVED):
            k = lbm.TF_conductivity
            if ti.static(lbm.TF_cond_model == CONDUCTIVITY_MODEL.POLYNOMIAL):
                k = lbm.TF_cond_poly[0] + T_phys * (
                    lbm.TF_cond_poly[1]
                    + T_phys * (
                        lbm.TF_cond_poly[2]
                        + T_phys * (lbm.TF_cond_poly[3] + T_phys * lbm.TF_cond_poly[4])
                    )
                )
            elif ti.static(lbm.TF_cond_model == CONDUCTIVITY_MODEL.EUCKEN):
                # OF `transport: sutherland` + `thermo: janaf` kappa:
                #   k = mu(T)*Cv(T)*(1.32 + 1.77*R_specific/Cv),  Cv = cp - R.
                # mu is the mass-fraction-weighted per-species record (NOT the momentum
                # `visco`); the loader rejects every missing prerequisite.
                cp_eucken = self._fluid_capacity_model(T_phys)
                cv_eucken = ti.max(cp_eucken - lbm._gas_R, EPS)
                mu_phys = self._flow_for_eucken._eucken_dynamic_mu(i, j)
                k = (mu_phys * cv_eucken
                     * (EUCKEN_C1 + EUCKEN_C2 * lbm._gas_R / cv_eucken))
            cp_f = self._fluid_capacity_model(T_phys)
            # alpha = k/(cp_g*rho_g).  ``lattice`` (default, archived) reads the lattice
            # field, ``physical`` reads ``_rho_phys``; they differ by a temperature-
            # dependent factor (1.37 at 250 K, 0.379 at 900 K).  The fitted polynomial IS
            # plain physical k (+1.09 % vs N2 at 305 K), so "lattice" is missing the
            # ideal-gas factor.
            # Each branch assigns D in full: a ti.static if/else that only ASSIGNS a
            # variable used afterwards trips `Name "rho_g" is not defined`.
            if ti.static(lbm.TF_cond_model == CONDUCTIVITY_MODEL.EUCKEN):
                # Eucken is the OF basis: alpha = kappa/(rho_phys*cp), so this branch
                # is forced to the physical density and deliberately SKIPS the
                # pore-tortuosity divisor (OF has no such term in this table).
                D = k / (cp_f * ti.max(lbm._rho_phys(i, j), EPS))
            elif ti.static(lbm._fluid_diff_density_basis_physical):
                D = k / (cp_f * ti.max(lbm._rho_phys(i, j), EPS))
            else:
                # The lattice density on purpose: the scalar field's own
                # normalisation defines what its "1" means (ARCHIVED convention).
                if ti.static(lbm._fluid_capacity_volumetric):
                    # Nesting is required: with the inner test alone, a leg with the
                    # outer flag OFF would still pick up the pore factor.
                    if ti.static(lbm._capvol_diffusivity_keeps_eps):
                        # 气相 alpha：D = k/(cp*rho*(1-solid))，即 alpha_g = k/(phi*rho*cp)
                        # == OF 气相 alpha（879 K 实测 3.744e-4 vs OF 3.809e-4 = 0.98x）。
                        D = k / (cp_f * ti.max(lbm.rho[i, j], EPS)
                                 * ti.max(1.0 - lbm.solid[i, j], EPS))
                    else:
                        # OPT-IN A/B ONLY (DSH_AX_CAPVOL_KEEPS_EPS=0): 1/eps TOO SLOW
                        # for this family (200 s leg: te50 84.2 -> 90.1 s).
                        D = k / (cp_f * ti.max(lbm.rho[i, j], EPS))
                else:
                    # Old all-gas capacity book (outer flag OFF): the capacity is
                    # cp*rho_lattice for the WHOLE cell, so the flux carries no pore
                    # factor either; self-consistent only with that book.
                    D = k / (cp_f * ti.max(lbm.rho[i, j], EPS))
                # A/B: pore tortuosity.  Direct attribute read, NOT getattr -- Taichi
                # 1.7.4 does not process a getattr argument and it could silently resolve
                # to a default (a no-op divisor); `_core.py` always defines it.
                if ti.static(lbm._ab_pore_tortuosity != 1.0):
                    D = D / ti.max(lbm._ab_pore_tortuosity, EPS)
        return ti.max(D, 1e-12)

    def reset_and_step_ab_scalar_sources(self):
        """Zero G_comp, then collide+scatter -- in TWO launches, on purpose.

        The scatter PUSHES populations into the NEIGHBOURS' G_comp, so a clear in the
        same parallel loop wipes populations already pushed (measured: a ~1/6-per-step
        energy sink on every scalar leg).  Taichi has no barrier inside a parallel
        loop, so the clear has to be its own launch (R10 deviation, registered: this
        entry is in no fusion group or stream list).
        """
        self.reset_scalar_G()
        self.step_ab_scalar_sources()

    @ti.kernel
    def step_ab_scalar_sources(self):
        """Collide + scatter ONLY.  G_comp must be zeroed by a PRIOR launch.

        A clear inside the same parallel loop races with the scatter, so callers run
        ``reset_scalar_G()`` (or ``pyro_inject_and_reset_scalar_G``) first.
        """
        self._fused_scalar_body(process=True, do_process=False, reset=False)

    @ti.kernel
    def reset_scalar_G(self):
        """Reset only - zero G_comp buffers without processing."""
        self._fused_scalar_body(process=True, do_process=True, reset=True)

    # MUST BE ti.func, NOT ti.kernel: Taichi forbids nested kernels (a @ti.kernel
    # calling another dies with TaichiSyntaxError); the three public entries stay
    # kernels.  Guard: tests/axisym/test_ax_fused_scalar_body_shape.py.
    @ti.func
    def _fused_scalar_body(self, process: ti.template(), do_process: ti.template(),
                           reset: ti.template()):
        """Internal fused body: optionally resets G_comp, optionally processes.

        ``reset`` is a compile-time template so a caller can get the clear WITHOUT
        the scatter in the same parallel loop; never pass ``reset=True`` together
        with ``do_process=False``.
        """
        for i, j in ti.ndrange(self.LBM.nr, self.LBM.nz):
            # Loop-level locals: unconditional on purpose -- the chemistry section
            # consumes t_phys OUTSIDE `if not do_process:`, and Taichi block-scopes
            # conditionally assigned names.
            r = self.LBM.r_field[i]
            u = self.LBM.v_raw[i, j]
            rho = self.LBM.rho[i, j]
            t_phys = self.LBM.t[None]

            # Zero G_comp first (from reset_scalar_G).  Compile-time gated:
            # this must NOT share a parallel loop with the scatter below.
            if ti.static(reset):
                if ti.static(self.LBM.temperature):
                    for s in ti.static(range(5)):
                        ti.static(self.LBM.TF_G_comp[s])[i, j] = 0.0
                        ti.static(self.LBM.TS_G_comp[s])[i, j] = 0.0
                if ti.static(self.LBM.chemistry):
                    for sp_idx in ti.static(range(len(self.LBM.sp_S))):
                        for s in ti.static(range(5)):
                            ti.static(self.LBM.sp_G_comp[sp_idx][s])[i, j] = 0.0

            if not do_process:

                # Temperature: TF (fluid, all cells)
                if ti.static(self.LBM.temperature):
                    if t_phys >= self.LBM.TF_delay[None]:
                        H_local = self._ab_scalar_read(i, j, self.LBM.TF_g_comp)
                        # sum(H)/r is the authoritative local temperature: boundary
                        # reflection and periodic wrapping preserve H, so the equilibrium
                        # stays exactly conservative.
                        S_local = self._ab_scalar_sum_H(H_local) / r
                        D_tf = self._fluid_diffusivity(
                            self.LBM.TF_v_ref + S_local * self.LBM.TF_v_scale, i, j
                        )
                        tau = ti.max(
                            3.0 * (D_tf * self.LBM.dt / self.LBM.dx**2) + 0.5,
                            TAU_MIN,
                        )
                        dS_tf = self.LBM.TF_dS[i, j]
                        H_collided = self._ab_scalar_collide(
                            H_local, S_local, u, tau, dS_tf, r, rho,
                            False, self.LBM.s_mrt_q5_TF,
                        )
                        # Per-link 精确交换修正(TF):把每根径向链的净交换 E=H1(i)-H3(i+1)
                        # 对齐到目标物理通量 F_des,记成 keep-at-home q3->q0 转移(守恒、
                        # funds-clamped);邻居 q1 从共享 pre-collision 缓冲复制。
                        if i >= 1:
                            im = i - 1
                            r_im = self.LBM.r_field[im]
                            S_nb = self._ab_scalar_sum_at(
                                ti.static(self.LBM.TF_g_comp), im, j) / r_im
                            u_nb = self.LBM.v_raw[im, j]
                            D_nb = self._fluid_diffusivity(
                                self.LBM.TF_v_ref + S_nb * self.LBM.TF_v_scale, im, j
                            )
                            tau_nb = ti.max(
                                3.0 * D_nb * self.LBM.dt / self.LBM.dx**2 + 0.5,
                                TAU_MIN,
                            )
                            H1c_nb = self._nb_exchange_q1(
                                im, j, S_nb, u_nb, tau_nb,
                                self.LBM.TF_dS[im, j],
                                ti.static(self.LBM.TF_g_comp), r_im,
                                False, 1.0, True, self.LBM.s_mrt_q5_TF,
                            )
                            d_lu = (tau - 0.5) / 3.0
                            u_face = 0.5 * (self.LBM.v_raw[i, j][0] + u_nb[0])
                            phi_face = 0.5 * (S_local + S_nb)
                            # FACE RADIUS MUST BE IN THE SAME UNITS AS H: H carries
                            # r_field = (i+0.5)*dx in METRES, so the face between cells
                            # i-1 and i is r_face = i*dx, NOT the bare index.
                            r_face = i * self.LBM.dx
                            # F_des 为精确柱坐标 FV 目标，booking 逐链实现之：{1,r,r²}
                            # 剖面精确、绝热 Bessel 衰减 err 3.2e-4。
                            F_des = (
                                -d_lu * r_face * (S_local - S_nb)
                                + u_face * r_face * phi_face
                            )
                            # Radial-FV substepping: substep 0 books 1/m of the target
                            # and removes the FULL natural exchange; substeps 1..m-1 add
                            # the rest from the refreshed field.  m=1 is bit-exact.
                            F_des *= 1.0 / self.LBM._scalar_substeps_TF[None]
                            delta = F_des - (H1c_nb - H_collided[3])
                            # 正性守卫(funds bound):q3-=delta, q0+=delta 后两池均不得负 =>
                            # delta∈[-H0,H3]；未守卫 min/max 会折到 -H0 并翻转符号（实测
                            # -158.7 K/20 步，守卫 +10.3 K）。单格 sum(H) 不变，逐链不守恒。
                            if H_collided[3] >= 0.0 and H_collided[0] >= 0.0:
                                delta = ti.min(delta, H_collided[3])
                                delta = ti.max(delta, -H_collided[0])
                            H_collided[3] -= delta
                            H_collided[0] += delta
                        self._ab_scalar_stream(i, j, H_collided, -1)
                if ti.static(self.LBM.temperature):
                    if t_phys >= self.LBM.TS_delay[None]:
                        if self.LBM.solid[i, j] > 0.0:
                            v_ts = ti.Vector([0.0, 0.0, 0.0])
                            H_local = self._ab_scalar_read(i, j, self.LBM.TS_g_comp)
                            S_local = self.LBM.TS_S[i, j]
                            # 碰撞前把输运分布归一化到 ΣH=r·TS_S：不匹配会让过弛豫(ω≈1.98)
                            # 漂移，吃掉交换/辐射注入（TS 冻结根因）。S 符号无约束，故 scale_g
                            # 不取 max(·,0)。OPEN ITEM: 定时应改为 ASSERTION。
                            sum_h = self._ab_scalar_sum_H(H_local)
                            if sum_h > EPS:
                                # State-to-macro 调和（1e-6 门限高于 f32 噪声 16×、远低于宏观
                                # 失配）：健康运行此分支实为 no-op（实测 +6.7e-9/步）。
                                scale_g = r * S_local / sum_h
                                if abs(scale_g - 1.0) > 1.0e-6:
                                    # Exact-sum booking: pin ΣH to r·TS_S by booking the
                                    # rounding residual into q0, so a snap cannot leak.
                                    snap_new = 0.0
                                    for q in ti.static(range(5)):
                                        H_local[q] = H_local[q] * scale_g
                                        snap_new += H_local[q]
                                    H_local[0] += (r * S_local) - snap_new
                            D_ts = self._solid_diffusivity(
                                self.LBM.TS_v_ref + S_local * self.LBM.TS_v_scale, i, j
                            )
                            tau = ti.max(
                                3.0 * (D_ts * self.LBM.dt / self.LBM.dx**2) + 0.5,
                                TAU_MIN,
                            )
                            dS_ts = self.LBM.TS_dS[i, j]
                            H_collided = self._ab_scalar_collide(
                                H_local, S_local, v_ts, tau, dS_ts, r, rho,
                                False, self.LBM.s_mrt_q5_TS,
                            )
                            # Per-link exact exchange correction (TF twin above).  TS is
                            # confined to solid cells, so only links whose left neighbour is
                            # solid book; a fixedValue wall is a real Dirichlet reservoir and
                            # DOES take part (skipping it over-weighted the wall carry).

                            # i_min = 1: the axis link (0,1) MUST carry the F_des booking,
                            # or the axis column self-heats on its own R4 exotherm.
                            if i >= 1:
                                if self.LBM.solid[i - 1, j] > 0.0:
                                    im = i - 1
                                    r_im = self.LBM.r_field[im]
                                    S_nb = self.LBM.TS_S[im, j]
                                    D_nb = self._solid_diffusivity(
                                        self.LBM.TS_v_ref + S_nb * self.LBM.TS_v_scale,
                                        im, j,
                                    )
                                    # Replica of the neighbour's ACTUAL collision tau
                                    # (3 D dt/dx^2 + 1/2, TAU_MIN floor only).
                                    tau_nb = ti.max(
                                        3.0 * D_nb * self.LBM.dt / self.LBM.dx**2 + 0.5,
                                        TAU_MIN,
                                    )
                                    H1c_nb = self._nb_exchange_q1(
                                        im, j, S_nb, ti.Vector([0.0, 0.0, 0.0]),
                                        tau_nb, self.LBM.TS_dS[im, j],
                                        ti.static(self.LBM.TS_g_comp), r_im,
                                        False, 1.0, True, self.LBM.s_mrt_q5_TS,
                                    )
                                    # diffusion compensation: F_des carries the PHYSICAL
                                    # diffusivity; this removes the over-relaxed difference.
                                    d_lu = D_ts * self.LBM.dt / self.LBM.dx**2
                                    # r_face = i*dx, no extra metric factor (TF twin).  The
                                    # axis link (0,1) is CLOSED: same-step delivery is the pure
                                    # collision output H1c_nb; patching it was REVERTED.
                                    F_des = -d_lu * (i * self.LBM.dx) * (S_local - S_nb)
                                    # Radial-FV substepping (TF twin): substep 0 books
                                    # F_des/m; the others add the rest.  m=1 bit-exact.
                                    F_des *= 1.0 / self.LBM._scalar_substeps_TS[None]
                                    delta = F_des - (H1c_nb - H_collided[3])
                                    # Positivity guard (see the TF site): TS keeps
                                    # negative H, so it is the field the guard was found on.
                                    if H_collided[3] >= 0.0 and H_collided[0] >= 0.0:
                                        delta = ti.min(delta, H_collided[3])
                                        delta = ti.max(delta, -H_collided[0])
                                    H_collided[3] -= delta
                                    H_collided[0] += delta
                            self._ab_scalar_stream(i, j, H_collided, -2)
                        else:
                            # Solid=0: TS is not transported, but the stored field is
                            # preserved or macro recovery reads a reset buffer.
                            S_local = self.LBM.TS_S[i, j]
                            for q in ti.static(range(5)):
                                H_val = r * self.LBM.w5[q] * S_local
                                ti.static(self.LBM.TS_g_comp[q])[i, j] = H_val
                                ti.static(self.LBM.TS_G_comp[q])[i, j] = H_val
                            # Keep TS_S authoritative for a non-solid cell.
                            self.LBM.TS_S[i, j] = S_local
                if ti.static(self.LBM.chemistry):
                    if t_phys >= self.LBM.chemistry_field_delay[None]:
                        for sp_idx in ti.static(range(len(self.LBM.sp_S))):
                            if self.LBM.solid[i, j] < 1.0:
                                H_local = self._ab_scalar_read(
                                    i, j, ti.static(self.LBM.sp_g_comp[sp_idx])
                                )
                                # Hoisted once per species: the collide, its rounding
                                # compensation and the booking all need ΣH.
                                in_sum_H = self._ab_scalar_sum_H(H_local)
                                S_local = self.LBM.sp_S[sp_idx][i, j]
                                dS_species = self.LBM.sp_dS[sp_idx][i, j]
                                if self.LBM._chem_source_active[None] == 0:
                                    dS_species = 0.0
                                tau = (
                                    3.0
                                    * (
                                        ti.static(
                                            self.LBM.sp__D[
                                                ti.static(self.LBM._nonfix_sp_idx[sp_idx])
                                            ]
                                        )
                                        * self.LBM.dt
                                        / self.LBM.dx**2
                                    )
                                    + 0.5
                                )
                                tau = ti.max(tau, TAU_MIN)
                                H_collided = self._ab_scalar_collide(
                                    H_local, S_local, u, tau,
                                    dS_species, r, rho,
                                    True, ti.static(self.LBM.sp_s_mrt_q5[sp_idx]),
                                )
                                if ti.static(self.LBM.species_diffusion_form == "mass_fraction"):
                                    # Fraction-form flux correction (2D form ported): adds the
                                    # (1-ω/2)*w5*Y*(e_z*dz rho)*r post-collision source -- the z part
                                    # of rho*D*nabla Y only; the radial part is owned by the F_des
                                    # booking below (double counting blew tar inventory to 1e26).
                                    omega_mf = 1.0 / tau
                                    grad_rho_z = self._species_density_gradient(i, j)[1]
                                    for q in ti.static(range(5)):
                                        H_collided[q] += ((1.0 - 0.5 * omega_mf)
                                                          * self.LBM.w5[q] * S_local
                                                          * (self.LBM.e5[q][1] * grad_rho_z) * r)
                                # Per-link exact exchange correction (TF twin above).  Species
                                # flavour: capped omega, absolute-concentration equilibrium, FOLD-AWARE
                                # replica; booked on ALL links i >= 1 (mass is the law for species).
                                if i >= 1:
                                    if self.LBM.solid[i - 1, j] < 1.0:
                                        im = i - 1
                                        r_im = self.LBM.r_field[im]
                                        S_nb = self._ab_scalar_sum_at(
                                            ti.static(self.LBM.sp_g_comp[sp_idx]),
                                            im, j) / r_im
                                        u_nb = self.LBM.v_raw[im, j]
                                        D_sp = ti.static(
                                            self.LBM.sp__D[
                                                ti.static(self.LBM._nonfix_sp_idx[sp_idx])
                                            ]
                                        )
                                        tau_nb = ti.max(
                                            3.0 * D_sp * self.LBM.dt / self.LBM.dx**2 + 0.5,
                                            TAU_MIN,
                                        )
                                        H1c_nb = self._nb_exchange_q1(
                                            im, j, S_nb, u_nb, tau_nb,
                                            self.LBM.sp_dS[sp_idx][im, j],
                                            ti.static(self.LBM.sp_g_comp[sp_idx]), r_im,
                                            False, 1.0, False,
                                            ti.static(self.LBM.sp_s_mrt_q5[sp_idx]),
                                        )
                                        omega_eff = 1.0 / tau_nb
                                        d_lu = (1.0 / omega_eff - 0.5) / 3.0
                                        # Same SigmaH/r the collide computed and discarded; H_local
                                        # is not mutated, so this is hoisted, not re-derived.
                                        phi_here20 = in_sum_H / r
                                        u_face = 0.5 * (
                                            self.LBM.v_raw[i, j][0] + u_nb[0]
                                        )
                                        phi_face = 0.5 * (phi_here20 + S_nb)
                                        # r_face = i*dx (metres), same units as H = r_field*phi.
                                        r_face = i * self.LBM.dx
                                        # Correct lattice FV flux, no extra metric factor (TF twin).
                                        F_des = (
                                            -d_lu * r_face * (phi_here20 - S_nb)
                                            + u_face * r_face * phi_face
                                        )
                                        if ti.static(self.LBM.species_diffusion_form == "mass_fraction"):
                                            # Fraction-form radial flux: -D*grad(phi) ->
                                            # -D*(grad(phi) - Y*grad(rho)); the Y_face*drho term makes a
                                            # uniform-composition field flux-free under grad(rho).
                                            Y_face = 0.5 * (
                                                phi_here20 / ti.max(rho, EPS)
                                                + S_nb / ti.max(self.LBM.rho[im, j], EPS))
                                            F_des += d_lu * r_face * Y_face * (
                                                rho - self.LBM.rho[im, j])
                                        # Radial-FV substepping (TF twin): substep 0 books
                                        # F_des/m; the others add the rest.  m=1 bit-exact.
                                        F_des *= 1.0 / self.LBM._scalar_substeps_SP[None]
                                        delta = F_des - (H1c_nb - H_collided[3])
                                        # Same guard as the TF/TS sites: species fold to
                                        # non-negative, so this is written for uniformity.
                                        if H_collided[3] >= 0.0 and H_collided[0] >= 0.0:
                                            delta = ti.min(delta, H_collided[3])
                                            delta = ti.max(delta, -H_collided[0])
                                        # FCT-style limiter: bound the correction to a fraction of the local pool.
                                        H_collided[3] -= delta
                                        H_collided[0] += delta
                                self._ab_scalar_stream(i, j, H_collided, sp_idx)

    # Radial-FV substepping (explicit-CFL window of the exchange closure): the
    # closure is an explicit FV operator, stable only for d_lu <= 1/4, so the radial
    # update splits into m = ceil(4*d_lu) substeps (substep 0 is the fused booking).
    @ti.func
    def _emissivity_local(self, i, j, TS_phys):
        """Per-cell emissivity: the stored field, or the UDF of the local physical
        temperature (config: emissivity as a formula string, Park Eq.15 family)."""
        e = self.LBM.TS_emissivity[i, j]
        if ti.static(self.LBM.emis_udf_on):
            e = self.LBM.TS_emis_udf(TS_phys)
        return e

    @ti.func
    def _substep_face_flux_TF(self, i, j):
        """One-substep TF face flux on radial link (i-1, i).

        Same expression, buffer and guards as the fused booking's F_des, divided by
        the substep count; BOTH endpoint cells evaluate it on the same pre-substep
        buffer, so the books cancel bitwise.  MIXED-m GATE: returns 0 once the
        standalone substep index reaches this family's own m.
        """
        F = 0.0
        if self.LBM._scalar_substep_index[None] < self.LBM._scalar_substeps_TF[None]:
            if i >= 1:
                r_i = self.LBM.r_field[i]
                r_im = self.LBM.r_field[i - 1]
                S_i = self._ab_scalar_sum_at(
                    ti.static(self.LBM.TF_G_comp), i, j) / r_i
                S_im = self._ab_scalar_sum_at(
                    ti.static(self.LBM.TF_G_comp), i - 1, j) / r_im
                D_i = self._fluid_diffusivity(
                    self.LBM.TF_v_ref + S_i * self.LBM.TF_v_scale, i, j
                )
                tau_i = ti.max(
                    3.0 * D_i * self.LBM.dt / self.LBM.dx**2 + 0.5, TAU_MIN
                )
                d_lu = (tau_i - 0.5) / 3.0
                u_face = 0.5 * (
                    self.LBM.v_raw[i, j][0] + self.LBM.v_raw[i - 1, j][0]
                )
                phi_face = 0.5 * (S_i + S_im)
                # r_face = i*dx in metres, same units as H (TF twin above).
                r_face = i * self.LBM.dx
                F = (
                    -d_lu * r_face * (S_i - S_im)
                    + u_face * r_face * phi_face
                ) / self.LBM._scalar_substeps_TF[None]
        return F

    @ti.func
    def _substep_face_flux_TS(self, i, j):
        """One-substep TS face flux on radial link (i-1, i) (TF twin above).

        TS flavour: no advection, solid-masked links, physical d_lu, and the field
        read from the transported SigmaH (the stored TS_S is stale within a substep
        sequence).  MIXED-m GATE (TF twin): returns 0 once TS's own m is reached --
        without it a family with m=1 took a FULL second F_des (doubled diffusivity).
        """
        F = 0.0
        if self.LBM._scalar_substep_index[None] < self.LBM._scalar_substeps_TS[None]:
            if i >= 1:
                if self.LBM.solid[i, j] > 0.0:
                    if self.LBM.solid[i - 1, j] > 0.0:
                        r_i = self.LBM.r_field[i]
                        r_im = self.LBM.r_field[i - 1]
                        S_i = self._ab_scalar_sum_at(
                            ti.static(self.LBM.TS_G_comp), i, j) / r_i
                        S_im = self._ab_scalar_sum_at(
                            ti.static(self.LBM.TS_G_comp), i - 1, j) / r_im
                        D_i = self._solid_diffusivity(
                            self.LBM.TS_v_ref + S_i * self.LBM.TS_v_scale, i, j
                        )
                        d_lu = D_i * self.LBM.dt / self.LBM.dx**2
                        F = (
                            -d_lu
                            * (i * self.LBM.dx)
                            * (S_i - S_im)
                        ) / self.LBM._scalar_substeps_TS[None]
        return F

    @ti.func
    def _substep_face_flux_sp(self, i, j, sp_idx: ti.template()):
        """One-substep species face flux on radial link (i-1, i) (TF twin).

        Species flavour: capped omega, absolute-concentration field from SigmaH, and
        the fused guard set (every radial link booked, fluid-or-partial on BOTH
        sides).  MIXED-m GATE (TF twin above).
        """
        F = 0.0
        if self.LBM._scalar_substep_index[None] < self.LBM._scalar_substeps_SP[None]:
            if i >= 1:
                if self.LBM.solid[i, j] < 1.0:
                    if self.LBM.solid[i - 1, j] < 1.0:
                        r_i = self.LBM.r_field[i]
                        r_im = self.LBM.r_field[i - 1]
                        S_i = self._ab_scalar_sum_at(
                            ti.static(self.LBM.sp_G_comp[sp_idx]), i, j) / r_i
                        S_im = self._ab_scalar_sum_at(
                            ti.static(self.LBM.sp_G_comp[sp_idx]), i - 1,
                            j) / r_im
                        D_sp = ti.static(
                            self.LBM.sp__D[
                                ti.static(self.LBM._nonfix_sp_idx[sp_idx])
                            ]
                        )
                        tau_i = ti.max(
                            3.0 * D_sp * self.LBM.dt / self.LBM.dx**2 + 0.5,
                            TAU_MIN,
                        )
                        omega_eff = 1.0 / tau_i
                        d_lu = (1.0 / omega_eff - 0.5) / 3.0
                        u_face = 0.5 * (
                            self.LBM.v_raw[i, j][0]
                            + self.LBM.v_raw[i - 1, j][0]
                        )
                        phi_face = 0.5 * (S_i + S_im)
                        r_face = i * self.LBM.dx
                        F = (
                            -d_lu * r_face * (S_i - S_im)
                            + u_face * r_face * phi_face
                        )
                        if ti.static(self.LBM.species_diffusion_form == "mass_fraction"):
                            # Fraction-form radial flux: the substep twin of the fused
                            # booking's F_des extension, -D*grad(phi) -> -D*(grad(phi) - Y*grad(rho)).
                            rho_i = self.LBM.rho[i, j]
                            rho_im = self.LBM.rho[i - 1, j]
                            Y_face = 0.5 * (S_i / ti.max(rho_i, EPS)
                                            + S_im / ti.max(rho_im, EPS))
                            F += d_lu * r_face * Y_face * (rho_i - rho_im)
                        F = F / self.LBM._scalar_substeps_SP[None]
        return F

    @ti.kernel
    def _radial_substep_flux_pass(self):
        """Substep pass 1/2: per-cell divergence of the substepped face fluxes.

        Read-only: each face flux is computed twice (once per endpoint cell) from the
        same untouched buffer, so the books cancel bitwise and the scalar sum is
        conserved exactly; booking waits for pass 2 (a fused read+book pass would race).
        The rest-pool clamp is the positivity floor of the explicit FV substep --
        unreachable when m == 1, unmeasured when m > 1.
        """
        for i, j in ti.ndrange(self.LBM.nr, self.LBM.nz):
            if ti.static(self.LBM.temperature):
                dH_tf = 0.0
                if i >= 1:
                    dH_tf += self._substep_face_flux_TF(i, j)
                if i + 1 <= self.LBM.nr - 1:
                    dH_tf -= self._substep_face_flux_TF(i + 1, j)
                pool_tf = ti.static(self.LBM.TF_G_comp[0])[i, j]
                if dH_tf < -pool_tf:
                    dH_tf = -pool_tf
                self.LBM._scalar_substep_dH_TF[i, j] = dH_tf
                dH_ts = 0.0
                if i >= 1:
                    dH_ts += self._substep_face_flux_TS(i, j)
                if i + 1 <= self.LBM.nr - 1:
                    dH_ts -= self._substep_face_flux_TS(i + 1, j)
                pool_ts = ti.static(self.LBM.TS_G_comp[0])[i, j]
                if dH_ts < -pool_ts:
                    dH_ts = -pool_ts
                self.LBM._scalar_substep_dH_TS[i, j] = dH_ts
            if ti.static(self.LBM.chemistry):
                for sp_idx in ti.static(range(len(self.LBM.sp_S))):
                    dH_sp = 0.0
                    if i >= 1:
                        dH_sp += self._substep_face_flux_sp(i, j, sp_idx)
                    if i + 1 <= self.LBM.nr - 1:
                        dH_sp -= self._substep_face_flux_sp(i + 1, j, sp_idx)
                    pool_sp = ti.static(self.LBM.sp_G_comp[sp_idx][0])[i, j]
                    if dH_sp < -pool_sp:
                        dH_sp = -pool_sp
                    ti.static(self.LBM._sp_substep_dH[sp_idx])[i, j] = dH_sp

    @ti.kernel
    def _radial_substep_book_pass(self):
        """Substep pass 2/2: book the pass-1 divergence into the rest slots (race-free:
        each cell touches only its own scratch and rest population)."""
        for i, j in ti.ndrange(self.LBM.nr, self.LBM.nz):
            if ti.static(self.LBM.temperature):
                ti.static(self.LBM.TF_G_comp[0])[i, j] += (
                    self.LBM._scalar_substep_dH_TF[i, j]
                )
                ti.static(self.LBM.TS_G_comp[0])[i, j] += (
                    self.LBM._scalar_substep_dH_TS[i, j]
                )
            if ti.static(self.LBM.chemistry):
                for sp_idx in ti.static(range(len(self.LBM.sp_S))):
                    ti.static(self.LBM.sp_G_comp[sp_idx][0])[i, j] += (
                        ti.static(self.LBM._sp_substep_dH[sp_idx])[i, j]
                    )

    @ti.func
    def _stream_H_TF(self, q: ti.template(), ni, nj, H_val):
        """Stream TF volumetric D2Q5 scalar. q is compile-time. Clamps radial+axial coord."""
        lbm = self.LBM
        nj = ti.max(0, ti.min(lbm.nz - 1, nj))
        ni = ti.max(0, ti.min(lbm.nr - 1, ni))
        ti.static(lbm.TF_G_comp[q])[ni, nj] += H_val

    @ti.func
    def _stream_H_TS(self, q: ti.template(), ni, nj, H_val):
        """Stream TS volumetric D2Q5 scalar. q is compile-time. Clamps radial+axial coord."""
        lbm = self.LBM
        nj = ti.max(0, ti.min(lbm.nz - 1, nj))
        ni = ti.max(0, ti.min(lbm.nr - 1, ni))
        ti.static(lbm.TS_G_comp[q])[ni, nj] += H_val

    @ti.func
    def _stream_H_sp(self, q: ti.template(), ni, nj, H_val, sp_idx: ti.template()):
        """Stream species volumetric D2Q5 scalar. Clamps radial+axial coord."""
        lbm = self.LBM
        nj = ti.max(0, ti.min(lbm.nz - 1, nj))
        ni = ti.max(0, ti.min(lbm.nr - 1, ni))
        ti.static(lbm.sp_G_comp[sp_idx][q])[ni, nj] += H_val

    @ti.func
    def _reseed_scalar_face(self, g_comp: ti.template(), bc_val: ti.template(),
                            ii, jj, r, S):
        """Re-seed one BC face's g_comp from its S field (u=0 equilibrium).

        bc_val is a compile-time BC enum; only fixedValue / zeroGradient faces are
        reseeded.  AA mode: alternate substeps read LR[q] in place and elsewhere
        neighbours read q, so BOTH layouts must carry the equilibrium (writing only
        q starved the in-place substep and gave an exponential T profile).
        """
        if ti.static(bc_val == BC.fixedValue or bc_val == BC.zeroGradient):
            for q in ti.static(range(5)):
                val = r * self.LBM.w5[q] * S
                ti.static(g_comp[q])[ii, jj] = val
                if ti.static(self.LBM.streaming_model == STREAMING_MODEL.AA):
                    # mirror into the reversed slot (AA in-place substep reads LR)
                    ti.static(g_comp[_D2Q5_LR[q]])[ii, jj] = val

    @ti.func
    def _open_z_face_factor(self, e_z: ti.template(), u):
        """The invariant factor of the equilibrium population that can only arrive from
        OUTSIDE at a directed-open z face -- the single definition of it.

        'e_z' is the signed axial direction of that slot (+1 at z-min, -1 at z-max),
        so the factor is the full D2Q5 equilibrium factor
        '(1 + 3 e_z u_z + 4.5 (e_z u_z)^2 - 1.5 u.u)' (parity asserted by
        tests/axisym/test_ax_open_z_scalar_closure_order.py).  Return the FACTOR,
        not the whole term: H and the macro book multiply in different orders.
        No positivity rectifier -- max(val, 0) turns a negative rebuild into an
        injection whenever |u_z| > 1/3.
        """
        eu = ti.static(e_z) * u[1]
        invar = 1.0 + 3.0 * eu
        # 二阶项不是选项：一阶的话碰撞仍向完整 D2Q5 平衡松弛，差额就是边界格上
        # 每步 O(Ma²) 的标量源（实测面亏空 −8.55 → −2.73 K @15 s）。
        invar += 4.5 * eu * eu - 1.5 * (u[0] * u[0] + u[1] * u[1])
        return invar

    @ti.func
    def _open_z_scalar_missing(self, g_comp: ti.template(), i, j, r, phi, u,
                               q_miss: ti.template()):
        """Transparent open-face closure: rebuild ONLY the population that arrives from
        outside, as the equilibrium 'r*w_q*phi*(1 + 3 e_z*u_z + ...)' at the face state.

        Populations that arrived from inside are untouched, so the advective drift
        survives to stream out; the rebuilt slot against the arriving one gives a face
        flux of 'r*phi*u_z' (the macroscopic advective flux), while the full-column
        isotropic reseed it replaces imports 'w*r*phi' per step regardless of velocity.
        Readings: tests/axisym/test_ax_scalar_open_outflow.py.  No positivity rectifier.
        """
        e_z = ti.static(1.0 if q_miss == 2 else -1.0)
        val = r * self.LBM.w5[q_miss] * phi * self._open_z_face_factor(e_z, u)
        ti.static(g_comp[q_miss])[i, j] = val
        if ti.static(self.LBM.streaming_model == STREAMING_MODEL.AA):
            # AA 的原地子步读反序布局，两个槽都要写（同 `_reseed_scalar_face`）。
            ti.static(g_comp[_D2Q5_LR[q_miss]])[i, j] = val

    @ti.kernel
    def sync_scalar_g_at_boundary(self):
        """Sync g_comp at BC cells to equilibrium (conserves heat / species mass).

        Without it a BC overwrite of S leaves a stale g_comp behind and the
        over-relaxation (omega > 1) amplifies the mismatch into exponential growth at
        wall/axis corners.  Chemistry: every non-FIX species is re-seeded at
        zeroGradient / fixedValue faces from the post-BC S field (u = 0 equilibrium),
        which makes the wall a conservative no-flux emitter instead of a source.
        """
        lbm = self.LBM
        nr = lbm.nr
        nz = lbm.nz
        # 定向开口 z 面：输运标量的闭合是「只重建域外到达的那一个种群」，不是
        # 整列各向同性重播种（见 `_open_z_scalar_missing`）。判据逐标量：
        # 面是流向的开口面 **且该标量在此面是 zeroGradient**。fixedValue 是真
        # 水库，仍走整列重播种。TS 不走这条（它被约束在固相里，从不跨开口面）。
        zmin_directed = ti.static(int(lbm.bc[2]) in _Z_FACE_DIRECTED)
        zmax_directed = ti.static(int(lbm.bc[3]) in _Z_FACE_DIRECTED)
        tf_zmin_open = ti.static(zmin_directed and lbm.bc_TF[2] == BC.zeroGradient)
        tf_zmax_open = ti.static(zmax_directed and lbm.bc_TF[3] == BC.zeroGradient)
        if ti.static(lbm.temperature):
            for i, j in ti.ndrange(nr, nz):
                # Every branch below writes only on the perimeter (i in {0, nr-1}
                # or j in {0, nz-1}); an interior cell does nothing.  Skipping it
                # is exact and avoids the r_field read for the whole interior.
                if i != 0 and i != nr - 1 and j != 0 and j != nz - 1:
                    continue
                r = lbm.r_field[i]
                if i == 0:
                    # The axis is a symmetry plane, not a thermal Dirichlet boundary:
                    # reseeding it deleted the energy of its finite-volume annulus.
                    pass
                if i == nr - 1:
                    # Re-seeding an axisymmetric zero-gradient wall from S replaces its
                    # transported H by an equilibrium value and leaks; only Dirichlet
                    # faces need it (no-flux faces are handled linkwise in streaming).
                    self._reseed_scalar_face(
                        lbm.TF_g_comp, BC.fixedValue if ti.static(lbm.bc_TF[1] == BC.fixedValue) else BC.periodic, nr - 1, j, r,
                        lbm.TF_S[nr - 1, j])
                    self._reseed_scalar_face(
                        lbm.TS_g_comp, BC.fixedValue if ti.static(lbm.bc_TS[1] == BC.fixedValue) else BC.periodic, nr - 1, j, r,
                        lbm.TS_S[nr - 1, j])
                if j == 0:
                    if ti.static(tf_zmin_open):
                        # The only population a z-min face cannot get from inside is +z.
                        self._open_z_scalar_missing(
                            lbm.TF_g_comp, i, 0, r, lbm.TF_S[i, 0],
                            lbm.v_raw[i, 0], 2)
                    else:
                        self._reseed_scalar_face(
                            lbm.TF_g_comp, BC.fixedValue if ti.static(lbm.bc_TF[2] == BC.fixedValue) else BC.periodic, i, 0, r, lbm.TF_S[i, 0])
                    self._reseed_scalar_face(
                        lbm.TS_g_comp, BC.fixedValue if ti.static(lbm.bc_TS[2] == BC.fixedValue) else BC.periodic, i, 0, r, lbm.TS_S[i, 0])
                if j == nz - 1:
                    if ti.static(tf_zmax_open):
                        # ... and at z-max the -z one.  TF_S is the cell's own recovered
                        # macro: apply_scalar_BC skips the zeroGradient mirror there.
                        self._open_z_scalar_missing(
                            lbm.TF_g_comp, i, nz - 1, r, lbm.TF_S[i, nz - 1],
                            lbm.v_raw[i, nz - 1], 4)
                    else:
                        self._reseed_scalar_face(
                            lbm.TF_g_comp, BC.fixedValue if ti.static(lbm.bc_TF[3] == BC.fixedValue) else BC.periodic, i, nz - 1, r,
                            lbm.TF_S[i, nz - 1])
                    self._reseed_scalar_face(
                        lbm.TS_g_comp, BC.fixedValue if ti.static(lbm.bc_TS[3] == BC.fixedValue) else BC.periodic, i, nz - 1, r,
                        lbm.TS_S[i, nz - 1])
        if ti.static(lbm.chemistry):
            for i, j in ti.ndrange(nr, nz):
                # Same perimeter argument as the temperature loop above: the
                # interior writes nothing, yet it would still sum 5 g_comp
                # values per species into phi_own.  Skip before that work.
                if i != 0 and i != nr - 1 and j != 0 and j != nz - 1:
                    continue
                r = lbm.r_field[i]
                for sp_idx, sp_obj in ti.static(zip(range(len(lbm.sp_S)), lbm._sp_BC_map)):
                    # Re-seed g_comp from the boundary cell's OWN absolute concentration
                    # (Sigma g_comp / r), so the re-seed PRESERVES the cell's mass; using
                    # the post-BC fraction S was a mass source (+0.5%/60 steps probe).
                    phi_own = 0.0
                    for s in ti.static(range(5)):
                        phi_own += ti.static(lbm.sp_g_comp[sp_idx][s])[i, j]
                    phi_own *= 1.0 / r
                    # 逐物种判据：值型 BC（fixedValue）走整列重播种，只有
                    # zeroGradient 才走透明通量闭合。
                    sp_zmin_open = ti.static(
                        zmin_directed and sp_obj.BC[2] == BC.zeroGradient)
                    sp_zmax_open = ti.static(
                        zmax_directed and sp_obj.BC[3] == BC.zeroGradient)
                    if i == 0 and j == nz - 1 and ti.static(sp_zmax_open):
                        # 轴-出口角的 ZH 闭合：轴行此前被下面的 `elif i != 0` 挡在所有 z 面
                        # 闭合外，而 (0, nz-1) 的 q4 没有流送写入者 ⇒ 慢质量汇。
                        self._open_z_scalar_missing(
                            lbm.sp_g_comp[sp_idx], 0, nz - 1, r,
                            lbm.rho[0, nz - 1] * lbm.sp_S[sp_idx][0, nz - 1],
                            lbm.v_raw[0, nz - 1], 4)
                    elif i == 0 and j == 0 and ti.static(sp_zmin_open):
                        # 轴-入口角同款（q2）。
                        self._open_z_scalar_missing(
                            lbm.sp_g_comp[sp_idx], 0, 0, r,
                            lbm.rho[0, 0] * lbm.sp_S[sp_idx][0, 0],
                            lbm.v_raw[0, 0], 2)
                    elif i != 0:
                        # The axis row keeps its from-S reseed exclusion: it is a symmetry
                        # plane, not a boundary.  ZH-governed corner cells (wall x open z
                        # face) skip the wall reseed: it wrote all 5 slots from a PRE-patch
                        # phi_own (5/6*phi), so q0..q3 stayed 1/6 short (a constant sink).
                        zh_governs_corner = (
                            (j == nz - 1 and ti.static(sp_zmax_open))
                            or (j == 0 and ti.static(sp_zmin_open))
                        ) and ti.static(sp_obj.BC[1] != BC.fixedValue)
                        # FixedValue faces are a REAL reservoir: the reseed source is the
                        # PRESCRIBED value (sp_bc_val), not the cell's own inventory -- the
                        # own-inventory replay made the inlet zero-penetration.
                        if i == nr - 1 and not zh_governs_corner:
                            S_wall = phi_own
                            if ti.static(sp_obj.BC[1] == BC.fixedValue):
                                S_wall = lbm.rho[i, j] * lbm.sp_bc_val[sp_idx][1]
                            self._reseed_scalar_face(
                                lbm.sp_g_comp[sp_idx], sp_obj.BC[1], nr - 1, j, r,
                                S_wall)
                        if j == 0:
                            if ti.static(sp_zmin_open):
                                self._open_z_scalar_missing(
                                    lbm.sp_g_comp[sp_idx], i, 0, r,
                                    lbm.rho[i, 0] * lbm.sp_S[sp_idx][i, 0],
                                    lbm.v_raw[i, 0], 2)
                            else:
                                S_in = phi_own
                                if ti.static(sp_obj.BC[2] == BC.fixedValue):
                                    S_in = lbm.rho[i, 0] * lbm.sp_bc_val[sp_idx][2]
                                self._reseed_scalar_face(
                                    lbm.sp_g_comp[sp_idx], sp_obj.BC[2], i, 0, r,
                                    S_in)
                        if j == nz - 1:
                            if ti.static(sp_zmax_open):
                                # Transparent open outlet: rebuild ONLY the -z incoming
                                # slot from the face state (mirror skipped there).
                                self._open_z_scalar_missing(
                                    lbm.sp_g_comp[sp_idx], i, nz - 1, r,
                                    lbm.rho[i, nz - 1] * lbm.sp_S[sp_idx][i, nz - 1],
                                    lbm.v_raw[i, nz - 1], 4)
                            else:
                                S_out = phi_own
                                if ti.static(sp_obj.BC[3] == BC.fixedValue):
                                    S_out = lbm.rho[i, nz - 1] * lbm.sp_bc_val[sp_idx][3]
                                self._reseed_scalar_face(
                                    lbm.sp_g_comp[sp_idx], sp_obj.BC[3], i, nz - 1, r,
                                    S_out)
                    else:
                        # Axis row: the from-S reseed exclusion stands for zeroGradient; a
                        # fixedValue inlet IS a real boundary, so the reservoir feeds it.
                        if j == 0:
                            if ti.static(sp_zmin_open):
                                self._open_z_scalar_missing(
                                    lbm.sp_g_comp[sp_idx], 0, 0, r,
                                    lbm.rho[0, 0] * lbm.sp_S[sp_idx][0, 0],
                                    lbm.v_raw[0, 0], 2)
                            elif ti.static(sp_obj.BC[2] == BC.fixedValue):
                                self._reseed_scalar_face(
                                    lbm.sp_g_comp[sp_idx], sp_obj.BC[2], 0, 0, r,
                                    lbm.rho[0, 0] * lbm.sp_bc_val[sp_idx][2])


    @ti.func
    def _fluid_capacity_model(self, T_phys):
        """Fluid specific heat capacity (J/kgK) -- CONSTANT / POLYNOMIAL / NASA7.

        Thin delegate to the module-level ``fluid_capacity_model``, which the
        reaction-heat routing also reads: one cp per phase, so exchange and reaction
        heat cannot normalise two different cps.
        """
        return fluid_capacity_model(self.LBM, T_phys)

    @ti.func
    def _fluid_capacity(self, T_phys, i, j):
        """Thin method wrapper -- see the module-level `fluid_capacity`."""
        return fluid_capacity(self.LBM, T_phys, i, j)

    @ti.func
    def _interface_exchange_energy(self, ig, jg, is_, js):
        """气-固内界面交换热量（每弧度, J），正 = 气相放热、固相吸热。

        返回 ``(q, C_gas, C_solid)``：q 是这一步真正搬运的能量，C_* 是两侧的
        控制体积热容（J/K，同样每弧度）。调用方各自用**自己那一侧**的容量
        换 dS：气侧 ``TF_dS -= q/C_gas/TF_v_scale``，固侧
        ``TS_dS += q/C_solid/TS_v_scale``。两个角色传的 (ig,jg,is_,js) 完全
        相同、表达式相同，所以 q 逐位相同 ⇒ 两侧账本严格抵消（浮动点里
        (Tg−Ts) 与 (Ts−Tg) 也逐位反对称）。

        几何：面在气格中心与固格中心之间，径向面 ``A = 2π·r_f·dx`` 取
        ``r_f = (r_g+r_s)/2``，轴向面 ``A = 2π·r_g·dx``；控制体积
        ``V = 2π·r·dx²``（与 H = r·g 的环体积约定一致，2π 在 q/C 里对消，
        所以这里全程按「每弧度」写，不带 2π）。

        h 缺省 = ``2·k_g/dx``：气侧半格导热。这不是「一个换热系数」，而是
        界面无附加接触热阻时的共轭极限——气侧热阻只有 dx/2，固相 1 mm 石英
        （k≈1.4）在同 dx 下只占 2%，所以串/并联电阻的合成值就是 2k_g/dx
        （101 vs 103 W/(m²K)）。``flowProperties.solidInterfaceH`` 给数值时改用它。
        """
        lbm = self.LBM
        dx = lbm.dx
        r_g = lbm.r_field[ig]
        r_s = lbm.r_field[is_]
        a2 = r_g * dx
        if ig != is_:
            a2 = 0.5 * (r_g + r_s) * dx
        Tg = lbm.TF_v_ref + lbm.TF_S[ig, jg] * lbm.TF_v_scale
        Ts = lbm.TS_v_ref + lbm.TS_S[is_, js] * lbm.TS_v_scale
        c_g = self._fluid_capacity(Tg, ig, jg) * (r_g * dx * dx)
        c_s = (
            solid_capacity_model(lbm, Ts, is_, js)
            * ti.max(lbm.rhos[is_, js], lbm.tol)
            * (r_s * dx * dx)
        )
        # 缺省 auto = 气侧半格导热 2*k_g/dx（k_g = alpha_g * rho*cp）。
        # 注意 `h = <python float>` 这种**普通赋值**是必须的：把数值放进
        # `ti.static(...)` 的 else 分支再赋给 h，实测 h 会静默变成 0
        # （fixture 上 flux=True 时 TSdS 恒为 0，auto 臂正常）。
        h = 2.0 * self._fluid_diffusivity(Tg, ig, jg) * self._fluid_capacity(
            Tg, ig, jg) / dx
        if ti.static(lbm._solid_gas_h > 0.0):
            h = lbm._solid_gas_h + 0.0
        else:
            if ti.static(lbm._solid_interface_series):
                # OI-15 `series` mode: add the solid half-cell resistance, so
                # h = 2*k_g*k_s/(dx*(k_g+k_s)); the default `gas` is the k_s->inf limit and
                # stays bit-identical (compile-time switch, no runtime branch). An explicit
                # `flowProperties.solidInterfaceH` wins over both (checked above).
                h *= series_interface_factor(
                    self._fluid_diffusivity(Tg, ig, jg)
                    * self._fluid_capacity(Tg, ig, jg),
                    self._solid_conductivity(Ts, is_, js),
                )
        q = analytic_exchange_heat(Tg - Ts, h * a2, lbm.dt, c_g, c_s)
        return ti.Vector([q, c_g, c_s])

    @ti.kernel
    def apply_solid_zone_temperature(self):
        """solid>=1 的内部几何取**环境温度**（= r=R 壁的热边界，含 ramp）。

        为什么需要：1mm 石英锥/环隙在炉温里靠自身导热响应的时间是
        L²/alpha_s = (20e-3)²/2.17e-7 ≈ 1800 s，而算例只跑 100 s 量级 ——
        不给这个边界，锥在 1000 K 壁下 10 s 时只有 316–401 K，**永远跟不上
        ramp**（实测）。用户口径："锥面温度 = 边界条件环境温度"。

        取值链：`bc_TF_val[1]`（r=R 面，TF 口径归一化，ramp 每步更新）
        → 物理温度 → 换回 TS 的归一化口径。所以一条 ramp 曲线同时驱动管壁
        和内部固相，不会两边不同步。

        除了写 `TS_S`，还按静止平衡把 `TS_g_comp` 重播种（`r*w5[q]*S`），
        否则下一步 `step_ab_macro_scalar` 会从 ΣH/r 恢复出一个滞后值 ——
        那就是"软"Dirichlet 而不是真边界。调用点必须在
        `swap_flow_and_scalar_G` 之后（写的是 swap 之后的 g，与
        `sync_scalar_g_at_boundary` 同侧），且在 `apply_solid_interface_flux`
        之前（后者要读定型后的 TS_S）。
        """
        if ti.static(self.LBM._solid_gas_ts_from_wall):
            s_wall = self.LBM.bc_TF_val[1]
            S_ts = (
                self.LBM.TF_v_ref + s_wall * self.LBM.TF_v_scale
                - self.LBM.TS_v_ref) / self.LBM.TS_v_scale
            # TF 的镜像口径：与 `step_ab_macro_scalar` 里的固相镜像
            # 那三行**同一条表达式**（TB 侧只换归一化口径，物理温度不变）。
            S_tf = (
                self.LBM.TS_v_ref + S_ts * self.LBM.TS_v_scale
                - self.LBM.TF_v_ref) / self.LBM.TF_v_scale
            for i, j in ti.ndrange(self.LBM.nr, self.LBM.nz):
                if self.LBM.solid[i, j] >= 1.0:
                    self.LBM.TS_S[i, j] = S_ts
                    r = self.LBM.r_field[i]
                    for q in ti.static(range(5)):
                        ti.static(self.LBM.TS_g_comp[q])[i, j] = r * self.LBM.w5[q] * S_ts
                    # ── TF 同步镜像（顺序修复）─────────────────────────────
                    # `step_ab_macro_scalar` 里的镜像发生在这一步的 TS 定型**之前**：
                    # 它读的是 TS 串流恢复值。出口自由出流分支（本文件
                    # `_ab_scalar_stream` 的 flow-outlet 判据）把 TS 的出流槽
                    # 直接丢掉 ⇒ 恢复值偏低；随后本 kernel 才把 TS 钉回壁温，而没有人
                    # 回写 TF。实测 qz350 锥的出口端面（j=nz-1）39 个 solid=1 格
                    # TF_S = 716.7 K 而 TS_S = 800 K，差 83 K。
                    # 在这里补一次镜像 ⇒ 盖章之后 TF 与 TS 同源、同一步严格一致。
                    # 只写 solid>=1 格，对任何 φ<1 的格逐位无效；不写 TF_g_comp：
                    # 该格的 TF 分布每步都会在 `_ab_scalar_stream` 里被清零，宏观恢复
                    # 得 0 后仍由镜像覆盖，播种它反而会造出「固相里有气相等价」的假象。
                    self.LBM.TF_S[i, j] = S_tf

    @ti.kernel
    def apply_solid_interface_flux(self):
        """内边界面通量：把 q=h·A·(Tg−Ts)·dt 记到气/固**各自**的 dS 上。

        独立 launch 的理由：界面通量要读邻居格的 TF_S/TS_S，而
        `step_ab_macro_scalar` 正在并行写这两个场，同 kernel 里读会带来
        调度相关的结果（非逐位可复现）。放在 `apply_scalar_BC` 之后，两侧
        温度都已定型，本 kernel 只写**本格**的 dS ⇒ 无跨格写、无竞争。

        dS 的消费时相不变：`step_ab_macro_scalar` 下一步开头清零，串流/碰撞
        在清零之前取用，所以这里记的账与体积式 exchange 完全同一条流水线。
        """
        for i, j in ti.ndrange(self.LBM.nr, self.LBM.nz):
            if self.LBM.solid[i, j] < 1.0:
                # 气侧角色：逐面找 solid>=1 的邻居；定温壁水库已由盖章 kernel 耦合，
                # 这里排除以免双计（与 3D `_apply_solid_interface_flux` 同一契约）。
                for qb in ti.static(range(1, 5)):
                    ni = i + self.LBM.e5[qb][0]
                    nj = j + self.LBM.e5[qb][1]
                    if (0 <= ni < self.LBM.nr and 0 <= nj < self.LBM.nz
                            and self.LBM.solid[ni, nj] >= 1.0
                            and self.LBM.is_fixed_wall[ni, nj] == 0):
                        ex = self._interface_exchange_energy(i, j, ni, nj)
                        self.LBM.TF_dS[i, j] -= ex[0] / (
                            ti.max(ex[1], self.LBM.tol) * self.LBM.TF_v_scale
                        )
            elif self.LBM.is_fixed_wall[i, j] == 0:
                # 固侧角色：同一对格子、同一表达式，方向相反
                for qb in ti.static(range(1, 5)):
                    ni = i + self.LBM.e5[qb][0]
                    nj = j + self.LBM.e5[qb][1]
                    if (0 <= ni < self.LBM.nr and 0 <= nj < self.LBM.nz
                            and self.LBM.solid[ni, nj] < 1.0):
                        ex = self._interface_exchange_energy(ni, nj, i, j)
                        self.LBM.TS_dS[i, j] += ex[0] / (
                            ti.max(ex[2], self.LBM.tol) * self.LBM.TS_v_scale
                        )

    @ti.kernel
    def _stamp_fixed_wall_temperature(self):
        """定温壁水库盖章（与 2D/3D 同一契约，`geometry.<zone>.fixedWall`）。

        墙格（is_fixed_wall==1）钉在 fixed_wall_temperature 并按静止平衡重播种
        5 个 D2Q5 分布（否则下一步宏量恢复会把钉住的 S 再"恢复"回去）；相邻
        气格按共享面数 n_wall 注入解析面通量（无限容量水库极限，与 3D
        `_stamp_fixed_wall_temperature` 同一 `analytic_wall_heat` 口径）。

        hA 的几何：共享面按环面 A = r·dx 近似（与 `_interface_exchange_energy`
        的 a2 = r_g·dx 同阶；墙格与气格只差 dx/2，这里用气格自己的 r）。
        只写本格 dS/TS，无跨格写 ⇒ 无竞争。
        """
        lbm = self.LBM
        if ti.static(lbm.temperature):
            s_wall = lbm.fixed_wall_temperature[None]
            wall_phys = lbm.TS_v_ref + s_wall * lbm.TS_v_scale
            for i, j in ti.ndrange(lbm.nr, lbm.nz):
                if lbm.is_fixed_wall[i, j] == 1:
                    lbm.TS_S[i, j] = s_wall
                    r = lbm.r_field[i]
                    for q in ti.static(range(5)):
                        lbm.TS_g_comp[q][i, j] = r * lbm.w5[q] * s_wall
                elif lbm.is_fixed_wall[i, j] == 0 and lbm.solid[i, j] < 1.0:
                    n_wall = 0
                    for qb in ti.static(range(1, 5)):
                        ni = i + lbm.e5[qb][0]
                        nj = j + lbm.e5[qb][1]
                        if (0 <= ni < lbm.nr and 0 <= nj < lbm.nz
                                and lbm.is_fixed_wall[ni, nj] == 1):
                            n_wall += 1
                    if n_wall > 0:
                        Tg = lbm.TF_v_ref + lbm.TF_S[i, j] * lbm.TF_v_scale
                        r = lbm.r_field[i]
                        cv_g = self._fluid_capacity(Tg, i, j)
                        alpha_g = self._fluid_diffusivity(Tg, i, j)
                        c_g = cv_g * (r * lbm.dx * lbm.dx)
                        h_a = 2.0 * alpha_g * cv_g * n_wall * r
                        q = analytic_wall_heat(Tg - wall_phys, h_a, lbm.dt, c_g)
                        lbm.TF_dS[i, j] -= q / (
                            ti.max(c_g, lbm.tol) * lbm.TF_v_scale
                        )

    @ti.kernel
    def step_ab_macro_scalar(self):
        """Kernel 4: scalar macro recovery + BC + sources (exchange, radiation, chemistry)."""
        for i, j in ti.ndrange(self.LBM.nr, self.LBM.nz):
            r = self.LBM.r_field[i]
            t_phys = self.LBM.t[None]
            do_temp = ti.static(self.LBM.temperature)
            do_chem = ti.static(self.LBM.chemistry)

            # dS is reset here instead of a standalone kernel: this kernel only touches
            # its OWN cell's dS (never a neighbour) and nothing reads it in between, so
            # clear+accumulate in one launch is identical -- one launch fewer per step.
            if ti.static(do_temp):
                self.LBM.TF_dS[i, j] = 0.0
                self.LBM.TS_dS[i, j] = 0.0

            # Temperature macro
            if ti.static(do_temp):
                if t_phys >= self.LBM.TF_delay[None] or t_phys >= self.LBM.TS_delay[None]:
                    Tf = 0.0
                    Ts = 0.0
                    if r > self.LBM.dx * 0.5:
                        inv_r = 1.0 / r
                        for s in ti.static(range(5)):
                            tf_G = ti.static(self.LBM.TF_G_comp[s])[i, j]
                            ts_G = ti.static(self.LBM.TS_G_comp[s])[i, j]
                            ti.static(self.LBM.TF_g_comp[s])[i, j] = tf_G
                            ti.static(self.LBM.TS_g_comp[s])[i, j] = ts_G
                            Tf += tf_G
                            Ts += ts_G
                        Tf *= inv_r
                        Ts *= inv_r
                    else:
                        # Axis cell (i=0, staggered r = 0.5·dx, NON-zero):
                        # Recover directly from the streamed G_comp so the exchange/
                        # radiation injection at the axis cell is preserved (r is finite).
                        for s in ti.static(range(5)):
                            tf_G = ti.static(self.LBM.TF_G_comp[s])[i, j]
                            ts_G = ti.static(self.LBM.TS_G_comp[s])[i, j]
                            ti.static(self.LBM.TF_g_comp[s])[i, j] = tf_G
                            ti.static(self.LBM.TS_g_comp[s])[i, j] = ts_G
                            Tf += tf_G
                            Ts += ts_G
                        Tf *= 1.0 / r
                        Ts *= 1.0 / r
                    # TF 出口冷带修复：directed-open 流 z 面的 TF zeroGradient 面，其「从域外到达」
                    # 的入流槽（z-max q4、z-min q2）在流送缓冲里无写入者 ⇒ 裸 ΣG/r 每步丢 1/6
                    # 当量 = 出口列恒定冷汇（h300 生产腿实测面 350 K vs 场值 688 K）。
                    if ti.static(
                        int(self.LBM.bc[3]) in _Z_FACE_DIRECTED
                        and self.LBM.bc_TF[3] == BC.zeroGradient
                    ):
                        if j == self.LBM.nz - 1:
                            # Tf 已是 φ=ΣH/r 单位：缺失槽贡献 (r·w·φ)/r = w·φ，不带 r。
                            Tf += self.LBM.w5[4] * (
                                self.LBM.TF_S[i, j] * self._open_z_face_factor(
                                    -1.0, self.LBM.v_raw[i, j]))
                    if ti.static(
                        int(self.LBM.bc[2]) in _Z_FACE_DIRECTED
                        and self.LBM.bc_TF[2] == BC.zeroGradient
                    ):
                        if j == 0:
                            Tf += self.LBM.w5[2] * (
                                self.LBM.TF_S[i, j] * self._open_z_face_factor(
                                    1.0, self.LBM.v_raw[i, j]))
                    # Trange [Tmin, Tmax] is a LINEAR MAP, not a physical limit: S outside
                    # [0,1] extrapolates T = v_ref + S*v_scale in BOTH directions -- no floor,
                    # no ceiling (a floor rectified cold undershoot into 3.6x fake heat; a
                    # ceiling silently froze the 879 K furnace).  Runaway protection is the
                    # velocity limiter + scarcity scaling, not a temperature clamp.
                    self.LBM.TF_S[i, j] = Tf
                    self.LBM.TS_S[i, j] = Ts

                    # ── 内边界气固界面：solid>=1 格里没有气相 ──────────────
                    # TF_S 镜像 TS_S（换成 TF 的归一化口径，两个 v_ref/v_scale
                    # 不一定相同），下游读 TF_S 的化学/物性/浮力看到的是固相温度
                    # 而不是惰性 0。界面的热流通道见 `apply_solid_interface_flux`
                    # —— 它必须是一个**独立 launch**：界面通量要读邻居格的 S，而本
                    # kernel 正在并行写 S，同 kernel 里读会引入无序遍历相关。
                    if self.LBM.solid[i, j] >= 1.0:
                        Tf = (
                            self.LBM.TS_v_ref + Ts * self.LBM.TS_v_scale
                            - self.LBM.TF_v_ref) / self.LBM.TF_v_scale
                        self.LBM.TF_S[i, j] = Tf

                    # 圆柱闭合·面通量补偿: 蓝图试验的旧校准会发散至 Trange 上限（格点单位错误），
                    # 已撤；正确修复是放宽 normalize.Trange 下限（Bessel 15K -> 0.34K）。

                    # Heat exchange + radiation (only at solid cells).  The axis solid (i=0)
                    # exchanges with its OWN pore gas (conservative, debit on its own TF_dS);
                    # without it the axis column has no gas outlet and runs away.
                    # 固相判据 = rhos > tol（对齐 2D/3D）：体积源除以 cp·rhos，而 solid 的几何
                    # 平滑残值（~1e-29 denormal）能通过 >0 门却让除数落到地板。ax 的 tol=EPS=1e-12
                    # 比 2D/3D 的 1e-8 更松，更需要这道门。
                    if self.LBM.solid[i, j] > 0 and self.LBM.rhos[i, j] > self.LBM.tol:
                        TF_phys = self.LBM.TF_v_ref + Tf * self.LBM.TF_v_scale
                        TS_phys = self.LBM.TS_v_ref + Ts * self.LBM.TS_v_scale
                        h_sav = self.LBM.TS_exchangeCoef[i, j] * self.LBM.TS_exchangeSurface[i, j]
                        # 保能解析交换（温差 exp(−a) 衰减；a≪1 一阶同旧）
                        rhos = ti.max(self.LBM.rhos[i, j], self.LBM.tol)
                        # LATTICE density on purpose: TF's own normalisation says what its
                        # "1" is; the PORE-VOLUME factor lives in `_fluid_capacity`.
                        dH = analytic_exchange_heat(
                            TF_phys - TS_phys,
                            h_sav,
                            self.LBM.dt,
                            self._fluid_capacity(TF_phys, i, j),
                            solid_capacity_model(self.LBM, TS_phys, i, j) * rhos,
                        )
                        self.LBM.TS_dS[i, j] += dH / (
                            solid_capacity_model(self.LBM, TS_phys, i, j) * rhos * self.LBM.TS_v_scale
                        )
                        # 气相热容在这里是除数，而 `fluid_capacity` 的
                        # `max(1-solid, 0.0)` 在 phi==0 的纯固格（收口锥、壁面
                        # 内部格）上恰好为 0：`dH` 自身 ∝ cap_g → 0，于是
                        # dH/cap_g 是 **0/0 = NaN**，一个时间步内就把 TF 打成
                        # NaN 再经 dT 传回 TS（实测锥的 816 个 solid=1 格全灭）。
                        # OF 从不在固相区组装气相能量方程；LBM 的等价闭合就是
                        # 让该源项消失，所以除数取 tol 地板即可（dH→0 已保证）。
                        # 该地板对所有 phi>1e-9 的在役配置逐位无效（cap>=1e-9
                        # ≫ tol=1e-12），只改 solid=1 格。
                        self.LBM.TF_dS[i, j] -= dH / (
                            ti.max(self._fluid_capacity(TF_phys, i, j), self.LBM.tol)
                            * self.LBM.TF_v_scale
                        )
                        if ti.static(self.LBM.radiation and self.LBM.TS_isRadiation):
                            Tamb = self.LBM.TS_Tambient[None]
                            # Two deposition forms for the border-layer band (bandForm):
                            # surfaceFlux is the historical arm q = eps*sigma*(S/V)*dT4 (22 W on
                            # the 879 K pellet); volumetric is the P1 driver 4*a_s*sigma*dT4.
                            rad = 0.0
                            if ti.static(self.LBM._p_rad_volumetric):
                                rad = (
                                    self._emissivity_local(i, j, TS_phys)
                                    * 5.67e-8
                                    * 4.0
                                    * self.LBM.TS_rad_abs_coeff[None]
                                    * quartic_exchange(TS_phys, Tamb)
                                )
                            else:
                                rad = (
                                    self._emissivity_local(i, j, TS_phys)
                                    * 5.67e-8
                                    * self.LBM.TS_radiation_surface[i, j]
                                    / self.LBM.dx
                                    * quartic_exchange(TS_phys, Tamb)
                                )
                            self.LBM.TS_dS[i, j] += (
                                rad
                                * self.LBM.dt
                                / (solid_capacity_model(self.LBM, TS_phys, i, j) * rhos * self.LBM.TS_v_scale)
                            )

                    # Gas-phase radiation (H8 parity with 2D/3D): `fluidExchangeSurface` gives
                    # the gas its own radiating surface (sv*dx on the pure-fluid complement),
                    # read from the dedicated field so the solid accumulator is not double
                    # counted.  FLUID temperature on purpose.  Off by default.
                    if ti.static(self.LBM._fluid_radiation_active):
                        if self.LBM.TS_fluid_radiation_surface[i, j] > 0.0:
                            TF_phys_rad = self.LBM.TF_v_ref + Tf * self.LBM.TF_v_scale
                            q_rad_f = (
                                self.LBM.TS_emissivity[i, j]
                                * 5.67e-8
                                * self.LBM.TS_fluid_radiation_surface[i, j]
                                / self.LBM.dx
                                * quartic_exchange(
                                    TF_phys_rad, self.LBM.TS_Tambient[None])
                            )
                            self.LBM.TF_dS[i, j] += (
                                q_rad_f
                                * self.LBM.dt
                                / (ti.max(self._fluid_capacity(TF_phys_rad, i, j), self.LBM.tol)
                                   * self.LBM.TF_v_scale)
                            )

            # Chemistry species macro
            if ti.static(do_chem):
                if t_phys >= self.LBM.chemistry_field_delay[None]:
                    rho = ti.max(self.LBM.rho[i, j], EPS)
                    # Fused inert ledger: accumulate RAW phi (including negative
                    # values) exactly as 2D does, before sp_S is clamped.  Declared
                    # unconditionally but written only under the opt-in gate, so
                    # the legacy path stays arithmetically unchanged.
                    total_active_phi = 0.0
                    # Recover non-FIX species from G_comp
                    for sp_idx in ti.static(range(len(self.LBM.sp_S))):
                        phi = 0.0
                        if r > self.LBM.dx * 0.5:
                            inv_r = 1.0 / r
                            for s in ti.static(range(5)):
                                gv = ti.static(self.LBM.sp_G_comp[sp_idx][s])[i, j]
                                ti.static(self.LBM.sp_g_comp[sp_idx][s])[i, j] = gv
                                phi += gv
                            phi *= inv_r
                            # Mass fraction S = phi/rho — NOT capped to [0,1]: 挥发分聚集超过
                            # 气体密度时分数可>1，钳位会静默销毁 S 场与惰性余量质量。
                            # directed-open 流 z 面 zeroGradient 物种:入流槽(z-max q4/z-min q2)
                            # 无写入者,补 w_miss·sp_S·(1∓3u)（二阶平衡因子）。
                            if ti.static(
                                int(self.LBM.bc[3]) in _Z_FACE_DIRECTED
                                and self.LBM._sp_BC_map[sp_idx].BC[3] == BC.zeroGradient
                            ):
                                if j == self.LBM.nz - 1:
                                    phi += rho * self.LBM.w5[4] * (
                                        self.LBM.sp_S[sp_idx][i, j] *
                                        self._open_z_face_factor(
                                            -1.0, self.LBM.v_raw[i, j]))
                            if ti.static(
                                int(self.LBM.bc[2]) in _Z_FACE_DIRECTED
                                and self.LBM._sp_BC_map[sp_idx].BC[2] == BC.zeroGradient
                            ):
                                if j == 0:
                                    phi += rho * self.LBM.w5[2] * (
                                        self.LBM.sp_S[sp_idx][i, j] *
                                        self._open_z_face_factor(
                                            1.0, self.LBM.v_raw[i, j]))
                            if ti.static(self.LBM._p_inert_closure
                                         and self.LBM._inert_nonfix_idx >= 0
                                         and sp_idx != self.LBM._inert_nonfix_idx):
                                total_active_phi += phi
                            self.LBM.sp_S[sp_idx][i, j] = ti.max(0.0, phi / rho)
                        else:
                            # Axis cell (i=0): the first annulus [0,dx] has finite volume radius
                            # r_0 = dx/2, so its own transported phi = ΣH/r_0 is authoritative
                            # (a neighbour mirror would contradict the distribution at r = 0).
                            for s in ti.static(range(5)):
                                gv = ti.static(self.LBM.sp_G_comp[sp_idx][s])[i, j]
                                ti.static(self.LBM.sp_g_comp[sp_idx][s])[i, j] = gv
                                phi += gv
                            phi *= 1.0 / r
                            # 轴行（i=0）同款入流槽补偿：与主分支同式同源。
                            if ti.static(
                                int(self.LBM.bc[3]) in _Z_FACE_DIRECTED
                                and self.LBM._sp_BC_map[sp_idx].BC[3] == BC.zeroGradient
                            ):
                                if j == self.LBM.nz - 1:
                                    phi += rho * self.LBM.w5[4] * (
                                        self.LBM.sp_S[sp_idx][i, j] *
                                        self._open_z_face_factor(
                                            -1.0, self.LBM.v_raw[i, j]))
                            if ti.static(
                                int(self.LBM.bc[2]) in _Z_FACE_DIRECTED
                                and self.LBM._sp_BC_map[sp_idx].BC[2] == BC.zeroGradient
                            ):
                                if j == 0:
                                    phi += rho * self.LBM.w5[2] * (
                                        self.LBM.sp_S[sp_idx][i, j] *
                                        self._open_z_face_factor(
                                            1.0, self.LBM.v_raw[i, j]))
                            if ti.static(self.LBM._p_inert_closure
                                         and self.LBM._inert_nonfix_idx >= 0
                                         and sp_idx != self.LBM._inert_nonfix_idx):
                                total_active_phi += phi
                            self.LBM.sp_S[sp_idx][i, j] = ti.max(0.0, phi / rho)
                    # Opt-in absolute-phi inert remainder closure.  The legacy
                    # implementation rebuilt populations from a CAPPED mass
                    # fraction Y, which erased real inert mass whenever Σphi
                    # exceeded rho.  Here phi_inert = rho - Σ(active phi) and
                    # H = r*w*phi_inert, in the same absolute-concentration book
                    # the D2Q5 collision uses.  Default off keeps archived digits.
                    if ti.static(self.LBM._p_inert_closure
                                 and self.LBM._inert_nonfix_idx >= 0):
                        phi_inert = rho - total_active_phi
                        if phi_inert < 0.0:
                            phi_inert = 0.0
                        inert_idx = ti.static(self.LBM._inert_nonfix_idx)
                        self.LBM.sp_S[inert_idx][i, j] = phi_inert / rho
                        for q in ti.static(range(5)):
                            H_inert = r * self.LBM.w5[q] * phi_inert
                            ti.static(self.LBM.sp_g_comp[inert_idx][q])[i, j] = H_inert
                            ti.static(self.LBM.sp_G_comp[inert_idx][q])[i, j] = H_inert

            # Chemistry sources only on active subcycle steps (transport runs every step).
            if ti.static(do_chem):
                if t_phys >= self.LBM.chemistry_field_delay[None] and self.LBM._chem_active[None] != 0:
                    # 1) Apply the PENDING dS to FIX species FIRST (self-limiting). The gas phase
                    #    consumed exactly this dS during this step's scalar collision (the D2Q5
                    #    source reads sp_dS written by the previous macro pass), so applying the
                    #    fresh dS here would put the solid one step AHEAD of the gas: a gas->solid
                    #    reaction (tar => char) then creates mass out of nothing on the first step.
                    for sp_idx in ti.static(range(len(self.LBM.sp_FIX_S))):
                        ds = ti.static(self.LBM.sp_FIX_dS[sp_idx])[i, j]
                        if ds < 0.0:
                            s_curr = ti.static(self.LBM.sp_FIX_S[sp_idx])[i, j]
                            if -ds > s_curr:
                                ds = -s_curr
                        ti.static(self.LBM.sp_FIX_S[sp_idx])[i, j] += ds
                    # 2) Compute the new dS from reactions (consumed by the NEXT collision).
                    self.LBM.reactions.update_dS(i, j)
                    # 3) dS for non-FIX species: the D2Q5 collision source owns it (skip).
                    pass
                elif t_phys >= self.LBM.chemistry_field_delay[None]:
                    # Clear the pending GAS source (consumed by every step's collision). The FIX
                    # pending source is NOT cleared: the solid keeps it until the next ACTIVE
                    # subcycle step, exactly like the gas keeps the same dS until its next
                    # collision. Clearing it here would drop the solid's share whenever
                    # chem_subcycle_interval > 1 (measured: A frozen at its initial value).
                    for sp_idx in ti.static(range(len(self.LBM.sp_dS))):
                        ti.static(self.LBM.sp_dS[sp_idx])[i, j] = 0.0
                    self.LBM.drho[i, j] = 0.0

    @ti.kernel
    def apply_scalar_BC(self):
        """Enforce scalar boundary conditions for TF, TS, and species."""
        lbm = self.LBM
        nr, nz = lbm.nr, lbm.nz

        # Face 0 (r=0, axis) and Face 1 (r=R, wall)
        for j in range(nz):
            for face in ti.static([0, 1]):
                i = 0 if ti.static(face == 0) else nr - 1
                ni = ti.min(1, nr - 1) if ti.static(face == 0) else ti.max(0, nr - 2)
                if ti.static(lbm.temperature):
                    bc_tf = ti.static(lbm.bc_TF[face])
                    if ti.static(bc_tf == BC.fixedValue):
                        lbm.TF_S[i, j] = lbm.bc_TF_val[face]
                    elif ti.static(bc_tf == BC.zeroGradient):
                        # Axis face (0): the recovered ΣH/r_0 is authoritative -- keep it;
                        # the wall face (1) keeps the mirror.
                        if ti.static(face == 0):
                            pass
                        else:
                            lbm.TF_S[i, j] = lbm.TF_S[ni, j]
                    bc_ts = ti.static(lbm.bc_TS[face])
                    if ti.static(bc_ts == BC.fixedValue):
                        lbm.TS_S[i, j] = lbm.bc_TS_val[face]
                    elif ti.static(bc_ts == BC.zeroGradient):
                        # The axis is a symmetry boundary, not a fluid/solid interface: do not
                        # overwrite a solid TS with the adjacent fluid value.
                        if ti.static(face == 0):
                            pass
                        else:
                            if lbm.solid[i, j] <= 0.0:
                                lbm.TS_S[i, j] = lbm.TS_S[ni, j]
                if ti.static(lbm.chemistry):
                    for sp_idx, sp_obj in ti.static(zip(range(len(lbm.sp_S)), lbm._sp_BC_map)):
                        bc_f = ti.static(sp_obj.BC[face])
                        if ti.static(bc_f == BC.zeroGradient):
                            # Axis face: ΣH/r_0 is authoritative (the macro kernel wrote it).
                            if ti.static(face == 0):
                                pass
                            else:
                                # r=R 壁：邻居是 solid>=1 时**不得复制**。固相格的物种
                                # 被 `sp_iface_block` / 清零分支恒置 0，无条件复制会把
                                # 0 灌进最外圈气相格 —— qz350 实测：径向 trap 让
                                # i=48 (r=24.25mm) 整列 solid=0，锥段 i=47 是锥壁
                                # (solid=1, sp≡0)，于是 i=48 的 N2 在**第一步**就归零，
                                # 那圈格变成「有 rho、无组分」的幽灵气，把质量权 ΣY
                                # 从 1 拉到 0.94（250 s 腿）。与 TS 分支的
                                # `solid[i,j] <= 0.0` 保护同源，这里多查一侧邻居。
                                if lbm.solid[ni, j] < 1.0:
                                    lbm.sp_S[sp_idx][i, j] = lbm.sp_S[sp_idx][ni, j]
                        elif ti.static(bc_f == BC.fixedValue):
                            lbm.sp_S[sp_idx][i, j] = lbm.sp_bc_val[sp_idx][face]

        # 定向开口**出流**面上，被输运的值是权威的：镜像会把自由出流刚移除的东西
        # 补回去，所以跳过（fixedValue 分支不受影响）。入流面不跳 —— 那里值型
        # zeroGradient 的含义是「域外没有信息」，镜像正是要表达的。
        # 判据只看流场面，因为这段代码本身已在各标量的 zeroGradient 分支内。
        open_outlet = ti.static(int(lbm.bc[3]) in _Z_FACE_OUTLET)
        for i in range(nr):
            for face in ti.static([2, 3]):
                j = 0 if ti.static(face == 2) else nz - 1
                nj = ti.min(1, nz - 1) if ti.static(face == 2) else ti.max(0, nz - 2)
                if ti.static(lbm.temperature):
                    bc_tf = ti.static(lbm.bc_TF[face])
                    if ti.static(bc_tf == BC.fixedValue):
                        lbm.TF_S[i, j] = lbm.bc_TF_val[face]
                    elif ti.static(bc_tf == BC.zeroGradient):
                        if ti.static(face == 3 and open_outlet):
                            pass
                        else:
                            lbm.TF_S[i, j] = lbm.TF_S[i, nj]
                    bc_ts = ti.static(lbm.bc_TS[face])
                    if ti.static(bc_ts == BC.fixedValue):
                        lbm.TS_S[i, j] = lbm.bc_TS_val[face]
                    elif ti.static(bc_ts == BC.zeroGradient):
                        if lbm.solid[i, j] <= 0.0:
                            lbm.TS_S[i, j] = lbm.TS_S[i, nj]
                if ti.static(lbm.chemistry):
                    for sp_idx, sp_obj in ti.static(zip(range(len(lbm.sp_S)), lbm._sp_BC_map)):
                        bc_f = ti.static(sp_obj.BC[face])
                        if ti.static(bc_f == BC.zeroGradient):
                            if ti.static(face == 3 and open_outlet):
                                pass
                            else:
                                lbm.sp_S[sp_idx][i, j] = lbm.sp_S[sp_idx][i, nj]
                        elif ti.static(bc_f == BC.fixedValue):
                            lbm.sp_S[sp_idx][i, j] = lbm.sp_bc_val[sp_idx][face]

    # ``step_ab_scalar_sources`` / ``reset_scalar_G`` are defined ONCE, above: a second
    # pair of "compatible wrappers" here once shadowed them (last-def-wins) and their
    # ``only_reset=True`` is not a kernel parameter, so the call would have raised --
    # tests/misc/test_no_shadowed_definitions.py is the resident gate.  AGENTS R12: when a
    # fused kernel takes over a name, delete the old entry points, do not re-declare them.

    @ti.kernel
    def swap_scalar_G(self):
        """Copy G_comp → g_comp, then zero G_comp for next step."""
        for i, j in ti.ndrange(self.LBM.nr, self.LBM.nz):
            if ti.static(self.LBM.temperature):
                for s in ti.static(range(5)):
                    ti.static(self.LBM.TF_g_comp[s])[i, j] = ti.static(self.LBM.TF_G_comp[s])[i, j]
                    ti.static(self.LBM.TS_g_comp[s])[i, j] = ti.static(self.LBM.TS_G_comp[s])[i, j]
                    ti.static(self.LBM.TF_G_comp[s])[i, j] = 0.0
                    ti.static(self.LBM.TS_G_comp[s])[i, j] = 0.0
            if ti.static(self.LBM.chemistry):
                for sp_idx in ti.static(range(len(self.LBM.sp_S))):
                    for s in ti.static(range(5)):
                        gv = ti.static(self.LBM.sp_G_comp[sp_idx][s])[i, j]
                        ti.static(self.LBM.sp_g_comp[sp_idx][s])[i, j] = gv
                        ti.static(self.LBM.sp_G_comp[sp_idx][s])[i, j] = 0.0

    @ti.kernel
    def init_scalar_g_from_S(self):
        """Seed every scalar g_comp from its S field as a u=0 equilibrium (required
        before the first scalar step: g_comp starts at zero)."""
        for i, j in ti.ndrange(self.LBM.nr, self.LBM.nz):
            r = self.LBM.r_field[i]
            if ti.static(self.LBM.temperature):
                S_tf = self.LBM.TF_S[i, j]
                S_ts = self.LBM.TS_S[i, j]
                for q in ti.static(range(5)):
                    ti.static(self.LBM.TF_g_comp[q])[i, j] = r * self.LBM.w5[q] * S_tf
                    ti.static(self.LBM.TS_g_comp[q])[i, j] = r * self.LBM.w5[q] * S_ts
            if ti.static(self.LBM.chemistry):
                for sp_idx in ti.static(range(len(self.LBM.sp_S))):
                    # sp_S is a MASS FRACTION Y; the transported D2Q5 carrier is
                    # phi = rho_lattice * Y.  rho=1 at t=0 archived identically.
                    S_sp = self.LBM.rho[i, j] * self.LBM.sp_S[sp_idx][i, j]
                    for q in ti.static(range(5)):
                        ti.static(self.LBM.sp_g_comp[sp_idx][q])[i, j] = r * self.LBM.w5[q] * S_sp


    @ti.kernel
    def copy_scalar_g_to_G(self):
        """Copy g_comp → G_comp for all cells (so macro reads from G_comp)."""
        for i, j in ti.ndrange(self.LBM.nr, self.LBM.nz):
            if ti.static(self.LBM.temperature):
                for q in ti.static(range(5)):
                    gv = ti.static(self.LBM.TF_g_comp[q])[i, j]
                    ti.static(self.LBM.TF_G_comp[q])[i, j] = gv
                    gv = ti.static(self.LBM.TS_g_comp[q])[i, j]
                    ti.static(self.LBM.TS_G_comp[q])[i, j] = gv
            if ti.static(self.LBM.chemistry):
                for sp_idx in ti.static(range(len(self.LBM.sp_S))):
                    for q in ti.static(range(5)):
                        gv = ti.static(self.LBM.sp_g_comp[sp_idx][q])[i, j]
                        ti.static(self.LBM.sp_G_comp[sp_idx][q])[i, j] = gv
