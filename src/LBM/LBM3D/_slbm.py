"""SLBM 3D -- Simplified LBM solver for LBM3D (composition, no mixin).

Role:
    SlbmSolver3D: distribution-free flow worker (rho and u only), assembled from module-level
    @ti.func building blocks; attached as solver.slbm, NOT on the MRO. No distribution arrays:
    only rho, u (4 floats/cell). BGK + MRT collision (D3Q19).
Callers:
    _core.py composes it as self.slbm; _evolution.py dispatches to it from step(). Collision
    kernels are imported from _collision.py.
"""

import taichi as ti

from ..common._thermal_base import analytic_exchange_heat
from ..util.constant import EPS, INV_POROSITY_MAX, OMEGA_BGK_MAX, TAU_MIN, VELOCITY_LIMIT
from ..util.flag import BC_FLOW, COLLISION_MODEL, FLUID_STATE_EQUATION, VISCOSITY_MODEL
from ..util.gpu_block_config import GPU_BLOCK_DIM
from . import _collision as collision


@ti.func
def _slbm_bc_point_3d(face: ti.template(), idx, nb, lbm: ti.template()):
    """SLBM 3D flow BC point. Uses standard BC_FLOW / v_BC / rho_BC fields."""
    if ti.static(lbm.bc[face] == BC_FLOW.inlet or lbm.bc[face] == BC_FLOW.inlet_flow):
        lbm.v[idx] = lbm.v_BC[face]
        lbm.rho[idx] = lbm.rho_BC[face]
    elif ti.static(lbm.bc[face] == BC_FLOW.wall):
        lbm.v[idx] = lbm.v_BC[face]
        lbm.rho[idx] = lbm.rho[nb]
    elif ti.static(lbm.bc[face] == BC_FLOW.outlet or lbm.bc[face] == BC_FLOW.outlet_pressure):
        lbm.rho[idx] = lbm.rho_BC[face]
        lbm.v[idx] = lbm.v[nb]
    elif ti.static(lbm.bc[face] == BC_FLOW.outlet_convective):
        lbm.rho[idx] = lbm.rho[nb]
        lbm.v[idx] = lbm.v[nb]
    elif ti.static(lbm.bc[face] == BC_FLOW.symmetric):
        lbm.v[idx] = lbm.v[nb]
        lbm.rho[idx] = lbm.rho[nb]
        if ti.static(face == 0 or face == 1):
            lbm.v[idx][0] = 0.0
        elif ti.static(face == 2 or face == 3):
            lbm.v[idx][1] = 0.0
        else:
            lbm.v[idx][2] = 0.0
    # PERIODIC: handled by the face-pair copy in _slbm_apply_flow_bc_3d_kernel


@ti.func
def slbm_bgk_cell_3d(
    rho_pre: ti.template(),
    v_pre: ti.template(),
    idx,
    nu: ti.template(),
    e19: ti.template(),
    w19: ti.template(),
    ext_f: ti.template(),
    force_model: ti.template(),
    EOS: ti.template(),
    eps_cell: ti.f32,
    nx: ti.i32,
    ny: ti.i32,
    nz: ti.i32,
) -> ti.template():
    """SLBM BGK update for one D3Q19 cell (mass-conserving formulation).
    注：Guo 力幅值未做偏移速度补偿（W·F = (1−ω/2)·F），SLBM 质量守恒格式的力记账需专属推导。"""
    tau = 3.0 * nu[None] + 0.5
    tau = ti.max(tau, TAU_MIN)  # tau < 0.5 => omega > 2 breakdown
    omega = ti.min(1.0 / tau, OMEGA_BGK_MAX)  # stability cap
    # 本格/邻居一律读步前快照（rho_pre/v_pre）：活场在本 kernel 内只写不读。
    rho_local = rho_pre[idx]
    u_local = v_pre[idx]
    slbm_scale = 1.0 / (eps_cell + EPS)
    slbm_scale = ti.min(slbm_scale, INV_POROSITY_MAX)
    rho_new = 0.0
    rho_u_new = ti.Vector([0.0, 0.0, 0.0])
    for q in ti.static(range(19)):
        nb = ti.Vector(
            [
                ti.max(0, ti.min(nx - 1, idx[0] - e19[q][0])),
                ti.max(0, ti.min(ny - 1, idx[1] - e19[q][1])),
                ti.max(0, ti.min(nz - 1, idx[2] - e19[q][2])),
            ]
        )
        rho_nb = rho_pre[nb]
        eff_rho = (1.0 - omega) * rho_nb + omega * rho_local
        u_nb = v_pre[nb]
        eun = e19[q].dot(u_nb)
        uvn = u_nb.dot(u_nb)
        f_post = w19[q] * eff_rho * (1.0 + 3.0 * eun + (4.5 * eun * eun - 1.5 * uvn) * slbm_scale)
        rho_new += f_post
        rho_u_new += ti.cast(e19[q], ti.f32) * f_post
    # Guo force — always applied when ext_f is set (matches AB behavior)
    F_body = ext_f[None]
    # 教科书 Guo 偏移速度 u* = u + F/2（与 2D AB BGK 同等处理）
    u_local = u_local + F_body * 0.5
    guo_margin = 1.0 - 0.5 * omega  # same capped omega as collision
    uF = u_local.dot(F_body)
    for q in ti.static(range(19)):
        eu = e19[q].dot(u_local)
        eF = e19[q].dot(F_body)
        guo_term = 0.0
        if ti.static(EOS == FLUID_STATE_EQUATION.INCOMPRESSIBLE):
            guo_term = guo_margin * w19[q] * (3.0 * eF + 9.0 * eu * eF * slbm_scale - 3.0 * uF * slbm_scale)
        else:
            guo_term = guo_margin * rho_new * w19[q] * (3.0 * eF + 9.0 * eu * eF * slbm_scale - 3.0 * uF * slbm_scale)
        rho_u_new += ti.cast(e19[q], ti.f32) * guo_term
    # Mass conservation: renormalize to rho_local
    scale = rho_local / ti.max(rho_new, EPS)
    rho_new = rho_local
    rho_u_new *= scale
    u_new = rho_u_new / ti.max(rho_new, EPS)
    return rho_new, u_new[0], u_new[1], u_new[2]


@ti.func
def slbm_mrt_cell_3d(
    rho_pre: ti.template(),
    v_pre: ti.template(),
    idx,
    nu: ti.template(),
    s_mrt: ti.template(),
    M19: ti.template(),
    invM19: ti.template(),
    e19: ti.template(),
    w19: ti.template(),
    ext_f: ti.template(),
    force_model: ti.template(),
    EOS: ti.template(),
    eps_cell: ti.f32,
    nx: ti.i32,
    ny: ti.i32,
    nz: ti.i32,
) -> ti.template():
    """SLBM MRT update for one D3Q19 cell (mass-conserving formulation).
    注：Guo 力幅值未做偏移速度补偿（同 BGK cell）。"""
    rho_local = rho_pre[idx]
    u_local = v_pre[idx]
    slbm_scale = 1.0 / (eps_cell + EPS)
    slbm_scale = ti.min(slbm_scale, INV_POROSITY_MAX)
    tau = 3.0 * nu[None] + 0.5
    tau = ti.max(tau, TAU_MIN)  # tau < 0.5 => omega > 2 breakdown
    omega = ti.min(1.0 / tau, OMEGA_BGK_MAX)  # stability cap
    feq_nb_vec = ti.Vector([0.0 for _ in ti.static(range(19))])
    feq_local_vec = ti.Vector([0.0 for _ in ti.static(range(19))])
    for q in ti.static(range(19)):
        uv_local = u_local.dot(u_local)
        eu = e19[q].dot(u_local)
        feq_local_vec[q] = w19[q] * rho_local * (1.0 + 3.0 * eu + (4.5 * eu * eu - 1.5 * uv_local) * slbm_scale)
        nb = ti.Vector(
            [
                ti.max(0, ti.min(nx - 1, idx[0] - e19[q][0])),
                ti.max(0, ti.min(ny - 1, idx[1] - e19[q][1])),
                ti.max(0, ti.min(nz - 1, idx[2] - e19[q][2])),
            ]
        )
        rho_nb = rho_pre[nb]
        eff_rho = (1.0 - omega) * rho_nb + omega * rho_local
        u_nb = v_pre[nb]
        eun = e19[q].dot(u_nb)
        uvn = u_nb.dot(u_nb)
        feq_nb_vec[q] = w19[q] * eff_rho * (1.0 + 3.0 * eun + (4.5 * eun * eun - 1.5 * uvn) * slbm_scale)
    f_collided = collision.slbm_collide_mrt_D3Q19(feq_nb_vec, feq_local_vec, s_mrt, M19, invM19)
    rho_new = 0.0
    rho_u_new = ti.Vector([0.0, 0.0, 0.0])
    for q in ti.static(range(19)):
        rho_new += f_collided[q]
        rho_u_new += ti.cast(e19[q], ti.f32) * f_collided[q]
    # Guo force — always applied when ext_f is set (matches AB behavior)
    F_body = ext_f[None]
    # 教科书 Guo 偏移速度 u* = u + F/2（与 2D AB BGK 同等处理）
    u_local = u_local + F_body * 0.5
    guo_margin = 1.0 - 0.5 * omega  # same capped omega as collision
    uF = u_local.dot(F_body)
    for q in ti.static(range(19)):
        eu = e19[q].dot(u_local)
        eF = e19[q].dot(F_body)
        guo_term = 0.0
        if ti.static(EOS == FLUID_STATE_EQUATION.INCOMPRESSIBLE):
            guo_term = guo_margin * w19[q] * (3.0 * eF + 9.0 * eu * eF * slbm_scale - 3.0 * uF * slbm_scale)
        else:
            guo_term = guo_margin * rho_new * w19[q] * (3.0 * eF + 9.0 * eu * eF * slbm_scale - 3.0 * uF * slbm_scale)
        rho_u_new += ti.cast(e19[q], ti.f32) * guo_term
    # Mass conservation: renormalize to rho_local
    scale = rho_local / ti.max(rho_new, EPS)
    rho_new = rho_local
    rho_u_new *= scale
    u_new = rho_u_new / ti.max(rho_new, EPS)
    return rho_new, u_new[0], u_new[1], u_new[2]


@ti.kernel
def _snap_macro_pre_kernel(
    rho: ti.template(),
    v: ti.template(),
    rho_pre: ti.template(),
    v_pre: ti.template(),
):
    """把活场宏量快照到影子缓冲（每步开始、BC 盖章后调用）。"""
    if ti.static(GPU_BLOCK_DIM > 0):
        ti.loop_config(block_dim=GPU_BLOCK_DIM)
    for idx in ti.grouped(rho):
        rho_pre[idx] = rho[idx]
        v_pre[idx] = v[idx]


@ti.kernel
def _step_bgk_kernel(
    rho: ti.template(),
    v: ti.template(),
    rho_pre: ti.template(),
    v_pre: ti.template(),
    nu: ti.template(),
    e19: ti.template(),
    w19: ti.template(),
    ext_f: ti.template(),
    force_model: ti.template(),
    EOS: ti.template(),
    eps_cell: ti.f32,
    nx: ti.i32,
    ny: ti.i32,
    nz: ti.i32,
    lbm: ti.template(),
):
    """BGK SLBM flow kernel: updates rho, v for all interior cells.
    Scalar D3Q7 coupling is done by slbm_macro_recovery. Solid/porous per field: TF solid_local < 1
    (fluid+porous); TS solid_local > 0 (solid+porous); chemistry (gas species) solid_local < 1."""
    if ti.static(GPU_BLOCK_DIM > 0):
        ti.loop_config(block_dim=GPU_BLOCK_DIM)
    for idx in ti.grouped(rho):
        if idx[0] < 1 or idx[0] >= nx - 1:
            continue
        if idx[1] < 1 or idx[1] >= ny - 1:
            continue
        if idx[2] < 1 or idx[2] >= nz - 1:
            continue
        rho_new, ux, uy, uz = slbm_bgk_cell_3d(
            rho_pre, v_pre, idx, nu, e19, w19, ext_f, force_model, EOS, eps_cell, nx, ny, nz,
        )
        rho[idx] = rho_new
        u_local = ti.Vector([ux, uy, uz])
        if ti.static(lbm._has_psc):
            # SLBM stores no populations: PSC enters at the momentum level,
            # rho*u += B*rho*(u_s - u)/tau (tau = 3 nu + 0.5).  This is the
            # moment of the Noble-Torczynski operator, not a per-direction blend.
            b = lbm.psc.b[idx[0], idx[1], idx[2]]
            if b > 0.0:
                bid = lbm.psc.body_id[idx[0], idx[1], idx[2]]
                us = lbm.psc.u_s[idx[0], idx[1], idx[2]]
                d_mom = b * rho_new * (us - u_local) / (3.0 * nu[None] + 0.5)
                u_local += d_mom / ti.max(rho_new, EPS)
                rel = ti.Vector([
                    ti.cast(idx[0], ti.f32) - lbm.psc.pos[bid][0],
                    ti.cast(idx[1], ti.f32) - lbm.psc.pos[bid][1],
                    ti.cast(idx[2], ti.f32) - lbm.psc.pos[bid][2],
                ])
                for c in ti.static(range(3)):
                    ti.atomic_add(lbm.psc.force[bid][c], -d_mom[c])
                ti.atomic_add(lbm.psc.torque[bid], -rel.cross(d_mom))
        # 速度限幅 (BGK 稳定边界) — 见 collision.limit_velocity
        v[idx] = collision.limit_velocity(u_local, VELOCITY_LIMIT)
        # 标量 D3Q7 由 slbm_macro_recovery 统一处理：此处再调 _aa_*_point 会与 macro 的
        # _slbm_scalar_collide_stream 每步双碰撞，TS/TF 冻结。移除后标量仅经 macro 路径处理一次。


@ti.kernel
def _step_mrt_kernel(
    rho: ti.template(),
    v: ti.template(),
    rho_pre: ti.template(),
    v_pre: ti.template(),
    nu: ti.template(),
    s_mrt: ti.template(),
    M19: ti.template(),
    invM19: ti.template(),
    e19: ti.template(),
    w19: ti.template(),
    ext_f: ti.template(),
    force_model: ti.template(),
    EOS: ti.template(),
    eps_cell: ti.f32,
    nx: ti.i32,
    ny: ti.i32,
    nz: ti.i32,
    lbm: ti.template(),
):
    """MRT SLBM flow kernel: updates rho, v for all interior cells (same per-field solid handling as BGK)."""
    for idx in ti.grouped(rho):
        if idx[0] < 1 or idx[0] >= nx - 1:
            continue
        if idx[1] < 1 or idx[1] >= ny - 1:
            continue
        if idx[2] < 1 or idx[2] >= nz - 1:
            continue
        rho_new, ux, uy, uz = slbm_mrt_cell_3d(
            rho_pre,
            v_pre,
            idx,
            nu,
            s_mrt,
            M19,
            invM19,
            e19,
            w19,
            ext_f,
            force_model,
            EOS,
            eps_cell,
            nx,
            ny,
            nz,
        )
        rho[idx] = rho_new
        u_local = ti.Vector([ux, uy, uz])
        if ti.static(lbm._has_psc):
            # Momentum-level PSC, same book as the BGK SLBM kernel.
            b = lbm.psc.b[idx[0], idx[1], idx[2]]
            if b > 0.0:
                bid = lbm.psc.body_id[idx[0], idx[1], idx[2]]
                us = lbm.psc.u_s[idx[0], idx[1], idx[2]]
                d_mom = b * rho_new * (us - u_local) / (3.0 * nu[None] + 0.5)
                u_local += d_mom / ti.max(rho_new, EPS)
                rel = ti.Vector([
                    ti.cast(idx[0], ti.f32) - lbm.psc.pos[bid][0],
                    ti.cast(idx[1], ti.f32) - lbm.psc.pos[bid][1],
                    ti.cast(idx[2], ti.f32) - lbm.psc.pos[bid][2],
                ])
                for c in ti.static(range(3)):
                    ti.atomic_add(lbm.psc.force[bid][c], -d_mom[c])
                ti.atomic_add(lbm.psc.torque[bid], -rel.cross(d_mom))
        # 速度限幅 (BGK 稳定边界) — 见 collision.limit_velocity
        v[idx] = collision.limit_velocity(u_local, VELOCITY_LIMIT)
        # 标量 D3Q7 由 slbm_macro_recovery 统一处理，见 _step_bgk_kernel 注释。


# SlbmSolver3D class (composition)


@ti.data_oriented
class SlbmSolver3D:
    """Simplified 3D SLBM flow solver (composition: stores the LBM3DSolver reference, no
    inheritance). Only rho/v fields needed (4 floats/cell), no distribution arrays. Supports BGK
    and MRT; s_mrt_D3Q19 is always ready (initialized in LBM3DBase.__init__ before this object)."""

    def __init__(self, lb):
        self.LBM = lb
        self._slbm_nu = ti.field(float, shape=())
        self._slbm_nu[None] = 2e-5
        # 步前宏量快照（影子缓冲）：主 kernel 的邻居/本格拉取全部读快照、写只落活场，消除单遍原位
        # 拉取的方向不对称竞态（CPU x-序调度下 +x 拉新值、-x/-y/-z 拉旧值）。
        self._rho_pre = ti.field(float, shape=(lb.nx, lb.ny, lb.nz))
        self._v_pre = ti.Vector.field(3, float, shape=(lb.nx, lb.ny, lb.nz))

    @ti.kernel
    def _slbm_apply_flow_bc_3d_kernel(self):
        """Apply flow BC at all 6 faces (standard LBM BC_FLOW / v_BC / rho_BC fields)."""
        lbm = self.LBM
        if ti.static(lbm.bc[0] == BC_FLOW.periodic and lbm.bc[1] == BC_FLOW.periodic):
            for j, k in ti.ndrange(lbm.ny, lbm.nz):
                lbm.rho[0, j, k] = lbm.rho[lbm.nx - 2, j, k]
                lbm.v[0, j, k] = lbm.v[lbm.nx - 2, j, k]
                lbm.rho[lbm.nx - 1, j, k] = lbm.rho[1, j, k]
                lbm.v[lbm.nx - 1, j, k] = lbm.v[1, j, k]
        else:
            for j, k in ti.ndrange(lbm.ny, lbm.nz):
                _slbm_bc_point_3d(0, ti.Vector([0, j, k]), ti.Vector([1, j, k]), lbm)
                _slbm_bc_point_3d(
                    1, ti.Vector([lbm.nx - 1, j, k]), ti.Vector([lbm.nx - 2, j, k]), lbm
                )
        if ti.static(lbm.bc[2] == BC_FLOW.periodic and lbm.bc[3] == BC_FLOW.periodic):
            for i, k in ti.ndrange(lbm.nx, lbm.nz):
                lbm.rho[i, 0, k] = lbm.rho[i, lbm.ny - 2, k]
                lbm.v[i, 0, k] = lbm.v[i, lbm.ny - 2, k]
                lbm.rho[i, lbm.ny - 1, k] = lbm.rho[i, 1, k]
                lbm.v[i, lbm.ny - 1, k] = lbm.v[i, 1, k]
        else:
            for i, k in ti.ndrange(lbm.nx, lbm.nz):
                _slbm_bc_point_3d(2, ti.Vector([i, 0, k]), ti.Vector([i, 1, k]), lbm)
                _slbm_bc_point_3d(
                    3, ti.Vector([i, lbm.ny - 1, k]), ti.Vector([i, lbm.ny - 2, k]), lbm
                )
        if ti.static(lbm.bc[4] == BC_FLOW.periodic and lbm.bc[5] == BC_FLOW.periodic):
            for i, j in ti.ndrange(lbm.nx, lbm.ny):
                lbm.rho[i, j, 0] = lbm.rho[i, j, lbm.nz - 2]
                lbm.v[i, j, 0] = lbm.v[i, j, lbm.nz - 2]
                lbm.rho[i, j, lbm.nz - 1] = lbm.rho[i, j, 1]
                lbm.v[i, j, lbm.nz - 1] = lbm.v[i, j, 1]
        else:
            for i, j in ti.ndrange(lbm.nx, lbm.ny):
                _slbm_bc_point_3d(4, ti.Vector([i, j, 0]), ti.Vector([i, j, 1]), lbm)
                _slbm_bc_point_3d(
                    5, ti.Vector([i, j, lbm.nz - 1]), ti.Vector([i, j, lbm.nz - 2]), lbm
                )

    def _slbm_apply_flow_bc(self):
        """Apply SLBM flow BC (kernel wrapper)."""
        self._slbm_apply_flow_bc_3d_kernel()

    @ti.kernel
    def _slbm_apply_scalar_bc_3d_kernel(self):
        """Apply D3Q7 scalar BC at all 6 faces for TF, TS, and species."""
        lbm = self.LBM
        for j, k in ti.ndrange(lbm.ny, lbm.nz):
            if ti.static(lbm.temperature):
                lbm.TF.boundary_condition_scalar_aa(0, 0, j, k)
                lbm.TS.boundary_condition_scalar_aa(0, 0, j, k)
                lbm.TF.boundary_condition_scalar_aa(1, lbm.nx - 1, j, k)
                lbm.TS.boundary_condition_scalar_aa(1, lbm.nx - 1, j, k)
            if ti.static(lbm.chemistry):
                for sp in ti.static(list(lbm.species)):
                    if ti.static(not sp.fix and not sp.isInert):
                        sp.boundary_condition_scalar_aa(0, 0, j, k)
                        sp.boundary_condition_scalar_aa(1, lbm.nx - 1, j, k)
        for i, k in ti.ndrange(lbm.nx, lbm.nz):
            if ti.static(lbm.temperature):
                lbm.TF.boundary_condition_scalar_aa(2, i, 0, k)
                lbm.TS.boundary_condition_scalar_aa(2, i, 0, k)
                lbm.TF.boundary_condition_scalar_aa(3, i, lbm.ny - 1, k)
                lbm.TS.boundary_condition_scalar_aa(3, i, lbm.ny - 1, k)
            if ti.static(lbm.chemistry):
                for sp in ti.static(list(lbm.species)):
                    if ti.static(not sp.fix and not sp.isInert):
                        sp.boundary_condition_scalar_aa(2, i, 0, k)
                        sp.boundary_condition_scalar_aa(3, i, lbm.ny - 1, k)
        for i, j in ti.ndrange(lbm.nx, lbm.ny):
            if ti.static(lbm.temperature):
                lbm.TF.boundary_condition_scalar_aa(4, i, j, 0)
                lbm.TS.boundary_condition_scalar_aa(4, i, j, 0)
                lbm.TF.boundary_condition_scalar_aa(5, i, j, lbm.nz - 1)
                lbm.TS.boundary_condition_scalar_aa(5, i, j, lbm.nz - 1)
            if ti.static(lbm.chemistry):
                for sp in ti.static(list(lbm.species)):
                    if ti.static(not sp.fix and not sp.isInert):
                        sp.boundary_condition_scalar_aa(4, i, j, 0)
                        sp.boundary_condition_scalar_aa(5, i, j, lbm.nz - 1)

    def _slbm_apply_scalar_bc_3d(self):
        """Apply scalar BC at all 6 faces (kernel wrapper)."""
        self._slbm_apply_scalar_bc_3d_kernel()

    @ti.kernel
    def _slbm_source_step_kernel(self):
        """Apply source terms: heat exchange + radiation (chemistry lives in slbm_macro_recovery)."""
        lbm = self.LBM
        t_local = lbm.time_lattice
        tf_delay = 0.0
        ts_delay = 0.0
        if ti.static(lbm.temperature):
            tf_delay = lbm.TF_delay[None]
            ts_delay = lbm.TS_delay[None]
        for idx in ti.grouped(lbm.rho):
            if ti.static(lbm.temperature):
                solid_local = lbm.solid[idx]
                rho_local = lbm.rho[idx]
                if t_local >= tf_delay and t_local >= ts_delay:
                    lbm.TS.dS[idx] = 0.0
                    lbm.TF.dS[idx] = 0.0
                    if solid_local > 0:
                        if solid_local < 1:
                            # 保能解析气固交换（温差 exp(-a) 衰减，q 两侧同值入账；a<<1 时与旧显式一阶
                            # 同值），与 2D/3D _evolution、ax _step_sources 同一道算术（R13）。
                            dT = (
                                lbm.TF.physical_value(lbm.TF.S[idx])
                                - lbm.TS.physical_value(lbm.TS.S[idx])
                            )
                            dH = analytic_exchange_heat(
                                dT,
                                lbm.TS.exchangeCoef[idx] * lbm.TS.exchangeSurface[idx],
                                lbm.dt,
                                lbm.TF.capacity_m(idx) * ti.max(rho_local, lbm.tol),
                                lbm.TS.capacity_m(idx) * ti.max(lbm.rhos[idx], lbm.tol),
                            )
                            lbm.TS.dS[idx] += (
                                dH
                                / lbm.TS.capacity_m(idx)
                                / max(lbm.rhos[idx], lbm.tol)
                                / lbm.TS.v_scale
                            )
                            lbm.TF.dS[idx] += (
                                -dH
                                / lbm.TF.capacity_m(idx)
                                / max(rho_local, lbm.tol)
                                / lbm.TF.v_scale
                            )
                        if ti.static(lbm.radiation):
                            lbm.TS.dS[idx] += (
                                lbm.TS.radiation(idx)
                                * lbm.dt
                                / lbm.TS.capacity_m(idx)
                                / max(lbm.rhos[idx], lbm.tol)
                                / lbm.TS.v_scale
                            )
            # 反应源只在 slbm_macro_recovery（_slbm_macro_chemistry）算一次：本 kernel 早于
            # 物种 collide+stream 跑，此处再算一遍会让固相库存消费「输运前」的 dS、气相在
            # macro 里消费「输运后」的 dS（R89 同相位），且白烧一次化学 kernel。chem_delay
            # 门控在 update_dS 内部（chemistry_field_delay 分支），此处不再重复。

    def _slbm_source_step(self):
        """Apply source terms (kernel wrapper)."""
        self._slbm_source_step_kernel()

    def step(self):
        """Single SLBM flow step; dispatches to the BGK or MRT kernel.

        With thermal/chemical coupling enabled it also updates the D3Q7 scalar fields and applies
        their BCs. s_mrt_D3Q19 is ready before this object exists.
        """
        lbm = self.LBM
        nx, ny, nz = lbm.nx, lbm.ny, lbm.nz
        eps_cell = 1.0

        # Sync SLBM viscosity. visco[None] units are per-model: NONE = physical m2/s (x dt/dx2 applied
        # later in viscosity()), CONSTANT = already LU; a raw copy leaves NONE tau~0.5, off by 5 orders
        # at dx=1e-4. Sutherland/MIXTURE need per-cell nu (scalar _slbm_nu can't) => loud reject.
        _vm = lbm.viscosity_model
        # Host mirror (captured from visco[None] at its write sites): same stored
        # f32/f64 value, no device→host sync per step. visco is never written
        # during stepping; SLBM rejects Sutherland/MIXTURE (no per-cell nu).
        if _vm == VISCOSITY_MODEL.NONE:
            self._slbm_nu[None] = lbm._visco_host * lbm.dt / lbm.dx**2
        elif _vm == VISCOSITY_MODEL.CONSTANT:
            self._slbm_nu[None] = lbm._visco_host
        else:
            raise NotImplementedError(
                f"SLBM streaming supports viscosity models NONE | CONSTANT only "
                f"(got {_vm!r}): Sutherland/MIXTURE need per-cell nu, which the "
                "scalar _slbm_nu cannot represent"
            )

        # Flow BC applied before kernel (ensures boundary grid points have correct ρ/v)
        self._slbm_apply_flow_bc()

        # BC 盖章后、主 kernel 前快照宏量：拉取全部读快照。
        _snap_macro_pre_kernel(lbm.rho, lbm.v, self._rho_pre, self._v_pre)

        if lbm.collision_model == COLLISION_MODEL.BGK:
            _step_bgk_kernel(
                lbm.rho,
                lbm.v,
                self._rho_pre,
                self._v_pre,
                self._slbm_nu,
                lbm.e19,
                lbm.w19,
                lbm.ext_f,
                lbm.force_term_model,
                lbm.eos,
                eps_cell,
                nx,
                ny,
                nz,
                lbm,
            )
        elif lbm.collision_model == COLLISION_MODEL.MRT:
            _step_mrt_kernel(
                lbm.rho,
                lbm.v,
                self._rho_pre,
                self._v_pre,
                self._slbm_nu,
                lbm.s_mrt_D3Q19,
                lbm.M19,
                lbm.invM19,
                lbm.e19,
                lbm.w19,
                lbm.ext_f,
                lbm.force_term_model,
                lbm.eos,
                eps_cell,
                nx,
                ny,
                nz,
                lbm,
            )
        else:
            raise NotImplementedError(
                f"SLBM 3D collision model {lbm.collision_model} not implemented"
            )

        # Scalar BC + source terms (handled separately when temperature/chemistry enabled)
        if lbm.temperature or lbm.chemistry:
            self._slbm_apply_scalar_bc_3d()
            self._slbm_source_step()

        lbm._advance_even_step()
        lbm._advance_time()
        # tLattice 由 LBM3D.step() 统一 +1，此处不再 +1（否则双倍计数）。
