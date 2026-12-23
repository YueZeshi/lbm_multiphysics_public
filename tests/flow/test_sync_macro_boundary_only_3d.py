"""test_sync_macro_boundary_only_3d.py — 3D `sync_macro_from_f` 必须只写 6 个面平面。

与 2D 孪生门 `tests/flow/test_sync_macro_boundary_only.py` 同一契约（R13：三格式同一角色
同一道算术）：3D `boundary_condition_nee` 只写 6 面 + 8 角（角在面平面内），
`boundary_condition_regularized` 只写 6 面；旧实现遍历整个 `_sparse_iter`（含 ghost 行），
只为刷新 O(nx*ny) 个面格。

两条腿（对哨兵生效）：内部格逐位保留哨兵；面格被刷新为 f_comp 重算值（≤4 ulp，
fast-math 重结合）。周期面由内核跳过，本门用全非周期盒子。
"""

import numpy as np
import taichi as ti

from LBM.LBM3D import LBM3DSolver
from LBM.util.flag import BC_FLOW, BC_MODEL, COLLISION_MODEL, FLUID_STATE_EQUATION, STREAMING_MODEL

NX = NY = NZ = 8
SENTINEL = np.float32(0.5)
ULP_TOL = 4.0 * float(np.spacing(np.float32(1.0)))


def _case_3d(model=BC_MODEL.NEE):
    ti.init(arch=ti.cpu, cpu_max_num_threads=1, offline_cache=True)
    s = LBM3DSolver(float(NX), float(NY), float(NZ), 1.0, 1.0, f"sync_gate_{model}",
                    isThermal=False, isChemical=False, isPoro=False, isRadiation=False,
                    streaming_model=STREAMING_MODEL.AB,
                    collision_model=COLLISION_MODEL.BGK)
    faces = [BC_FLOW.wall] * 6
    faces[0] = BC_FLOW.inlet
    faces[1] = BC_FLOW.outlet
    for f, bc in enumerate(faces):
        s.set_BC(f, bc)
    s.set_v_BC_value(0, [0.01, 0.0, 0.0])
    s.set_rho_BC_value(0, 1.0)
    s.set_rho_BC_value(1, 1.0)
    s.set_viscosity(0.02)
    s.boundary_condition_model = model
    s.init_simulation()
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.init_kernel()
    for _ in range(3):
        s.step()
    return s


def _face_mask(lb):
    face = np.zeros((NX, NY, NZ), dtype=bool)
    face[0, :, :] = True
    face[NX - 1, :, :] = True
    face[:, 0, :] = True
    face[:, NY - 1, :] = True
    face[:, :, 0] = True
    face[:, :, NZ - 1] = True
    solid = np.asarray(lb.solid.to_numpy(), dtype=np.float32).reshape(NX, NY, NZ)
    free = solid < 1
    return (face & free), (free & ~face)


def _reference_macros(lb):
    from LBM.util.constant import VELOCITY_LIMIT

    f = [np.asarray(lb.f_comp[s].to_numpy(), dtype=np.float32).reshape(NX, NY, NZ) for s in range(19)]
    e19 = np.asarray(lb.e19.to_numpy(), dtype=np.int32)
    rho = np.zeros((NX, NY, NZ), dtype=np.float32)
    v = np.zeros((NX, NY, NZ, 3), dtype=np.float32)
    for s in range(19):
        rho = rho + f[s]
        v = v + e19[s][None, None, None, :].astype(np.float32) * f[s][..., None]
    if lb.eos != FLUID_STATE_EQUATION.INCOMPRESSIBLE:
        v = v / np.maximum(rho, 1e-12)[..., None]
    # 3D sync 走 collision.limit_velocity：|v|>VELOCITY_LIMIT 时按比例缩回
    n2 = (v.astype(np.float64) ** 2).sum(-1)
    scale = np.where(n2 > VELOCITY_LIMIT**2, VELOCITY_LIMIT / np.sqrt(np.maximum(n2, 1e-300)), 1.0)
    v = (v * scale[..., None]).astype(np.float32)
    return rho, v


def test_sync_3d_refreshes_faces_and_leaves_interior_untouched():
    # 只跑 NEE：REGULARIZED 走同一个 `sync_macro_from_f`（`step_ab_bc_tail` 的两个分支），
    # 3D CPU 编译一次约 2–4 min，第二份 arm 只重复同一内核。
    s = _case_3d(BC_MODEL.NEE)
    face, interior = _face_mask(s)
    assert face.sum() > 0 and interior.sum() > 0, "两条腿都要非空"

    rho0 = np.asarray(s.rho.to_numpy(), dtype=np.float32)
    v0 = np.asarray(s.v.to_numpy(), dtype=np.float32)
    s.rho.from_numpy(np.full_like(rho0, SENTINEL))
    s.v.from_numpy(np.full_like(v0, SENTINEL))

    # 走真实调用点：step_ab_bc_tail = BC 内核 + sync（sync 是 @ti.func，不能在 Python 域直接调）。
    # 2026-12-08 起 BC 尾核接收「本步规范分布缓冲」参数；拷贝模式就是 _buf_f（= f_comp）。
    s.step_ab_bc_tail(s._buf_f)

    rho = np.asarray(s.rho.to_numpy(), dtype=np.float32).reshape(NX, NY, NZ)
    v = np.asarray(s.v.to_numpy(), dtype=np.float32).reshape(NX, NY, NZ, 3)
    assert np.all(rho[interior] == SENTINEL), "内部格 rho 被改写——sync 必须只写面平面"
    assert np.all(v[interior] == SENTINEL), "内部格 v 被改写——sync 必须只写面平面"

    rho_ref, v_ref = _reference_macros(s)
    d_rho = np.abs(rho[face] - rho_ref[face]).max()
    d_v = np.abs(v[face] - v_ref[face]).max()
    assert d_rho <= ULP_TOL, f"面格 rho 未按 f_comp 刷新 max|Δ|={d_rho:.3e}"
    assert d_v <= ULP_TOL, f"面格 v 未按 f_comp 刷新 max|Δ|={d_v:.3e}"
