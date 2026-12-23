"""test_sync_macro_boundary_only.py — 2D `sync_macro_from_f` 必须只写边界平面。

背景（2026-12-05 GPU 优化迭代）：`sync_macro_from_f` 的任务是把 BC 内核刚改过的
`f_comp` 反映回 rho/v。BC 内核（NEE / REGULARIZED / BOUZIDI，AB 与 AA）只在
4 个面平面（3D 6 个）+ 落在面平面上的角点写 f，然而旧实现遍历整个 `_sparse_iter`
（1024x512 = 524288 格），只为了刷新 O(nx+ny) 格——RTX 4060 上 2D AB 单步的 20 %
（`tests/docs/experiments/gpu_onsite_2d_1024x512_ab_kernel_profile_2026-12-05.json`）。

两条腿（都对哨兵值生效，所以回退到全域扫描 / 漏掉面都会红）：
1. **内部不写**：内部格的 rho/v 先写成哨兵 0.5，调用内核后必须逐位原样保留。
2. **面覆盖**：面格的哨兵必须被刷新成按 f_comp 逐格重算的值（≤2 ulp：Taichi 的
   fast-math 会重结合求和，内核与 numpy 顺序累加差最后一位是常态，不是缺陷）。
"""

import numpy as np
import taichi as ti

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import BC_FLOW, STREAMING_MODEL

NX, NY = 40, 16
SENTINEL = np.float32(0.5)
# Taichi fast-math 重结合后的最后一位偏差；缺面/漏面的偏差是 O(1e-2)，量级差 5 个数量级。
ULP_TOL = 4.0 * float(np.spacing(np.float32(1.0)))


def _case_2d():
    ti.init(arch=ti.cpu)
    s = LBM2DSolver(X=NX, Y=NY, streaming_model=STREAMING_MODEL.AB)
    s.set_BC(0, BC_FLOW.inlet)
    s.set_BC(1, BC_FLOW.outlet)
    s.set_BC(2, BC_FLOW.wall)
    s.set_BC(3, BC_FLOW.wall)
    s.set_v_BC_value(0, [0.01, 0.0, 0.0])
    s.set_rho_BC_value(0, 1.0)
    s.set_rho_BC_value(1, 1.0)
    s.init_simulation()
    return s


def _masks(lb):
    face = np.zeros((NX, NY), dtype=bool)
    if lb.bc[0] != BC_FLOW.periodic:
        face[0, :] = True
    if lb.bc[1] != BC_FLOW.periodic:
        face[NX - 1, :] = True
    if lb.bc[2] != BC_FLOW.periodic:
        face[:, 0] = True
    if lb.bc[3] != BC_FLOW.periodic:
        face[:, NY - 1] = True
    solid = np.asarray(lb.solid.to_numpy(), dtype=np.float32).reshape(NX, NY)
    wall = np.asarray(lb.wall_mask.to_numpy(), dtype=np.float32).reshape(NX, NY)
    free = (solid < 1) & (wall < 1)
    return (face & free), (free & ~face)


def _reference_macros(lb):
    """按 sync_macro_from_f 的算术重算 rho/v：动量求和，非 INCOMPRESSIBLE 再除 rho。"""
    from LBM.util.flag import FLUID_STATE_EQUATION

    f = [np.asarray(lb.f_comp[s].to_numpy(), dtype=np.float32).reshape(NX, NY) for s in range(9)]
    e9 = np.asarray(lb.e9.to_numpy(), dtype=np.int32)
    rho = np.zeros((NX, NY), dtype=np.float32)
    v = np.zeros((NX, NY, 3), dtype=np.float32)
    for s in range(9):
        rho = rho + f[s]
        v = v + e9[s][None, None, :].astype(np.float32) * f[s][..., None]
    if lb.eos != FLUID_STATE_EQUATION.INCOMPRESSIBLE:
        v = v / np.maximum(rho, 1e-12)[..., None]
    return rho, v


def test_sync_refreshes_faces_and_leaves_interior_untouched():
    s = _case_2d()
    lb = s
    for _ in range(5):
        s.step()

    face, interior = _masks(lb)
    assert face.sum() > 0 and interior.sum() > 0, "掩码两条腿都要非空，否则门没有牙"

    rho_np = np.asarray(lb.rho.to_numpy(), dtype=np.float32).reshape(NX, NY).copy()
    v_np = np.asarray(lb.v.to_numpy(), dtype=np.float32).reshape(NX, NY, 3).copy()
    rho_np[face | interior] = SENTINEL
    v_np[face | interior] = SENTINEL
    lb.rho.from_numpy(rho_np.reshape(NX, NY, 1))
    lb.v.from_numpy(v_np.reshape(NX, NY, 1, 3))

    s.flow.sync_macro_from_f(s.flow.LBM._buf_f)

    rho = np.asarray(lb.rho.to_numpy(), dtype=np.float32).reshape(NX, NY)
    v = np.asarray(lb.v.to_numpy(), dtype=np.float32).reshape(NX, NY, 3)

    # 腿 1：内部格逐位保持哨兵（全域扫描实现会覆盖它们 → 红）
    assert np.all(rho[interior] == SENTINEL), (
        "内部格 rho 被同步内核改写——sync_macro_from_f 必须只写边界平面"
    )
    assert np.all(v[interior] == SENTINEL), (
        "内部格 v 被同步内核改写——sync_macro_from_f 必须只写边界平面"
    )

    # 腿 2：面格哨兵被刷新为 f_comp 重算值（漏面 → 哨兵残留 / 偏差 O(1e-2) → 红）
    rho_ref, v_ref = _reference_macros(lb)
    d_rho = np.abs(rho[face] - rho_ref[face])
    d_v = np.abs(v[face] - v_ref[face])
    assert d_rho.max() <= ULP_TOL, (
        f"面格 rho 未按 f_comp 刷新：max|Δ|={d_rho.max():.3e} > {ULP_TOL:.1e}"
    )
    assert d_v.max() <= ULP_TOL, (
        f"面格 v 未按 f_comp 刷新：max|Δ|={d_v.max():.3e} > {ULP_TOL:.1e}"
    )
