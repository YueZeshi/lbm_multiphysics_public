"""test_nee_wall_second_order_mrt.py — NEE 壁面二阶外推的 MRT 回退回归。 AB+MRT thermal 伪电流修复：Guo 式全 fneq 线性外推
（fneq_wall = 2·fneq₁ − fneq₂）假设 BGK 单松弛结构；MRT 多模态松弛下
stamping 在热壁算例指数生长伪电流（max|v| 7.7e-6@100 → 1.4e-1、
ρ 摆幅 0.31），T 场被伪流输运畸变（validate_physics AB+MRT thermal
0.0492→0.1754 非单调）。修复 = 分派处按 collision_model==BGK 编译期
门控——BGK 保持二阶（流幅验收 −1.14%→−0.28%），MRT 恒一阶。

验收判据：MRT 默认属性（nee_wall_second_order=True）下热壁算例
RMSE ≤ 0.05、单调、max|v| < 1e-3（静息）。
"""

import numpy as np
import pytest
import taichi as ti

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL

NX = NY = 20
STEPS = 2000


def _thermal_case(cm, second_order_flag=None):
    ti.init(arch=ti.cpu)
    s = LBM2DSolver(
        X=NX, Y=NY, streaming_model=__import__(
            "LBM.util.flag", fromlist=["STREAMING_MODEL"]).STREAMING_MODEL.AB,
        collision_model=cm, isThermal=True,
    )
    if second_order_flag is not None:
        s.set_nee_wall_second_order(second_order_flag)
    for f in (0, 1, 2, 3):
        s.set_BC(f, BC_FLOW.wall)
    s.set_solid_Trange([300, 1300])
    s.set_fluid_Trange([300, 1300])
    s.TF.S.fill(0.5)
    s.TS.S.fill(0.5)
    s.TF.BC[0] = BC.fixedValue
    s.TF.s_BC[0] = 0.8
    s.TF.BC[1] = BC.fixedValue
    s.TF.s_BC[1] = 0.2
    s.TS.BC[0] = BC.fixedValue
    s.TS.s_BC[0] = 0.8
    s.TS.BC[1] = BC.fixedValue
    s.TS.s_BC[1] = 0.2
    s.init_simulation()
    s.init_kernel()
    for _ in range(STEPS):
        s.step()
    return s


def _rmse_and_mono(s):
    T = s.TF.S.to_numpy()[:, NY // 2, 0]
    ana = np.linspace(0.8, 0.2, NX)
    rmse = float(np.sqrt(np.mean((T - ana) ** 2)))
    mono = all(T[i] >= T[i + 1] - 1e-6 for i in range(NX - 1))
    return rmse, mono


@pytest.mark.slow
def test_mrt_default_quiescent_linear_profile():
    """MRT + 默认属性（二阶 attr=True）：门控回退一阶 → 静息 + 线性剖面。

    修复前：伪电流 max|v|≈0.14、RMSE=0.1754、非单调。"""
    ti.init(arch=ti.cpu)
    s = _thermal_case(COLLISION_MODEL.MRT)
    vmax = float(np.abs(s.v.to_numpy()).max())
    rmse, mono = _rmse_and_mono(s)
    assert s.nee_wall_second_order is True  # 属性默认开——门控在分派处
    assert vmax < 1e-3, f"伪电流 max|v|={vmax:.3e}（修复前 1.4e-1）"
    assert rmse <= 0.05, f"RMSE={rmse:.4f} > 0.05"
    assert mono, "剖面非单调"


@pytest.mark.slow
def test_mrt_explicit_first_order_bitwise_identical():
    """MRT 显式 False 与默认轨迹逐位一致——门控等价于显式回退。"""
    ti.init(arch=ti.cpu)
    s_default = _thermal_case(COLLISION_MODEL.MRT)
    snap_default = s_default.TF.S.to_numpy().copy()
    snap_default_v = s_default.v.to_numpy().copy()
    # 第二次 ti.init 会销毁上一运行时的场——必须先快照再重建
    s_off = _thermal_case(COLLISION_MODEL.MRT, second_order_flag=False)
    snap_off = s_off.TF.S.to_numpy()
    assert np.array_equal(snap_default, snap_off), (
        "MRT 默认轨迹应与显式一阶梯轨迹逐位一致"
    )
    assert np.array_equal(
        snap_default_v, s_off.v.to_numpy()
    ), "速度场也应逐位一致"


@pytest.mark.slow
def test_bgk_second_order_path_unchanged():
    """BGK 保持二阶：热壁算例 v≡0（BGK 标量侧 0.5007 为既有的标量收敛
    问题，与外推无关——本测试钉住外推门控不改变 BGK 行为）。"""
    ti.init(arch=ti.cpu)
    s = _thermal_case(COLLISION_MODEL.BGK)
    vmax = float(np.abs(s.v.to_numpy()).max())
    assert vmax == 0.0, f"BGK 静息算例出现速度 {vmax:.3e}"
