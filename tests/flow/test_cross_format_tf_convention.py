"""test_cross_format_tf_convention.py — #5/#6 跨格式 TF 热口径统一 parity。

化学量纲审计 #5/#6：2D/3D 的 TF 热归一化统一 lattice rho（F21 +
volumetric_heat_capacity 访问器；ax 为同一约定的自身容量实现）。
本测试用**同一格子参数**的 0-D 多孔换热盒验证 2D 与 3D 的 TF/TS
热响应逐点一致（传输无操作、纯交换）——口径分裂会直接表现为
ΔT 比例 = rho0 = 1.185。
"""

import pytest
import taichi as ti

from LBM.LBM2D import LBM2DSolver
from LBM.LBM3D import LBM3DSolver
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL

DT = 1e-5
TR = (300.0, 1300.0)
N = 6


def _case_2d():
    ti.init(arch=ti.cpu)
    s = LBM2DSolver(
        N, N, 1.0, 1.0, DT, "xconv_2d", isThermal=True,
        isChemical=False, isPoro=False, isRadiation=False,
        streaming_model=__import__("LBM.util.flag", fromlist=["STREAMING_MODEL"]).STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK,
    )
    for f in (0, 1, 2, 3):
        s.set_BC(f, BC_FLOW.periodic)
    s.set_fluid_Trange(list(TR))
    s.set_solid_Trange(list(TR))
    s.init_simulation()
    s.solid.fill(0.5)
    s.rho.fill(1.0)
    s.rhos.fill(500.0)
    s.TS.exchangeCoef.fill(2e5)
    s.TS.exchangeSurface.fill(1.0)
    s.TF.S.fill(0.5)
    s.TS.S.fill(0.1)
    s.init_kernel()
    for _ in range(200):
        s.step()
    return s.TF.S.to_numpy().mean(), s.TS.S.to_numpy().mean()


def _case_3d():
    ti.init(arch=ti.cpu)
    s = LBM3DSolver(
        N, N, N, 1.0, DT, "xconv_3d", isThermal=True,
        isChemical=False, isPoro=False, isRadiation=False,
        streaming_model=__import__("LBM.util.flag", fromlist=["STREAMING_MODEL"]).STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK,
    )
    for f in (0, 1, 2, 3, 4, 5):
        s.set_BC(f, BC_FLOW.periodic)
    # 3D 的保守 faceFlux 固相导热不接受周期标量面；本夹具只测均匀 0-D 换热，
    # 六个 TS 面给 zeroGradient 即可，不引入边界通量。
    for f in (0, 1, 2, 3, 4, 5):
        s.set_TS_BC(f, BC.zeroGradient)
    s.set_fluid_Trange(list(TR))
    s.set_solid_Trange(list(TR))
    s.init_simulation()
    s.solid.fill(0.5)
    s.rho.fill(1.0)
    s.rhos.fill(500.0)
    s.TS.exchangeCoef.fill(2e5)
    s.TS.exchangeSurface.fill(1.0)
    s.TF.S.fill(0.5)
    s.TS.S.fill(0.1)
    s.init_kernel()
    for _ in range(200):
        s.step()
    return s.TF.S.to_numpy().mean(), s.TS.S.to_numpy().mean()


@pytest.mark.slow
def test_2d_3d_thermal_pulse_parity():
    """同一 LU 参数：2D 与 3D 的换热热响应一致（口径统一）。"""
    tf2, ts2 = _case_2d()
    tf3, ts3 = _case_3d()
    assert tf2 == pytest.approx(tf3, rel=2e-3), f"TF: 2D={tf2:.6f} vs 3D={tf3:.6f}"
    assert ts2 == pytest.approx(ts3, rel=2e-3), f"TS: 2D={ts2:.6f} vs 3D={ts3:.6f}"
    # 均朝平衡温度收敛（排除"两边都错但相等"）
    t_star = (1000.0 * 1.0 * 0.5 + 1000.0 * 500.0 * 0.1) / (1000.0 * 1.0 + 1000.0 * 500.0)
    tf_star = (t_star - TR[0]) / (TR[1] - TR[0])
    assert abs(tf2 - tf_star) < abs(0.5 - tf_star), "2D 未朝平衡温度收敛"
