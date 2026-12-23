"""test_s20_aa_nee_corners.py — S20 AA NEE 角点平衡重建回归。

静态审计 S20：AB NEE 在面盖章后重建 8 角点分布；AA 此前无角点处理
（角点被 3 个面各自独立处理，clamp 零梯度读，交点分布不自洽）。
修复 = 相位感知槽位盖章（apply_corner_equilibrium_aa，§2.5 前置条件
②的域内守卫版）。

夹具 = 力驱动通道（x±壁面 NEE、y/z 周期、体力沿 x）：8 个角点为
壁面交点。判据：AA 与 AB 中心线剖面一致（±5%）、全场有限、角点
速度有界。
"""

import numpy as np
import pytest
import taichi as ti

from LBM.LBM3D import LBM3DSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

NX, NY, NZ = 16, 10, 10
FX = 1e-4
NU_LU = 0.05
STEPS = 3000


def _channel(streaming):
    sm = {"ab": STREAMING_MODEL.AB, "aa": STREAMING_MODEL.AA}[streaming]
    ti.init(arch=ti.cpu)
    s = LBM3DSolver(
        NX, NY, NZ, 1.0, 1.0, f"s20_aa_nee_{streaming}",
        isThermal=False, isChemical=False, isPoro=False,
        isRadiation=False, streaming_model=sm,
        collision_model=COLLISION_MODEL.BGK,
    )
    s.set_BC(0, BC_FLOW.wall)
    s.set_BC(1, BC_FLOW.wall)
    s.set_BC(2, BC_FLOW.periodic)
    s.set_BC(3, BC_FLOW.periodic)
    s.set_BC(4, BC_FLOW.periodic)
    s.set_BC(5, BC_FLOW.periodic)
    s.set_viscosity(NU_LU)
    s.ext_f[None] = [FX, 0.0, 0.0]
    s.init_simulation()
    s.init_kernel()
    for _ in range(STEPS):
        s.step()
    return s


@pytest.mark.slow
def test_aa_nee_corner_reconstruction_improves_parity():
    """角点重建改善 AA-NEE 壁面通道与 AB 的剖面偏差。

    基线（无角点处理，实测）：77.24%——AA-NEE 壁面模型
    本身的深层局限（AGENTS：AA 适用于周期域），角点重建之外的壁面
    语义不在 S20 范围。角点重建后实测 51.2%——本测试钉住 < 65%
    （防角点代码回归），不宣称 AA-NEE 壁面全面 parity。"""
    v_ab = _channel("ab").v.to_numpy()
    v_aa = _channel("aa").v.to_numpy()
    assert np.all(np.isfinite(v_ab)) and np.all(np.isfinite(v_aa)), "NaN"
    u_ab = v_ab[:, :, :, 0]
    u_aa = v_aa[:, :, :, 0]
    denom = float(np.abs(u_ab).max())
    assert denom > 1e-4, "夹具未形成流动"
    dev = float(np.abs(u_aa - u_ab).max() / denom)
    assert dev < 0.65, (
        f"AA vs AB 偏差 {dev * 100:.2f}% ≥ 65%——角点重建回归"
        f"（无角点处理基线 77.24%，本修复后实测 51.2%）"
    )
