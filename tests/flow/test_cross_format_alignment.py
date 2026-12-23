"""test_cross_format_alignment.py — LBM2D 跨格式对齐回归（AB 为基准）。

钉住 跨格式对标（benchmarks/vv2d/cross_format_alignment.py）
的结论：

  * AA 与 AB 完全对齐：金判据 slope/g 0.99999（BGK/MRT），体力通道
    R²≈0.9999、幅值偏差 ≤0.7%（MRT-Guo 修复后）。
  * SLBM 是包络受限格式：速度级重构在 ω>1 不稳定（负 eff_rho 权重，
    实测 NaN），τ<1.05 时钳位把等效黏度抬高到 ≥0.183 LU，力驱动幅值
    塌缩（−88%@ν_lu=0.0375）——init_slbm 现发 RuntimeWarning；
    包络内（τ≥1.05）形状 R²=0.99996、幅值残差 ≈−10%（速度级方案偏差，
    修复需方案级推导，未做）。

高黏度工作点（dx=dt=1、ν_lu=0.25、τ=1.25）三格式同场对标：
  AB +0.28% / AA +0.70% / SLBM −10.25%（幅度对 analytic）。
"""

from __future__ import annotations

import numpy as np
import pytest
import taichi as ti

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

NX, NY = 40, 20
NU_LU = 0.10          # 扩散数 w=5.98ν=0.598 < 0.95：新包络内（）
FX = 7e-5
STEPS = 6000


def _run(sm, cm):
    ti.init(arch=ti.cpu, default_fp=ti.f32)
    s = LBM2DSolver(
        X=NX, Y=NY, Z=1.0, dx=1.0, dt=1.0, name=f"xalign_{sm.name}_{cm.name}",
        isThermal=False, isChemical=False, isPoro=False, isRadiation=False,
        streaming_model=sm, collision_model=cm,
    )
    s._allocate_fields()
    s.set_BC(0, BC_FLOW.periodic)
    s.set_BC(1, BC_FLOW.periodic)
    s.set_BC(2, BC_FLOW.wall)
    s.set_BC(3, BC_FLOW.wall)
    s.set_viscosity(NU_LU)
    s.ext_f[None] = [FX, 0.0, 0.0]
    if sm == STREAMING_MODEL.SLBM:
        s.slbm.init_slbm()
    s.init_simulation()
    for _ in range(STEPS):
        s.step()
    return s.v.to_numpy()[:, :, 0, 0][NX // 2, :]


@pytest.mark.slow
@pytest.mark.parametrize("col", ["bgk", "mrt"])
def test_aa_matches_ab_within_one_percent(col):
    """AA 与 AB 的通道剖面逐点偏差 <1%（MRT-Guo 修复后）。"""
    cm = COLLISION_MODEL.MRT if col == "mrt" else COLLISION_MODEL.BGK
    ab = _run(STREAMING_MODEL.AB, cm)
    aa = _run(STREAMING_MODEL.AA, cm)
    dev = float(np.abs(aa - ab).max() / np.abs(ab).max())
    assert dev < 0.01, f"AA-{col} vs AB max deviation {dev * 100:.3f}%"


@pytest.mark.slow
def test_slbm_envelope_channel_aligned():
    """包络内（ν_lu=0.10 < 0.16）SLBM BGK：迎风松弛修复后形状 R²>0.999、
    幅值对齐 ±5%（ 修复前为 −10% 方案偏差、修复前前为 −88%）。"""
    slbm = _run(STREAMING_MODEL.SLBM, COLLISION_MODEL.BGK)
    H = NY - 1
    umax_th = FX * H * H / (8.0 * NU_LU)
    ys = np.arange(NY) / H
    ana = 4.0 * ys * (1.0 - ys)
    pn = slbm / slbm.max()
    r2 = 1 - np.sum((pn - ana) ** 2) / np.sum((ana - ana.mean()) ** 2)
    err = (slbm.max() - umax_th) / umax_th
    assert r2 > 0.999, f"SLBM profile R²={r2:.6f}"
    assert abs(err) < 0.05, f"SLBM amplitude err {err * 100:.2f}% outside ±5%"


@pytest.mark.slow
def test_slbm_above_envelope_warns():
    """ν_lu>~0.16（扩散数超限）时 init_slbm 必须发 RuntimeWarning（不静默）。"""
    ti.init(arch=ti.cpu, default_fp=ti.f32)
    s = LBM2DSolver(
        X=NX, Y=NY, Z=1.0, dx=1.0, dt=1.0, name="xalign_warn",
        isThermal=False, isChemical=False, isPoro=False, isRadiation=False,
        streaming_model=STREAMING_MODEL.SLBM, collision_model=COLLISION_MODEL.BGK,
    )
    s._allocate_fields()
    s.set_BC(0, BC_FLOW.periodic)
    s.set_BC(1, BC_FLOW.periodic)
    s.set_BC(2, BC_FLOW.wall)
    s.set_BC(3, BC_FLOW.wall)
    s.set_viscosity(0.3)  # > 0.16：扩散数超限，NaN 区
    with pytest.warns(RuntimeWarning, match="diffusion-number"):
        s.slbm.init_slbm()
