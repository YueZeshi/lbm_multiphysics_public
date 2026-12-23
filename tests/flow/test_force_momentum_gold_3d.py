"""3D 周期均匀体积力动量守恒（牛顿第二定律黄金判据，3D 版）。

与 2D 版（test_force_momentum_gold.py）同判据：完全周期域 + 均匀体积力，
无壁面/无剪切/无稳态过程，牛顿第二定律要求 d⟨u_x⟩/dt = g。

实测（，f32，g=1e-4）：
   - 旧未偏移梯形权重 (1−ω/2)：斜率/g = 0.23076 —— 3D 与 2D 同源缺陷
     （该逃生舱已删除，现由 assert-raise 腿钉住）
   - 偏移速度 u* = v + F/2 + 源权重 (1−ω/2)（默认全权重）：斜率/g = 1.0
"""

import numpy as np
import pytest
import taichi as ti

from LBM.LBM3D import LBM3DSolver
from LBM.util.flag import BC_FLOW

N = 8
NU = 0.05
GX = 1.0e-4
STEPS = 300
SAMPLE_EVERY = 20
FIT_FROM = 20


def _momentum_slope_over_g(guo_shift, collision_model=None):
    """六面全周期 + 均匀体积力，返回线性拟合斜率 / g。"""
    ti.init(arch=ti.cpu, default_fp=ti.f32)
    if collision_model is None:
        s = LBM3DSolver(X=N, Y=N, Z=N, dx=1.0, dt=1.0, name="gold_mom_3d")
    else:
        s = LBM3DSolver(X=N, Y=N, Z=N, dx=1.0, dt=1.0, name="gold_mom_3d",
                        collision_model=collision_model)
    s.visco[None] = NU
    s.ext_f[None] = ti.Vector([GX, 0.0, 0.0])
    s.set_guo_velocity_shift(guo_shift)
    s.init_python()
    for b in range(6):
        s.set_BC(b, BC_FLOW.periodic)
    s.init_kernel()

    samples = []
    for t in range(1, STEPS + 1):
        s.step()
        if t % SAMPLE_EVERY == 0:
            samples.append((t, float(s.v.to_numpy()[:, :, :, 0].mean())))
    t_arr = np.array([t for t, _ in samples], dtype=np.float64)
    u_arr = np.array([u for _, u in samples], dtype=np.float64)
    mask = t_arr >= FIT_FROM
    slope = np.polyfit(t_arr[mask], u_arr[mask], 1)[0]
    return slope / GX


@pytest.mark.slow
def test_gold_criterion_shift_on():
    """默认（guo_shift=True 偏移速度）：d⟨u⟩/dt = g 精确成立（±1%）。"""
    ratio = _momentum_slope_over_g(True)
    assert ratio == pytest.approx(1.0, abs=0.01), ratio


def test_legacy_trapezoid_rejected():
    """旧 (1−ω/2) 定量钉子翻转为 assert-raise：False 档已删除（R86）。"""
    ti.init(arch=ti.cpu, default_fp=ti.f32)
    s = LBM3DSolver(X=N, Y=N, Z=N, dx=1.0, dt=1.0, name="gold_mom_3d_legacy")
    with pytest.raises(ValueError, match=r"set_guo_velocity_shift\(False\) was removed"):
        s.set_guo_velocity_shift(False)
    assert s.guo_shift is True


@pytest.mark.slow
def test_gold_criterion_mrt_moment_space_source():
    """MRT（Guo-MRT 矩空间源）：d⟨u⟩/dt = g 精确成立（±1%）。 修复前的缺陷签名：MRT 动量矩守恒（s=0），BGK 的 feq(u+F/2)
    偏移补偿通道（动量向 ρu* 弛豫）不存在，速度空间源只乘剪切 margin 时
    净注入 = (1−1/2τ)·g = 0.23077·g（实测）。修复 = 源投影到矩空间逐模
    施加 (1−s_i/2)（守恒模 margin=1），见 _collision.mrt_collide_D3Q19。
    """
    from LBM.util.flag import COLLISION_MODEL

    ratio = _momentum_slope_over_g(True, COLLISION_MODEL.MRT)
    assert ratio == pytest.approx(1.0, abs=0.01), ratio
