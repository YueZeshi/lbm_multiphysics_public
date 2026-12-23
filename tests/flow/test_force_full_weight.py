"""test_force_full_weight.py — Guo 源项权重（全权重强制；False 逃生舱已删除）。

背景：
   - 本实现的 feq 吃偏移速度 u*=v+F/2，源项权重 (1−ω/2)；两者互补，
     完全周期 + 均匀体积力下净动量注入精确。
   - 决定性判据（牛顿第二定律要求 d⟨u⟩/dt = g）：
       偏移速度 + 源权重 (1−ω/2) → d⟨u⟩/dt = 1.00000·g（偏差 +2.3e-6）⇒ 精确
       旧的未偏移梯形逃生舱     → d⟨u⟩/dt = 0.23075·g（注入缺失 77%）
     见 `tests/flow/test_force_momentum_gold.py`。
   - `set_guo_velocity_shift(False)` 已退役：点名 raise「was removed」（R86/R57）；
     `set_guo_velocity_shift(True)` 是 no-op，`s.guo_shift` 恒为 True。

注意 `_poiseuille_amplitude_ratio` 的**工况依赖性**：下面 Poiseuille 那一档的
读数（≈0.979）不是渐近值——它与 NX 和步数都有关（NX=4/8/32 → 0.966/0.979/0.990，
且随时间以 ~1e-7/步 缓慢下漂）。所以此处只做 ±4% 的冒烟断言，真正的定量判据是
`test_force_momentum_gold.py` 里的动量守恒。
"""

import pytest
import taichi as ti

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import BC_FLOW

NX, NY, NU, GX = 8, 25, 0.05, 3.0e-5
STEPS = 16000


def _poiseuille_amplitude_ratio():
    """稳态 Poiseuille 幅值 / 教科书 g·H²/(8ν)（默认全权重）。"""
    ti.init(arch=ti.cpu, default_fp=ti.f32)
    s = LBM2DSolver(X=NX, Y=NY, Z=1.0, dx=1.0, dt=1.0, name="ff_test")
    s.visco[None] = NU
    s.ext_f[None] = ti.Vector([GX, 0.0, 0.0])
    s.init_python()
    for b, v in ((0, BC_FLOW.periodic), (1, BC_FLOW.periodic),
                 (2, BC_FLOW.wall), (3, BC_FLOW.wall)):
        s.set_BC(b, v)
    s.init_kernel()
    for _ in range(STEPS):
        s.step()
    H = NY - 1
    u_max = float(s.v.to_numpy()[NX // 2, :, 0, 0].max())
    return u_max / (GX * H * H / (8.0 * NU))


def test_default_is_full_weight():
    """默认即为全权重（不需要显式调用开关）。"""
    ti.init(arch=ti.cpu, default_fp=ti.f32)
    s = LBM2DSolver(X=4, Y=4, Z=1.0, dx=1.0, dt=1.0, name="ff_flag")
    assert s.guo_shift is True


def test_legacy_shift_off_rejected():
    """旧契约「可显式关闭」翻转为 assert-raise；True 是 no-op。"""
    ti.init(arch=ti.cpu, default_fp=ti.f32)
    s = LBM2DSolver(X=4, Y=4, Z=1.0, dx=1.0, dt=1.0, name="ff_flag2")
    with pytest.raises(ValueError, match=r"set_guo_velocity_shift\(False\) was removed"):
        s.set_guo_velocity_shift(False)
    assert s.guo_shift is True
    s.set_guo_velocity_shift(True)
    assert s.guo_shift is True


@pytest.mark.slow
def test_default_amplitude_matches_textbook():
    """默认（全权重）：Poiseuille 幅值回到教科书值（此工况读数 ≈0.979，±4% 冒烟）。"""
    ratio = _poiseuille_amplitude_ratio()
    assert ratio == pytest.approx(1.0, abs=0.04), f"ratio={ratio:.5f}"


def test_legacy_trapezoid_rejected():
    """旧 (1−ω/2) 幅值腿翻转为 assert-raise：逃生舱不再能复现旧读数。"""
    ti.init(arch=ti.cpu, default_fp=ti.f32)
    s = LBM2DSolver(X=4, Y=4, Z=1.0, dx=1.0, dt=1.0, name="ff_legacy")
    with pytest.raises(ValueError, match=r"set_guo_velocity_shift\(False\) was removed"):
        s.set_guo_velocity_shift(False)
    assert s.guo_shift is True
