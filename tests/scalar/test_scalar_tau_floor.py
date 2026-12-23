"""test_scalar_tau_floor.py — D2Q5 标量 τ 地板契约（ 去钳位轮）。

钉住 的「去 2D 标量 ω 钳位」重构契约：
  * τ 下限在设率处抬到 TAU_SCALAR_MIN = TAU_MIN（ScalarField.tau 与
    _init_mrt_rates），ω ≤ OMEGA_SCALAR_MAX = 1/TAU_MIN ≈ 1.9996 由构造成立；
  * 碰撞内核（bgk_collide_D2Q5）不再做静默 ω 钳位；
  * D_lu 低于地板时仍发 RuntimeWarning（不静默）且有效 ω 恰为
    1/TAU_MIN ≈ 1.9996（与钳位时代数值等效，唯一被根除的是 τ=0.5→ω=2.0
    恰好临界的 f32 敏感路径——由 test_taichi_kernels 的 NaN 回归守护）。 勘误（本段此前全是陈旧数字）：旧文写 TAU_SCALAR_MIN = 1/1.95、
「ω ≤ 1.95」与「有效 ω 恰为 1.95」——那是 OMEGA_MRT_MAX = 1.95 时代的数；
该常量已于 退役，TAU_SCALAR_MIN 现在是 TAU_MIN = 0.5001 的别名，
OMEGA_SCALAR_MAX = 1/TAU_MIN = 1.99960。腿本身断言的是常量，所以一直是绿的，
红的是这段说明书（由
§3.4 抓出）。

背景： 曾直接移除内核钳位（τ 仍可取 0.5），
test_no_nan_after_10_steps_chem 概率性失败后回滚；本轮按 CONTRIBUTING.md
处方先抬 τ 地板、再去钳位。
"""

from __future__ import annotations

import warnings

import pytest

from LBM.LBM2D import LBM2DSolver
from LBM.util.constant import OMEGA_SCALAR_MAX, TAU_SCALAR_MIN

NX = NY = 8


def _make_thermal_solver(name):
    s = LBM2DSolver(
        X=0.01, Y=0.01, Z=0.001, dx=0.001, dt=1e-5,
        name=name, isThermal=True,
    )
    s.init_simulation()
    s.init_kernel()
    return s


def test_mrt_rates_floored_at_omega_max():
    """D_lu 远低于地板：MRT 设率恰好 ω=1.95 且发 RuntimeWarning（不静默）。"""
    s = _make_thermal_solver("tau_floor_lowD")
    # D_lu = D_phys * dt / dx² = D * 1e-5 / 1e-6 = 10·D → 取 1e-7 得 D_lu=1e-6。
    s.set_fluid_thermal_diff(1e-7)
    with pytest.warns(RuntimeWarning, match="raises the effective diffusivity"):
        s.TF._init_mrt_rates()
    omega = float(s.TF.s_mrt_q5.to_numpy()[1])
    assert omega == pytest.approx(1.0 / TAU_SCALAR_MIN, rel=1e-6)
    assert omega == pytest.approx(OMEGA_SCALAR_MAX, rel=1e-6)


def test_mrt_rates_unclamped_above_floor():
    """D_lu 高于地板：ω = 1/(3D_lu+0.5)，不受任何钳位影响。"""
    s = _make_thermal_solver("tau_floor_highD")
    # D_lu = 0.01 → τ = 0.53 → ω ≈ 1.8868（钳位时代同样不触发）。
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s.set_fluid_thermal_diff(1e-3)
        s.TF._init_mrt_rates()
    omega = float(s.TF.s_mrt_q5.to_numpy()[1])
    assert omega == pytest.approx(1.0 / (3.0 * 0.01 + 0.5), rel=1e-5)
    assert omega < OMEGA_SCALAR_MAX


def test_tau_scalar_min_constant_consistent():
    """常量单源真相：TAU_SCALAR_MIN ≡ 1/OMEGA_SCALAR_MAX。"""
    assert TAU_SCALAR_MIN == pytest.approx(1.0 / OMEGA_SCALAR_MAX)
    assert TAU_SCALAR_MIN > 0.5  # 严格离开 ω=2.0 临界
