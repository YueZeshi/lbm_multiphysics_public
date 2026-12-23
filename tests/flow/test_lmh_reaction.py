"""test_lmh_reaction.py — Langmuir–Hinshelwood 反应类型 oracle（ 实现）。

LMH 速率律：dφ/dt = −k(T)·φ/(1 + K·φ)，一阶吸附物种（第一反应物）。

隐式解析解（每步解析积分的极限，k、K 为常数时全局精确）：
    ln(φ(t)/φ0) + K·(φ(t) − φ0) + k·t = 0
对给定 t 用二分法解 φ(t)，与 LBM 逐 checkpoint 对比。

实现位置：`_analytical_consumed` 的 Newton 分支（K>0 时隐式解，K=0 保持
一阶闭式）；`reaction`/`reaction_with_kr` 使用点除饱和分母。
"""

import numpy as np
import pytest
import taichi as ti

from LBM.LBM2D import LBM2DSolver

K_LMH = 1.5
A_RATE = 1000.0  # b=0, Ea=0 → k(T) = A = 1000 /s 恒定


@pytest.fixture
def lmh_solver():
    ti.init(arch=ti.cpu, default_fp=ti.f32)
    s = LBM2DSolver(
        X=0.003, Y=0.003, Z=0.001, dx=0.001, dt=1e-5,
        name="lmh_oracle", isThermal=True, isChemical=True, isPoro=True,
    )
    s.visco[None] = 0.01
    s.set_specie("Wood", Fix=True, molemass=1.0)
    s.set_specie("Char", Fix=True, molemass=1.0)
    s.set_specie("N2", Fix=False, molemass=1.0)
    s.set_inert_specie("N2")
    s.init_simulation()
    s.init_kernel()
    s.set_solid_Trange([300, 1300])
    s.set_fluid_Trange([300, 1300])
    s.chemistry_field_delay[None] = 0
    s.solid.fill(0.9)
    wood, char, n2 = s.species[0], s.species[1], s.species[2]
    wood.S.fill(1.0)
    char.S.fill(0.0)
    n2.S.fill(0.0)
    s.TS.S.fill(0.2)  # T = 500 K
    s.TF.S.fill(0.2)
    # deltaH=0 → T 恒 500K → k(T) = A 恒定
    s.add_reaction("Wood => Char", A=A_RATE, Ea=0.0, b=0.0, deltaH=0.0, lmh_K=K_LMH)
    return s


def _implicit_phi(t, phi0, k, K):
    """二分求解 ln(φ/φ0) + K(φ−φ0) + k·t = 0（φ ∈ (0, φ0]，单调）。"""
    def g(phi):
        return np.log(phi / phi0) + K * (phi - phi0) + k * t
    lo, hi = 1e-12, phi0  # g 单调递增（dg/dφ = 1/φ + K > 0）
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if g(mid) > 0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def test_lmh_saturation_implicit_oracle(lmh_solver):
    """LBM 逐 checkpoint 对比隐式解析解（饱和使衰减显著慢于一阶）。"""
    s = lmh_solver
    dt = 1e-5
    checkpoints = [100, 300, 600, 1000]
    results = []
    idx = 0
    wood = s.species[0].S.to_numpy()
    results.append((0, float(wood.mean())))
    for t in range(1, checkpoints[-1] + 1):
        s.step()
        if idx < len(checkpoints) and t == checkpoints[idx]:
            wood = s.species[0].S.to_numpy()
            results.append((t, float(wood.mean())))
            idx += 1
    assert np.all(np.isfinite([v for _, v in results])), "LMH: NaN"

    phi0 = results[0][1]
    k = A_RATE  # b=0, Ea=0 → k 恒定
    for t, meas in results[1:]:
        phi_exact = _implicit_phi(t * dt, phi0, k, K_LMH)
        dev = abs(meas - phi_exact) / max(phi_exact, 1e-12)
        print(f"  t={t:5d}  LBM={meas:.5f}  隐式解={phi_exact:.5f}  偏差={dev:.3%}")
        assert dev < 0.05, (t, meas, phi_exact)


def test_lmh_initial_rate_reduction(lmh_solver):
    """初始反应速率应为 1/(1+K·φ0) 倍（饱和定义式）。"""
    s = lmh_solver
    dt = 1e-5
    r0 = s.species[0].S.to_numpy().mean()
    for _ in range(50):
        s.step()
    r1 = s.species[0].S.to_numpy().mean()
    # 初始段 K·φ 变化尚小，平均速率 ≈ 初速率
    slope_meas = (r0 - r1) / (50 * dt)
    slope_th = A_RATE * r0 / (1.0 + K_LMH * r0)
    assert slope_meas == pytest.approx(slope_th, rel=0.25), (slope_meas, slope_th)
