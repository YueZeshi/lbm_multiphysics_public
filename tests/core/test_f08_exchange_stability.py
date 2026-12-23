"""test_f08_exchange_stability.py — F08 保能解析气固交换验收。

static_multiphysics_review F08：显式 Q=h·ΔT·dt 在刚性条件（大 h、
小 rhos）下无稳定界——a = dt·h·(1/Cf+1/Cs) > 1 反向过冲、> 2 发散。
解析交换把温差按 exp(−a) 衰减：能量严格守恒（流体失去 = 固体得到）、
任意 a 单调收敛到能量加权平衡温度 T* = (Cf·Tf0 + Cs·Ts0)/(Cf+Cs)。

夹具 = 均匀多孔 0-D 盒（全格 solid=0.5、零速度、无梯度）——输运无操作，
纯两相换热。Cf = 1000·ρ=1000、Cs = 1000·rhos=5e5（code 约定分母）。
"""

import numpy as np
import pytest
import taichi as ti

from LBM.LBM3D import LBM3DSolver
from LBM.util.flag import COLLISION_MODEL

NX = NY = NZ = 6
DT = 1e-5
TR = (300.0, 1300.0)
CF = 1000.0 * 1.0  # capacity_m(默认1000)·rho(1)
CS = 1000.0 * 500.0  # capacity_m·rhos


def _make(h_ext, tf_s=0.9, ts_s=0.1):
    s = LBM3DSolver(
        NX, NY, NZ, 1.0, DT, "f08_exchange",
        isThermal=True, isChemical=False, isPoro=False,
        isRadiation=False, streaming_model=__import__(
            "LBM.util.flag", fromlist=["STREAMING_MODEL"]).STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK,
    )
    s.set_solid_Trange(list(TR))
    s.set_fluid_Trange(list(TR))
    s.solid.fill(0.5)
    s.rho.fill(1.0)
    s.rhos.fill(500.0)
    s.TF.S.fill(tf_s)
    s.TS.S.fill(ts_s)
    s.TS.exchangeCoef.fill(h_ext)
    s.TS.exchangeSurface.fill(1.0)
    s.init_simulation()
    s.init_kernel()
    return s


def _phys(s_arr):
    return TR[0] + s_arr * (TR[1] - TR[0])


def _energy(s):
    tf = _phys(s.TF.S.to_numpy().mean())
    ts = _phys(s.TS.S.to_numpy().mean())
    return CF * tf + CS * ts


@pytest.mark.slow
@pytest.mark.parametrize("h_ext,a_expected", [(5e7, 0.5), (3e8, 3.0)])
def test_exchange_conserved_monotonic_stable(h_ext, a_expected):
    """a≈0.5 与 a≈3（旧显式在 a>1 反向过冲、a>2 发散）：能量守恒 +
    |ΔT| 单调衰减 + 收敛到能量加权平衡温度。"""
    ti.init(arch=ti.cpu, default_fp=ti.f32)
    s = _make(h_ext)
    tf0 = _phys(s.TF.S.to_numpy().mean())
    ts0 = _phys(s.TS.S.to_numpy().mean())
    e0 = CF * tf0 + CS * ts0
    # DT is the effective step here: chem_subcycle does not participate in
    # the exchange coupling (no sub-stepping of the source term).
    a = DT * h_ext * (1.0 / CF + 1.0 / CS)
    assert a == pytest.approx(a_expected, rel=0.05)

    t_star = (CF * tf0 + CS * ts0) / (CF + CS)
    prev_gap = abs(tf0 - ts0)
    n_steps = 400
    for step in range(n_steps):
        s.step()
        tf = _phys(s.TF.S.to_numpy().mean())
        ts = _phys(s.TS.S.to_numpy().mean())
        assert np.isfinite(tf) and np.isfinite(ts), f"step={step} NaN（发散）"
        gap = abs(tf - ts)
        # 近零温差处的 f32 均值读数噪声 ~1e-2 K；判据针对 O(ΔT) 量级的增长
        assert gap <= max(prev_gap * 1.001, prev_gap + 1e-2), (
            f"step={step}: |ΔT| 增大 {prev_gap:.4f} → {gap:.4f}（a={a:.2f}，"
            "解析交换应单调收敛）"
        )
        prev_gap = gap

    tf_f = _phys(s.TF.S.to_numpy().mean())
    ts_f = _phys(s.TS.S.to_numpy().mean())
    # 收敛到能量加权平衡温度
    assert tf_f == pytest.approx(t_star, rel=2e-3), f"Tf={tf_f:.2f} vs T*={t_star:.2f}"
    assert ts_f == pytest.approx(t_star, rel=2e-3), f"Ts={ts_f:.2f} vs T*={t_star:.2f}"
    # 能量守恒（两侧同 q 入账）
    e1 = _energy(s)
    assert e1 == pytest.approx(e0, rel=1e-4), f"E: {e0:.6e} → {e1:.6e}"
