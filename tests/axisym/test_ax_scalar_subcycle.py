"""Radial-FV substepping of the per-link scalar exchange closure.

The per-link exchange closure makes the radial scalar transport an EXPLICIT
finite-volume operator: one booking per step is stable only inside the 2-D
explicit-diffusion window ``d_lu <= 1/4`` (above it the closure degrades into
a growing period-2 radial mode).  The derived fix splits the per-step radial
update into ``m = ceil(4*d_lu)`` substeps — the fused booking books F_des/m
and removes the full natural exchange, standalone two-pass substeps add the
rest from the refreshed post-stream field — so any d_lu stays inside the
window WITHOUT reducing DT.

These tests pin, at the PHYSICAL production scale (dx=5e-4 m, dt=1e-3 s) and
with no fitted constants:

* the substep counts follow ``m = ceil(4*d_lu)`` per family,
* a uniform field stays a fixed point at d_lu = 0.4 with m = 2,
* the d_lu = 0.4 out-of-window case (period-2 blow-up without substeps) is
  stabilised: the z-sinusoidal mode decays cleanly with the axial transport
  coefficient preserved (D_eff/D ~ 1, R^2 ~ 1) and no growing structure.
"""
from __future__ import annotations

import logging

import numpy as np
import pytest
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

pytestmark = pytest.mark.slow

DX, DT = 5e-4, 1e-3
T_REF, AMP = 500.0, 20.0


def _build(d_lu, nr=33, nz=32, mode=20, ts_profile=None, ts_radial=None):
    """Source-free porous column at the production (dx, dt), given d_lu.

    ts_profile: optional per-j temperature profile (uniform in r) seeded as
    the TS initial condition before init_simulation.
    ts_radial: optional per-i profile (uniform in z) — the channel the radial
    FV substep actually rewrites; TF is seeded identically so no exchange
    drive can appear (the fixture has exchange zeroed anyway)."""
    D_phys = d_lu * DX**2 / DT
    s = LBM2DAxialSolver(
        Lx=float(nr - 1) * DX, Ly=float(nz) * DX, nz=nz, dx=DX, dt=DT,
        isThermal=True, isChemical=False, isPoro=True,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK,
    )
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.visco = 0.02
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.set_solid_Trange([300.0, 2000.0])
    s.set_fluid_Trange([300.0, 2000.0])
    s.set_solid_thermal_diff(D_phys)
    s.set_solid_capacity(1500.0)
    s.set_solid_conductivity(0.20487)
    s.set_fluid_thermal_diff(D_phys)
    s.set_fluid_capacity(1000.0)
    s.set_fluid_conductivity(0.0258)
    s.set_porous_solid(np.ones((s.nr, s.nz), dtype=np.float32), 0.4, 400.0, 0.0, 0.0)
    s.TS_exchangeSurface.fill(0.0)
    s.TS_exchangeCoef.fill(0.0)
    for face in range(4):
        s.set_TS_BC(face, BC.periodic if face in (2, 3) else BC.zeroGradient)
        s.set_TF_BC(face, BC.periodic if face in (2, 3) else BC.zeroGradient)
    s.init_field(s.TS_S, s.TS.get_normalized_value(T_REF))
    s.init_field(s.TF_S, s.TF.get_normalized_value(T_REF))
    if ts_profile is not None:
        prof2d = np.repeat(ts_profile[None, :], s.nr, axis=0).astype(np.float32)
        s.init_field(s.TS_S, s.TS.get_normalized_value(prof2d))
    if ts_radial is not None:
        prof2d = np.repeat(ts_radial[:, None], s.nz, axis=1).astype(np.float32)
        s.init_field(s.TS_S, s.TS.get_normalized_value(prof2d))
        s.init_field(s.TF_S, s.TF.get_normalized_value(prof2d))
    s.init_simulation()
    s.set_time_lattice(1.0)
    return s


def test_substep_counts_follow_ceil_4_dlu():
    """m = ceil(4*d_lu) per family; m=1 in window."""
    s = _build(0.4, nz=4)          # TF and TS both at d_lu = 0.4
    assert (s._scalar_substep_counts()["TF"] == 2
            and s._scalar_substep_counts()["TS"] == 2)
    s_in = _build(0.05, nz=4)      # inside the window: nothing to substep
    assert s_in._scalar_substep_counts() == {"TF": 1, "TS": 1, "SP": 1}


def test_out_of_window_uniform_fixed_point_with_substeps():
    """Uniform field at d_lu = 0.4, m = 2: fixed point to the f32 noise floor.

    (The pre-existing mode-20 TF f32 drift ~4e-3 K / 1000 steps is unrelated
    to substepping: the m=1 in-window baseline drifts the same way.)"""
    s = _build(0.4, nz=8)
    assert s._scalar_substep_counts()["TF"] == 2
    for _ in range(300):
        s.step()
    ts = s.TS.get_physical_value(s.TS_S.to_numpy())
    tf = s.TF.get_physical_value(s.TF_S.to_numpy())
    assert np.isfinite(ts).all() and np.isfinite(tf).all()
    assert np.abs(ts - T_REF).max() < 0.05
    assert np.abs(tf - T_REF).max() < 0.05


def test_out_of_window_z_mode_stabilised_and_transport_preserved():
    """At d_lu = 0.4 the z-sinusoidal mode decays cleanly with m = 2.

    Without substeps the same fixture grows a +/-60 K non-sinusoidal period-2
    radial structure while the fundamental collapses (measured, and the reason
    the production config had to leave DT = 1e-3).  With m = 2 the axial
    transport coefficient stays D_eff/D ~ 1 (late-window fit, R^2 > 0.99) —
    the closure is flux-exact and stable at a d_lu four times the window."""
    nz = 32
    j = np.arange(nz)
    s = _build(0.4, nz=nz, ts_profile=T_REF + AMP * np.cos(2 * np.pi * j / nz))
    s.set_time_lattice(1.0)
    lam = 4.0 * np.sin(np.pi / nz) ** 2 / DX**2

    def amplitude():
        p = s.TS.get_physical_value(s.TS_S.to_numpy()[s.nr // 2, :])
        return float(2.0 * np.sum(p * np.cos(2 * np.pi * j / s.nz)) / s.nz)

    ts, amps, peaks = [], [], []
    for k in range(1, 501):
        s.step()
        field = s.TS.get_physical_value(s.TS_S.to_numpy())
        peaks.append(field.max() - field.min())
        if k % 25 == 0:
            ts.append(k * DT)
            amps.append(abs(amplitude()))
    ts, amps = np.asarray(ts), np.asarray(amps)
    # No period-2 growth: the field envelope never exceeds the initial
    # 2*AMP sinusoid by more than the sub-step transient allowance.
    assert max(peaks) < 2.0 * AMP * 1.25, f"growing structure: {max(peaks):.1f} K"
    assert np.isfinite(amps).all() and amps[-1] > 0.0
    # Axial transport preserved: fit the LATE decay (before the f32 floor).
    half = len(ts) // 3
    g = amps[half:] > 1e-6
    slope, icpt = np.polyfit(ts[half:][g], np.log(amps[half:][g]), 1)
    d_eff = -slope / lam
    loga = np.log(amps[half:][g])
    resid = loga - (slope * ts[half:][g] + icpt)
    ss = np.sum((loga - loga.mean()) ** 2)
    r2 = 1.0 - float(np.sum(resid**2) / ss) if ss > 0 else float("nan")
    assert abs(d_eff / (0.4 * DX**2 / DT) - 1.0) < 0.05, (
        f"D_eff/D = {d_eff / (0.4 * DX**2 / DT):.4f}"
    )
    assert r2 > 0.99


J0_ROOT = 3.8317059702075125          # 柱坐标基模：J0'(lambda·R)=0 于壁面


def _j0(x):
    x = np.asarray(x, dtype=float)
    term = np.ones_like(x)
    out = term.copy()
    for k in range(40):
        term = term * -(x * x) / (4.0 * (k + 1) * (k + 1))
        out = out + term
    return out


@pytest.mark.parametrize("d_lu,expected_m", [(0.20, 1), (0.40, 2)])
def test_radial_mode_transport_preserved_across_substep_boundary(d_lu, expected_m):
    """径向基模衰减速率 = D·(j0'/R)^2，跨 m=1→2 边界交付率 1.00±0.01。

    上一条测试量的是**轴向**通道（D_eff/D=0.987）；轴向走普通 LBM 流送，
    而子步改写的是**径向面通量** ⇒ 轴向读数对径向没有约束力。本测试补上
    这个洞（报告 `` §10：+48 % 表观
    超额的候选之一「子步径向过交付」由此永久钉死为否）。

    夹具约束（两次踩坑换来的，勿改）：纯几何窗口 `n_steps ~ 3τ`（固定步数窗口
    会让读数按 1/dt 漂移）；TF≡TS 且交换为零（否则换热驱动污染衰减率）；
    扰动幅度用 K 量级而非 O(1)（`get_normalized_value` 之下 O(1) 会落到
    Trange 下限被钳平，表观「扩散停了」而 R^2 仍然 0.985）。
    """
    nr, nz = 26, 4
    rc = (np.arange(nr) + 0.5) * DX
    R = nr * DX
    mode = _j0(J0_ROOT * rc / R)
    s = _build(d_lu, nr=nr, nz=nz, ts_radial=T_REF + AMP * mode)
    assert s._scalar_substep_counts()["TS"] == expected_m

    D = d_lu * DX * DX / DT
    vol = 2.0 * np.pi * rc * DX * DX
    denom = float(np.sum(mode * mode * vol))

    def amp():
        S = s.TS_S.to_numpy()[:, 0].astype(np.float64)
        return float(np.sum((S - S.mean()) * mode * vol) / denom)

    tau = R * R / (D * J0_ROOT ** 2)
    n_steps = int(np.ceil(3.0 * tau / DT))
    sample = max(1, int(round(0.05 * tau / DT)))
    ts, amps, peaks = [], [], []
    for k in range(1, n_steps + 1):
        s.step()
        field = s.TS_S.to_numpy()[:, 0]
        peaks.append(float(field.max() - field.min()))
        if k % sample == 0:
            ts.append(k * DT)
            amps.append(amp())
    ts, amps = np.asarray(ts), np.asarray(amps)
    # 无增长型周期-2 结构：包络不得超过初值（子步失效的签名是包络反涨）
    assert max(peaks) < 2.0 * peaks[0]
    tail = max(1, len(ts) // 4)                  # 丢前 25 %：落地瞬态 + 高阶模
    keep = np.abs(amps) > 1e-5 * abs(amps[0])    # f32 噪声地板以下不入拟合
    keep[:tail] = False
    t_fit, a_fit = ts[keep], np.abs(amps[keep])
    loga = np.log(a_fit)
    slope, icpt = np.polyfit(t_fit, loga, 1)
    lam = (J0_ROOT / R) ** 2
    d_eff = -slope / lam
    resid = loga - (slope * t_fit + icpt)
    ss = float(np.sum((loga - loga.mean()) ** 2))
    r2 = 1.0 - float(np.sum(resid ** 2) / ss) if ss > 0 else float("nan")
    assert abs(d_eff / D - 1.0) < 0.01, f"D_eff/D = {d_eff / D:.4f} (m={expected_m})"
    assert r2 > 0.999, f"fit R^2 = {r2}"


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    ti.init(arch=ti.cpu)
    test_substep_counts_follow_ceil_4_dlu()
    test_out_of_window_uniform_fixed_point_with_substeps()
    test_out_of_window_z_mode_stabilised_and_transport_preserved()
    for dl, m in ((0.20, 1), (0.40, 2)):
        test_radial_mode_transport_preserved_across_substep_boundary(dl, m)
    print("all subcycle tests passed")
