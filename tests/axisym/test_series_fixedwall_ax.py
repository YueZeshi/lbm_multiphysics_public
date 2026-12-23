"""ax 系列腿：``interfaceConductance: series`` + ``geometry.<zone>.fixedWall``。

Role:
    Gate for LBM_ax's two new boundary/interface-heat arms (OI-15 + fixedWall parity):
    the resolved gas/solid face conductance must become
    ``h = 2 k_g k_s / (dx (k_g + k_s))``, and a flagged solid cell must pin its TS value
    every macro step while its gas neighbour books the analytic wall flux (infinite-
    capacity reservoir) and the face channel must skip both roles (no double count).
Callers:
    ``make test-slow`` / ``pytest -m slow``; 2D/3D legs live in
    ``tests/scalar/test_series_interface_2d.py`` / ``..._3d.py`` and
    ``tests/scalar/test_2d_solid_face_heat.py`` / ``test_3d_solid_face_heat.py``.

One solver, one test (a second instance would re-specialise the Taichi kernels).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import taichi as ti

from LBM.common._thermal_base import series_interface_conductance
from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC, BC_FLOW, STREAMING_MODEL

pytestmark = pytest.mark.slow

DX = 1.0
DT = 1.0
NR = 12
NZ = 8
GAS_R = 3  # gas row next to the solid band
WALL_R = 4  # first solid row
I_SOLID_END = 9  # solid rows [WALL_R, I_SOLID_END)
T_GAS = 305.0
T_SOLID = 1200.0
WALL_K = 900.0
CP_G = 1000.0
CP_S = 1800.0
RHO_S = 2600.0
TRANGE = [200.0, 2400.0]
J = 2


def _tf_kelvin(s, i, j):
    return float(s.TF_v_ref + s.TF_S[i, j] * s.TF_v_scale)


def _make_solver():
    s = LBM2DAxialSolver(
        Lx=float(NR - 1), Ly=float(NZ), nz=NZ, dx=DX, dt=DT,
        name="series_fixedwall_ax", isThermal=True,
        streaming_model=STREAMING_MODEL.AB,
    )
    s._solid_interface_series = True
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    for face in range(4):
        s.set_TF_BC(face, BC.zeroGradient)
        s.set_TS_BC(face, BC.zeroGradient)
    s.set_fluid_capacity(CP_G)
    s.set_solid_capacity(CP_S)
    s.set_fluid_thermal_diff(0.02)
    s.set_solid_thermal_diff(0.02)
    s.set_fluid_Trange(TRANGE)
    s.set_solid_Trange(TRANGE)
    solid_np = np.zeros((s.nr, s.nz), dtype=np.float32)
    solid_np[WALL_R:I_SOLID_END, :] = 1.0
    s.solid.from_numpy(solid_np)
    s.rhos.fill(RHO_S)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    s.TF_S.fill((T_GAS - s.TF_v_ref) / s.TF_v_scale)
    s.TS_S.fill((T_SOLID - s.TS_v_ref) / s.TS_v_scale)
    s.init_simulation()
    return s


def _host_values(s):
    """Host mirror of the kernel arithmetic at the radial interface (GAS_R <-> WALL_R)."""
    r_g = float(s.r_field[GAS_R])
    r_s = float(s.r_field[WALL_R])
    a2 = 0.5 * (r_g + r_s) * DX
    alpha = float(s.TF_thermal_diff)
    cv_g = float(s.TF_capacity) * max(float(s.rho[GAS_R, J]), float(s.tol))
    cv_g *= max(1.0 - float(s.solid[GAS_R, J]), 0.0)
    c_g = cv_g * (r_g * DX * DX)
    cp_s = float(s.TS_capacity)
    c_s = cp_s * max(float(s.rhos[WALL_R, J]), float(s.tol)) * (r_s * DX * DX)
    k_gas = alpha * cv_g
    k_solid = float(s.TS_conductivity)
    h_gas = 2.0 * k_gas / DX
    h_series = series_interface_conductance(k_gas, k_solid, DX)
    return {
        "r_g": r_g, "r_s": r_s, "a2": a2, "c_g": c_g, "c_s": c_s,
        "k_gas": k_gas, "k_solid": k_solid, "h_gas": h_gas, "h_series": h_series,
        "alpha": alpha, "cv_g": cv_g,
    }


def _q_analytic(d_t, h_a, c_g, c_s):
    a = DT * h_a * (1.0 / c_g + 1.0 / c_s)
    return d_t * h_a * DT * ((1.0 - math.exp(-a)) / a), a


def test_series_booking_and_fixed_wall_stamp():
    s = _make_solver()
    assert s._solid_interface_series is True

    # ── phase 1: the series arm books the series conductance, not h_gas ──
    v = _host_values(s)
    d_t = T_GAS - T_SOLID
    q_series, a_series = _q_analytic(d_t, v["h_series"] * v["a2"], v["c_g"], v["c_s"])
    q_gas, a_gas = _q_analytic(d_t, v["h_gas"] * v["a2"], v["c_g"], v["c_s"])
    print(
        f"[ax] k_gas={v['k_gas']:.4e} k_solid={v['k_solid']:.4e}"
        f" h_gas={v['h_gas']:.4e} h_series={v['h_series']:.4e}"
        f" a={a_series:.3e} (gas-only a={a_gas:.3e})"
        f" q_gas={q_gas:.6e} q_series={q_series:.6e} J/rad"
    )

    s.scalar.apply_solid_interface_flux()
    d_gas = float(s.TF_dS[GAS_R, J]) * v["c_g"] * float(s.TF_v_scale)
    d_sol = float(s.TS_dS[WALL_R, J]) * v["c_s"] * float(s.TS_v_scale)
    print(f"[ax] series booking gas={d_gas:.6e} solid={d_sol:.6e} J/rad")
    assert d_gas == pytest.approx(-q_series, rel=2e-4), (
        f"gas side booked {d_gas:.6e} instead of series {-q_series:.6e}: the ax `series`"
        " arm did not add the solid half-cell (or kept h = 2*k_gas/dx)"
    )
    assert d_sol == pytest.approx(q_series, rel=2e-4)
    assert abs(d_gas + d_sol) <= 1e-4 * abs(q_series)
    assert abs(d_gas) < abs(q_gas)
    # the two arms differ not only by h but by the analytic decay ratio at their
    # own ``a``: compare the full closed form, not just the small-a h ratio.
    ratio_series = (1.0 - math.exp(-a_series)) / a_series
    ratio_gas = (1.0 - math.exp(-a_gas)) / a_gas
    expected_ratio = (v["h_series"] / v["h_gas"]) * (ratio_series / ratio_gas)
    assert abs(d_gas) / abs(q_gas) == pytest.approx(expected_ratio, rel=1e-4)

    # ── phase 2: flagging the solid band makes those cells reservoirs ──
    zone = np.zeros((s.nr, s.nz), dtype=np.float32)
    zone[WALL_R:I_SOLID_END, :] = 1.0
    n = s.set_fixed_wall_temperature(WALL_K, zone)
    print(f"[ax] fixedWall pinned={n} cells")
    assert n == (I_SOLID_END - WALL_R) * NZ
    assert s._fixed_wall_count == n

    s.TF_dS.fill(0.0)
    s.TS_dS.fill(0.0)
    s.scalar._stamp_fixed_wall_temperature()
    wall_norm = float(s.fixed_wall_temperature[None])
    pinned = np.asarray(s.TS_S.to_numpy())[WALL_R:I_SOLID_END, :]
    print(f"[ax] pinned TS={pinned.min():.6f}..{pinned.max():.6f} expected {wall_norm:.6f}")
    assert np.max(np.abs(pinned - wall_norm)) < 1e-5

    # gas cell sees exactly one flagged face (radial WALL_R); analytic wall flux
    wall_phys = float(s.TS_v_ref + wall_norm * s.TS_v_scale)
    q_wall, _ = _q_analytic(T_GAS - wall_phys, 2.0 * v["k_gas"] * v["r_g"], v["c_g"], 1e30)
    d_stamp = float(s.TF_dS[GAS_R, J]) * v["c_g"] * float(s.TF_v_scale)
    print(f"[ax] stamp gas booking={d_stamp:.6e} expected={-q_wall:.6e} J/rad")
    assert d_stamp == pytest.approx(-q_wall, rel=2e-3), (
        "the gas cell next to the pinned wall did not book the analytic reservoir flux"
    )

    # no double count: the resolved face channel must skip flagged cells on both roles
    s.TF_dS.fill(0.0)
    s.TS_dS.fill(0.0)
    s.scalar.apply_solid_interface_flux()
    gas_booking = np.abs(s.TF_dS.to_numpy()[WALL_R:I_SOLID_END, :]).sum()
    sol_booking = np.abs(s.TS_dS.to_numpy()[WALL_R:I_SOLID_END, :]).sum()
    print(f"[ax] flagged-face residual gas={gas_booking:.3e} solid={sol_booking:.3e}")
    assert gas_booking == 0.0 and sol_booking == 0.0, (
        "the resolved face channel still books flux into/out of fixedWall cells"
    )

    # ── phase 3: the wall stays pinned and the gas heats over macro steps ──
    before = _tf_kelvin(s, GAS_R, J)
    for _ in range(20):
        s.step()
    wall_after = np.asarray(s.TS_S.to_numpy())[WALL_R:I_SOLID_END, :]
    gas_after = _tf_kelvin(s, GAS_R, J)
    far_after = _tf_kelvin(s, 1, J)
    print(
        f"[ax] after 20 steps: wall max drift={np.max(np.abs(wall_after - wall_norm)):.2e}"
        f" gas {before:.3f} -> {gas_after:.3f} K far={far_after:.3f} K"
    )
    assert np.max(np.abs(wall_after - wall_norm)) < 1e-5
    assert np.isfinite(gas_after)
    assert gas_after > T_GAS + 5.0, (
        "gas next to the pinned wall did not heat: the fixedWall stamp is a no-op"
    )
