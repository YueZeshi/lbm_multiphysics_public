"""Gate for the solid enthalpy ledger (which part of dT the solver-written source explains)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "experiments" / "solid_enthalpy_ledger.py"


def _load():
    spec = importlib.util.spec_from_file_location("solid_enthalpy_ledger", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ledger = _load()


def _frame(n=6, t=0.0, ts=None, ds=0.0, c_s=2.0e5, vol=1.0e-8, rhos=630.0):
    ts = np.full(n, 305.0) if ts is None else np.asarray(ts, dtype=np.float64)
    return {
        "_t": t,
        "_ts": ts,
        "_v": np.full(n, vol),
        "_c_s": np.full(n, c_s),
        "rhos": np.full(n, rhos),
        "TS_dS": np.full(n, ds),
    }


def test_a_source_that_explains_the_whole_rise_leaves_no_gap():
    steps = 400.0
    rise = 0.8
    ds = rise / (steps * ledger.V_SCALE)
    a = _frame(t=0.0, ds=ds)
    b = _frame(t=1.0, ts=np.full(6, 305.0 + rise), ds=ds)
    row = ledger.window(a, b)
    assert abs(row["share"]) < 1.0e-9, row
    assert row["cells"] == 6


def test_a_source_of_zero_means_the_rise_came_in_through_the_lattice():
    a = _frame(t=0.0)
    b = _frame(t=1.0, ts=np.full(6, 306.0))
    row = ledger.window(a, b)
    assert abs(row["share"] - 100.0) < 1.0e-9, row
    assert row["booked"] == 0.0


def test_the_gap_is_the_difference_and_the_share_is_relative_to_dE():
    a = _frame(t=0.0, ds=0.25 * 1.0 / (400.0 * ledger.V_SCALE))
    b = _frame(t=1.0, ts=np.full(6, 306.0), ds=0.25 * 1.0 / (400.0 * ledger.V_SCALE))
    row = ledger.window(a, b)
    assert abs(row["dE"] - row["booked"] - row["gap"]) < 1.0e-12 * max(1.0, abs(row["dE"]))
    assert abs(row["share"] - 75.0) < 1.0e-6, row


def test_cells_without_capacity_are_left_out_of_the_book():
    a = _frame(t=0.0)
    a["rhos"][:3] = 0.0
    b = _frame(t=1.0, ts=np.full(6, 306.0))
    row = ledger.window(a, b)
    assert row["cells"] == 3, row


def test_per_area_divides_all_three_totals_and_refuses_a_zero_area():
    rows = [{"dE": 10.0, "booked": 4.0, "gap": 6.0}]
    scaled = ledger.per_area(rows, 2.0)
    assert scaled["dE"] == 5.0 and scaled["booked"] == 2.0 and scaled["gap"] == 3.0
    assert scaled["area"] == 2.0
    with pytest.raises(ValueError):
        ledger.per_area(rows, 0.0)


AX_15_10 = REPO / "runs" / "_axprobe" / "T783_ax150_eqdepth" / "ckpt"
TD_15_10 = REPO / "runs" / "park6_six" / "T783_3d150" / "ckpt"


@pytest.mark.skipif(not AX_15_10.is_dir(), reason="archived 150 s legs are not on this machine")
def test_the_same_mesh_pair_agrees_per_area_and_not_per_body():
    ax_rows = ledger.report(AX_15_10, 0.001)
    td_rows = ledger.report(TD_15_10, 0.001)
    ax_area = ledger.contact_area(ledger.frames(AX_15_10, 0.001), 0.001, "ax")
    td_area = ledger.contact_area(ledger.frames(TD_15_10, 0.001), 0.001, "3d")
    ax = ledger.per_area(ax_rows, ax_area)
    td = ledger.per_area(td_rows, td_area)
    assert abs(td["gap"] / ax["gap"] - 1.0) < 0.05, (ax["gap"], td["gap"])
    assert td_area > 1.15 * ax_area
    total_ax = sum(r["gap"] for r in ax_rows)
    total_td = sum(r["gap"] for r in td_rows)
    assert total_td > 1.15 * total_ax, (total_ax, total_td)
    assert td["booked"] < 0.9 * ax["booked"], (ax["booked"], td["booked"])


AX_10 = REPO / "runs" / "_dens" / "T783_ax5s" / "ckpt"
AX_08 = REPO / "runs" / "_dens" / "T783_ax5s_dx0p80" / "ckpt"


@pytest.mark.skipif(not AX_10.is_dir(), reason="archived 5 s dense leg is not on this machine")
def test_the_archived_legs_still_show_a_25_to_32_percent_unbooked_share():
    rows_10 = ledger.report(AX_10, 0.001)
    rows_08 = ledger.report(AX_08, 0.0008)
    assert len(rows_10) == 5 and len(rows_08) == 5
    share_10 = 100.0 * (sum(r["dE"] for r in rows_10) - sum(r["booked"] for r in rows_10)) / sum(
        r["dE"] for r in rows_10)
    share_08 = 100.0 * (sum(r["dE"] for r in rows_08) - sum(r["booked"] for r in rows_08)) / sum(
        r["dE"] for r in rows_08)
    assert 30.0 < share_10 < 34.0, share_10
    assert 23.0 < share_08 < 27.0, share_08
    assert share_10 > share_08, (share_10, share_08)


def _block3d(n=3, dx=1.0, gate=0.5):
    solid = np.zeros((n, n, n))
    solid[1, 1, 1] = gate
    ts = np.full((n, n, n), 305.0)
    tf = np.full((n, n, n), 305.0)
    return {"solid": solid, "_ts": ts, "_tf": tf, "_v": np.full((n, n, n), dx ** 3),
            "_c_f": np.full((n, n, n), 1.0), "_c_s": np.full((n, n, n), 1.0),
            "rhos": np.full((n, n, n), 1.0), "TS_dS": np.zeros((n, n, n)), "_t": 0.0}


def test_flux_rate_is_six_faces_of_one_dx_and_scales_with_conductivity():
    a = _block3d()
    a["_tf"][:] = 405.0
    got = ledger.flux_rate(a, 1.0, "3d", 0.2046)
    assert got["faces"] == 6, got
    assert abs(got["area"] - 6.0) < 1e-12, got
    assert abs(got["mean_dt"] - 100.0) < 1e-9, got
    assert abs(got["rate"] - 0.2046 * 100.0 * 6.0) < 1e-6, got
    twice = ledger.flux_rate(a, 1.0, "3d", 0.4092)
    assert abs(twice["rate"] - 2.0 * got["rate"]) < 1e-6, (got, twice)


def test_flux_rate_vanishes_when_the_gas_and_the_particle_are_in_equilibrium():
    a = _block3d()
    got = ledger.flux_rate(a, 1.0, "3d", 0.2046)
    assert got["faces"] == 6 and abs(got["rate"]) < 1e-12, got


def test_gas_side_counts_only_the_cells_that_touch_the_particle():
    a = _block3d()
    b = _block3d()
    a["_c_f"][:] = 2.0e5
    b["_c_f"][:] = 2.0e5
    for axis in range(3):
        for step in (-1, 1):
            idx = [1, 1, 1]
            idx[axis] += step
            b["_tf"][tuple(idx)] = 405.0
    got = ledger.gas_side(a, b, 1.0)
    assert got["cells"] == 6, got
    assert abs(got["dE"] - 6.0 * 2.0e5 * 100.0) < 1e-3, got


def test_the_state_book_splits_into_kinetic_and_capacity():
    """dE is state based, so a draining capacity shows up as d_cap, not as hidden heat."""
    vol = 1.0e-8
    a0 = _frame(t=0.0, ts=np.full(6, 305.0 + 100.0), c_s=2.0e5, vol=vol)
    b0 = _frame(t=1.0, ts=np.full(6, 305.0 + 120.0), c_s=1.0e5, vol=vol)
    row = ledger.window(a0, b0)
    expect_cap = (1.0e5 - 2.0e5) * 120.0 * vol * 6
    expect_kin = 2.0e5 * 20.0 * vol * 6
    assert abs(row["d_cap"] - expect_cap) < 1e-6 * abs(expect_cap), row
    assert abs(row["d_kin"] - expect_kin) < 1e-6 * abs(expect_kin), row
    assert abs(row["dE"] - (row["d_kin"] + row["d_cap"])) < 1e-9 * abs(row["dE"])
    assert row["dE"] < row["d_kin"]  # the drain eats into the rise


@pytest.mark.skipif(not (AX_15_10.is_dir() and TD_15_10.is_dir()), reason="783 pair absent")
def test_the_state_book_reproduces_the_channel_budget():
    """The independent book (park6_channel_budget --dense) must agree to <0.1 % (audit 5.57)."""
    ax = sum(r["dE"] for r in ledger.report(AX_15_10, 0.001))
    td = sum(r["dE"] for r in ledger.report(TD_15_10, 0.001))
    assert abs(ax - 2457.5064) / 2457.5064 < 1.0e-3, ax
    assert abs(td - 2461.3281) / 2461.3281 < 1.0e-3, td
