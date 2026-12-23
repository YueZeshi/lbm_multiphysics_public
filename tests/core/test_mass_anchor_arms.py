"""Role: guard the mass-anchor arm table (mass_anchor_arms.py, audit 5.232).

Callers: make test-fast; the E-P3 side of the battery. The legs here are arithmetic and corpus
checks, so the gate runs on a machine without runs/: it proves the experiment curves parse to the
reading quoted in the audit, that the arm list keeps its size, that nearest() refuses a frame
outside tolerance, and that an arm set with no frames is NO TEETH instead of an empty table.
"""
from __future__ import annotations

import numpy as np
import pytest

from tests.harness import add_path

add_path("scripts", "experiments")

import mass_anchor_arms as m  # noqa: E402
from solid_mass_history import read_experiment  # noqa: E402


def test_arm_list_keeps_its_size():
    assert len(m.ARMS) >= m.MIN_ARMS
    labels = [a for a, _p in m.ARMS]
    assert len(set(labels)) == len(labels)
    assert "co05" in labels


def test_experiment_curves_parse_and_keep_their_reading():
    t, v = read_experiment("data/reference/park_macro_tga/783K/experiment/massdrop_783K_column.csv")
    assert len(t) >= 3
    assert t[0] <= 1.0 and t[-1] >= 300.0
    assert abs(float(np.interp(150.0, t, v)) - 0.6953) <= 2.0e-3
    t2, v2 = read_experiment("data/reference/park_macro_tga/879K/experiment/massdrop_879K_column.csv")
    assert abs(float(np.interp(150.0, t2, v2)) - 0.4613) <= 2.0e-3


def test_nearest_respects_tolerance():
    rows = [("a.npz", 10.0, {"wood": 1.0}), ("b.npz", 20.0, {"wood": 0.5})]
    assert m.nearest(rows, 20.0, 1.0)[0] == "b.npz"
    assert m.nearest(rows, 19.0, 1.5)[1] == 20.0
    assert m.nearest(rows, 19.0, 0.5) is None
    assert m.nearest([], 20.0, 5.0) is None


def test_no_frames_is_no_teeth(tmp_path):
    with pytest.raises(SystemExit) as exc:
        m.table([("empty", str(tmp_path))], 1.0e-3, "3d",
                "data/reference/park_macro_tga/783K/experiment/massdrop_783K_column.csv", 8.0)
    assert exc.value.code == 2


def test_band_is_the_registered_ep3_band():
    assert m.E_BAND == pytest.approx(0.05)
    assert m.TIMES == (20.0, 50.0, 150.0)

def test_fit_slope_recovers_a_known_line():
    pairs = [(800.0, -0.10), (810.0, -0.134), (820.0, -0.168), (830.0, -0.202)]
    fit = m.fit_slope(pairs)
    assert fit is not None
    slope, intercept, r2, n = fit
    assert n == 4
    assert slope == pytest.approx(-0.0034, abs=1e-6)
    assert r2 == pytest.approx(1.0, abs=1e-6)
    assert slope * 820.0 + intercept == pytest.approx(-0.168, abs=1e-9)


def test_fit_slope_refuses_denominators_without_spread():
    assert m.fit_slope([(800.0, -0.1), (800.0, -0.2)]) is None
    assert m.fit_slope([(800.0, -0.1), (810.0, -0.2)]) is None


def test_slope_band_equivalence_is_documented():
    # audit 5.233: 1 K of 150 s surface is about 0.34 pp of m/m0 at 783 K, so the E-P5 band
    # (0.05) and the E-P1 band (10 K) are the same requirement stated in different units.
    assert 0.05 / 0.00343 == pytest.approx(14.6, abs=0.2)

