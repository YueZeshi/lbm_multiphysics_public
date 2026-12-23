"""Role: guard the phase-shift instrument (phase_shift.py, audit 5.261).

Callers: make test-fast; the phase half of the shape diagnosis. The legs are arithmetic and
corpus checks so they run without runs/: a synthetic leg whose curve is the measured curve
advanced by a known number of seconds, the overlap masking, and the two NO TEETH paths.
"""
from __future__ import annotations

import numpy as np
import pytest

from tests.harness import add_path

add_path("scripts", "experiments")

import phase_shift as ps  # noqa: E402


def _measured(tmp_path, n=31, t_max=150.0):
    t = np.linspace(0.0, t_max, n)
    surf = 300.0 + 600.0 * (1.0 - np.exp(-t / 30.0))
    cent = 300.0 + 300.0 * (1.0 - np.exp(-t / 60.0))
    lines = ["# time_s, T_surface_K, T_center_K"]
    for a, b, c in zip(t, surf, cent):
        lines.append("%.6f,%.6f,%.6f" % (a, b, c))
    p = tmp_path / "temperature_park.csv"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p, t, surf, cent


def _leg(tmp_path, t, surf, cent, label="LEG"):
    d = tmp_path / label
    d.mkdir()
    for name, v in (("TS_surface_point.csv", surf), ("TS_center_point.csv", cent)):
        lines = ["# banner", "t (s),value (K)"]
        for a, b in zip(t, v):
            lines.append("%.6e,%.10e" % (a, b))
        (d / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return d


def test_identical_curves_need_zero_shift(tmp_path):
    exp_p, t, surf, cent = _measured(tmp_path)
    leg = _leg(tmp_path, t, surf, cent)
    t_e, s_e, c_e = ps.read_exp(exp_p)
    ts, vs = ps.read_series(leg / "TS_surface_point.csv")
    sh, rms = ps.best_shift(ts, vs, t_e, s_e)
    assert sh == pytest.approx(0.0, abs=0.51)
    assert rms < 1e-3


def test_known_advance_is_recovered(tmp_path):
    """A leg that is 7 s AHEAD of the measured curve must report shift ~ +7 s."""
    exp_p, t, surf, cent = _measured(tmp_path)
    t_leg = t + 7.0
    leg = _leg(tmp_path, t_leg, surf, cent)
    t_e, s_e, _ = ps.read_exp(exp_p)
    ts, vs = ps.read_series(leg / "TS_surface_point.csv")
    sh, rms = ps.best_shift(ts, vs, t_e, s_e)
    assert sh == pytest.approx(7.0, abs=0.51), sh
    assert rms < 1.0, rms


def test_shifted_windows_are_zero_for_an_identical_curve(tmp_path):
    exp_p, t, surf, cent = _measured(tmp_path)
    leg = _leg(tmp_path, t, surf, cent)
    t_e, s_e, _ = ps.read_exp(exp_p)
    ts, vs = ps.read_series(leg / "TS_surface_point.csv")
    row = ps.shifted_windows(ts, vs, t_e, s_e, 0.0)
    assert len(row) == len(ps.WINDOWS)
    assert all(abs(x) < 1e-3 for x in row)


def test_windows_tile_the_judged_interval():
    assert ps.WINDOWS[0][0] == 0.0
    assert ps.WINDOWS[-1][1] == 150.0
    for (a, b), (c, d) in zip(ps.WINDOWS, ps.WINDOWS[1:]):
        assert b == c


def test_no_teeth_on_missing_or_short_series(tmp_path):
    exp_p, t, surf, cent = _measured(tmp_path)
    t_e, s_e, _ = ps.read_exp(exp_p)
    leg = _leg(tmp_path, t, surf, cent)
    with pytest.raises(SystemExit) as exc:
        ps.read_series(leg / "missing.csv")
    assert exc.value.code == 2
    short = tmp_path / "short.csv"
    short.write_text("t,v\n0,1\n1,2\n", encoding="utf-8")
    with pytest.raises(SystemExit) as exc2:
        ps.read_series(short)
    assert exc2.value.code == 2
    with pytest.raises(SystemExit) as exc3:
        ps.best_shift(np.arange(0.0, 151.0), np.zeros(151), t_e, s_e, lo=1e6, hi=1e6 + 1)
    assert exc3.value.code == 2
