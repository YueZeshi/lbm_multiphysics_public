"""Role: guard the shape-residual instrument (shape_residual.py, audit 5.234).

Callers: make test-fast; the E-P7 side of the battery. The legs here are arithmetic and corpus
checks so they run without runs/: a synthetic sampler CSV in tmp_path, a synthetic measured curve,
the window partition, the sign convention, and the two NO TEETH paths.
"""
from __future__ import annotations

import numpy as np
import pytest

from tests.harness import add_path

add_path("scripts", "experiments")

import shape_residual as sr  # noqa: E402


def test_windows_tile_the_judged_interval():
    assert sr.WINDOWS[0][0] == 0.0
    assert sr.WINDOWS[-1][1] == 150.0
    for (a, b), (c, d) in zip(sr.WINDOWS, sr.WINDOWS[1:]):
        assert b == c, "windows must not leave a gap at %g..%g" % (b, c)
        assert d > c


def test_read_pair_skips_two_headers_and_reads_positionally(tmp_path):
    p = tmp_path / "TS_surface_point.csv"
    p.write_text(
        '#,"LBM simulation: x, dx=0.001"\n'
        "t (s),TS_surface (K)\n"
        "0.000000e+00,3.0500000101e+02\n"
        "1.000000e+00,3.2690990344e+02\n"
        "2.000000e+00,3.4000000000e+02\n",
        encoding="utf-8")
    t, v = sr.read_pair(p)
    assert t.tolist() == [0.0, 1.0, 2.0]
    assert v[1] == pytest.approx(326.90990344)


def test_window_means_sign_and_masking():
    t = np.arange(0.0, 151.0, 1.0)
    t_exp = np.arange(0.0, 151.0, 5.0)
    exp = np.full_like(t_exp, 500.0)
    # hot by +20 everywhere
    got = sr.window_means(t, np.full_like(t, 520.0), t_exp, exp)
    assert len(got) == len(sr.WINDOWS)
    assert all(abs(g - 20.0) < 1e-9 for g in got)
    # cold by -30 everywhere
    got = sr.window_means(t, np.full_like(t, 470.0), t_exp, exp)
    assert all(abs(g + 30.0) < 1e-9 for g in got)


def test_short_experiment_curve_is_no_teeth(tmp_path):
    p = tmp_path / "exp.csv"
    p.write_text("# t, Ts, Tc\n0,300,300\n5,390,309\n10,510,309\n", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        sr.read_experiment(p)
    assert exc.value.code == 2


def test_short_leg_is_no_teeth(tmp_path):
    for name in ("TS_surface_point.csv", "TS_center_point.csv"):
        rows = ["#,\"banner\"", "t (s),value (K)"]
        rows += ["%d,500" % i for i in range(5)]
        (tmp_path / name).write_text("\n".join(rows) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        sr.read_leg(tmp_path, 150.0)
    assert exc.value.code == 2


def test_measured_curve_parses_to_the_quoted_window():
    t, ts, tc = sr.read_experiment("data/reference/park_macro_tga/879K/experiment/temperature_park.csv")
    assert t[0] == 0.0 and t[-1] >= 360.0
    assert float(np.interp(150.0, t, ts)) == pytest.approx(826.0, abs=0.5)
    assert float(np.interp(150.0, t, tc)) == pytest.approx(530.0, abs=0.5)


def test_min_rows_scales_down_for_probe_legs_and_never_up():
    """A 20 s probe arm samples 21 points and must stay judgeable (audit 5.235)."""
    assert sr.min_rows(150.0) == 50, "full-history floor must not move"
    assert sr.min_rows(20.0) == 10
    assert sr.min_rows(40.0) == 20
    assert sr.min_rows(0.0) == 10, "degenerate t_max must not demand zero samples"
    for t_max in (1.0, 20.0, 90.0, 150.0, 600.0):
        assert 10 <= sr.min_rows(t_max) <= 50


def test_twenty_second_probe_leg_is_judgeable(tmp_path):
    """21 samples inside 0..20 s pass when t_max is the probe horizon."""
    for name in ("TS_surface_point.csv", "TS_center_point.csv"):
        rows = ["# banner line", "t (s),value (K)"]
        rows += ["%d,%d" % (i, 305 + i) for i in range(21)]
        (tmp_path / name).write_text("\n".join(rows) + "\n", encoding="utf-8")
    t, ts, tc = sr.read_leg(tmp_path, 20.0)
    assert t.size == 21
    assert float(ts[-1]) == pytest.approx(325.0)
    with pytest.raises(SystemExit) as exc:
        sr.read_leg(tmp_path, 150.0)
    assert exc.value.code == 2, "the same leg must still fail the full-history floor"


def test_dump_prints_the_paired_curve_and_shows_the_crossing(tmp_path, capsys):
    """Audit 5.242: --dump must expose the sign flip that a window mean hides."""
    exp = tmp_path / "exp.csv"
    rows = ["# t, Ts, Tc"]
    rows += ["%g,%g,%g" % (i, 300.0 + 10.0 * i, 300.0) for i in range(0, 31)]
    exp.write_text("\n".join(rows) + "\n", encoding="utf-8")
    leg = tmp_path / "leg"
    leg.mkdir()
    for name in ("TS_surface_point.csv", "TS_center_point.csv"):
        out = ["#,\"banner\"", "t (s),value (K)"]
        for i in range(0, 31):
            base = 300.0 + 10.0 * i
            out.append("%g,%g" % (i, base + 20.0 if i < 9 else base - 20.0))
        (leg / name).write_text("\n".join(out) + "\n", encoding="utf-8")
    rc = sr.main(["--exp", str(exp), "--leg", "x=%s" % leg, "--t-max", "30", "--dump", "2"])
    assert rc == 0
    text = capsys.readouterr().out
    assert "paired curve" in text
    dump = [ln for ln in text.splitlines() if ln.startswith("  ") and ln.split()[0].replace(".", "").isdigit()]
    assert len(dump) >= 15, "the dump must print the whole 0..30 s grid"
    signs = [ln.strip().endswith("-20.00") for ln in dump]
    assert signs[0] is False and signs[-1] is True, "the synthetic leg must change sign at 9 s"

