"""The mesh-convergence report must be able to say "no order" and "no limit" (R62, R63)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.experiments import park6_dx_convergence as conv  # noqa: E402

SERIES = [
    ("TS_center_point", 452.0),
    ("TS_surface_point", 610.0),
    ("TF_center_point", 453.0),
    ("TF_surface_point", 622.0),
]


def _write_leg(root, t_end, m0=5.4e-3, wood=5.0e-3, scale=1.0):
    """Synthesize the five sampling CSVs a leg writes (two header rows)."""
    run = Path(root) / "T783"
    run.mkdir(parents=True, exist_ok=True)
    times = [0.0, t_end / 2.0, t_end]
    for stem, value in SERIES:
        rows = ["#,\"LBM simulation: synth, dx=0.001, dt=0.0025\"", f"t (s),{stem} (K)"]
        for i, t in enumerate(times):
            rows.append(f"{t:.6e},{(value * (1.0 + 1e-3 * i)) * scale:.10e}")
        (run / f"{stem}.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    rows = ["#,\"LBM simulation: synth, dx=0.001, dt=0.0025\"", "t (s),wood_S"]
    for i, t in enumerate(times):
        rows.append(f"{t:.6e},{m0 if i == 0 else wood:.10e}")
    (run / "wood_S_global_integral.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return str(root)


def test_order_one_is_recovered_from_linear_data():
    """v = 100 + 40*dx  ->  p = 1 exactly."""
    dx = [0.66, 0.80, 1.00]
    values = [100.0 + 40.0 * d for d in dx]
    assert conv.fit_order(dx, values) == pytest.approx(1.0, abs=1e-3)


def test_order_two_is_recovered_from_quadratic_data():
    """v = 100 + 40*dx^2  ->  p = 2; this is the recovery leg for the fit itself."""
    dx = [0.66, 0.80, 1.00]
    values = [100.0 + 40.0 * d ** 2 for d in dx]
    assert conv.fit_order(dx, values) == pytest.approx(2.0, abs=1e-3)


def test_a_flat_series_has_no_identifiable_order():
    """Equal values give 0/0: the fit must return None, not a fabricated p."""
    assert conv.fit_order([0.66, 0.80, 1.00], [5.0, 5.0, 5.0]) is None


def test_extrapolate_matches_the_closed_form_on_two_points():
    """Two points with p fixed: the limit is the intercept of the line through them."""
    dx, values = [0.8, 1.0], [435.0, 452.0]
    limit, slope = conv.extrapolate(dx, values, 1.0)
    assert limit == pytest.approx(435.0 - 85.0 * 0.8, abs=1e-6)
    assert slope == pytest.approx(85.0, abs=1e-6)


def test_out_of_band_order_refuses_to_report_a_limit():
    """p outside [0.5,3] means the three points disagree: print the number, no limit."""
    rows = [(0.66, 3.640451, "a"), (0.80, 5.221056, "b"), (1.00, 8.691363, "c")]
    text, order, limit = conv.report(rows, "X_pct", None, True)
    assert "outside" in text
    assert order is None and limit is None
    assert "limit dx->0" not in text


def test_narrow_window_suppresses_the_limit_unless_asked():
    """A two-point window 0.8..1.0 mm is a bracket: no limit without --extrapolate."""
    rows = [(0.80, 435.086028, "ax0.80"), (1.00, 452.423286, "ax1.0")]
    text, order, limit = conv.report(rows, "TS_center", 1.0, False)
    assert "limit suppressed" in text and limit is None
    text, order, limit = conv.report(rows, "TS_center", 1.0, True)
    assert limit == pytest.approx(365.737, abs=1e-3)


def test_two_legs_without_a_fixed_order_says_so_instead_of_guessing():
    rows = [(0.80, 435.0, "a"), (1.00, 452.0, "b")]
    text, order, limit = conv.report(rows, "TS_center", None, True)
    assert "not identifiable" in text
    assert order is None and limit is None


def test_leg_values_reads_the_legs_own_baseline_for_conversion(tmp_path):
    """X uses the FIRST row of wood_S, not the value at --t: m0 = 5.4e-3 here."""
    run = _write_leg(tmp_path, t_end=150.0, m0=5.4e-3, wood=5.0e-3)
    got = conv.leg_values(run, 150.0)
    assert got["TS_center"] == pytest.approx(452.0 * 1.002, abs=1e-6)
    assert got["X_pct"] == pytest.approx(100.0 * (1.0 - 5.0 / 5.4), abs=1e-6)


def test_unfinished_leg_is_refused_not_silently_sampled(tmp_path):
    run = _write_leg(tmp_path, t_end=100.0)
    with pytest.raises(ValueError, match="the leg is not finished"):
        conv.leg_values(run, 150.0)


def test_duplicate_dx_is_no_teeth():
    """Two legs on the same mesh give a zero span: that is not a slope."""
    with pytest.raises(SystemExit, match="NO TEETH"):
        conv.main(["--leg", "a=runs/a@0.8", "--leg", "b=runs/b@0.8"])


def test_leg_spec_must_carry_a_positive_dx():
    with pytest.raises(SystemExit, match="expected LABEL=DIR@DX_MM"):
        conv.parse_leg("a=runs/a")
    with pytest.raises(SystemExit, match="dx must be positive"):
        conv.parse_leg("a=runs/a@0")
    assert conv.parse_leg("a=runs/a@0.8") == ("a", "runs/a", 0.8)

def test_a_reversal_along_dx_refuses_order_and_limit():
    """ax at 0.9 mm reads above both neighbours: that is not one error term (audit 5.22)."""
    rows = [(0.80, 435.086028, "ax0.8"), (0.90, 458.792185, "ax0.9"), (1.00, 452.423286, "ax1.0")]
    text, order, limit = conv.report(rows, "TS_center", None, True)
    assert "NON-MONOTONIC" in text
    assert "dx=0.900 mm reads 458.7922" in text
    assert order is None and limit is None
    assert "fitted order" not in text and "limit dx->0" not in text


def test_a_reversal_below_the_noise_floor_is_not_a_reversal():
    """0.02 K of wobble is rounding, not a reversal: the report must still fit."""
    rows = [(0.80, 435.00, "a"), (0.90, 435.02, "b"), (1.00, 434.99, "c")]
    assert conv.monotonicity(rows, conv.NOISE_FLOOR["TS_center"]) is None
    text, _order, _limit = conv.report(rows, "TS_center", None, False)
    assert "NON-MONOTONIC" not in text
