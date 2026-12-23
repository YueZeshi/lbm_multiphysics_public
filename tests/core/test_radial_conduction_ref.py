"""Gates for scripts/experiments/radial_conduction_ref.py (audit 5.252).

Role:
    Prove the 1-D radial conduction reference matches the Bessel series solution, closes its
    energy balance, converges under refinement, and that its teeth actually refuse bad input.
Callers:
    pytest (fast lane).
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
TOOL = REPO / "scripts" / "experiments" / "radial_conduction_ref.py"


def _load():
    spec = importlib.util.spec_from_file_location("radial_conduction_ref", TOOL)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules["radial_conduction_ref"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_self_checks_pass() -> None:
    mod = _load()
    ok, lines = mod.teeth()  # production resolution (n_cell=200, dt=0.5)
    assert ok, "\n".join(lines)
    assert len(lines) >= 5


def test_bessel_series_matches_a_known_value() -> None:
    mod = _load()
    # Fo = 1 is essentially equilibrated; the series must sit near 0.995.
    theta = mod.analytic_centre(1.0)
    assert 0.99 < theta < 1.0
    assert mod.analytic_centre(0.1) < mod.analytic_centre(0.5) < mod.analytic_centre(1.0)


def test_constant_step_reaches_the_wall_temperature() -> None:
    mod = _load()
    series = [(0.0, 700.0), (2000.0, 700.0)]
    _, centre, _, _ = mod.solve(series, 2000.0, n_cell=60, dt=5.0)
    assert centre[-1] == pytest.approx(700.0, abs=1.0)


def test_energy_balance_closes() -> None:
    mod = _load()
    series = [(0.0, 305.0), (30.0, 600.0), (60.0, 800.0)]
    _, _, e_in, e_st = mod.solve(series, 60.0, n_cell=80, dt=1.0)
    assert e_st[-1] > 0.0
    assert abs(e_in[-1] - e_st[-1]) / abs(e_st[-1]) < 1e-9


def test_lower_capacity_heats_the_core_faster() -> None:
    mod = _load()
    series = [(0.0, 305.0), (150.0, 826.0)]
    _, wood, _, _ = mod.solve(series, 150.0, n_cell=80, dt=1.0, alpha=0.2046 / (630.0 * 1800.0))
    _, char, _, _ = mod.solve(series, 150.0, n_cell=80, dt=1.0, alpha=0.2046 / (630.0 * 1054.0))
    assert char[-1] > wood[-1] + 50.0


def test_teeth_refuse_a_missing_history(tmp_path: Path) -> None:
    mod = _load()
    rc = mod.main(["--measured", str(tmp_path / "nope.csv")])
    assert rc == 1
