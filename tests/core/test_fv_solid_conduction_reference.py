"""Gate for the reference operator that OI-14 needs (P3 route B).

Pins three properties the solver change must reproduce: exact enthalpy conservation on a
closed capacity step, second order in dx, and continuous steady flux across a conductivity
step -- plus one negative result: on a smooth capacity step the schemes the solver uses
today drift by less than 1e-5 relative, so the 34-48 % "transport" residual of audit 5.36
cannot be the conduction operator failing to conserve enthalpy.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "experiments" / "fv_solid_conduction_reference.py"


def _load():
    spec = importlib.util.spec_from_file_location("fv_solid_conduction_reference", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


fv = _load()


def test_the_per_face_scheme_conserves_enthalpy_to_round_off():
    report = fv.drift_report(steps=2000)
    assert abs(report["per_face"]) < 1.0e-12, report


def test_the_temperature_schemes_lose_enthalpy_where_the_per_face_one_does_not():
    report = fv.drift_report(steps=2000)
    for scheme in ("temperature", "temperature_reference"):
        assert abs(report[scheme]) > 1.0e-10, (scheme, report)
        assert abs(report[scheme]) > 1.0e3 * abs(report["per_face"]), (scheme, report)


def test_the_per_face_scheme_is_second_order_in_dx():
    ratios = fv.convergence_ratios()
    assert len(ratios) == 3, ratios
    for ratio in ratios:
        assert 3.6 <= float(ratio) <= 4.4, ratios


def test_the_steady_flux_is_continuous_across_a_conductivity_step():
    gaps = fv.flux_gaps()
    assert len(gaps) == 3, gaps
    for gap in gaps:
        assert float(gap) < 1.0e-9, gaps


def test_the_operator_drift_is_too_small_to_explain_the_park6_residual():
    report = fv.drift_report(steps=2000)
    for scheme, value in report.items():
        assert abs(value) < 1.0e-5, (scheme, report)
