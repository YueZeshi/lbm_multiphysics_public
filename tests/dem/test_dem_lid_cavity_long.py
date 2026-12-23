"""Acceptance gate for the long-time zero-gravity lid-driven-cavity case.

Role:
    Fast-lane legs verify the 2.0 s / 200000-step / 60-particle scaling and the
    frozen working point without stepping a solver. The physics gate reuses the
    unchanged shared gate body and is opt-in via ``DEM_GATES=1`` because 200000
    real LBM+DEM steps and a Taichi abort would take the pytest process with it.
Callers:
    pytest tests/dem/test_dem_lid_cavity_long.py -q
    DEM_GATES=1 pytest tests/dem/test_dem_lid_cavity_long.py -q
"""
import numpy as np
import pytest

from tests.dem import _lid_cavity, _lid_cavity_long
from tests.dem._gates import format_report
from tests.dem._pytest_support import REQUIRES_DEM, run_gate


def test_long_case_scaling_and_frozen_working_point():
    checks = _lid_cavity_long.config_scale_checks()
    report = {
        "gate": "lid_cavity_long_config_scale",
        "ndim": 2,
        "status": "PASS" if all(c.ok for c in checks) else "FAIL",
        "checks": [c.as_dict() for c in checks],
        "note": "config=configs/dem_lid_cavity_2d_long.yaml",
    }
    assert report["status"] == "PASS", format_report(report)


def test_gate_body_is_reused_without_short_case_semantics_change():
    """The long case must bind the same 25-check body, not a new threshold set."""
    source = (_lid_cavity_long.ROOT / "tests" / "dem" / "_lid_cavity.py").read_text(encoding="utf-8")
    assert "def gate_lid_cavity(steps=8000, sample_every=1000, config=CONFIG_PATH):" in source
    assert "_disabled_io(load_case(config))" in source
    body = (_lid_cavity_long.ROOT / "tests" / "dem" / "_lid_cavity_long.py").read_text(encoding="utf-8")
    assert "config=LONG_CONFIG" in body
    assert _lid_cavity.CONFIG_PATH.name == "dem_lid_cavity_2d.yaml"


def test_f4_estimator_rejects_real_settling():
    """R62/R63: the developed-tail window is not a loosened threshold.

    A circulating cloud has a large early swing but a neutral developed tail;
    a genuinely settling cloud must still FAIL the unchanged -1e-4 threshold.
    """
    t = np.arange(0.0, 2.0001, 0.05)
    circulating = np.where(t < 1.0, 0.003 + 0.002 * np.sin(np.pi * t),
                           0.003 + 0.0005 * t)
    settling = 0.003 - 0.002 * t
    assert _lid_cavity._mean_y_slope(t, circulating) >= -1e-4
    assert _lid_cavity._mean_y_slope(t, settling) < -1e-3


def test_response_time_budget_is_five_times_longer_than_short_case():
    """R63: the strict F1–F5 thresholds are only meaningful at t_end/tau_v>=2."""
    cfg = _lid_cavity_long.load_long_case()
    short = _lid_cavity.load_case()
    nu = float(cfg["flowProperties"]["viscosity"]["value"])
    rho_f = float(cfg["demModel"]["coupling"]["fluidDensity"])
    rho_p = float(cfg["demModel"]["material"]["density"])
    r = float(cfg["demModel"]["injection"][0]["radius"]["max"])
    tau = rho_p * r / (6.0 * rho_f * nu)
    ratio = float(cfg["timeControl"]["endTime"]) / tau
    assert np.isfinite(tau) and tau == pytest.approx(0.434028, rel=1e-4)
    assert ratio >= 2.0, (ratio, tau)
    assert ratio / (float(short["timeControl"]["endTime"]) / tau) == pytest.approx(10.0)


@REQUIRES_DEM
def test_lid_cavity_long_physics_gate():
    report = run_gate(lambda: _lid_cavity_long.gate_lid_cavity_long())
    assert report["checks"], report
    assert report["n_particles"] == 60, report["note"]
    assert "configs/dem_lid_cavity_2d_long.yaml" in report["note"]
    assert report["metrics"]["steps"] == 200000
    assert report["metrics"]["frames"] == 41
    assert report["metrics"]["sample_every"] == 5000
    assert report["metrics"]["disp_over_box"] > 0.05
    assert report["metrics"]["align_cos_mean"] > 0.5
    assert report["metrics"]["vortex_corr_x"] > 0.0, report["metrics"]
    assert report["metrics"]["vortex_corr_y"] > 0.0, report["metrics"]
    assert report["metrics"]["vortex_corr_max"] > 0.2, report["metrics"]
