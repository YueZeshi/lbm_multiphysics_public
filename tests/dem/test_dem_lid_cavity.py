"""Acceptance gate for the zero-gravity lid-driven-cavity DEM–LBM case.

Role:
    Fast-lane legs check the YAML contract without stepping a solver (zero
    gravity, moving lid on the ``up`` face, loader/parse agreement, feasible
    response-time budget, figure colour scale taken from the lid). The physics
    gate itself is opt-in via ``DEM_GATES=1`` because it runs two real LBM+DEM
    legs and a Taichi abort would take the whole pytest process with it.
Callers:
    pytest tests/dem/test_dem_lid_cavity.py -q
    DEM_GATES=1 pytest tests/dem/test_dem_lid_cavity.py -q
"""
from pathlib import Path

import numpy as np
import pytest

from tests.dem import _api, _lid_cavity
from tests.dem._pytest_support import REQUIRES_DEM, run_gate

ROOT = Path(__file__).resolve().parents[2]
FIGURE_SCRIPT = ROOT / "scripts" / "figures" / "make_dem_lid_cavity_gif.py"


def _cfg():
    return _lid_cavity.load_case()


def test_case_declares_zero_gravity_and_a_moving_lid():
    cfg = _cfg()
    assert tuple(cfg["demModel"]["gravity"]) == (0.0, 0.0)
    bc = cfg["boundaryCondition"]
    assert str(bc["up"]["flow"]["type"]).lower() == "inlet"
    assert float(bc["up"]["flow"]["velocity"][0]) > 0.0
    for face in ("left", "right", "down"):
        assert str(bc[face]["flow"]["type"]).lower() == "wall", face
    assert "outlet_pressure" not in str(bc)


def test_loader_agrees_with_the_lid_working_point():
    cfg = _cfg()
    dx = float(cfg["spaceControl"]["DX"])
    dt = float(cfg["timeControl"]["DT"])
    nu_si = float(cfg["flowProperties"]["viscosity"]["value"])
    u_lu = float(cfg["boundaryCondition"]["up"]["flow"]["velocity"][0]) * dt / dx
    nu_lu = nu_si * dt / (dx * dx)
    assert u_lu == pytest.approx(0.1)
    assert nu_lu == pytest.approx(0.064)
    assert u_lu * round(float(cfg["spaceControl"]["geometry"][0]) / dx) / nu_lu == pytest.approx(100.0)
    assert 3.0 * nu_lu + 0.5 > 0.55  # away from the divergence floor (R63)


def test_dem_parser_accepts_the_case_and_keeps_gravity_zero():
    cfg = _cfg()
    model = _api.parse_dem_model(cfg["demModel"], dimension=2)
    assert tuple(float(x) for x in model.gravity) == (0.0, 0.0)
    assert model.coupling_mode == "one-way"
    assert model.fluid_viscosity == pytest.approx(6.4e-5)


def test_particle_response_time_is_reachable_in_the_run():
    """R63: prove the follow gate is achievable before asserting it."""
    cfg = _cfg()
    run_t = float(cfg["timeControl"]["endTime"])
    nu = float(cfg["flowProperties"]["viscosity"]["value"])
    rho_f = float(cfg["demModel"]["coupling"]["fluidDensity"])
    rho_p = float(cfg["demModel"]["material"]["density"])
    r = float(cfg["demModel"]["injection"][0]["radius"]["max"])
    tau = rho_p * r / (6.0 * rho_f * nu)
    lx = float(cfg["spaceControl"]["geometry"][0])
    u_lid = float(cfg["boundaryCondition"]["up"]["flow"]["velocity"][0])
    # Drag acceleration is a = u/tau, so 0.5*a*t^2 reaches 5% of the box after
    # this time. It is the R63 feasibility bound for the follow gate.
    t_req = np.sqrt(2.0 * 0.05 * lx * tau / u_lid)
    assert t_req < run_t, (t_req, run_t, tau)
    assert np.isfinite(tau)


def test_figure_colour_scale_comes_from_the_moving_lid():
    """The old script reads `left` (a wall here) and would saturate the GIF."""
    text = FIGURE_SCRIPT.read_text(encoding="utf-8")
    assert 'def _lid_speed(cfg)' in text
    assert 'boundaryCondition' in text and '"inlet"' in text
    assert 'lid_speed * 1.6' in text
    assert 'vmax = max(1e-9, lid_speed * 1.6)' in text


@REQUIRES_DEM
def test_lid_cavity_zero_g_physics_gate():
    report = run_gate(_lid_cavity.gate_lid_cavity)
    assert report["checks"], report
    assert report["metrics"]["disp_over_box"] > 0.05
    assert report["metrics"]["align_cos_mean"] > 0.5
    # F3 vortex-direction signature (design §2): both correlations positive,
    # at least one above 0.2 — proves the particles follow the clockwise vortex,
    # not just that they move.
    assert report["metrics"]["vortex_corr_x"] > 0.0, report["metrics"]
    assert report["metrics"]["vortex_corr_y"] > 0.0, report["metrics"]
    assert report["metrics"]["vortex_corr_max"] > 0.2, report["metrics"]
