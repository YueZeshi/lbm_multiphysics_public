"""Gate 2: two-body contact must reproduce restitution and Coulomb friction.

Role:
    Head-on and oblique impacts of two equal disks/spheres against the analytic
    pair model, plus the frictionless control leg and the static-friction cap.
Callers:
    pytest (fast lane, auto-skipped until ``DEM`` exists)
"""

import pytest

from tests.dem._gates import gate_coulomb, gate_coulomb_frictionless, gate_restitution
from tests.dem._pytest_support import REQUIRES_DEM, run_gate


@REQUIRES_DEM
def test_head_on_restitution_090():
    report = run_gate(gate_restitution, ndim=2, e=0.9)
    met = report["metrics"]
    assert report["n_particles"] == 2
    assert met["steps"] > 0
    assert abs(met["e_meas"] - 0.9) <= 0.02


@REQUIRES_DEM
def test_head_on_restitution_050():
    report = run_gate(gate_restitution, ndim=2, e=0.5)
    met = report["metrics"]
    assert abs(met["e_meas"] - 0.5) <= 0.02
    assert abs(met["energy_ratio"] - met["energy_ref"]) <= 0.02


@REQUIRES_DEM
def test_oblique_impact_saturates_at_the_coulomb_cap():
    report = run_gate(gate_coulomb, ndim=2)
    met = report["metrics"]
    # ``cap_velocity`` is the m/s cap ``mu*(1+e)*v_n/2`` (e=0 here); saturation is
    # read in impulse-ratio form because that is the quantity the gate books
    # (``j_t/j_n``), and the pair mass is internal to the gate.
    assert met["cap_velocity"] > 0.0
    assert met["j_n"] > 0.0
    assert abs(met["j_t"] / met["j_n"] - met["mu"]) <= 0.08 * met["mu"], met


@REQUIRES_DEM
def test_frictionless_impact_has_no_tangential_impulse():
    report = run_gate(gate_coulomb_frictionless, ndim=2)
    met = report["metrics"]
    # The documented tolerance is two named parts, not the instrument floor alone:
    # |dv_t| <= SLIP_FLOOR + v_n*v_t*t_contact/(2R), the second term being the
    # rotation of the contact normal while the frictionless pair slides.
    assert met["slip_floor"] == pytest.approx(1e-4)
    assert met["allowance"] == pytest.approx(met["slip_floor"] + met["geometric_allowance"])
    assert abs(met["dv_t"]) <= met["allowance"], met


@REQUIRES_DEM
@pytest.mark.parametrize("e", [0.2, 0.9])
def test_contact_window_matches_the_spring_period(e):
    report = run_gate(gate_restitution, ndim=2, e=e)
    met = report["metrics"]
    assert met["steps"] * 5e-7 >= met["t_contact"]
