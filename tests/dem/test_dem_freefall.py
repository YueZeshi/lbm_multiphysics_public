"""Gate 1: a single particle in vacuum must follow the analytic trajectory.

Role:
    Cover the integrator (velocity Verlet) with no contact and no wall: gravity
    plus a constant velocity, 2D and 3D, against the closed form; and prove a
    null coupler does not perturb that trajectory.
Callers:
    pytest (fast lane, auto-skipped until ``DEM`` exists)
"""

from tests.dem._gates import gate_freefall, gate_null_coupler
from tests.dem._pytest_support import REQUIRES_DEM, run_gate


@REQUIRES_DEM
def test_single_particle_freefall_2d():
    report = run_gate(gate_freefall, ndim=2)
    assert report["n_particles"] == 1
    met = report["metrics"]
    assert met["moved"] > 0.5 * met["drop"], met


@REQUIRES_DEM
def test_single_particle_freefall_3d():
    report = run_gate(gate_freefall, ndim=3)
    assert report["n_particles"] == 1
    assert report["metrics"]["drop"] > 1e-3


@REQUIRES_DEM
def test_null_coupler_leaves_the_trajectory_untouched():
    report = run_gate(gate_null_coupler, ndim=2)
    assert report["gate"] == "null-coupler"
    assert report["n_particles"] == 1
    assert report["metrics"]["vel_err"] <= 1e-4 * report["metrics"]["speed"]
