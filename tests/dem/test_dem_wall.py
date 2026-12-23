"""Gate 3: the wall must stop a fast particle by projection, not by bouncing.

Role:
    A particle shot at the floor at 2 m/s must end resting on it, with the
    normal velocity dead and sub-5 % penetration. This is the leg that DPM's
    position-reflect cannot pass at high speed.
Callers:
    pytest (fast lane, auto-skipped until ``DEM`` exists)
"""

from tests.dem._gates import gate_wall
from tests.dem._pytest_support import REQUIRES_DEM, run_gate


@REQUIRES_DEM
def test_fast_particle_is_stopped_2d():
    report = run_gate(gate_wall, ndim=2, speed=2.0)
    met = report["metrics"]
    assert report["n_particles"] == 1
    assert met["rel_penetration"] <= 0.05, met


@REQUIRES_DEM
def test_fast_particle_is_stopped_3d():
    report = run_gate(gate_wall, ndim=3, speed=2.0)
    assert report["metrics"]["rel_penetration"] <= 0.05


@REQUIRES_DEM
def test_very_fast_particle_does_not_tunnel():
    report = run_gate(gate_wall, ndim=2, speed=5.0, steps=6000)
    assert report["metrics"]["min_clearance"] > -0.05 * 5e-4
