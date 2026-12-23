"""Gate 4 (slow): bed porosity must grow monotonically with friction.

Role:
    Run both YAML cases at mu = 0, 0.25, 0.5 and require
    eps(0.5) - eps(0) >= 0.005 with each adjacent step >= -0.003, plus a settled
    bed at every friction above zero. The frictionless leg is allowed to creep:
    with no tangential dissipation it never freezes (measured: 12000 steps,
    v_rms at 14 % of the settle bound), and the registered V3.4 criteria are
    porosity and overlap, not "the cloud stopped". See
    ``docs/devlog/2026-12/2026-12-01.md``.
Callers:
    pytest (slow lane: ``make test-slow`` / ``-m slow``)
"""

import pytest

from tests.dem import _cases
from tests.dem._gates import gate_packing
from tests.dem._pytest_support import REQUIRES_DEM, run_gate

pytestmark = pytest.mark.slow


@REQUIRES_DEM
def test_2d_packing_porosity_rises_with_friction():
    report = run_gate(gate_packing, key="dem_2d_packing")
    met = report["metrics"]
    assert report["n_particles"] == _cases.geometry("dem_2d_packing")["count"]
    assert met["epsilon"][-1] - met["epsilon"][0] >= 0.005, met


@REQUIRES_DEM
def test_3d_packing_porosity_rises_with_friction():
    report = run_gate(gate_packing, key="dem_3d_packing")
    met = report["metrics"]
    assert report["n_particles"] == _cases.geometry("dem_3d_packing")["count"]
    assert met["epsilon"][-1] - met["epsilon"][0] >= 0.005, met


@REQUIRES_DEM
def test_packing_runs_are_settled():
    report = run_gate(gate_packing, key="dem_2d_packing")
    checks = {item["name"]: item for item in report["checks"]}
    assert checks["settled_friction_legs"]["ok"], checks["settled_friction_legs"]
    assert checks["max_overlap_rel"]["ok"], checks["max_overlap_rel"]
    for epsilon in report["metrics"]["epsilon"]:
        assert 0.1 < epsilon < 0.9, epsilon
