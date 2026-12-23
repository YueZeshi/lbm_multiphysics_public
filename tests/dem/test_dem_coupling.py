"""Coupling gates: Newton's third law across the DEM/LBM boundary.

Role:
    Two-way: the fluid momentum change must cancel the particle momentum change
    on a periodic box (kg*m/s, absolute units). Control leg: an empty periodic
    box keeps its momentum. One-way: particles move, the flow does not react.
Callers:
    pytest (fast lane; the LBM control leg runs even before ``DEM`` exists)
"""

from tests.dem._gates import (
    gate_coupling,
    gate_coupling_control,
    gate_one_way_non_reacting,
)
from tests.dem._pytest_support import REQUIRES_DEM, run_gate


def test_empty_periodic_box_keeps_its_momentum():
    report = run_gate(gate_coupling_control)
    assert report["metrics"]["p0"] != 0.0
    assert report["metrics"]["rel"] <= 1e-3


@REQUIRES_DEM
def test_two_way_ledger_closes_in_absolute_units():
    report = run_gate(gate_coupling)
    met = report["metrics"]
    # Gate default is a 2x2 particle lattice (``n_particles=4``); the count is the
    # fixture's self-certification that four particles actually exist.
    assert report["n_particles"] == 4
    assert abs(met["rel"]) <= 2e-3, met
    assert met["particle"] > 0.0 and met["fluid"] > 0.0


@REQUIRES_DEM
def test_one_way_coupling_does_not_react_on_the_flow():
    report = run_gate(gate_one_way_non_reacting)
    assert report["metrics"]["drift"] <= 1e-3


@REQUIRES_DEM
def test_coupler_adaptation_is_recorded():
    report = run_gate(gate_coupling)
    assert isinstance(report["adaptations"], list)
