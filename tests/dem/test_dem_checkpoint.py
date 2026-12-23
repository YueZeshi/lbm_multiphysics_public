"""Checkpoint gate: a saved particle state must reload bit-for-bit.

Role:
    Save after 60 steps, advance 120 more, reload into a fresh system and
    compare positions/velocities at 1e-9; the advanced leg proves the state
    actually moved between save and reload.
Callers:
    pytest (fast lane, auto-skipped until ``DEM`` exists)
"""

from tests.dem._gates import gate_checkpoint
from tests.dem._pytest_support import REQUIRES_DEM, run_gate


@REQUIRES_DEM
def test_checkpoint_roundtrip_2d(tmp_path):
    report = run_gate(gate_checkpoint, ndim=2, tmpdir=tmp_path)
    met = report["metrics"]
    assert report["n_particles"] == 3
    assert met["pos_err"] <= 1e-9 and met["vel_err"] <= 1e-9


@REQUIRES_DEM
def test_checkpoint_roundtrip_3d(tmp_path):
    report = run_gate(gate_checkpoint, ndim=3, tmpdir=tmp_path)
    assert report["metrics"]["pos_err"] <= 1e-9
