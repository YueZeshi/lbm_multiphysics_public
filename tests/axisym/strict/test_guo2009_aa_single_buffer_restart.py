"""Checkpoint/restart preserves strict one-field AA twisted parity.

UN-SKIPPED (measured, not assumed).
    This module's blanket `pytestmark = pytest.mark.skip("WIP: ax 非 AB+BGK ...")`
    was one of 8 of the 9 `test_guo2009_aa_*` modules that parked themselves
    wholesale at HEAD : 17 of that lane's 20 legs never ran, and a
    full-lane run therefore read 3 passed / 17 skipped.  A skip is not a green
    reading, so every AA leg was
    MEASURED first (one process each, via
    `scripts/experiments/ax_aa_wip_leg_runner.py`) and this one passed; the skip
    is removed so it can fail loudly if AA ever regresses.  The remaining ax AA
    WIP surface is only the tau=1.25 convergence legs, parked as strict xfail in
    `test_guo2009_aa_single_buffer_convergence.py` with their own measurement.
    `tests/axisym/test_ax_aa_lane_parking_gate.py` now forbids the blanket skip
    from coming back.
"""

import logging
import os

import numpy as np
import pytest
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

# Checkpoint round-trip is a JIT integration leg (minutes): slow lane, not fast.
pytestmark = pytest.mark.slow


def _solver():
    s = LBM2DAxialSolver(Lx=7.0, Ly=8.0, nz=8, dx=1.0, dt=1.0,
                         streaming_model=STREAMING_MODEL.AA,
                         collision_model=COLLISION_MODEL.MRT)
    s.eos = 1; s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.visco = .75 / 3; s.ext_f[None] = ti.Vector([0.0, 2e-6, 0.0])
    s.rho.fill(1); s.v.fill(0); s.v_raw.fill(0)
    s.flow.init_flow_strict(); s.set_time_lattice(1.0)
    return s


def test_restart_from_twisted_layout_is_continuous():
    checkpoint_dir = os.path.join(os.getcwd(), "_tmp", "aa_restart_checkpoint")
    os.makedirs(checkpoint_dir, exist_ok=True)
    uninterrupted = _solver()
    for _ in range(7):
        uninterrupted.step()
    assert uninterrupted.even_step[None] == 1
    path = uninterrupted.export_checkpoint(checkpoint_dir)
    with np.load(path) as ckpt:
        assert "G_buffer_0" not in ckpt.files
        assert int(ckpt["aa_layout"][0]) == 1
    restarted = _solver()
    restarted.import_checkpoint(path, {}, logging.getLogger("aa-restart"))
    assert restarted.even_step[None] == 1
    for _ in range(5):
        uninterrupted.step(); restarted.step()
    np.testing.assert_array_equal(restarted.G_comp.to_numpy(), uninterrupted.G_comp.to_numpy())
    np.testing.assert_array_equal(restarted.rho.to_numpy(), uninterrupted.rho.to_numpy())
    np.testing.assert_array_equal(restarted.v_raw.to_numpy(), uninterrupted.v_raw.to_numpy())
