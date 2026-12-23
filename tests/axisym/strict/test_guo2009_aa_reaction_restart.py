"""Reactive Guo AA checkpoint preserves parity and pending chemistry source.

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
from test_guo2009_aa_reaction import _inventory, _solver

from LBM.util.flag import STREAMING_MODEL

pytestmark = pytest.mark.slow


def test_aa_reaction_restart_from_pending_twisted_state():
    directory = os.path.join(os.getcwd(), "_tmp", "aa_reaction_restart")
    os.makedirs(directory, exist_ok=True)
    direct = _solver(STREAMING_MODEL.AA)
    for _ in range(7): direct.step()
    assert direct.even_step[None] == 1
    assert np.any(np.abs(direct.sp_dS[0].to_numpy()) > 0)
    path = direct.export_checkpoint(directory)
    restarted = _solver(STREAMING_MODEL.AA)
    restarted.import_checkpoint(path, {}, logging.getLogger("aa-reaction-restart"))
    np.testing.assert_array_equal(restarted.sp_dS[0].to_numpy(), direct.sp_dS[0].to_numpy())
    for _ in range(5): direct.step(); restarted.step()
    np.testing.assert_array_equal(restarted.G_comp.to_numpy(), direct.G_comp.to_numpy())
    np.testing.assert_array_equal(restarted.sp_g_comp[0][0].to_numpy(), direct.sp_g_comp[0][0].to_numpy())
    np.testing.assert_allclose(_inventory(restarted), _inventory(direct), atol=0, rtol=0)
