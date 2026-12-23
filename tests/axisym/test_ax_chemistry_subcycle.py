"""Regression tests for LBM_ax chemistry subcycling."""

import numpy as np
import pytest
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW, STREAMING_MODEL

pytestmark = pytest.mark.slow


def _solver(interval):
    s = LBM2DAxialSolver(
        Lx=4.0, Ly=8.0, nz=8, dx=1.0, dt=0.02,
        isChemical=True, streaming_model=STREAMING_MODEL.AB,
    )
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.set_specie("A", FIX=True)
    s.set_specie("B", FIX=False)
    s.set_chemistry_subcycle(interval)
    s.reactions.add_reaction("A => 1 B", A=0.1, Ea=0.0, Tmin=0.0, deltaH=0.0)
    s.solid.fill(0.0)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    s.sp_FIX_S[0].fill(1.0)
    s.sp_S[0].fill(0.0)
    s.init_simulation()
    return s


def _mean_a(s):
    return float(s.sp_FIX_S[0].to_numpy()[1:-1, 1:-1].mean())


def test_ax_subcycle_matches_physical_reaction_time():
    a = _solver(1)
    b = _solver(4)
    for _ in range(20):
        a.step()
        b.step()
    # Both have advanced the same physical time. Subcycling changes only the
    # reaction evaluation cadence, not the accumulated reaction time.
    assert abs(_mean_a(a) - _mean_a(b)) < 3.0e-2
    expected = np.exp(-0.1 * 20 * 0.02)
    assert abs(_mean_a(b) - expected) < 5.0e-2


def test_ax_subcycle_source_is_not_replayed_on_skipped_steps():
    s = _solver(4)
    values = []
    for _ in range(5):
        s.step()
        values.append(float(s._chem_active[None]))
    assert values == [1.0, 0.0, 0.0, 0.0, 1.0]
    assert np.isfinite(s.drho.to_numpy()).all()
