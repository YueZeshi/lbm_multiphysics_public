"""Mode 22 (full-LBM cylindrical closure attempt) — pinned NEGATIVE result.

The mode-22 experiment ( requested as "try a full-LBM D2Q5
scalar": pure-shift streaming everywhere + the discrete gamma excess
removal booked as a plain conservative source) is measured NOT viable.
These tests pin the two halves of the verdict so the mode cannot silently
regress into looking viable, and so any future attempt starts from the
recorded failure mechanism (see
):

* the volume-form gamma source does NOT keep a uniform field stationary:
  with the boundary faces unbookable from the gamma identity, cell 1
  carries a one-sided -gamma_1 sink and cell nr-2 a +gamma source every
  step (O(d_lu*phi) each), draining the column to the Trange clamps;
* the same fixture under mode 20 is machine-flat — the contrast that
  forces the conclusion "the uniform fixed point requires the feedback
  (measure-and-replace) booking, an open-loop source cannot reach it".
"""
from __future__ import annotations

import numpy as np
import pytest

from tests.axisym.test_ax_scalar_subcycle import T_REF, _build

pytestmark = pytest.mark.slow


def _uniform_drift(mode, steps=100, d_lu=5e-3):
    s = _build(d_lu, nr=33, nz=8, mode=mode)
    for _ in range(steps):
        s.step()
    ts = s.TS.get_physical_value(s.TS_S.to_numpy())
    return ts


def test_mode22_stays_unconstructible():
    """Mode-22 语义已随动物园删减移除（67883d6d）：负结果由本契约门固化——
    该模式不得静默复活（重建即需从 git 历史 +
    的失败机制记录重新出发，而非无意回归）。"""
    with pytest.raises(ValueError, match="mode"):
        _uniform_drift(22, steps=1)


def test_mode20_uniform_machine_flat_same_fixture():
    """The contrast: mode 20 on the identical fixture is machine-flat."""
    ts = _uniform_drift(20)
    assert np.abs(ts - T_REF).max() < 0.05
