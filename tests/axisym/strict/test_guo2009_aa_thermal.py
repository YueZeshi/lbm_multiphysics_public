"""Thermal coupling smoke/conservation for strict Guo2009 AA flow."""

import numpy as np
import pytest
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

pytestmark = pytest.mark.slow


def _solver(streaming):
    s = LBM2DAxialSolver(Lx=9.0, Ly=10.0, nz=10, dx=1.0, dt=1.0,
                         isThermal=True, streaming_model=streaming,
                         collision_model=COLLISION_MODEL.BGK)
    s.eos = 1; s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    for f in range(4):
        s.set_TF_BC(f, BC.zeroGradient); s.set_TS_BC(f, BC.zeroGradient)
    s.set_fluid_thermal_diff(.02); s.set_solid_thermal_diff(.02)
    s.rho.fill(1); s.v.fill(0); s.v_raw.fill(0); s.ext_f[None] = ti.Vector([0.,0.,0.])
    s.TF_S.fill(.35); s.TS_S.fill(.35); s.init_simulation()
    return s


@pytest.mark.parametrize("streaming", [STREAMING_MODEL.AB,
    STREAMING_MODEL.AA])
def test_uniform_temperature_remains_finite_and_bounded(streaming):
    s = _solver(streaming)
    for _ in range(40): s.step()
    for field in (s.TF_S, s.TS_S):
        a = field.to_numpy()
        assert np.isfinite(a).all()
        assert a.min() > .2 and a.max() < .5
