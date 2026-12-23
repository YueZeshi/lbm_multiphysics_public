"""BGK-limit identity for the Wang2010 transformed-moment collision."""

import numpy as np
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

# Un-skipped: with the force moved back into moment space
# (`_collide_mrt`: m+ = m - S(m - meq) + (I - S/2) Phi), the degenerate all-omega
# rate set is ALGEBRAICALLY the BGK branch -- M^-1 (omega I) M = omega I and
# M^-1 (I - omega/2 I) M S = (1 - omega/2) S -- so this identity holds by
# construction and not by tuning.  It is the archive-inert half of the
# fix: every leg that ran on the all-omega set keeps its trajectory.
# (The AA / SLBM combinations are still WIP per the decision.)


def _solver(collision):
    s = LBM2DAxialSolver(Lx=7.0, Ly=8.0, nz=8, dx=1.0, dt=1.0,
                         streaming_model=STREAMING_MODEL.AB,
                         collision_model=collision)
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.visco = 0.75 / 3.0
    s.ext_f[None] = ti.Vector([0.0, 2e-6, 0.0])
    s.rho.fill(1.0); s.v.fill(0.0); s.v_raw.fill(0.0)
    s.flow.init_flow_strict(); s.set_time_lattice(1.0)
    return s


def test_wang2010_mrt_uniform_rates_reproduce_bgk():
    bgk = _solver(COLLISION_MODEL.BGK)
    mrt = _solver(COLLISION_MODEL.MRT)
    omega = 1.0 / (0.75 + 0.5)
    for q in range(9):
        mrt.s_mrt[q] = omega
    for _ in range(8):
        bgk.step(); mrt.step()
    np.testing.assert_allclose(mrt.G_comp.to_numpy(), bgk.G_comp.to_numpy(), atol=8e-7, rtol=0.0)
    np.testing.assert_allclose(mrt.v_raw.to_numpy(), bgk.v_raw.to_numpy(), atol=8e-7, rtol=0.0)
