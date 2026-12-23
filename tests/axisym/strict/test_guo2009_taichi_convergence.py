"""Grid-convergence acceptance for production Guo-2009 AB-BGK mode."""

import numpy as np
import pytest
import taichi as ti
from native_guo2009_convergence import weighted_relative_l2

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL


def _error(nr, tau, time_factor=60):
    nz = 8
    acceleration = 2.0e-4 / nr**2
    s = LBM2DAxialSolver(
        Lx=float(nr - 1), Ly=float(nz), nz=nz, dx=1.0, dt=1.0,
        streaming_model=STREAMING_MODEL.AB, collision_model=COLLISION_MODEL.BGK,
    )
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.visco = tau / 3.0
    s.ext_f[None] = ti.Vector([0.0, acceleration, 0.0])
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.flow.init_flow_strict()
    s.set_time_lattice(1.0)
    for _ in range(time_factor * nr * nr):
        s.step()
    r = np.arange(nr, dtype=float) + 0.5
    profile = s.v_raw.to_numpy()[:, 1:-1, 1].mean(axis=1)
    exact = acceleration * nr**2 / (4.0 * (tau / 3.0)) * (1.0 - (r / nr) ** 2)
    return weighted_relative_l2(profile, exact, r)


@pytest.mark.slow
@pytest.mark.sweep
@pytest.mark.parametrize("tau", [0.75, 1.25])
def test_production_guo2009_poiseuille_converges_second_order(tau):
    ns = (8, 12, 16)
    errors = [_error(n, tau) for n in ns]
    orders = [np.log(errors[i - 1] / errors[i]) / np.log(ns[i] / ns[i - 1])
              for i in range(1, len(ns))]
    assert errors[2] < errors[1] < errors[0]
    assert min(orders) > 1.85
    assert errors[-1] < 0.02
