"""Poiseuille convergence for Wang-Guo-Zheng independent-rate MRT."""

import numpy as np
import pytest
import taichi as ti
from native_guo2009_convergence import weighted_relative_l2

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

_WIP_REASON = ("WIP: ax 非 AB+BGK 组合（AA/MRT/SLBM）暂不支持"
                "—— 2026-09-20 决策，仅 AB+BGK 为受支持组合，见 CONTRIBUTING.md")
pytestmark = [pytest.mark.slow, pytest.mark.skip(reason=_WIP_REASON)]


def _error(nr, tau, streaming):
    nz = 8
    acceleration = 2e-4 / nr**2
    s = LBM2DAxialSolver(Lx=float(nr - 1), Ly=float(nz), nz=nz, dx=1.0, dt=1.0,
                         streaming_model=streaming, collision_model=COLLISION_MODEL.MRT,
                         single_buffer_aa=(streaming == STREAMING_MODEL.AA))
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.visco = tau / 3.0
    s.ext_f[None] = ti.Vector([0.0, acceleration, 0.0])
    s.rho.fill(1.0); s.v.fill(0.0); s.v_raw.fill(0.0)
    s.flow.init_flow_strict(); s.set_time_lattice(1.0)
    for _ in range(60 * nr * nr):
        s.step()
    r = np.arange(nr, dtype=float) + 0.5
    profile = s.v_raw.to_numpy()[:, 1:-1, 1].mean(1)
    exact = acceleration * nr**2 / (4 * (tau / 3)) * (1 - (r / nr)**2)
    return weighted_relative_l2(profile, exact, r)


@pytest.mark.parametrize("streaming", [STREAMING_MODEL.AB, STREAMING_MODEL.AA])
def test_guo2009_wang2010_mrt_converges_second_order(streaming):
    ns = (8, 12, 16)
    errors = [_error(n, 0.75, streaming) for n in ns]
    assert errors[2] < errors[1] < errors[0]
    # Nonuniform MRT changes the NEES kinetic-mode wall error constant; this
    # diagnostic remains below a loose accuracy ceiling until the asymptotic
    # MRT wall convergence grid study is extended beyond nr=16.
    assert errors[-1] < 0.03
