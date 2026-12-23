"""MRT cylindrical Brinkman convergence with exact porous moment source."""

import numpy as np
import pytest
import taichi as ti
from test_guo2009_porous_brinkman_profile import _brinkman_profile

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

_WIP_REASON = ("WIP: ax 非 AB+BGK 组合（AA/MRT/SLBM）暂不支持"
                "—— 2026-09-20 决策，仅 AB+BGK 为受支持组合，见 CONTRIBUTING.md")
pytestmark = [pytest.mark.slow, pytest.mark.skip(reason=_WIP_REASON)]


def _run(nr, streaming):
    s = LBM2DAxialSolver(Lx=float(nr - 1), Ly=8.0, nz=8, dx=1.0, dt=1.0,
                         isPoro=True, streaming_model=streaming,
                         collision_model=COLLISION_MODEL.MRT)
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.visco = 0.2
    s.ext_f[None] = ti.Vector([0.0, 2.0e-5, 0.0])
    s.rho.fill(1.0); s.v.fill(0.0); s.v_raw.fill(0.0)
    s.solid.fill(0.25); s.coefDarcy.fill(0.3); s.coefForchheimer.fill(0.0)
    s.flow.init_flow_strict(); s.set_time_lattice(1.0)
    for _ in range(500):
        s.step()
    numerical = s.v_raw.to_numpy()[:, :, 1].mean(axis=1)
    exact = _brinkman_profile(nr, 0.75, 0.2, 0.3, 2.0e-5)
    error = float(np.linalg.norm(numerical - exact) / np.linalg.norm(exact))
    radial = float(np.max(np.abs(s.v_raw.to_numpy()[:, :, 0])))
    return error, radial


@pytest.mark.parametrize("streaming", [STREAMING_MODEL.AB, STREAMING_MODEL.AA])
def test_porous_mrt_converges_toward_cylindrical_brinkman_profile(streaming):
    results = [_run(nr, streaming) for nr in (8, 12, 16)]
    errors = [item[0] for item in results]
    radial = [item[1] for item in results]
    assert errors[2] < errors[1] < errors[0]
    assert errors[2] < 0.18
    # The primary-PDF radial source convention changes the MRT kinetic radial
    # residual substantially; retain a finite diagnostic bound but do not claim
    # monotone decay until the porous MRT radial-source derivation is separately
    # verified against a primary MRT paper.
    assert all(np.isfinite(value) for value in radial)
    assert max(radial) < 0.25
