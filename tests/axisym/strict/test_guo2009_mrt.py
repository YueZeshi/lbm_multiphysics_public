"""Transformed-moment MRT checks for production Guo-2009 flow."""

import numpy as np
import pytest
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

_WIP_REASON = ("WIP: ax 非 AB+BGK 组合（AA/MRT/SLBM）暂不支持"
                "—— 2026-09-20 决策，仅 AB+BGK 为受支持组合，见 CONTRIBUTING.md")
# MRT is resolved : the axisymmetric MRT now runs stably and
# reduces to the validated BGK rate set (see AxialInput._sync_mrt_shear_rates /
# LBM_ax._flow._collide_mrt).  Un-skipped so the static-stability and AA/AB MRT
# parity checks run in CI; AA and SLBM remain WIP per the original decision.
# pytestmark = pytest.mark.skip(reason=_WIP_REASON)


def _solver(streaming, collision):
    s = LBM2DAxialSolver(Lx=7.0, Ly=8.0, nz=8, dx=1.0, dt=1.0,
                         streaming_model=streaming, collision_model=collision,
                         single_buffer_aa=(streaming == STREAMING_MODEL.AA))
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.visco = 0.75 / 3.0
    s.ext_f[None] = ti.Vector([0.0, 2e-6, 0.0])
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.flow.init_flow_strict()
    s.set_time_lattice(1.0)
    return s


@pytest.mark.parametrize("streaming", [STREAMING_MODEL.AB, STREAMING_MODEL.AA])
def test_guo2009_mrt_is_finite_and_static_without_force(streaming):
    s = _solver(streaming, COLLISION_MODEL.MRT)
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    s.flow.init_flow_strict()
    for _ in range(20):
        s.step()
    assert np.isfinite(s.G_comp.to_numpy()).all()
    assert np.max(np.abs(s.rho.to_numpy() - 1.0)) < 3e-6
    assert np.max(np.abs(s.v_raw.to_numpy())) < 3e-6


def test_guo2009_aa_mrt_single_buffer_matches_ab_mrt():
    ab = _solver(STREAMING_MODEL.AB, COLLISION_MODEL.MRT)
    aa = _solver(STREAMING_MODEL.AA, COLLISION_MODEL.MRT)
    for _ in range(12):
        ab.step()
        aa.step()
    np.testing.assert_allclose(aa.G_comp.to_numpy(), ab.G_comp.to_numpy(), atol=2e-6, rtol=0.0)
    np.testing.assert_allclose(aa.v_raw.to_numpy(), ab.v_raw.to_numpy(), atol=2e-6, rtol=0.0)
