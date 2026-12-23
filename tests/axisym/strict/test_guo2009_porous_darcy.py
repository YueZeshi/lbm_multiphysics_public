"""Homogeneous linear-Darcy acceptance for strict transformed Guo flow."""

import numpy as np
import pytest
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

pytestmark = pytest.mark.slow

_WIP = pytest.mark.skip(reason="WIP: ax 非 AB+BGK 组合（AA/MRT/SLBM）暂不支持—— 2026-09-20 决策，仅 AB+BGK 为受支持组合")


def _solver(streaming, collision, darcy, solid_fraction=.25):
    nr, nz = 8, 8
    s = LBM2DAxialSolver(Lx=float(nr - 1), Ly=float(nz), nz=nz, dx=1.0, dt=1.0,
                         isPoro=True, streaming_model=streaming,
                         collision_model=collision)
    s.eos = 1; s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.visco = .2; s.ext_f[None] = ti.Vector([0., 2e-5, 0.])
    s.rho.fill(1); s.v.fill(0); s.v_raw.fill(0); s.solid.fill(solid_fraction)
    s.coefDarcy.fill(darcy); s.coefForchheimer.fill(0)
    s.flow.init_flow_strict(); s.set_time_lattice(1)
    return s


def _mean_uz(s):
    return float(s.v_raw.to_numpy()[:, 1:-1, 1].mean())


def test_porous_ab_bgk_weak_darcy_reduces_velocity_but_tracks_density_drift():
    free = _solver(STREAMING_MODEL.AB, COLLISION_MODEL.BGK, 0.0)
    porous = _solver(STREAMING_MODEL.AB, COLLISION_MODEL.BGK, 0.3)
    for _ in range(500): free.step(); porous.step()
    uf, up = _mean_uz(free), _mean_uz(porous)
    assert np.isfinite(porous.v_raw.to_numpy()).all()
    assert 0 < up < .5 * uf
    rho = porous.rho.to_numpy()
    assert rho.min() > .9 and rho.max() < 1.02
    assert np.abs(porous.v_raw.to_numpy()[:, :, 0]).max() < 3e-4


@_WIP
@pytest.mark.parametrize("collision", [COLLISION_MODEL.BGK, COLLISION_MODEL.MRT])
def test_porous_aa_matches_ab_axial_response(collision):
    ab = _solver(STREAMING_MODEL.AB, collision, 0.3)
    aa = _solver(STREAMING_MODEL.AA, collision, 0.3)
    for _ in range(80): ab.step(); aa.step()
    # Storage formats need not be population-identical during a wall transient;
    # they must predict the same Darcy axial response.
    uz_ab, uz_aa = _mean_uz(ab), _mean_uz(aa)
    assert abs(uz_aa / uz_ab - 1.0) < .01
    np.testing.assert_allclose(aa.rho.to_numpy(), ab.rho.to_numpy(), atol=7e-4, rtol=0)
    assert np.isfinite(aa.v_raw.to_numpy()).all()
    assert aa.G_buffer.shape == (1, 1)


@pytest.mark.parametrize("streaming", [STREAMING_MODEL.AB,
    pytest.param(STREAMING_MODEL.AA, marks=_WIP)])
def test_zero_darcy_preserves_nonporous_guo_contract(streaming):
    poro = _solver(streaming, COLLISION_MODEL.BGK, 0.0, solid_fraction=0.0)
    base = LBM2DAxialSolver(Lx=7., Ly=8., nz=8, dx=1., dt=1.,
                            streaming_model=streaming, collision_model=COLLISION_MODEL.BGK)
    base.eos=1; base.bc=poro.bc; base.visco=.2; base.ext_f[None]=ti.Vector([0.,2e-5,0.])
    base.rho.fill(1); base.v.fill(0); base.v_raw.fill(0)
    base.flow.init_flow_strict(); base.set_time_lattice(1)
    for _ in range(20): poro.step(); base.step()
    np.testing.assert_allclose(poro.v_raw.to_numpy(), base.v_raw.to_numpy(), atol=8e-7, rtol=0)
