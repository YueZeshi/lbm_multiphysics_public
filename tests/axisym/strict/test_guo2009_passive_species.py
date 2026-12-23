"""Passive concentration coupled to the strict Guo-2009 AB-BGK flow."""

import numpy as np
import pytest
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

pytestmark = pytest.mark.slow

_WIP = pytest.mark.skip(reason="WIP: ax 非 AB+BGK 组合（AA/MRT/SLBM）暂不支持—— 2026-09-20 决策，仅 AB+BGK 为受支持组合")


def _species_mass(s, idx=0):
    return sum(float(s.sp_g_comp[idx][q].to_numpy().sum()) for q in range(5))


def _solver(nr=10, nz=10, force=0.0, streaming=STREAMING_MODEL.AB):
    s = LBM2DAxialSolver(
        Lx=float(nr - 1), Ly=float(nz), nz=nz, dx=1.0, dt=1.0,
        isChemical=True, streaming_model=streaming,
        collision_model=COLLISION_MODEL.BGK,
        single_buffer_aa=(streaming == STREAMING_MODEL.AA),
    )
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.set_BCs(s.bc)
    for face in range(4):
        s.set_species_BC(face, BC.zeroGradient)
    s.set_specie("A", False, 1.0)
    s.set_specie_diff("A", 0.02)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, force, 0.0])
    return s


@pytest.mark.parametrize("streaming", [STREAMING_MODEL.AB,
    pytest.param(STREAMING_MODEL.AA, marks=_WIP)])
def test_uniform_volumetric_species_is_finite_and_mass_conservative(streaming):
    s = _solver(streaming=streaming)
    s.init_specie("A", 0.4)
    s.init_simulation()
    m0 = _species_mass(s)
    for _ in range(20):
        s.step()
    concentration = s.sp_S[0].to_numpy()
    m1 = _species_mass(s)
    assert np.isfinite(concentration).all()
    assert abs(m1 / m0 - 1.0) < 2e-3


@pytest.mark.parametrize("streaming", [STREAMING_MODEL.AB,
    pytest.param(STREAMING_MODEL.AA, marks=_WIP)])
def test_closed_passive_species_mass_is_conserved_with_guo2009_flow(streaming):
    s = _solver(nr=12, nz=12, streaming=streaming)
    blob = np.zeros((s.nr, s.nz), dtype=float)
    blob[3:7, 4:8] = 0.8
    s.init_specie("A", blob)
    s.init_simulation()
    m0 = _species_mass(s)
    for _ in range(60):
        s.step()
    m1 = _species_mass(s)
    assert abs(m1 / m0 - 1.0) < 2e-3
    assert np.isfinite(s.sp_S[0].to_numpy()).all()
