"""Species source accounting with strict Guo-2009 flow coupling."""

import numpy as np
import pytest
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

pytestmark = pytest.mark.slow


def _mass(s):
    return sum(float(s.sp_g_comp[0][q].to_numpy().sum()) for q in range(5))


def test_species_source_is_injected_once_as_r_dphi():
    nr, nz = 8, 8
    s = LBM2DAxialSolver(Lx=float(nr - 1), Ly=float(nz), nz=nz, dx=1.0, dt=1.0,
                         isChemical=True, streaming_model=STREAMING_MODEL.AB,
                         collision_model=COLLISION_MODEL.BGK)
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
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    s.init_specie("A", 0.2)
    s.init_simulation()
    before = _mass(s)
    dphi = 1.0e-4
    s.sp_dS[0].fill(dphi)
    expected = dphi * nz * np.sum(np.arange(s.nr, dtype=float) + 0.5)
    s.step()
    after = _mass(s)
    assert abs((after - before) - expected) < max(2e-5, expected * 2e-3)
