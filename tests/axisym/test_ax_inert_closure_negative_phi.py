"""ax inert closure: raw (negative) phi parity with 2D and default-off bit fence."""

from __future__ import annotations

import pytest
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

pytestmark = pytest.mark.slow

N = 12


@pytest.fixture(autouse=True)
def _ti():
    ti.init(arch=ti.cpu, offline_cache=True, default_fp=ti.f32)
    yield


def _solver(closure: bool):
    s = LBM2DAxialSolver(
        Lx=float(N), Ly=float(N), nz=N, dx=1.0, dt=1.0,
        isChemical=True, streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK,
    )
    s.eos = 0
    s.set_viscosity(0.02)
    s.set_specie("N2", False, 28.0)   # inert, index 0
    s.set_specie("A", False, 100.0)   # active, index 1
    s.set_inert_specie("N2")
    if closure:
        s.set_inert_closure(True)
    s.set_specie_diff("N2", 0.02)
    s.set_specie_diff("A", 0.02)
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.wall, BC_FLOW.wall]
    s.set_BCs(s.bc)
    for face in range(4):
        s.set_species_BC(face, BC.zeroGradient)
    s.rho.fill(1.0)
    s.v.fill((0.0, 0.0, 0.0))
    s.init_specie("N2", 0.0)
    s.init_specie("A", 0.0)
    s.init_simulation()
    s.set_time_lattice(1.0)
    return s


def _seed_negative_active_phi(s):
    """One fluid cell with raw phi_A = -0.4; all other populations zero."""
    i, j = 4, 4
    r = float(s.r_field[i])
    phi_active = -0.4
    s.sp_G_comp[0][0][i, j] = 0.0
    s.sp_G_comp[1][0][i, j] = r * phi_active
    for q in range(1, 5):
        s.sp_G_comp[1][q][i, j] = 0.0
        s.sp_G_comp[0][q][i, j] = 0.0
    return i, j


def test_negative_raw_phi_is_added_to_inert_remainder():
    s = _solver(closure=True)
    i, j = _seed_negative_active_phi(s)
    s.scalar.step_ab_macro_scalar()
    r = float(s.r_field[i])
    # 2D parity: total_active = max(0,phi)*rho + min(raw_phi,0) = -0.4
    expected_phi_inert = 1.0 - (-0.4)
    expected_S_inert = expected_phi_inert / 1.0
    assert float(s.sp_S[0][i, j]) == pytest.approx(expected_S_inert, abs=1e-6)
    for q in range(5):
        assert float(s.sp_G_comp[0][q][i, j]) == pytest.approx(
            r * float(s.w5[q]) * expected_phi_inert, abs=1e-6)


def test_default_off_preserves_capped_fraction():
    s = _solver(closure=False)
    i, j = _seed_negative_active_phi(s)
    s.scalar.step_ab_macro_scalar()
    # Legacy path: active negative phi is clamped to S=0; inert is untouched.
    assert float(s.sp_S[1][i, j]) == 0.0
    assert float(s.sp_S[0][i, j]) == 0.0
