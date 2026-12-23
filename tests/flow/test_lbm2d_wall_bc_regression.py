"""LBM2D wall-BC regression — fixes B1-B4 (branch fix/lbm2d-scalar-bc).

Pins the corrected AB wall boundary handlers against their documented
pre-fix failure modes:

  - B1: AB NEBB wall faces 2/3 had their missing/known direction sets
    inverted by d04a08d (wrote KNOWN outgoing directions, read STALE missing
    ones) → equilibrium-type walls + wall-cell mass drift. Pre-fix
    diagnostics (tests/flow/test_lbm2d_nebb_aa.py header): bgk+ab R² 0.9897,
    mrt+ab 0.9918 — worse than the timing-handicapped AA.
  - B2/B4: AB Bouzidi had the same inverted sets + unguarded corner-neighbour
    reads (umax ≈ 9e-4 artifact) and the orchestrator force-applied the wall
    to periodic faces.
  - B3: shared _D2Q9_BOUZIDI_NB face-0 diagonal offsets were swapped
    (q5 read on the e8 link and vice versa).

The table invariant test is pure Python (no JIT); the flow tests are
cheap 40×20 channel runs.
"""

import numpy as np
import pytest
import taichi as ti

from LBM.LBM2D import LBM2DSolver
from LBM.LBM2D._bchandler import (
    _D2Q9_BOUZIDI_NB,
    _D2Q9_E,
    _D2Q9_NEBB_MISSING,
    _D2Q9_NEBB_OPPOSITE,
)
from LBM.util.flag import (
    BC_FLOW,
    BC_MODEL,
    COLLISION_MODEL,
    FLUID_STATE_EQUATION,
    STREAMING_MODEL,
)

NX, NY = 40, 20
DX, DT = 2e-4, 5e-5
NU_PHYS = 3e-5
FX = 1e-4

Y_NORM = np.linspace(-1, 1, NY)
ANALYTICAL_NORM = 1 - Y_NORM**2


class TestBouzidiTableInvariants:
    """B3: neighbour offsets must be the link continuation x_b + e_missing."""

    @pytest.mark.parametrize("face", range(4))
    def test_nb_table_is_link_continuation(self, face):
        for q_idx in range(3):
            miss = _D2Q9_NEBB_MISSING[face][q_idx]
            nb = _D2Q9_BOUZIDI_NB[face][q_idx]
            assert tuple(nb) == tuple(_D2Q9_E[miss]), (
                f"face {face} q_idx {q_idx}: neighbour {tuple(nb)} is not the "
                f"link continuation of e{miss}={_D2Q9_E[miss]}"
            )

    @pytest.mark.parametrize("face", range(4))
    def test_missing_opposite_sets_disjoint_and_mirror(self, face):
        missing = _D2Q9_NEBB_MISSING[face]
        opp = _D2Q9_NEBB_OPPOSITE[face]
        assert set(missing).isdisjoint(opp)
        for m, o in zip(missing, opp):
            assert _D2Q9_E[m] == tuple(-c for c in _D2Q9_E[o])


def _make_channel(col: str, stream: str, bc_model):
    """Periodic-x channel with y walls driven by a body force."""
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    cm = COLLISION_MODEL.MRT if col == "mrt" else COLLISION_MODEL.BGK
    sm = STREAMING_MODEL.AB if stream == "ab" else STREAMING_MODEL.AA
    s = LBM2DSolver(
        NX * DX, NY * DX, 1, DX, DT,
        f"wallreg_{bc_model.name[:4]}_{col}_{stream}", False, False, False, False,
        streaming_model=sm, collision_model=cm,
    )
    s.boundary_condition_model = bc_model
    if bc_model == BC_MODEL.BOUZIDI:
        s.eos = FLUID_STATE_EQUATION.INCOMPRESSIBLE
    s.set_BC(0, BC_FLOW.periodic)
    s.set_BC(1, BC_FLOW.periodic)
    s.set_BC(2, BC_FLOW.wall)
    s.set_BC(3, BC_FLOW.wall)
    s.ext_f[None] = ti.Vector([FX, 0.0, 0.0])
    s.set_viscosity(NU_PHYS)
    if cm == COLLISION_MODEL.MRT:
        s.setup_mrt_rates(s_magic=1.0)
    s.init_simulation()
    return s


def _profile_r2(ux_profile: np.ndarray) -> float:
    p_norm = ux_profile / np.max(np.abs(ux_profile))
    ss_res = float(np.sum((p_norm - ANALYTICAL_NORM) ** 2))
    ss_tot = float(np.sum((ANALYTICAL_NORM - np.mean(ANALYTICAL_NORM)) ** 2))
    return 1 - ss_res / ss_tot if ss_tot > 0 else 0.0


class TestABNEBBWallRegression:
    """B1: AB NEBB y-walls must match/exceed AA quality (pre-fix: R² 0.9897,
    mass drift from stale-direction reads)."""

    @pytest.mark.parametrize("col", ["bgk", "mrt"])
    def test_ab_nebb_poiseuille_r2(self, col):
        s = _make_channel(col, "ab", BC_MODEL.NEBB)
        for _ in range(5000):
            s.step()
        v = s.v.to_numpy()[..., 0, :]
        assert np.all(np.isfinite(v)), "NaN in AB NEBB channel"
        ux = v[:, :, 0]
        r2 = _profile_r2(ux[ux.shape[0] // 2, :])
        # pre-fix bgk+ab 0.9897 / mrt+ab 0.9918 (AA reference 0.9936/0.9979)
        assert r2 > 0.993, f"AB NEBB {col}: R²={r2:.6f} (pre-fix regression)"

    @pytest.mark.parametrize("col", ["bgk", "mrt"])
    def test_ab_nebb_mass_conserved(self, col):
        s = _make_channel(col, "ab", BC_MODEL.NEBB)
        for _ in range(10):
            s.step()
        m0 = float(s.rho.to_numpy()[..., 0].sum())
        for _ in range(4990):
            s.step()
        rho = s.rho.to_numpy()[..., 0]
        assert np.all(np.isfinite(rho)), "NaN in AB NEBB channel"
        drift = abs(float(rho.sum()) - m0) / m0
        assert drift < 0.005, f"AB NEBB {col}: mass drift {drift * 100:.2f}%"


class TestABBouzidiWallRegression:
    """B2/B4: AB Bouzidi channel with periodic x — the pre-fix orchestrator
    walled the periodic faces and corner reads were unguarded (umax stuck
    at the ~9e-4 artifact level)."""

    @pytest.mark.parametrize("col", ["bgk", "mrt"])
    def test_ab_bouzidi_periodic_channel_flow(self, col):
        s = _make_channel(col, "ab", BC_MODEL.BOUZIDI)
        for _ in range(3000):
            s.step()
        v = s.v.to_numpy()[..., 0, :]
        rho = s.rho.to_numpy()[..., 0]
        assert np.all(np.isfinite(v)), f"AB Bouzidi {col}: NaN"
        assert np.all(np.isfinite(rho)), f"AB Bouzidi {col}: NaN density"
        ux = v[:, :, 0]
        umax = float(np.abs(ux).max())
        # pre-fix: flow stalls at the OOB-artifact level (~1e-3 despite F=1e-4)
        assert umax > 0.003, f"AB Bouzidi {col}: umax={umax:.3e} (periodic x destroyed)"
        r2 = _profile_r2(ux[ux.shape[0] // 2, :])
        assert r2 > 0.98, f"AB Bouzidi {col}: R²={r2:.6f}"

    @pytest.mark.parametrize("col", ["bgk", "mrt"])
    def test_ab_bouzidi_mass_conserved(self, col):
        s = _make_channel(col, "ab", BC_MODEL.BOUZIDI)
        for _ in range(10):
            s.step()
        m0 = float(s.rho.to_numpy()[..., 0].sum())
        for _ in range(2990):
            s.step()
        rho = s.rho.to_numpy()[..., 0]
        drift = abs(float(rho.sum()) - m0) / m0
        assert drift < 0.005, f"AB Bouzidi {col}: mass drift {drift * 100:.2f}%"
