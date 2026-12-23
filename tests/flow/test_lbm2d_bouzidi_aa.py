"""LBM2D Bouzidi boundary-condition validation — AA curved-wall bounce-back.

Validates the AA BOUZIDI implementation (D2Q9 curved-wall interpolation
bounce-back, ported from the AB _bouzidi_wall with phase-aware AA reads/writes)
against the AB BOUZIDI baseline.

Covered here:
  - Curved-wall Poiseuille (AA only): periodic x + Bouzidi walls at y, driven by
    a body force. With a partial-solid wall band (solid = 0.3 → q = 0.7) the
    interpolation must still enforce no-slip: parabolic profile R² > 0.98 and
    zero wall velocity. AB cannot run this configuration (its BOUZIDI applies
    the wall reconstruction to every face unconditionally, destroying periodic
    faces), so this class is AA-only.
  - Obstacle stability (AB/AA × BGK/MRT): closed box of Bouzidi walls + a
    circular solid obstacle + body force. 1000 steps, no NaN, bounded velocity,
    solid-interior velocity ≈ 0.
  - Fallback removal: AA+BOUZIDI no longer emits the "not yet AA-compatible"
    warning (it used to fall back to NEE_AA).

Diagnostic evidence ( 40×20, dx=2e-4, dt=5e-5, ν=3e-5, F=1e-4):
  curved-wall Poiseuille R² (5000 steps): bgk+aa s=0 → 0.99273,
    mrt+aa s=0 → 0.99841, bgk+aa s=0.3 → 0.98909, mrt+aa s=0.3 → 0.99621
  wall u = 0 exactly for all cases; mass stable (800.02–802.5)
  obstacle stability (1000 steps, closed box): AB umax ≈ 9e-4 (corner OOB
    artifact), AA umax ≈ 4e-6 (no corner artifact), solid vel = 0 for both
"""

import warnings

import numpy as np
import pytest
import taichi as ti

from LBM.LBM2D import LBM2DSolver
from LBM.LBM2D._bchandler import _bouzidi_wall_2d_AA, apply_BOUZIDI_flow_face_AA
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

# Analytical parabola normalized: u/umax = 1 − (2y/H)², y in [-1, 1]
Y_NORM = np.linspace(-1, 1, NY)
ANALYTICAL_NORM = 1 - Y_NORM**2

_PARAMS = [
    pytest.param("bgk", "ab", id="bgk-ab"),
    pytest.param("bgk", "aa", id="bgk-aa"),
    pytest.param("mrt", "ab", id="mrt-ab"),
    pytest.param("mrt", "aa", id="mrt-aa"),
]


def _make_poiseuille(col: str, solid_wall: float):
    """AA-only curved-wall Poiseuille: periodic x + Bouzidi walls at y."""
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    cm = COLLISION_MODEL.MRT if col == "mrt" else COLLISION_MODEL.BGK
    s = LBM2DSolver(
        NX * DX, NY * DX, 1, DX, DT,
        f"bouzidi_{col}_{solid_wall}", False, False, False, False,
        streaming_model=STREAMING_MODEL.AA, collision_model=cm,
    )
    s.boundary_condition_model = BC_MODEL.BOUZIDI
    s.eos = FLUID_STATE_EQUATION.INCOMPRESSIBLE
    s.set_viscosity(NU_PHYS)
    if cm == COLLISION_MODEL.MRT:
        s.setup_mrt_rates(s_magic=1.0)
    s.set_BC(0, BC_FLOW.periodic)
    s.set_BC(1, BC_FLOW.periodic)
    s.set_BC(2, BC_FLOW.wall)
    s.set_BC(3, BC_FLOW.wall)
    s.ext_f[None] = ti.Vector([FX, 0.0, 0.0])
    if solid_wall > 0:
        for i in range(s.nx):
            s.solid[i, 0, 0] = solid_wall
            s.solid[i, s.ny - 1, 0] = solid_wall
    s.init_simulation()
    return s


def _make_obstacle(col: str, stream: str):
    """Closed box of Bouzidi walls + circular solid obstacle + body force."""
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    cm = COLLISION_MODEL.MRT if col == "mrt" else COLLISION_MODEL.BGK
    sm = STREAMING_MODEL.AB if stream == "ab" else STREAMING_MODEL.AA
    s = LBM2DSolver(
        NX * DX, NY * DX, 1, DX, DT,
        f"bouzidi_obs_{col}_{stream}", False, False, False, False,
        streaming_model=sm, collision_model=cm,
    )
    s.boundary_condition_model = BC_MODEL.BOUZIDI
    s.eos = FLUID_STATE_EQUATION.INCOMPRESSIBLE
    s.set_viscosity(NU_PHYS)
    if cm == COLLISION_MODEL.MRT:
        s.setup_mrt_rates(s_magic=1.0)
    for f in range(4):
        s.set_BC(f, BC_FLOW.wall)
    s.ext_f[None] = ti.Vector([1e-5, 0.0, 0.0])
    cx, cy = NX // 4, NY // 2
    for i in range(NX):
        for j in range(NY):
            d = np.sqrt((i - cx) ** 2 + (j - cy) ** 2)
            if d < 5:
                s.solid[i, j, 0] = 1.0
            elif d < 7:
                frac = (d - 5.0) / 2.0
                s.solid[i, j, 0] = 1.0 - min(1.0, max(0.0, frac))
    s.init_simulation()
    return s


def _profile_r2(ux_profile: np.ndarray) -> float:
    p_norm = ux_profile / np.max(np.abs(ux_profile))
    ss_res = float(np.sum((p_norm - ANALYTICAL_NORM) ** 2))
    ss_tot = float(np.sum((ANALYTICAL_NORM - np.mean(ANALYTICAL_NORM)) ** 2))
    return 1 - ss_res / ss_tot if ss_tot > 0 else 0.0


class TestModule:
    def test_aa_bouzidi_funcs_importable(self):
        assert _bouzidi_wall_2d_AA is not None
        assert apply_BOUZIDI_flow_face_AA is not None

    def test_enum(self):
        assert BC_MODEL.BOUZIDI == 5


class TestBouzidiCurvedWallPoiseuille:
    """AA-only: periodic x + Bouzidi walls at y, flat or partial-solid wall band."""

    @pytest.mark.parametrize("col", ["bgk", "mrt"])
    @pytest.mark.parametrize("solid_wall", [0.0, 0.3])
    def test_profile_r2(self, col, solid_wall):
        s = _make_poiseuille(col, solid_wall)
        for _ in range(5000):
            s.step()
        v = s.v.to_numpy()[..., 0, :]
        assert np.all(np.isfinite(v)), "NaN in AA Bouzidi Poiseuille run"
        ux = v[:, :, 0]
        profile = ux[ux.shape[0] // 2, :]
        r2 = _profile_r2(profile)
        assert r2 > 0.98, f"{col}+AA s={solid_wall}: R²={r2:.6f}"

    @pytest.mark.parametrize("col", ["bgk", "mrt"])
    @pytest.mark.parametrize("solid_wall", [0.0, 0.3])
    def test_no_slip_walls(self, col, solid_wall):
        s = _make_poiseuille(col, solid_wall)
        for _ in range(5000):
            s.step()
        v = s.v.to_numpy()[..., 0, :]
        ux = v[:, :, 0]
        wall_u = max(float(np.abs(ux[:, 0]).max()), float(np.abs(ux[:, -1]).max()))
        assert wall_u < 1e-4, f"{col}+AA s={solid_wall}: wall_u={wall_u:.3e}"

    @pytest.mark.parametrize("col", ["bgk", "mrt"])
    def test_stable_no_nan(self, col):
        s = _make_poiseuille(col, 0.3)
        for _ in range(5000):
            s.step()
        v = s.v.to_numpy()[..., 0, :]
        rho = s.rho.to_numpy()[..., 0]
        assert np.all(np.isfinite(v)), "NaN in AA Bouzidi Poiseuille run"
        assert np.all(np.isfinite(rho)), "NaN density in AA Bouzidi Poiseuille run"
        mass = float(rho.sum())
        assert 700.0 < mass < 900.0, f"{col}+AA: mass={mass:.2f}"


class TestBouzidiObstacleStability:
    """Closed box + circular solid obstacle: stability parity AB vs AA."""

    @pytest.mark.parametrize("col,stream", _PARAMS)
    def test_no_nan_bounded(self, col, stream):
        s = _make_obstacle(col, stream)
        for _ in range(1000):
            s.step()
        v = s.v.to_numpy()[..., 0, :]
        rho = s.rho.to_numpy()[..., 0]
        solid = s.solid.to_numpy()[..., 0]
        assert np.all(np.isfinite(v)), f"{col}+{stream}: NaN in obstacle run"
        assert np.all(np.isfinite(rho)), f"{col}+{stream}: NaN density in obstacle run"
        umax = float(np.abs(v).max())
        assert umax < 0.05, f"{col}+{stream}: umax={umax:.6f}"
        solid_vel = float(np.abs(v[solid > 0.99]).max()) if (solid > 0.99).any() else 0.0
        assert solid_vel < 1e-6, f"{col}+{stream}: solid vel={solid_vel:.3e}"


class TestBouzidiAANoFallback:
    """AA+BOUZIDI must use the real AA Bouzidi BC, not fall back to NEE_AA."""

    def test_no_fallback_warning(self):
        s = _make_poiseuille("bgk", 0.0)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for _ in range(10):
                s.step()
        fallback = [w for w in caught if "not yet AA-compatible" in str(w.message)]
        assert not fallback, "AA+BOUZIDI still falls back to NEE_AA"

    def test_aa_vs_ab_no_nan_parity(self):
        """Both AB and AA BOUZIDI stay finite on the obstacle case."""
        for col, stream in [("bgk", "ab"), ("bgk", "aa"), ("mrt", "ab"), ("mrt", "aa")]:
            s = _make_obstacle(col, stream)
            for _ in range(300):
                s.step()
            v = s.v.to_numpy()[..., 0, :]
            assert np.all(np.isfinite(v)), f"{col}+{stream}: NaN"
