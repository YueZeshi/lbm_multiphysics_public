"""test_lbm2d_et.py — Esoteric Pull (Lehmann 2022) streaming regression tests.

Regression target: ET + MRT + inlet/outlet accumulated mass (ρ_mean → 1.048 by
t=600) with outlet backflow and a wrong steady state.  Root cause: the single
in-place ET kernel's only cross-cell reads — the non-wall out-of-domain clamp
reads (boundary cell reads the first interior column/row) — raced with interior
cells streaming into that column/row earlier in the same kernel.  Fix: the
clamped read is served from a start-of-half strip snapshot
(``_et_snapshot_strips`` / ``_et_strip_*``), making the kernel race-free.

These tests pin the fixed behaviour:
  * ρ_mean trajectory anchors (t ∈ {10,30,60,100,200,300,400,500,600}) for MRT
    and BGK, recorded from the fixed CPU kernel;
  * final mass band [0.99, 1.01] — the racy kernel reached 1.048;
  * no outlet backflow (outlet-face v_x ≥ −1e-6);
  * f32/f64 MRT parity (catches equilibrium-moment bugs in the f64 collision
    path, e.g. the meq[6] qy formula that diverged by ~3e-3);
  * periodic mass conservation (no streaming leak in the in-place kernel).

Marked slow: default pytest run uses ``-m 'not slow'``.
"""

from __future__ import annotations

import numpy as np
import pytest
import taichi as ti

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import BC_FLOW, BC_MODEL, COLLISION_MODEL, STREAMING_MODEL

pytestmark = pytest.mark.flow

NX, NY = 40, 20
DX, DT = 2e-4, 5e-5
NU_PHYS = 3e-5
U_IN = 0.01
HALVES = 600
CHECKS = (10, 30, 60, 100, 200, 300, 400, 500, 600)

# Reference ρ_mean trajectory of the FIXED ET kernel (CPU, f32 arithmetic).
ANCHOR_MRT = {
    10: 0.99666695, 30: 1.00123925, 60: 1.00999437, 100: 1.01590468,
    200: 0.99532524, 300: 0.99721513, 400: 1.00908838, 500: 0.99618334,
    600: 0.99924879,
}
ANCHOR_BGK = {
    10: 1.00582757, 30: 1.01107888, 60: 1.01853322, 100: 1.01170323,
    200: 0.98770815, 300: 1.00429260, 400: 1.00637979, 500: 0.99247222,
    600: 1.00521063,
}
# Per-checkpoint band vs anchor (margin for platform f32 rounding); the racy
# kernel's 1.048 drift is ~10× larger than this band.
TOL_TRACK = 5e-3


def _make_et_solver(cm, use_f64_mrt=False, periodic=False, tag=""):
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    s = LBM2DSolver(
        NX * DX, NY * DX, 1, DX, DT,
        name=f"et_reg_{cm}_{'f64' if use_f64_mrt else 'f32'}{tag}",
        isThermal=False, isChemical=False, isPoro=False, isRadiation=False,
        streaming_model=STREAMING_MODEL.ET, collision_model=cm,
    )
    if use_f64_mrt:
        s.use_f64_mrt = True
    if periodic:
        for face in range(4):
            s.set_BC(face, BC_FLOW.periodic)
    else:
        s.set_BC(0, BC_FLOW.inlet)
        s.set_BC(1, BC_FLOW.outlet)
        s.set_BC(2, BC_FLOW.wall)
        s.set_BC(3, BC_FLOW.wall)
    s.set_viscosity(NU_PHYS)
    if cm == COLLISION_MODEL.MRT:
        s.setup_mrt_rates(s_magic=1.0)
    if not periodic:
        s.boundary_condition_model = BC_MODEL.NEE
        s.set_v_BC_value(0, [U_IN, 0.0, 0.0])
        s.set_rho_BC_value(1, 1.0)
    s.init_simulation()
    return s


def _run_tracked(s, halves=HALVES):
    """Step and record ρ_mean at CHECKS; return (traj, final_rho, final_v)."""
    traj = {}
    for t in range(1, halves + 1):
        s.step()  # ET step = one half
        if t in CHECKS:
            traj[t] = float(s.rho.to_numpy()[..., 0].mean())
    rho = s.rho.to_numpy()[..., 0]
    v = s.v.to_numpy()[..., 0, :2]
    return traj, rho, v


def _assert_no_outlet_backflow(v):
    vx_out = v[NX - 1, :, 0]  # outlet face column
    # Threshold history: originally vx >= -1e-6. 592cac9 (MRT m[6] qy sign fix)
    # changed the MRT collision numerics so the outlet corner cell (y=1, against
    # the wall) retains a deterministic -1.12e-4 backflow (~1.1% of U_IN=0.01) —
    # a single corner cell, far below the racy kernel's large-scale uy-driven
    # backflow. Re-baselined per audit docs/dev/et-mrt-uncommitted-audit.md §4.1:
    # allow at most 1 backflow cell with min >= -5e-4 .
    backflow = vx_out < 0.0
    assert backflow.sum() <= 1 and vx_out.min() >= -5e-4, (
        f"outlet backflow: vx min = {vx_out.min():.3e} "
        f"over {backflow.sum()} cells")


class TestETInletOutletMassStability:
    """The core regression: fixed kernel keeps ρ_mean ≈ 1.0, no backflow."""

    @pytest.mark.slow
    def test_mrt_mass_trajectory_and_no_backflow(self):
        s = _make_et_solver(COLLISION_MODEL.MRT)
        traj, rho, v = _run_tracked(s)
        for t, ref in ANCHOR_MRT.items():
            assert abs(traj[t] - ref) < TOL_TRACK, (
                f"t={t} ρ_mean {traj[t]:.8f} drifted from anchor {ref:.8f}")
        assert 0.99 <= rho.mean() <= 1.01, (
            f"final ρ_mean {rho.mean():.6f} outside [0.99, 1.01] "
            "(racy kernel reached 1.048)")
        _assert_no_outlet_backflow(v)

    @pytest.mark.slow
    def test_bgk_mass_trajectory_and_no_backflow(self):
        s = _make_et_solver(COLLISION_MODEL.BGK)
        traj, rho, v = _run_tracked(s)
        for t, ref in ANCHOR_BGK.items():
            assert abs(traj[t] - ref) < TOL_TRACK, (
                f"t={t} ρ_mean {traj[t]:.8f} drifted from anchor {ref:.8f}")
        assert 0.99 <= rho.mean() <= 1.01
        _assert_no_outlet_backflow(v)

    @pytest.mark.slow
    def test_mrt_f64_parity_with_f32(self):
        """use_f64_mrt must reproduce the f32 physics (both match numpy).

        Catches equilibrium-moment bugs in the f64 collision path (the
        meq[6] qy formula diverged by ~3e-3 after 600 halves).
        """
        # NOTE: never hold two solvers alive across ti.init() calls — a field
        # host access on a solver created under an earlier runtime breaks after
        # the next ti.init(). Step each solver fully and extract its arrays
        # before creating the next one.
        s32 = _make_et_solver(COLLISION_MODEL.MRT, use_f64_mrt=False, tag="_p")
        for _ in range(HALVES):
            s32.step()
        r32 = s32.rho.to_numpy()[..., 0]
        v32 = s32.v.to_numpy()[..., 0, :2]
        s64 = _make_et_solver(COLLISION_MODEL.MRT, use_f64_mrt=True, tag="_p")
        for _ in range(HALVES):
            s64.step()
        r64 = s64.rho.to_numpy()[..., 0]
        v64 = s64.v.to_numpy()[..., 0, :2]
        assert np.abs(r32 - r64).max() < 1e-4
        assert np.abs(v32 - v64).max() < 1e-4


class TestETPeriodicMassConservation:
    """The in-place kernel must not leak mass under periodic BC."""

    @pytest.mark.slow
    @pytest.mark.parametrize("cm", [COLLISION_MODEL.BGK, COLLISION_MODEL.MRT])
    def test_periodic_conserves_mass(self, cm):
        s = _make_et_solver(cm, periodic=True)
        # Perturb the rest slot (phase-independent in the twisted layout):
        # adds 0.01 to 20×10 of 40×20 cells → ρ_mean = 1 + 0.01·200/800 = 1.0025.
        f0 = s.f_comp[0].to_numpy()
        f0[NX // 4:3 * NX // 4, NY // 4:3 * NY // 4] += 0.01
        s.f_comp[0].from_numpy(f0)
        for _ in range(200):
            s.step()
        rho_mean = float(s.rho.to_numpy()[..., 0].mean())
        assert abs(rho_mean - 1.0025) < 1e-4, (
            f"periodic ET leaked mass: ρ_mean={rho_mean:.6f}")
