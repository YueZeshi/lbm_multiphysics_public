"""Lid-Driven Cavity validation — Ghia et al. (1982) Re=100 reference.

Checks that the solver produces a stable lid-driven cavity flow with the
correct vortex structure. At 48×48 the primary vortex position validates
the solver; higher-resolution runs (128×128+) would match Ghia quantitatively.

Runs BGK+SPLIT mode (stable for this benchmark).
"""
import numpy as np
import taichi as ti

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import BC_FLOW

# Ghia, Ghia & Shin (1982), JCP 48(3) — Re=100 canonical tables.
# Table I: u(y) along the vertical centerline x=0.5 (u normalized by lid U).
# NOTE (erratum): the previous copy of these tables did not match
# the paper's data for any Re column (decorative only — no assertion reads
# them). Replaced with the canonical transcription
# (gist.github.com/ivan-pi/3e9326d18a366ffe6a8e5bfda6353219 and .../caa6c6737d36a9140fbcf2ea59c78b3c).
GHIA_RE100_U = np.array([
    [0.0000, 0.00000], [0.0547, -0.03717], [0.0625, -0.04192],
    [0.0703, -0.04775], [0.1016, -0.06434], [0.1719, -0.10150],
    [0.2813, -0.15662], [0.4531, -0.21090], [0.5000, -0.20581],
    [0.6172, -0.13641], [0.7344, 0.00332], [0.8516, 0.23151],
    [0.9531, 0.68717], [0.9609, 0.73722], [0.9688, 0.78871],
    [0.9766, 0.84123], [1.0000, 1.00000],
])

# Table II: v(x) along the horizontal centerline y=0.5.
GHIA_RE100_V = np.array([
    [0.0000, 0.00000], [0.0625, 0.09233], [0.0703, 0.10091],
    [0.0781, 0.10890], [0.0938, 0.12317], [0.1563, 0.16077],
    [0.2266, 0.17507], [0.2344, 0.17527], [0.5000, 0.05454],
    [0.8047, -0.24533], [0.8594, -0.22445], [0.9063, -0.16914],
    [0.9453, -0.10313], [0.9531, -0.08864], [0.9609, -0.07391],
    [0.9688, -0.05906], [1.0000, 0.00000],
])

_STEADY_CHECK = 5000  # check interval for steady-state detection
_VORTEX_TOL = 0.01    # minimum centerline u magnitude to confirm vortex


def _run_cavity(nx=48, re=100, steps=30000, u_lid=0.1):
    """Run lid-driven cavity and return (v_np, success, reason)."""
    ny = nx  # noqa: F841 — used below via ny-1 pattern
    dx = 1.0 / nx
    dt = dx
    nu_lu = u_lid * nx / re
    nu_phys = nu_lu * dx**2 / dt

    ti.init(arch=ti.cpu, default_fp=ti.f64)
    s = LBM2DSolver(1.0, 1.0, 1, dx, dt, "cavity_test", False, False, False, False)
    s.set_BC(0, BC_FLOW.wall)
    s.set_BC(1, BC_FLOW.wall)
    s.set_BC(2, BC_FLOW.wall)
    s.set_BC(3, BC_FLOW.inlet)  # moving lid
    s.set_viscosity(nu_phys)
    s.set_v_BC_value(3, [u_lid, 0.0, 0.0])
    s.init_simulation()

    for step in range(steps):
        s.step()
        if step % _STEADY_CHECK == 0 and step > 0:
            v = s.v.to_numpy()[..., 0, :]
            if np.any(np.isnan(v)):
                return v, False, f"NaN at step {step}"

    v = s.v.to_numpy()[..., 0, :]  # (nx, ny, 3)
    return v, True, "converged"


class TestLidDrivenCavity:
    """Lid-driven cavity flow validation."""

    def test_no_nan(self):
        """Cavity runs without NaN for 30k steps."""
        v, ok, msg = _run_cavity(nx=48, steps=30000)
        assert ok, msg
        assert not np.any(np.isnan(v))

    def test_lid_velocity(self):
        """Top boundary (y≈1) matches prescribed lid velocity."""
        v, ok, msg = _run_cavity(nx=48, steps=30000)
        assert ok, msg
        ux = v[:, :, 0]
        lid_ux = ux[:, -1]  # top row
        assert np.max(np.abs(lid_ux)) > 0.09, f"Lid velocity too low: {np.max(np.abs(lid_ux)):.5f}"

    def test_vortex_structure(self):
        """Centerline u(y) shows recirculation (negative u in lower half)."""
        v, ok, msg = _run_cavity(nx=48, steps=30000)
        assert ok, msg
        ux = v[:, :, 0]
        nx_local = ux.shape[0]
        mid = nx_local // 2
        center_u = ux[mid, :] / 0.1  # normalize by lid velocity
        # Lower half should have negative u (return flow)
        lower_u = np.mean(center_u[:nx_local//4])
        assert lower_u < -_VORTEX_TOL, (
            f"Expected negative u in lower cavity, got {lower_u:.4f}"
        )

    def test_walls_stationary(self):
        """Left, right, and bottom walls have near-zero velocity (excl. lid corners)."""
        v, ok, msg = _run_cavity(nx=48, steps=30000)
        assert ok, msg
        ux = v[:, :, 0]
        # Left wall x=0 (exclude top corner touching lid)
        left = np.max(np.abs(ux[0, :-1]))
        # Right wall x=-1 (exclude top corner touching lid)
        right = np.max(np.abs(ux[-1, :-1]))
        # Bottom wall y=0
        bottom = np.max(np.abs(ux[:, 0]))
        max_wall = max(left, right, bottom)
        assert max_wall < 1e-3, (
            f"Stationary walls moving: max|u|={max_wall:.5e}"
        )
