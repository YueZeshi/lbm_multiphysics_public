"""Regression for the ax cylindrical scalar closure operator .

These tests pin the fixture-backed facts established while fixing the ax scalar
transport, using the probes as the single source of truth for the fixtures
(``scripts/probe/probe_ax_scalar_*``).  Every criterion is dimensionless and contains
no fitted constant:

* a UNIFORM scalar field must be a fixed point of the closure to machine
  precision;
* the AXIAL transport must reproduce the configured diffusivity (z-sinusoidal
  eigenmode decay vs the discrete Laplacian eigenvalue);
* the RADIAL booked face exchange must reproduce the physical volume-weighted FV
  flux.  Note the measurement floor: the per-face fluxes of a near-eigenstate are
  small differences of populations ~1e5 times larger, so the audit is run at
  d_lu = 5e-3 (4x the production value) where the fluxes are well above the f32
  cancellation floor.  At production d_lu the per-cell ratios scatter by +-30 %
  purely from cancellation (documented in
  ).

"""

import numpy as np
import pytest
import taichi as ti

from tests.harness import add_path

add_path("src")
add_path("scripts", "probe")

pytestmark = pytest.mark.slow

CLOSURE_MODES = (20,)


@pytest.fixture(scope="module", autouse=True)
def _ti_init():
    ti.init(arch=ti.cpu)


def test_uniform_field_is_a_fixed_point():
    """A uniform field must not drift: the closure is consistent linkwise."""
    import probe_ax_scalar_face_flux as ff

    for mode in CLOSURE_MODES:
        d_lu = 1.36e-3
        dx, dt = 5e-4, 1e-3
        s = ff.build(dx, dt, d_lu * dx**2 / dt, mode, profile="uniform")
        h0 = ff.h_field(s, ff.NZ // 2)
        for _ in range(200):
            s.step()
        h1 = ff.h_field(s, ff.NZ // 2)
        r = np.array([s.r_field[i] for i in range(s.nr)])
        drift = float(np.abs((h1 - h0) / r).max())
        assert drift < 1e-6 * ff.AMP, f"mode {mode}: uniform field drifted {drift:.3e}"


def test_axial_diffusivity_matches_config():
    """D_eff along z must equal the configured diffusivity (few %)."""
    import probe_ax_scalar_mode_decay as md

    d_lu = 1.36e-3
    dx, dt = 5e-4, 1e-3
    D_phys = d_lu * dx**2 / dt
    for mode in CLOSURE_MODES:
        d_eff, r2, _ts, _amps = md.run(dx, dt, D_phys, mode, 4000, 50)
        ratio = d_eff / D_phys
        assert r2 > 0.999, f"mode {mode}: non-exponential decay (R2={r2:.6f})"
        assert abs(ratio - 1.0) < 0.025, (
            f"mode {mode}: axial D_eff/D_config = {ratio:.4f} (expected 1 +- 2.5 %)"
        )




def test_axis_link_reflects_radial_population_instead_of_rest_folding():
    """Axis boundary must preserve directional second moment via q1/q3 swap."""
    import probe_ax_scalar_booking_budget as bb

    s = bb.build(5e-4, 1e-3, 5e-3 * (5e-4**2) / 1e-3, 20)
    j = bb.NZ // 2
    s.step()
    q1_before = float(s.TS_g_comp[1].to_numpy()[0, j])
    q3_before = float(s.TS_g_comp[3].to_numpy()[0, j])
    s.step()
    q1_after = float(s.TS_g_comp[1].to_numpy()[0, j])
    q3_after = float(s.TS_g_comp[3].to_numpy()[0, j])
    assert np.isfinite([q1_before, q3_before, q1_after, q3_after]).all()
    assert abs(q1_after - q3_after) < 0.25 * max(abs(q1_before), abs(q3_before), 1e-12)


def test_booked_radial_face_flux_matches_physical_FV_flux():
    """Booked radial face flux == physical FV flux, incl. the axis link."""
    import probe_ax_scalar_booking_budget as bb

    dx, dt, d_lu = 5e-4, 1e-3, 5e-3      # 4x production: above the f32 floor
    D_phys = d_lu * dx**2 / dt
    j = bb.NZ // 2
    ratios = []
    for mode in CLOSURE_MODES:
        s = bb.build(dx, dt, D_phys, mode)
        for _ in range(500):
            s.step()
        S_field = s.TS_S.to_numpy()[:, j]
        H0 = bb.snapshot(s, j)[1]
        for _ in range(50):
            s.step()
        H1 = bb.snapshot(s, j)[1]
        dH = (H1 - H0) / 50
        E = np.concatenate(([0.0], np.cumsum(-dH[:-1])))
        k = np.arange(bb.NR)
        dphi = np.concatenate(([0.0], S_field[1:] - S_field[:-1]))
        F = -d_lu * (k * dx) * dphi
        pool = float(np.abs(bb.snapshot(s, j)[0]).max())
        for kk in range(1, bb.NR - 1):
            if abs(F[kk]) > 1e-6 * pool:
                ratios.append(E[kk] / F[kk])
        # axis link specifically (the (0,1) face, booked by cell 1)
        r_axis = float(s.r_field[0])
        phi0 = bb.snapshot(s, j)[0][0].sum() / r_axis
        F_axis = -d_lu * dx * (S_field[1] - S_field[0])
        assert abs(F_axis) > 0, "axis target vanished - fixture broken"
        pre0 = bb.snapshot(s, j)[0][0]
        omega = 1.0 / (3.0 * d_lu + 0.5)
        w1 = 1.0 / 6.0
        replica = pre0[1] - omega * (pre0[1] - w1 * r_axis * phi0)
        s.step()
        arr1 = float(s.TS_g_comp[1].to_numpy()[1, j])
        arr0 = float(s.TS_g_comp[3].to_numpy()[0, j])
        assert abs(arr1 / replica - 1.0) < 0.02, (
            f"mode {mode}: delivered q1 / replica = {arr1 / replica:.4f}"
        )
        axis_ratio = (arr1 - arr0) / F_axis
        assert abs(axis_ratio - 1.0) < 0.10, (
            f"mode {mode}: axis link achieved/target = {axis_ratio:.4f}"
        )
    r = np.asarray(ratios)
    assert abs(r.mean() - 1.0) < 0.05, (
        f"radial booked/target mean = {r.mean():.4f} over {len(r)} faces "
        f"(median {np.median(r):.4f})"
    )
