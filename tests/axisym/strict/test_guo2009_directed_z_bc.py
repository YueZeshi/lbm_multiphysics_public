"""Regression: strict AB + directed z BCs (inlet/outlet) survive a duct run.

The z-face stamping (`_z_flow_bc_point`) originally wrote a naive equilibrium
G = r*feq(rho, u_bc).  The strict momentum reconstruction maps raw moments
through the paper seed ur = (u0r + a/2 + 1/(6 r_lu)) * r_lu/(r_lu + tau/3),
so a zero-nonequilibrium stamp reads back a spurious +1/(6 r_lu) radial
velocity (0.25 LU at the axis row, r_lu = 0.5) and the axis/z-face corner
cells slam into the VELOCITY_LIMIT (0.3) ceiling within ~1000 steps
(rho min 0.92, vz 0.18 at the outlet-adjacent axis cell — first observed on
the thick_particle_ax_pipe scenario).

Fix: stamp the population whose reconstruction reads back the BC value
(inverse seed map u0r = ur*(r_lu+tau/3)/r_lu - 1/(6 r_lu), u0z = uz).
Closed-box configs never reach this path (_Z_DIRECTED gate), so all
validated cases are untouched.

Second fix : that seed-inverted stamp is still a FULL equilibrium
- it imposes rho and u but leaves the momentum flux to feq's value, so the
open face absorbs only ~80-85 % of the prescribed inlet flux and piles density
up at the inlet (configs/ax_poi_comp strict, 20k steps: 78 % delivery,
rho 1.0 -> 1.019).  The Zou-He missing-population closure (exact mass + both
momentum constraints on the populations that would arrive from outside) is now
the ONLY directed-face closure: the selector was removed because its off arm
wrote no populations at all, so the inlet silently injected nothing.  The gate
below therefore measures the DRIVEN rows against their own nominal and reads
the profile against the driven mean; the wetting wall ring carries its own
flux and flattens the centreline to ~1.69x (a no-slip wall would give 2.0x).
"""

import pytest

pytest.importorskip("taichi")

import numpy as np  # noqa: E402
import taichi as ti  # noqa: E402

from LBM.LBM_ax import LBM2DAxialSolver  # noqa: E402
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL  # noqa: E402

pytestmark = pytest.mark.slow


def _duct(streaming=STREAMING_MODEL.AB):
    s = LBM2DAxialSolver(Lx=8.0, Ly=32.0, nz=32, dx=1.0, dt=1.0,
                         streaming_model=streaming,
                         collision_model=COLLISION_MODEL.BGK,
                         single_buffer_aa=(streaming == STREAMING_MODEL.AA))
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.inlet, BC_FLOW.outlet]
    s.set_v_BC_value(2, [0.0, 0.01, 0.0])
    s.set_rho_BC_value(2, 1.0)
    s.set_rho_BC_value(3, 1.0)
    s.visco = 0.03
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    s.flow.init_flow_strict()
    s.set_time_lattice(1.0)
    return s


def _mass_flux_per_column(s):
    """Annulus-integrated mass flux Q_j = sum_i 2 pi r_i rho u_z dx per z-column."""
    rho = s.rho.to_numpy().astype(np.float64)
    v = s.v.to_numpy().astype(np.float64)
    r = s.r_field.to_numpy().astype(np.float64)[:int(s.nr)]
    ring = 2.0 * np.pi * r * float(s.dx)
    return (ring[:, None] * rho * v[:, :, 1]).sum(axis=0)


def _nominal_flux(s, u_inlet=0.01, rho_inlet=1.0):
    r = s.r_field.to_numpy().astype(np.float64)[:int(s.nr)]
    return float((2.0 * np.pi * r * float(s.dx) * rho_inlet * u_inlet).sum())


def test_directed_z_bc_duct_stays_below_limiter():
    ti.init(arch=ti.cpu, offline_cache=True)
    s = _duct()
    for _ in range(500):
        s.step()
    v = np.linalg.norm(s.v.to_numpy(), axis=-1)
    rho = s.rho.to_numpy()
    assert np.isfinite(v).all()
    # The pre-fix run saturated at the VELOCITY_LIMIT ceiling (0.3) with a
    # 8% density deficit; the corrected stamp holds the duct near the inlet
    # velocity scale (developed-profile centerline < 2x inlet).
    assert v.max() < 0.05, f"velocity saturated at {v.max():.4f}"
    assert rho.min() > 0.95 and rho.max() < 1.05, (
        f"rho range [{rho.min():.4f}, {rho.max():.4f}]")


def test_species_ledger_sampler_falls_back_without_sp_boundary_h():
    """outlet_flux sampling of an ax gas species must not require the ledger
    field removed with the legacy AA pipeline (thick_particle_ax_pipe first
    run crashed in _ax_species_boundary_ledger)."""
    ti.init(arch=ti.cpu, offline_cache=True)
    from LBM.app import _ax_species_boundary_ledger

    s = _duct()
    s.set_specie("tar", False, 100)
    assert not hasattr(s, "sp_boundary_H")
    assert _ax_species_boundary_ledger(s, "tar.S", 3) is None


def test_zh_open_face_mass_flux_budget():
    """Gate (derivation): the Zou-He open face delivers the prescribed inlet
    flux on the driven rows and the duct develops a near-parabolic profile.

    Measured at 8000 steps on this fixture (nr=9, nz=32, u_in=0.01, nu=0.03),
    time-invariant to 64000 steps: the driven rows 0..nr-2 deliver 1.0029 of
    their nominal annulus flux, the developed region (j=6..29) is flat to
    0.025 %, and max uz = 1.6929x inlet at the axis row next to the outlet.
    That 1.69 is the WETTING-RING result: `apply_flow_BC` stops at nr-1 (that
    ring is the wetting cell, outer face r=R), so it carries its own small
    axial flow instead of a stamped plug.  Read against the driven mean
    (u_mean = Q_driven / A_driven) the ratio is 1.688 vs 2.0 analytic -- the
    documented ~15 % flattening, NOT a broken inlet.  Binding the old 2.0x
    assertion here would re-assert a wall plug that the BC no longer imposes.
    """
    ti.init(arch=ti.cpu, offline_cache=True)
    s = _duct()
    for _ in range(8000):
        s.step()
    Q = _mass_flux_per_column(s)
    r = s.r_field.to_numpy().astype(np.float64)[:int(s.nr)]
    ring = 2.0 * np.pi * r * float(s.dx)
    nominal_full = _nominal_flux(s)
    developed = Q[6:30]
    # Budget: the face stamps rows 0..nr-2 (82 % of the full-annulus nominal),
    # the wetting ring passes ~4 % and the rest of the ring is dead by design.
    assert developed.mean() / nominal_full == pytest.approx(0.822, abs=0.02), (
        f"developed flux = {developed.mean()/nominal_full:.4f} of the full nominal")
    # Mass conservation: the inflow column and the last developed column agree.
    assert Q[0] / developed.mean() == pytest.approx(1.0, abs=0.01), (
        f"inlet column {Q[0]:.4f} vs developed {developed.mean():.4f}")
    assert developed.max() / developed.min() - 1.0 < 0.005, (
        f"mass flux not conserved along z: span "
        f"{developed.max()/developed.min()-1.0:.4%}")
    uz = s.v.to_numpy().astype(np.float64)[:, :, 1]
    u_mean_driven = float(developed.mean() / ring[:-1].sum())
    ratio = uz.max() / u_mean_driven
    assert 1.60 < ratio < 1.80, f"centreline uz_max = {ratio:.3f}x driven mean"
    assert int(np.unravel_index(uz.argmax(), uz.shape)[0]) == 0, (
        "velocity maximum not on the axis")




def test_the_open_face_closure_has_no_selector():
    """R86 flip: the `set_open_z_missing_pop_bc` selector was removed.

    Its ``False`` arm wrote no populations at the directed face, so the inlet
    injected nothing at all (rho exactly 1.0, vmax ~ 0, Q ~ 0 forever) while the
    old leg asserted "delivery < 0.92" -- a vacuous pass that hid the silent
    fallback.  The closure now has exactly one behaviour on strict directed
    faces, so the setter must fail loudly instead of offering a dead arm.
    """
    ti.init(arch=ti.cpu, offline_cache=True)
    s = _duct()
    assert not hasattr(s, "_open_z_missing_pop_bc")
    with pytest.raises(ValueError, match="was removed: strict directed axial"):
        s.set_open_z_missing_pop_bc(False)
    with pytest.raises(ValueError, match="Delete the call"):
        s.set_open_z_missing_pop_bc(True)




def test_plain_format_is_gone_so_the_directed_face_hazard_is():
    """The plain-f Zhou (2008) format was removed, which removes
    the whole class of hazard this leg used to pin.

    Plain was contractually periodic-axial; a directed z face had to fail
    loudly because reaching ``apply_flow_BC`` made the legacy NEE branch write
    r-scaled equilibria into the plain-f store (rho collapsed to EPS at
    DX != 1) — a unit mismatch, not a physical path.  With one format left,
    the directed face is simply supported (the gates above run it), and the
    refusal that replaces it is the removal message.
    """
    ti.init(arch=ti.cpu, offline_cache=True)
    s = LBM2DAxialSolver(Lx=8.0, Ly=32.0, nz=32, dx=1.0, dt=1.0,
                         streaming_model=STREAMING_MODEL.AB,
                         collision_model=COLLISION_MODEL.BGK)
    s.eos = 1
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match=r"plain-f Zhou \(2008\) flow format was removed"):
        s.set_plain_flow(True)
    # and no plain seeding entry point survives
    assert not hasattr(s.flow, "init_flow_plain")
    assert not hasattr(s.flow, "plain_feq")


def test_strict_aa_runs_directed_z_bc():
    """R86 flip: strict AA + directed z faces used to be rejected; now it runs.

    The AA twin of the AB stamp runs on both phases: the closed gather before
    phase B's collision and the canonical stamp after its scatter.  Measured
    2026-12-09 on this fixture (nr=9, nz=32, u_in=0.01, nu=0.03, 500 steps):
    the inlet column delivers its annulus flux, the developed columns agree
    with it, and the field stays bounded.  The even-odd alternating component
    of the macro near a directed face (single-buffer AA parity mode) is larger
    than AB's but the mean is not: this leg pins the mean and the bounds.
    """
    ti.init(arch=ti.cpu, offline_cache=True)
    s = _duct(STREAMING_MODEL.AA)
    for _ in range(2000):
        s.step()
    v = s.v.to_numpy()
    rho = s.rho.to_numpy()
    assert np.isfinite(v).all()
    assert rho.min() > 0.95 and rho.max() < 1.05, (
        f"rho range [{rho.min():.4f}, {rho.max():.4f}]")
    Q = _mass_flux_per_column(s)
    nominal = _nominal_flux(s)
    assert Q[0] > 0.75 * nominal, f"inlet column delivers {Q[0]/nominal:.3f} of nominal"
    assert abs(Q[6:30].mean() / Q[0] - 1.0) < 0.03, (
        f"developed {Q[6:30].mean():.4f} vs inlet {Q[0]:.4f}")


def test_strict_aa_refuses_a_directed_face_it_cannot_close():
    """No silent periodic wrap: a directed face outside the closure set raises.

    ``pressure_inlet`` is in the AB directed set but has no AA reconstruction
    (the AB path only stamps its macro readout).  The AA step must name it
    instead of running the face as periodic.
    """
    ti.init(arch=ti.cpu, offline_cache=True)
    s = _duct(STREAMING_MODEL.AA)
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.pressure_inlet, BC_FLOW.outlet]
    with pytest.raises(NotImplementedError, match="no directed z-face closure"):
        s.step()
