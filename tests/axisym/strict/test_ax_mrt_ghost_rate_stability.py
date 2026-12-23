"""The ax MRT ghost-rate lane must be a RUNNABLE lane, not just a correct force.

WHAT THIS PINS
    Two things were true at once on and they are easy to confuse, so
    both are pinned here:

    1. FORCE (already pinned in
       ``tests/axisym/strict/test_ax_mrt_force_injection.py``): the source has to
       be applied in MOMENT space with the relaxation's own matrix,
       ``m+ = m - S (m - meq) + (I - S/2) Phi``.  In velocity space with a BGK
       weight the per-step momentum increment measures 0.52 of the force.

    2. STABILITY (this file): the CE requirement is only that ONE matrix appear
       in both places -- it does not fix that matrix's entries.  Cartesian MRT
       may set the conserved rows to rate 0 because ``m_q == meq_q`` there and
       their relaxation term vanishes.  In this axisymmetric VOLUMETRIC solver it
       does not vanish: ``_macro_local`` rebuilds the radial velocity as

           ur = (u0r + a_r/2 + s) f,   s = cs^2/(2 r_lu),  f = r_lu/(r_lu + nu)

       so ``m3 - meq3 = -Phi3/2`` is a structural geometric offset (measured
       -1/6 on every row at rest), the relaxation term is what damps it, and the
       geometric source feeds it back with gain ``2 cs^2 sf f / r_lu^2``.  At the
       half-cell axis row (r_lu = 0.5) rate 0 leaves

           gain = 1 - 8 (nu + 1/6)

       which exceeds 1 in magnitude for every nu > 1/6.  MEASURED at nu = 0.25:
       the quiescent fixture grows +0.134/step and is NaN by step ~100 with
       rate-0 momentum rows, clean with them at omega.  At nu = 0.1 the same
       rate-0 set is stable (predicted gain -0.78), which is why the defect only
       shows up on the viscous side.

    So: the momentum rows keep ``s = omega``; the ghost block (e, eps, q_r, q_z)
    keeps the published 1.1 / 1.0 / 1.2 / 1.2.  That is still a genuinely
    non-uniform MRT, and it is a lane you can run.

    ONE MORE THING THE SAME MODEL PREDICTS, AND WHICH THIS FILE DOES NOT TEST
    (it is a property of BGK itself, not of the rate set): the same Jacobian with
    ``s3 = omega`` crosses -1 at nu = 0.384, so this fixture has an UPPER viscosity
    bound as well as the familiar lower one (omega <= 1.75, i.e. nu >= 0.024).
    MEASURED (quiescent, 800 steps, ``_tmp/ax_viscosity_upper_bound.py``):

        nu      0.25   0.30   0.35   0.38   0.40   0.45
        nr=8    ok     ok     ok     ok     ok     blowup @200
        nr=24   ok     ok     ok     ok     ok     blowup @200

    so the real threshold sits between 0.40 and 0.45 -- the single-node model is
    conservative by ~10 % because it ignores the neighbour coupling that damps the
    mode -- and it is the SAME at nr = 8 and nr = 24, which is the point: both
    bounds live on the half-cell axis row (r_lu = 0.5 whatever the mesh) and are
    therefore mesh-independent.  Under a driven pipe the same nu = 0.40 already
    diverges, so treat 0.384 as the safe side of the estimate.

    ASCII-only prints.
"""
import numpy as np
import pytest
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

NU = 0.75 / 3.0                       # omega = 0.8, the nu the blow-up was recorded at
OMEGA = 1.0 / (3.0 * NU + 0.5)
AZ = 2.0e-6                           # axial body acceleration (LU)
NR_EFF = 8.0                          # nr = int(Lx/dx) + 1 with Lx = 7, dx = 1
U_MAX_ANALYTIC = AZ * NR_EFF ** 2 / (4.0 * NU)

# The measured-unstable set: conserved rows at 0, published ghosts, shear = omega.
RATE0 = (0.0, 1.1, 1.0, 0.0, 1.2, 0.0, 1.2, OMEGA, OMEGA)


def _build(mode="plain"):
    """mode: 'plain' | 'wang' | 'rate0'."""
    s = LBM2DAxialSolver(Lx=7.0, Ly=8.0, nz=8, dx=1.0, dt=1.0,
                         streaming_model=STREAMING_MODEL.AB,
                         collision_model=COLLISION_MODEL.MRT)
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.visco = NU
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.flow.init_flow_strict()
    s.set_time_lattice(1.0)
    if mode == "wang":
        s.set_mrt_rates_wang()
    elif mode == "rate0":
        s.step()                      # let _sync_mrt_shear_rates run (cached on visco)
        for q, v in enumerate(RATE0):
            s.s_mrt[q] = v
    return s


def _build_bgk():
    """BGK reference on the same fixture (the degenerate rate set IS BGK)."""
    s = LBM2DAxialSolver(Lx=7.0, Ly=8.0, nz=8, dx=1.0, dt=1.0,
                         streaming_model=STREAMING_MODEL.AB,
                         collision_model=COLLISION_MODEL.BGK)
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.visco = NU
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.flow.init_flow_strict()
    s.set_time_lattice(1.0)
    return s


def _blown(s):
    """True once the state is no longer a number OR has left the rest state.

    ``rho`` alone is not enough: the diverging rate-0 lane saturates
    ``max|rho-1|`` at 1.0 (finite!) while ``v_raw`` is already NaN, so a
    finiteness-only check reports 'survived'.
    """
    rho = s.rho.to_numpy()
    v = s.v_raw.to_numpy()
    if not np.isfinite(rho).all() or not np.isfinite(v).all():
        return True
    return float(np.max(np.abs(rho - 1.0))) > 1.0e-2


def _run(s, steps, az=0.0, check_every=100):
    """Step until the lane blows up; return the step number, or None if it does not."""
    s.ext_f[None] = ti.Vector([0.0, az, 0.0])
    for n in range(steps):
        s.step()
        if (n + 1) % check_every == 0 and _blown(s):
            return n + 1
    return steps if _blown(s) else None


def test_the_shipped_ghost_set_keeps_the_momentum_rows_at_omega():
    """API gate: ``set_mrt_rates_wang`` must not hand out rate-0 momentum rows.

    Rate 0 is a trap here: it is CORRECT on the force (the injection gate passes
    with it) and UNSTABLE in time, so a caller that only checks the force would
    ship a lane that dies at step ~100 for nu > 1/6.  This is the gate that
    stops that, and it is the reason the rate-0 set is not the default.
    """
    s = _build("wang")
    s.step()                          # triggers _sync_mrt_shear_rates
    rates = [float(s.s_mrt[q]) for q in range(9)]
    print("  shipped ghost rates:", [round(v, 4) for v in rates])
    # s_mrt is a ti.field(float) -> f32, so 1e-6 absolute, not 1e-12.
    assert rates[3] == pytest.approx(OMEGA, abs=1e-6), (
        f"s_mrt[3] (j_r) is {rates[3]} instead of omega={OMEGA}: rate 0 on the "
        f"radial momentum row removes the damping of the axis-row geometric "
        f"feedback mode and the lane diverges for nu > 1/6")
    assert rates[5] == pytest.approx(OMEGA, abs=1e-6), (
        f"s_mrt[5] (j_z) is {rates[5]} instead of omega={OMEGA}: same mode, same "
        f"reason")
    # And the ghost block must really be independent, or this is BGK in disguise.
    for q, expected in ((1, 1.1), (2, 1.0), (4, 1.2), (6, 1.2)):
        assert rates[q] == pytest.approx(expected, abs=1e-6), (
            f"s_mrt[{q}] is {rates[q]}, expected the published Wang ghost rate "
            f"{expected}")


@pytest.mark.slow
def test_ghost_rates_survive_the_quiescent_fixture():
    """nu = 0.25 quiescent, 1200 steps: the lane that used to be NaN by step ~100."""
    s = _build("wang")
    nan_at = _run(s, 1200)
    assert nan_at is None, f"ghost-rate lane reached NaN at step {nan_at}"
    err = float(np.max(np.abs(s.rho.to_numpy() - 1.0)))
    print(f"  ghost lane quiescent: max|rho-1| = {err:.3e} after 1200 steps")
    assert err < 1.0e-3, (
        f"ghost-rate lane drifts to max|rho-1| = {err:.3e}: the axis-row mode is "
        f"growing even though it has not reached NaN yet")


@pytest.mark.slow
def test_ghost_rates_reproduce_the_bgk_poiseuille_amplitude():
    """The amplitude is the CE statement 'the force is rho*a per step'."""
    s = _build_bgk()
    assert _run(s, 1500, az=AZ) is None, "BGK reference lane diverged"
    base = s.v_raw.to_numpy()[:, :, 1].mean(axis=1)

    g = _build("wang")
    assert _run(g, 1500, az=AZ) is None, "ghost-rate lane diverged on the driven pipe"
    prof = g.v_raw.to_numpy()[:, :, 1].mean(axis=1)

    r_bgk = float(np.max(base)) / U_MAX_ANALYTIC
    r_wang = float(np.max(prof)) / U_MAX_ANALYTIC
    d = float(np.max(np.abs(prof - base)))
    print(f"  u_max/analytic: BGK {r_bgk:.4f} | ghosts {r_wang:.4f} | "
          f"|profile-BGK| = {d:.3e} ({100 * d / max(np.max(np.abs(base)), 1e-30):.2f}%)")

    # 8 %, not 1 %: the ghost block is far from omega here (1.1/1.0/1.2/1.2 vs
    # 0.8) and this fixture is 8 cells across, so MRT and BGK differ at a few
    # percent by design.  MEASURED: 0.75 % at nu = 0.1 (omega = 1.25, ghosts
    # close to omega) and 4.69 % at nu = 0.25 (omega = 0.8).  What the band has
    # to catch is the failure it replaced -- the rejected axis-row closure was
    # 31 % off, and a broken force channel is ~50 % off.
    assert r_bgk == pytest.approx(1.0, abs=5.0e-2), (
        f"BGK reads {r_bgk:.4f} of the analytic Poiseuille amplitude")
    assert r_wang == pytest.approx(r_bgk, rel=8.0e-2), (
        f"ghost-rate lane reads {r_wang:.4f} vs BGK {r_bgk:.4f}: the force "
        f"channel is not carrying rho*a per step")
    assert d < 8.0e-2 * max(float(np.max(np.abs(base))), 1e-30), (
        f"ghost-rate profile is {100 * d / max(np.max(np.abs(base)), 1e-30):.2f}% "
        f"away from BGK -- that is the size of a broken force channel or of the "
        f"rejected axis closure (31 %), not of an independent ghost block")


@pytest.mark.slow
def test_rate_zero_conserved_modes_really_is_unstable_here():
    """Falsification record, and the tooth for the API gate above.

    This is the lane the morning conclusion wanted to ship.  It is
    CORRECT on the force (the injection gate passes with it -- 1.0058 vs BGK
    0.9971) and it is unusable in time.  Pinning the failure keeps anyone from
    "simplifying" the shipped set back to rate 0 on the strength of the force
    measurement alone.
    """
    s = _build("rate0")
    n_blown = _run(s, 1200, check_every=50)
    if n_blown is None:
        raise AssertionError(
            f"rate-0 conserved modes no longer diverge within 1200 steps "
            f"(max|rho-1| = {float(np.max(np.abs(s.rho.to_numpy() - 1.0))):.3e}) "
            f"-- if that is a real fix, the derivation in _io._sync_mrt_shear_"
            f"rates and the shipped rate set must be updated together")
    print(f"  rate-0 lane blew up at step {n_blown}")
