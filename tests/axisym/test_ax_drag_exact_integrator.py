"""Regression: the exact-exponential Darcy integrator (opt-in, default OFF).

Introduced as an opt-in switch.  On its promotion to
production default was PRE-REGISTERED (tests/docs/experiments/
 §6) and REJECTED by its own
shipping floor: the bare-default lane at nr=16/lambda_R=30 went NaN@1958 against
the algebraic NaN@687, and with the derived drag velocity armed BOTH lanes are
clean -- so the flip removed the sign-reflection it was written for without
curing the high-Darcy wall, while re-baselining every archived drag number.  The
default therefore stayed the algebraic map and this switch remains per-leg.
Four claims:

1. The algebraic implicit solve `u = (u0 + F/2)/(1 + beta/2)` returns
   `a = F - beta*u`, so with F=0 the realized step is
   ``u1 = u0 - beta*u0/(1+beta/2)``, i.e. **u1/u0 = (1 - beta/2)/(1 + beta/2)**:
   negative for beta > 2.  The drag flips the momentum sign every step -- a
   period-2 oscillation, the same species as the scalar closure's CFL signature.
   The exact integrator gives ``u1 = exp(-beta)*u0``, strictly positive, same
   Darcy fixed point ``F/beta``.  Measured
   .
2. It is NOT the cure for the high-resistance divergence: at delta = 0.5 cells of
   Brinkman layer the same leg survives 350 -> 1600 steps (4.6x longer) and still
   dies, and the growing channel is the **axis-row density collapse**
   (rho_min 0.875 -> 0.22 -> 0) with a spurious |u_r| ~ 0.24 LU at i=0 while u_z
   stays at its physical 6e-5.
3. It COMPOSES with the derived drag-velocity convention
   ``dragSeedCompensation`` , because the two are orthogonal:
   that hook decides WHICH velocity the drag acts on, this one decides HOW it
   is integrated.  The reconstruction touches the radial component only, so the
   radial rate is ``beta*f`` (f = r_lu/(r_lu + tau_paper/3)) while the axial
   rate stays ``beta``; the algebraic form there maps the seed-polarized moment
   by ``A_pade(beta*f)``, i.e. the same sign-flip defect rescaled by f -- which
   is why the composition had to be derived before the switch could even be
   considered a default (16 production configs arm the seed hook).
4. The two are NOT equally load-bearing (the attribution,
   scripts/experiments/ax_drag_expint_lam30_attribution.py): at lambda_R=30
   beta = 0.70, so ``A_pade = +0.48`` -- that leg never enters the reflection
   region, which is why removing the reflection does not save it.  With the seed
   hook ON both integrators run clean; with it OFF both go NaN.  The high-Darcy
   wall is the drag velocity convention.

OFF is the archived map, so the rejection matrix and both one-step maps are
pinned for either setting; the gate that would have made ON the default is
retired to an xfail that says which claim it falsified.
"""
import logging

import numpy as np
import pytest
import taichi as ti

from LBM.config._config_loader import load_axis_closures
from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

EPS = 0.5


def _solver(nr, nu, dc, exact=None, ext_f=(0.0, 0.0), seed_uz=0.0, seed=False,
            periodic_r=False):
    """Small homogeneous porous duct.

    ``exact``: True/False force the integrator; ``None`` leaves the solver
    default (OFF -- the archived algebraic map) untouched -- that is what the
    default pin checks.  ``seed`` arms the derived drag-velocity convention.
    """
    s = LBM2DAxialSolver(Lx=float(nr - 1), Ly=float(nr), nz=nr, dx=1.0, dt=1.0,
                         isPoro=True, streaming_model=STREAMING_MODEL.AB,
                         collision_model=COLLISION_MODEL.BGK)
    s.eos = 1
    s.visco = nu
    s.bc = ([BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
            if not periodic_r else
            [BC_FLOW.axis, BC_FLOW.periodic, BC_FLOW.periodic, BC_FLOW.periodic])
    s.solid.fill(1.0 - EPS)
    s.coefDarcy.fill(dc)
    s.coefForchheimer.fill(0.0)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    if seed_uz:
        for i in range(s.nr):
            for j in range(s.nz):
                s.v_raw[i, j] = ti.Vector([0.0, seed_uz, 0.0])
                s.v[i, j] = ti.Vector([0.0, seed_uz, 0.0])
    s.ext_f[None] = ti.Vector([ext_f[0], ext_f[1], 0.0])
    # Setter order mirrors the loader (darcyExactIntegrator before
    # dragSeedCompensation) so the composition is exercised the way a config
    # reaches it.
    if exact is not None:
        s.set_drag_exact_integrator(bool(exact))
    if seed:
        s.set_drag_seed_compensation(True)
    s.flow.init_flow_strict()
    s.set_time_lattice(1.0)
    return s


# ── contract / rejection (no JIT) ──────────────────────────────────────────

def test_default_is_the_archived_algebraic_map_and_rejects_non_strict_paths():
    """The pre-registered shipping floor said: ON unless the bare
    default lane is finite at lambda_R=30.  It was not (NaN@1958 vs the
    algebraic NaN@687, and both clean under ``dragSeedCompensation``), so the
    default is OFF and this pin holds the archived map in place.
    """
    s = _solver(8, 0.05, 1.0, exact=None)
    assert s._drag_exact_expint is False, (
        "darcyExactIntegrator is an opt-in research switch: the default flip was "
        "pre-registered and rejected on 2026-09-28 (report §6, G2 red). If this "
        "flipped, every archived drag number re-baselines without buying the "
        "high-Darcy acceptance it promised -- re-run "
        "scripts/experiments/ax_drag_expint_lam30_attribution.py first")
    # merge note: the legacy volumetric format and the plain-f Zhou2008 format
    # were both REMOVED, and then the format selector itself was removed — so
    # there is no longer ANY way to request a non-strict format.  The
    # population-path guard that used to be exercised via plain is now reached
    # through SLBM, the one model that stores no directional populations.
    legacy_gone = _solver(8, 0.05, 1.0, exact=False)
    assert not hasattr(legacy_gone, "set_strict_flow"), (
        "the retired format selector came back; strict is unconditional")
    assert legacy_gone.strict_flow is True
    slbm = LBM2DAxialSolver(Lx=7.0, Ly=8.0, nz=8, dx=1.0, dt=1.0, isPoro=False,
                            streaming_model=STREAMING_MODEL.SLBM,
                            collision_model=COLLISION_MODEL.BGK)
    with pytest.raises(ValueError, match="darcyExactIntegrator"):
        slbm.set_drag_exact_integrator(True)


def test_composes_with_drag_seed_compensation():
    """ACCEPT leg of the composition (the pair of the raise leg).

    seed x expint is the arm combination the 16 ``basic.dragSeedCompensation:
    true`` configs can reach by adding the integrator key; it must build without
    raising and both flags must be readable in the compiled state.  Composition
    was a PRECONDITION of the default flip, not a consequence of it -- the flip
    was rejected the same day, so ``exact=None`` here is the OFF default and the
    legs below arm the integrator explicitly.
    """
    s = _solver(8, 0.05, 1.0, exact=True)                   # used to raise
    s.set_drag_seed_compensation(True)
    assert s._drag_seed_compensation is True
    assert s._drag_exact_expint is True
    # and the reverse order (loader applies the integrator key first, but an
    # API user may not)
    t = _solver(8, 0.05, 1.0, exact=None)
    t.set_drag_seed_compensation(True)
    t.set_drag_exact_integrator(True)
    assert t._drag_seed_compensation and t._drag_exact_expint


def test_still_rejected_with_axis_drag_physical():
    """RAISE legs, both directions; axisDragPhysical has no exact leg.

    It is the f = 1 predecessor of the derived convention (armed by zero
    configs), so it stays exclusive with BOTH other drag hooks -- and because
    the integrator composes with the seed hook but NOT with this one, an
    axisDragPhysical leg that has the opt-in integrator armed must drop the
    integrator first (the setter raises rather than silently dropping the hook).
    """
    s = _solver(8, 0.05, 1.0, exact=True)
    with pytest.raises(ValueError, match="darcyExactIntegrator"):
        s.set_axis_drag_physical(True)
    t = _solver(8, 0.05, 1.0, exact=False)
    t.set_axis_drag_physical(True)
    with pytest.raises(ValueError, match="axisDragPhysical"):
        t.set_drag_exact_integrator(True)
    # the sanctioned route for an archived axisDragPhysical leg
    u = _solver(8, 0.05, 1.0, exact=False)
    u.set_axis_drag_physical(True)
    assert u._axis_drag_physical and not u._drag_exact_expint


def test_forchheimer_warns_that_those_cells_keep_the_quadratic_solve(caplog):
    s = _solver(8, 0.05, 1.0, exact=False)
    s.coefForchheimer.fill(0.3)
    with caplog.at_level("WARNING", logger="LBM.LBM_ax._io"):
        s.set_drag_exact_integrator(True)
    assert any("coefForchheimer" in r.getMessage() for r in caplog.records)


# ── loader advisories (G7, pure Python: no JIT) ────────────────────────────
#
# Both sides of the key must be audible in the leg's own log -- the same reason
# the pyrolysis switches state their default (test_ax_pyro_mass_source.
# test_unset_strict_keys_still_state_their_effective_value).  After the rejected
# flip the two sides changed sign: the ABSENT key is the archived map (INFO, so a
# reader can tell "not asked" from "asked for"), and an explicit `true` is the
# one that silently re-baselines the leg's drag numbers, so it gets the WARNING --
# and the warning has to tell the truth about scope (it removes the beta > 2
# reflection; it does not cure the high-Darcy velocity-convention wall).

class _Log:
    """Recorder shaped like the runner logger (error = loud, as in the loader)."""

    def __init__(self):
        self.infos = []
        self.warnings = []

    def info(self, msg):
        self.infos.append(msg)

    def warning(self, msg):
        self.warnings.append(msg)

    def error(self, msg):
        raise AssertionError(f"loader error: {msg}")


def _cfg(**basic):
    return {"basic": dict(basic), "module": {}}


def test_absent_key_states_the_effective_default():
    s = _solver(8, 0.05, 1.0, exact=None)
    log = _Log()
    load_axis_closures(_cfg(), s, log)
    infos = "\n".join(log.infos)
    assert "exact-exponential Darcy integrator: False" in infos, infos
    assert "the archived map" in infos, infos
    # the composition fact belongs in the same line, since 16 configs arm the
    # seed hook and a reader must be able to see they do not conflict
    assert "radial rate beta*f" in infos, infos
    assert s._drag_exact_expint is False


def test_explicit_true_warns_and_names_the_flipping_zones():
    s = _solver(8, 0.05, 1.0, exact=None)
    log = _Log()
    load_axis_closures(_cfg(darcyExactIntegrator=True), s, log)
    assert s._drag_exact_expint is True, "the opt-in must actually arm"
    warns = "\n".join(log.warnings)
    assert "(1-beta/2)/(1+beta/2)" in warns, warns
    assert "ax_drag_beta_census.py" in warns, warns
    # and it must not oversell: the rejected-flip scope claim belongs in the
    # same warning, or the next session repeats this one
    assert "does NOT cure the high-Darcy" in warns, warns
    assert not [m for m in log.warnings if "axisymmetric-only" in m], (
        "an ax solver must not be told the key is inert")


def test_key_on_a_non_ax_solver_is_a_warning_not_a_silent_drop():
    """Raise/accept pairing: the same key must be audible on the path that
    cannot honour it (2D/3D have no such setter; their drag channels are
    separate code and carry their own advisory, see common/_shared_io.py)."""
    class _NotAx:
        pass

    log = _Log()
    load_axis_closures(_cfg(darcyExactIntegrator=True), _NotAx(), log)
    warns = "\n".join(log.warnings)
    assert "axisymmetric-only keys" in warns, warns
    assert "darcyExactIntegrator" in warns, warns
    # accept side of the same guard: on a strict ax solver the key is live, so
    # the loader must NOT call it inert (otherwise the warning is just noise and
    # the "no silent degradation" claim becomes unfalsifiable).  Arm it with the
    # non-default value, so a loader that silently dropped the key would show up.
    s = _solver(8, 0.05, 1.0, exact=None)
    ok = _Log()
    load_axis_closures(_cfg(darcyExactIntegrator=True), s, ok)
    assert not any("axisymmetric-only" in m for m in ok.warnings), ok.warnings
    assert s._drag_exact_expint is True


def test_basic_section_whitelist_accepts_the_ei_key(caplog):
    """`basic.darcyExactIntegrator` must not be reported as inert.

    Same defect family as the `units` leg in test_ax_format_hygiene: the key
    was consumed by `load_axis_closures` (the "exact-exponential Darcy
    integrator: True" INFO line) but missing from the generic `_BASIC_KEYS`
    set, so a production leg ( the Darcy ladder) logged BOTH
    "It has NO effect — the solver is NOT running what you think" AND the
    integration-armed INFO line.  A warning that says its own opposite is
    noise that erodes exactly the trust the unknown-key warning exists for.
    Both values silent, like the units leg.
    """
    from LBM.config._config_loader import load_basic_config

    for value in (True, False):
        cfg = {"basic": {"name": "t", "dimension": 2, "arch": "cpu",
                         "darcyExactIntegrator": value}}
        with caplog.at_level(logging.WARNING, logger="test_ei_whitelist"):
            load_basic_config(cfg, logging.getLogger("test_ei_whitelist"))
        assert not [r for r in caplog.records
                    if "not a recognized basic-section key" in r.message], value


# ── the composed algebra (pure Python, no JIT) ─────────────────────────────

def test_composed_seed_leg_keeps_the_darcy_fixed_point_and_half_shift():
    """The exact exchange on the derived velocity must land on the same Darcy.

    Both legs write the radial acceleration as ``a_r = <rate form> * (F_r -
    beta*f*z)`` with ``z = u0r + s``, and Guo's convention puts the equilibrium
    on the half-shifted velocity through the reconstruction:

        algebraic:  a_r = (F_r - beta*f*z) / (1 + beta*f/2)
        exact:      a_r = w_r * (F_r - beta*f*z),  w_r = (1-e^{-beta*f})/(beta*f)
        both:       u_r = f * (z + 0.5 * a_r),  z_next = z + a_r

    Consequences pinned here (the discipline: "the fixed point is
    identical in both writings, so a 30x error in the RATE is invisible to a
    steady-state test" -- therefore test the fixed point AND the small-beta
    agreement AND the large-beta sign, separately):

    * the fixed point ``a_r = 0`` is ``z* = F_r/(beta*f)`` for both, where
      ``u_r = f*z* = F_r/beta`` -- the Darcy terminal velocity, independent of
      ``f`` and of the integrator;
    * the two maps agree to O((beta*f)^2) near ``z*`` (creeping-flow legs are
      unaffected by the flip to that order);
    * the realized homogeneous factor on ``z`` is ``exp(-beta*f)`` for the
      exact leg and the Padé ``(1-beta*f/2)/(1+beta*f/2)`` for the algebraic
      one -- NEGATIVE once ``beta*f > 2``, which is the defect every one of the
      16 ``dragSeedCompensation`` configs still runs unless it also arms
      ``darcyExactIntegrator`` (the default flip that would have removed it
      silently was rejected on, see the module docstring).
    """
    f = 0.7                                    # any reconstruction factor
    for beta_f in (1e-6, 0.2, 1.25, 8.0, 495.0):
        for F_r in (0.0, 1e-4, 3e-3):
            z_star = F_r / beta_f              # a_r = 0 for BOTH writings
            w = (1.0 - np.exp(-beta_f)) / beta_f if beta_f > 1e-4 else \
                1.0 - 0.5 * beta_f + beta_f * beta_f / 6.0
            for name, rate in (("algebraic", 1.0 / (1.0 + 0.5 * beta_f)),
                               ("exact", w)):
                a_r = rate * (F_r - beta_f * z_star)
                assert abs(a_r) < 1e-12 * max(1.0, abs(F_r)), (
                    f"{name}: beta*f={beta_f}: fixed point is not stationary")
                # u_r at the fixed point = the Darcy terminal velocity F_r/beta
                u_star = f * (z_star + 0.5 * a_r)
                assert u_star == pytest.approx(F_r / beta_f * f, rel=1e-12)
                assert u_star == pytest.approx(F_r / (beta_f / f), rel=1e-12)
            # off the fixed point the two differ by O((beta*f)^2) -- the order
            # statement that makes the flip neutral on creeping production legs
            # (beta ~ 1e-2 there, so the per-step map difference ~beta^3/12).
            z = z_star + 0.01
            a_alg = (F_r - beta_f * z) / (1.0 + 0.5 * beta_f)
            a_exp = w * (F_r - beta_f * z)
            scale = abs(beta_f * 0.01)
            if beta_f < 0.2:
                assert abs(a_exp - a_alg) <= 0.2 * beta_f * scale
        pade = (1.0 - 0.5 * beta_f) / (1.0 + 0.5 * beta_f)
        assert np.exp(-beta_f) > 0.0
        if beta_f > 2.0:
            assert pade < 0.0, (
                f"beta*f={beta_f}: expected the algebraic map to flip; the "
                "seed hook carries that defect on every arm that does not also "
                "arm darcyExactIntegrator")


# ── behaviour: the sign flip is real, and the exponential removes it ────────

@pytest.mark.slow
def test_realized_one_step_drag_factor_pade_vs_exponential():
    """One step, seeded uniform u_z, no body force: read the realized u1/u0.

    The assertions state the shape, the numbers are this test's own output:
    the algebraic solve must realize the trapezoid/Padé factor
    (1 - beta/2)/(1 + beta/2), and the exact branch must realize exp(-beta).
    For beta > 2 the Padé factor is NEGATIVE — the drag reflects the momentum
    instead of dissipating it — while exp(-beta) stays in (0, 1).

    Probed at a core cell after one step, before wall-influenced diffusion
    arrives (sqrt(nu*t) < 1 cell), so this isolates the drag channel from the
    collision's own period-2 behaviour at over-relaxed omega.
    """
    nu, seed = 0.05, 0.02
    for beta in (0.2, 0.8, 2.0, 8.0):
        dc = beta / (EPS * nu)
        pade = (1.0 - 0.5 * beta) / (1.0 + 0.5 * beta)
        got = {}
        for exact in (False, True):
            s = _solver(20, nu, dc, exact=exact, seed_uz=seed)
            i0, j0 = s.nr // 2, s.nz // 2
            u0 = float(s.v[i0, j0][1])
            s.step()
            got[exact] = float(s.v[i0, j0][1]) / u0
        # algebraic == Padé.  The abs floor matters at beta = 2, where the Padé
        # factor is exactly zero and a relative tolerance against 0 is meaningless
        # (the measured residual there is -5.2e-6, from the other terms).
        assert got[False] == pytest.approx(pade, rel=1e-3, abs=1e-4), (
            f"beta={beta}: algebraic realized factor {got[False]:+.5f} "
            f"!= (1-b/2)/(1+b/2) = {pade:+.5f}")
        # The exponential branch tracks exp(-beta) where the drag dominates the
        # local momentum (beta <= 0.8: within ~8 %).  At larger beta the dragged
        # velocity is ~0 and the residual is set by the axisymmetric geometric
        # source (the (1/3)/r_lu term), so only the sign and the order of
        # magnitude are meaningful there.
        assert got[True] == pytest.approx(np.exp(-beta), rel=0.45, abs=1e-4), (
            f"beta={beta}: exponential realized factor {got[True]:+.5f} "
            f"!= exp(-beta) = {np.exp(-beta):.5f}")
        if beta > 2.0:
            assert got[False] < 0.0, "expected the drag to flip the sign here"
            assert got[True] > 0.0, "exponential branch must never flip"


@pytest.mark.slow
def test_composition_keeps_the_axial_map_identical():
    """The same one-step probe with the seed hook ARMED.

    The reconstruction only touches the radial component, so the AXIAL drag
    rate stays `beta` on the composed leg: seed ON + exact ON must realize
    exp(-beta) on u_z, and seed ON + exact OFF (the default pair) must still
    realize the Padé factor.  A radial-rate (beta*f) probe needs the raw-moment
    read and is part of the acceptance ladder (the derived radial fixed point
    u_r* = F_r/beta is pinned in closed form above).
    """
    nu, seed = 0.05, 0.02
    for beta in (0.2, 8.0):
        dc = beta / (EPS * nu)
        pade = (1.0 - 0.5 * beta) / (1.0 + 0.5 * beta)
        got = {}
        for exact in (False, True):
            s = _solver(20, nu, dc, exact=exact, seed_uz=seed, seed=True)
            i0, j0 = s.nr // 2, s.nz // 2
            u0 = float(s.v[i0, j0][1])
            s.step()
            got[exact] = float(s.v[i0, j0][1]) / u0
        assert got[False] == pytest.approx(pade, rel=1e-3, abs=1e-4), (
            f"beta={beta} (seed leg): algebraic realized axial factor "
            f"{got[False]:+.5f} != {pade:+.5f}")
        assert got[True] == pytest.approx(np.exp(-beta), rel=0.45, abs=1e-4), (
            f"beta={beta} (seed leg): exact realized axial factor "
            f"{got[True]:+.5f} != {np.exp(-beta):.5f}")
        if beta > 2.0:
            assert got[False] < 0.0 and got[True] > 0.0


@pytest.mark.slow
def test_darcy_fixed_point_is_the_same_both_ways():
    """u1 = F/beta is untouched by the integrator change (within a few percent)."""
    nr, nu, dc = 16, 0.2, 0.5                   # beta = 0.05, delta = 2 cells
    u_plug = 1e-4 / (nu * dc)
    out = {}
    for exact in (False, True):
        s = _solver(nr, nu, dc, exact=exact, ext_f=(0.0, 1e-4))
        for _ in range(3000):
            s.step()
        v = s.v.to_numpy()
        assert np.isfinite(v).all()
        out[exact] = float(np.abs(v[:, :, 1]).max())
    for exact in (False, True):
        assert out[exact] / u_plug == pytest.approx(1.0, rel=0.15), (
            f"exact_integrator={exact}: u_max {out[exact]:.3e} vs Darcy "
            f"{u_plug:.3e}")


@pytest.mark.slow
def test_small_darcy_transient_agrees_with_the_linear_approximation():
    """小 Darcy 契约（，用户提问「darcy 较小时与线性近似是否一致」）。

    单步映射：Padé (1−β/2)/(1+β/2) 与 exp(−β) 在 β→0 时同到 O(β²)
    （两者之差 = β³/12·u 每步）。β = 5e-3 时 400 步的累积轨迹差
    ≈ 1e-6·u* —— 远低于物理容差、高于 f32 地板。这是「exact 可作
    DARCY_HIGH 主积分器」的小 β 一致性半边；大 β 半边（单调不翻号）
    由 test_realized_one_step_drag_factor 钉住。
    """
    nr, nu, dc = 16, 0.2, 0.05                 # beta = eps*nu*dc = 5e-3
    u_star = 1e-4 / (EPS * nu * dc)            # Darcy 终端速度（Brinkman 中心修正 ~几 %）
    trajs = {}
    for exact in (False, True):
        s = _solver(nr, nu, dc, exact=exact, ext_f=(0.0, 1e-4))
        traj = np.empty(800)
        for k in range(800):
            s.step()
            traj[k] = float(s.v[nr // 2, s.nz // 2][1])
        assert np.isfinite(traj).all()
        trajs[exact] = traj
    d = np.abs(trajs[True] - trajs[False])
    # 主契约 = 两积分器的瞬态轨迹一致性（O(β²)/步 ⇒ 800 步累积差 ≪ 物理量级）；
    # 次契约 = 两者都爬向同一终端量级（粘性发展 800 步 ~ 0.3·稳态，容差放宽）。
    assert d.max() < 5e-3 * u_star, (
        f"small-beta transient drift {d.max():.3e} (u*={u_star:.3e}) — "
        "the exact integrator is not reducing to the linear approximation"
    )
    assert 0.1 * u_star < trajs[False][-1] < 1.2 * u_star
    assert 0.1 * u_star < trajs[True][-1] < 1.2 * u_star
