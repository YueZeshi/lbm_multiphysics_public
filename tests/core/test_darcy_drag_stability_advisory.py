"""Explicit-Darcy-drag stability advisory — 2D/3D (migrated from the ax line).

What is being guarded
---------------------
``SharedIOMixin._warn_explicit_drag_stability`` warns once, at the first
``step()``, when the *measured* per-step amplification of the explicit Guo-force
Darcy drag leaves the unit disk.  The advisory content is not a guess: the
realized maps below were measured leg-by-leg by
``scripts/experiments/lbm2d3d_darcy_one_step_map_probe.py`` (all-periodic
uniform box, BGK, f64, increment-ratio estimator):

    path                                    realized m(beta)   |m| >= 1 from
    --------------------------------------  -----------------  --------------
    2D AB / 2D AA / 2D ET                     1 - beta          beta = 2
    3D AB DARCY                               1 - beta          beta = 2
    3D AA DARCY (API path, porous_fraction=0) 1 - beta          beta = 2
    3D AA DARCY (config roles path, armed)   (1-b/2)/(1+b/2)   never
    2D SLBM (macro division, only channel)   1 / (1 + beta)    never
    3D AB DARCY_HIGH (implicit force)        (1-b/2)/(1+b/2)   never

The 3D AA pair is the point of the last two rows: the same kernel line
(``v /= 1 + beta/2`` feeding ``darcy_force``) is gated on ``porous_fraction > 0``,
a field only ``set_geometry_roles`` — i.e. the config ``materialRole: porous``
path — ever writes.  One streaming mode, two realized maps, separated by which
entry path built the case, so the advisory exempts exactly the armed cells
(:meth:`LBM3DSolver._drag_implicit_arm_mask`) instead of guessing per mode.

with ``beta = eps * nu_lu * coefDarcy_lu``.  Because the setter stores
``coefDarcy_lu = coef_phys * dx**2`` and ``set_viscosity`` stores
``nu_lu = nu_phys * dt / dx**2``, ``dx`` cancels exactly: the band is a bound on
the *rate*, moves with ``dt`` only, and does NOT care how large ``coefDarcy`` is
in LU.  That is the defect this replaces in 3D, which warned at a fixed
``coef_LU > 1e3`` (neither necessary nor sufficient; the true edge is
``coef_LU >= 2/(eps*nu_lu)``), and which 2D never had at all.

Test-lane note (AGENTS: every "tests pass" claim names its lane)
---------------------------------------------------------------
The units below call the advisory directly on host numpy state: no
``init_simulation()``, no JIT, so they run in the DEFAULT lane
(``addopts = -m 'not slow'``).  The one end-to-end leg that proves ``step()``
actually triggers the advisory does step a solver and is marked ``slow`` — the
default lane deselects it, so "the advisory fires from step()" must be asserted
with ``-m slow``.

Raise legs always come with their accept leg (AGENTS: 「raise 腿必须配同族的
accept 腿」): every "fires" test has a matching silent-below-the-edge test, and
each deliberate silence is pinned as its own leg so it cannot be widened into a
false alarm by accident.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from LBM.util.flag import (
    BC_FLOW,
    COLLISION_MODEL,
    FLUID_STATE_EQUATION,
    PORO_MODEL,
    STREAMING_MODEL,
    VISCOSITY_MODEL,
)

NU_LU = 0.1
SOLID = 0.5
EPS = 1.0 - SOLID
NX, NY, NZ = 12, 12, 6

FORMATS = {
    2: {
        "AB": STREAMING_MODEL.AB,
        "SLBM": STREAMING_MODEL.SLBM,
    },
    3: {
        "AB": STREAMING_MODEL.AB,
        "AA": STREAMING_MODEL.AA,
    },
}


def _solver(dim: int, streaming, dx: float = 1.0, dt: float = 1.0):
    """Host-only solver: fields exist, EOS/porous state is settable, nothing JITs.

    ``eos`` is assigned exactly the way ``config/_config_loader.py`` assigns it
    (no setter exists in 2D/3D) — the advisory's INCOMPRESSIBLE gate is what
    makes beta host-computable, so the leg has to state it.

    The constructors take the **physical extent**, not the cell count
    (``NX=12, dx=2`` builds a 6-cell box), so the extent is scaled by ``dx`` to
    keep the grid itself — and therefore the number of drag-bearing cells —
    identical across the dx legs.  The mask is taken from the solved field
    shape rather than from ``NX`` for the same reason: an advisory that reads
    cell counts must be handed a mask that actually matches them.
    """
    if dim == 2:
        from LBM.LBM2D import LBM2DSolver

        s = LBM2DSolver(NX * dx, NY * dx, dx, dx, dt, "advisory2d", False, False, True, False,
                        streaming_model=streaming,
                        collision_model=COLLISION_MODEL.BGK)
        s._allocate_fields()
        faces = range(4)
    else:
        from LBM.LBM3D import LBM3DSolver

        s = LBM3DSolver(NX * dx, NY * dx, NZ * dx, dx, dt, "advisory3d", False, False, True, False,
                        streaming_model=streaming,
                        collision_model=COLLISION_MODEL.BGK)
        faces = range(6)
    for face in faces:
        s.set_BC(face, BC_FLOW.periodic)
    s.set_viscosity(NU_LU)
    s.eos = FLUID_STATE_EQUATION.INCOMPRESSIBLE
    s.solid.fill(SOLID)
    return s, np.ones(s.solid.to_numpy().shape, dtype=np.float32)


def _darcy(s, mask, beta: float, dx: float = 1.0):
    """Set the linear Darcy coefficient whose lattice-unit rate equals ``beta``."""
    s.set_poro_Darcy(mask, beta / (EPS * NU_LU * dx**2))


def _collect(fn):
    """Run ``fn`` and return the RuntimeWarnings it emitted."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fn()
    return [w for w in caught if issubclass(w.category, RuntimeWarning)]


# ── the two halves of the edge: fires at beta >= 2, silent below ─────────────
@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("beta", [2.0, 3.0])
def test_exceedance_warns_and_names_the_cell(dim, beta):
    s, mask = _solver(dim, FORMATS[dim]["AB"])
    _darcy(s, mask, beta)
    s._drag_stability_checked = False
    warns = _collect(s._warn_explicit_drag_stability)
    assert len(warns) == 1, f"beta={beta} must warn (edge is inclusive)"
    msg = str(warns[0].message)
    # names the rate, the mechanism, and the format-specific remedy
    assert f"beta = eps*nu_lu*coefDarcy_lu = {beta:g}" in msg, msg
    assert "m = 1 - beta" in msg, msg
    assert "period-2" in msg, msg
    assert "still exists" in msg, msg  # fixed point is not the problem
    if dim == 2:
        # 2D got the implicit lane on 2026-11-26 (e-2026-11-26-32), so the remedy
        # now *offers* it instead of saying it does not exist.
        assert "2D has an implicit large-Darcy channel" in msg, msg
        assert "no implicit large-Darcy channel" not in msg, msg
    else:
        assert "3D has an implicit large-Darcy channel" in msg, msg


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("beta", [0.5, 1.5, 1.999])
def test_below_the_edge_is_silent(dim, beta):
    """Accept leg: the same code path with beta < 2 must not cry wolf."""
    s, mask = _solver(dim, FORMATS[dim]["AB"])
    _darcy(s, mask, beta)
    s._drag_stability_checked = False
    assert _collect(s._warn_explicit_drag_stability) == []


# ── beta is grid-scale invariant: the host formula carries the same dx² ──────
@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("dx", [1.0, 2.0, 0.25])
def test_beta_is_dx_invariant(dim, dx):
    """Same physical coef/nu at three dx => same beta => same verdict.

    Written as a pair, not as three silent legs: a dx-independent physical
    setting at dt = dx keeps beta fixed, while the LU coefficient swings by
    1/dx**2 — so an advisory that keyed on coef_LU (the bug this replaces)
    would fire at dx=0.25 and stay silent at dx=2.
    """
    dt = dx
    s, mask = _solver(dim, FORMATS[dim]["AB"], dx=dx, dt=dt)
    # nu_lu = nu_phys*dt/dx**2 with nu_phys = NU_LU*dx  =>  nu_lu stays NU_LU
    s.set_viscosity(NU_LU * dx)
    _darcy(s, mask, 3.0, dx=dx)
    s._drag_stability_checked = False
    assert len(_collect(s._warn_explicit_drag_stability)) == 1
    s2, mask2 = _solver(dim, FORMATS[dim]["AB"], dx=dx, dt=dt)
    s2.set_viscosity(NU_LU * dx)
    _darcy(s2, mask2, 1.0, dx=dx)
    s2._drag_stability_checked = False
    assert _collect(s2._warn_explicit_drag_stability) == []


# ── VISCOSITY_MODEL.NONE: the host must convert exactly like the kernel ──────
@pytest.mark.parametrize("dim", [2, 3])
def test_none_viscosity_model_converts_like_the_kernel(dim):
    """NONE stores physical mu and multiplies by dt/dx**2 at read time
    (``_flow.viscosity`` / ``_evolution.viscosity``); the advisory mirrors that,
    so the same mu must reproduce beta = eps*nu_lu*coef."""
    dx = dt = 1.0
    s, mask = _solver(dim, FORMATS[dim]["AB"], dx=dx, dt=dt)
    s.viscosity_model = VISCOSITY_MODEL.NONE
    s.visco[None] = NU_LU * dx**2 / dt  # physical mu == nu_lu at dx=dt=1
    _darcy(s, mask, 3.0, dx=dx)
    s._drag_stability_checked = False
    warns = _collect(s._warn_explicit_drag_stability)
    assert len(warns) == 1 and "beta = eps*nu_lu*coefDarcy_lu = 3" in str(warns[0].message)


# ── Forchheimer: the linear rate is only a lower bound ───────────────────────
@pytest.mark.parametrize("dim", [2, 3])
def test_forchheimer_is_reported_as_a_lower_bound(dim):
    s, mask = _solver(dim, FORMATS[dim]["AB"])
    s.set_poro_Darcy_Forchheimer(mask, 3.0 / (EPS * NU_LU), 1.0)
    s._drag_stability_checked = False
    warns = _collect(s._warn_explicit_drag_stability)
    assert len(warns) == 1, [str(w.message) for w in warns]
    assert "LOWER bound" in str(warns[0].message)


# ── every declared member must actually fire ─────────────────────────────────
#: One entry per member of the two ``_EXPLICIT_DRAG_STREAMING`` sets; the
#: membership test below asserts the two agree, so a member cannot be added to
#: a set (or dropped from these legs) without the other half being updated.
#: ``AA`` here needs no ``set_geometry_roles``: since 2026-11-26 nothing arms a
#: 3D cell, so armed == unarmed (see the porous-fraction leg further down).
MEMBER_LEGS = [
    (2, "AB"),
    (2, "AA"),
    (2, "ET"),
    (3, "AB"),
    (3, "AA"),
]


@pytest.mark.parametrize("dim,name", MEMBER_LEGS, ids=[f"{d}-{n}" for d, n in MEMBER_LEGS])
def test_every_declared_member_warns(dim, name):
    """Behavioural half of membership: a listed path must fire at beta = 3.

    Host-only (no ``init_simulation``), so this stays in the default lane even
    though it constructs five solver objects.
    """
    s, mask = _solver(dim, STREAMING_MODEL[name])
    _darcy(s, mask, 3.0)
    s._drag_stability_checked = False
    warns = _collect(s._warn_explicit_drag_stability)
    assert len(warns) == 1, f"{dim}D {name} is declared explicit but stayed silent"


@pytest.mark.parametrize(
    "dim,streaming,setup",
    [
        # not on the measured explicit map: SLBM divides macroscopically
        # (and 1/(1+beta) never leaves the unit disk)
        (2, STREAMING_MODEL.SLBM, "darcy"),
        # implicit force channel, unconditionally stable (measured Pade)
        (3, STREAMING_MODEL.AB, "darcy_high"),
    ],
    ids=["2d-slbm-division", "3d-darcy-high-implicit"],
)
def test_stable_or_unlisted_channels_are_silent(dim, streaming, setup):
    s, mask = _solver(dim, streaming)
    if setup == "darcy_high":
        s.set_poro_Darcy_high(mask, 50.0 / (EPS * NU_LU))
    else:
        _darcy(s, mask, 50.0)
    s._drag_stability_checked = False
    assert _collect(s._warn_explicit_drag_stability) == []


def test_membership_sets_are_the_measured_ones():
    """The declared sets are *measurements*, not inferences, so they are pinned:
    widening one is a deliberate act that owes a new probe leg.  The shared
    mixin default is empty on purpose — a format that has not read its own
    drag channels says nothing (fail-silent, never fail-wrong)."""
    from LBM.common._shared_io import SharedIOMixin

    assert SharedIOMixin._EXPLICIT_DRAG_STREAMING == frozenset()
    from LBM.LBM2D import LBM2DSolver
    from LBM.LBM3D import LBM3DSolver

    assert LBM2DSolver._EXPLICIT_DRAG_STREAMING == {
        STREAMING_MODEL.AB,
        STREAMING_MODEL.AA,
        STREAMING_MODEL.ET,
    }
    assert LBM3DSolver._EXPLICIT_DRAG_STREAMING == {STREAMING_MODEL.AB, STREAMING_MODEL.AA}
    assert SharedIOMixin.EXPLICIT_DRAG_UNSTABLE_BETA == 2.0
    # The remedies must state the *offer*, not merely avoid a string: both formats
    # now HAVE the implicit channel (2D since e-2026-11-26-32), so a substring test
    # on the key alone would pass for the wrong reason.
    assert "2D has an implicit large-Darcy channel" in LBM2DSolver._DRAG_REMEDY
    assert "3D has an implicit large-Darcy channel" in LBM3DSolver._DRAG_REMEDY
    assert "2D has no implicit large-Darcy channel" not in LBM2DSolver._DRAG_REMEDY
    # ... and every member owes a behavioural leg (test_every_declared_member_warns)
    declared = {(2, m.name) for m in LBM2DSolver._EXPLICIT_DRAG_STREAMING} | {
        (3, m.name) for m in LBM3DSolver._EXPLICIT_DRAG_STREAMING
    }
    assert declared == set(MEMBER_LEGS), (declared, MEMBER_LEGS)


@pytest.mark.parametrize("dim", [2, 3])
def test_unmeasured_drag_models_are_silent(dim):
    """SPHERICAL/ERGUN do put drag on the explicit channel, but their rate is a
    different expression that has never been measured — silent, not guessed."""
    s, mask = _solver(dim, FORMATS[dim]["AB"])
    _darcy(s, mask, 50.0)
    s.poro_model = PORO_MODEL.SPHERICAL
    s._drag_stability_checked = False
    assert _collect(s._warn_explicit_drag_stability) == []


@pytest.mark.parametrize("dim", [2, 3])
def test_cell_dependent_viscosity_is_silent(dim):
    """SUTHERLAND/MIXTURE make nu cell-dependent; the host cannot bound beta
    without re-deriving the field."""
    s, mask = _solver(dim, FORMATS[dim]["AB"])
    _darcy(s, mask, 50.0)
    s.set_viscosity_sutherland(As=1.0, Ts=300.0)
    s._drag_stability_checked = False
    assert _collect(s._warn_explicit_drag_stability) == []


@pytest.mark.parametrize("dim", [2, 3])
def test_compressible_eos_is_silent(dim):
    """With COMPRESSIBLE (the config default) the kernel divides nu by rho, which
    only the run determines — and 2D/3D do not even agree on WHEN that
    division happens (registered divergence)."""
    s, mask = _solver(dim, FORMATS[dim]["AB"])
    s.eos = FLUID_STATE_EQUATION.COMPRESSIBLE
    _darcy(s, mask, 50.0)
    s._drag_stability_checked = False
    assert _collect(s._warn_explicit_drag_stability) == []


@pytest.mark.parametrize("dim", [2, 3])
def test_no_drag_bearing_cell_is_silent(dim):
    """An all-zero activation mask means no drag at all (coef field is 0), and
    the kernel's own gate is 0 < solid < 1 — hard walls are not 'unstable'."""
    s, mask = _solver(dim, FORMATS[dim]["AB"])
    s.set_poro_Darcy(np.zeros_like(mask), 50.0 / (EPS * NU_LU))
    s._drag_stability_checked = False
    assert _collect(s._warn_explicit_drag_stability) == []

    s2, mask2 = _solver(dim, FORMATS[dim]["AB"])
    _darcy(s2, mask2, 50.0)
    s2.solid.fill(1.0)  # impermeable solid: no pore flow, no drag
    s2._drag_stability_checked = False
    assert _collect(s2._warn_explicit_drag_stability) == []


# ── 3D AA: nothing is armed, geometry roles do NOT buy an implicit channel ───
def test_aa_advisory_ignores_the_porous_fraction_gate():
    """3D AA has no implicit drag channel on any path, so geometry roles cannot
    exempt a cell from the measured explicit map.

    History (2026-11-26 audit, e-2026-11-26-33): this leg used to assert the
    opposite, on the strength of a ``v /= 1 + eps*nu*coef/2`` recovery division
    "gated on ``porous_fraction > 0``". That division never existed for linear
    DARCY (only SPHERICAL / DARCYFORCHHEIMER had the nonlinear Pade divisor, and
    it was a *second* application of the same drag: -44.3 % under
    ``bc_model=NONE``), and it has now been removed. ``porous_fraction`` has no
    momentum effect at all (only writer: ``set_geometry_roles``; only consumer:
    the geometry-mask output), so armed cells are just as explicit as unarmed
    ones and the advisory must fire for both."""
    s, mask = _solver(3, STREAMING_MODEL.AA)
    _darcy(s, mask, 3.0)
    assert s._drag_implicit_arm_mask() is None, (
        "3D must not arm any cell: the recovery division it used to exempt was "
        "removed, so an exemption here would hide a genuinely unstable leg"
    )
    s._drag_stability_checked = False
    assert len(_collect(s._warn_explicit_drag_stability)) == 1, (
        "unarmed 3D AA must be treated as explicit — it measures 1 - beta"
    )

    s2, mask2 = _solver(3, STREAMING_MODEL.AA)
    _darcy(s2, mask2, 3.0)
    s2.set_geometry_roles(mask2, np.zeros_like(mask2))
    assert s2._drag_implicit_arm_mask() is None
    s2._drag_stability_checked = False
    assert len(_collect(s2._warn_explicit_drag_stability)) == 1, (
        "materialRole: porous must NOT silence the advisory any more"
    )

    s3, mask3 = _solver(3, STREAMING_MODEL.AA)
    _darcy(s3, mask3, 3.0)
    armed = np.zeros_like(mask3)
    armed[: NX // 2, ...] = 1.0
    s3.set_geometry_roles(armed, np.zeros_like(mask3))
    s3._drag_stability_checked = False
    assert len(_collect(s3._warn_explicit_drag_stability)) == 1, (
        "partially armed is still explicit: the surviving cells must warn"
    )


# ── the latch: one host read per run, then free ──────────────────────────────
@pytest.mark.parametrize("dim", [2, 3])
def test_fires_exactly_once_per_run(dim):
    s, mask = _solver(dim, FORMATS[dim]["AB"])
    _darcy(s, mask, 3.0)
    s._drag_stability_checked = False
    assert len(_collect(lambda: [s._warn_explicit_drag_stability() for _ in range(3)])) == 1


# ── the step() hook (slow lane: it builds and steps a real solver) ───────────
@pytest.mark.slow
@pytest.mark.parametrize("dim", [2, 3])
def test_step_triggers_the_advisory_without_being_asked(dim):
    """The advisory must be reachable from the real entry point AND from the
    real trigger ordering: the coefficient field is only final after the last
    geometry/setter write, which scripts put after set_poro_Darcy (this test
    deliberately fills ``solid`` after the setter, like
    tests/flow/test_lbm3d_darcy_high.py does)."""
    s, mask = _solver(dim, FORMATS[dim]["AB"])
    s.set_poro_Darcy(mask, 3.0 / (EPS * NU_LU))
    s.solid.fill(SOLID)
    s.init_simulation()
    warns = _collect(s.step)
    assert len(warns) == 1, [str(w.message) for w in warns]
    assert "beta = eps*nu_lu*coefDarcy_lu = 3" in str(warns[0].message)
    # second step is free (latch), so the hot path pays nothing after step 1
    assert _collect(s.step) == []


# ── the corpus census: who actually hears the advisory ───────────────────────
# Loaded from scripts/experiments/ so the SAME arithmetic that answers the corpus
# question is the arithmetic under test (repo pattern:
# tests/axisym/strict/test_guo2009_porous_darcy_range.py imports its oracle).
# Pure Python -- yaml only, no Taichi, no solver, so this stays in the default lane.
import importlib.util as _ilu
import pathlib as _pathlib

_CENSUS = (_pathlib.Path(__file__).resolve().parents[2]
           / "scripts" / "experiments" / "lbm2d3d_explicit_drag_beta_census.py")
_spec = _ilu.spec_from_file_location("darcy_drag_beta_census", _CENSUS)
census = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(census)

CONFIGS = _pathlib.Path(__file__).resolve().parents[2] / "configs"


def test_yaml_numeric_string_shorthand_is_read_like_the_loader():
    """The census must see what the solver sees.

    YAML 1.1 resolvers only parse a scientific notation with a SIGNED exponent,
    so the corpus shorthand ``DX: 1e-3`` / ``darcy: 6.0e10`` arrives as a *str*
    and ``_config_loader.normalise_numeric_strings`` converts it once at load
    time.  The first version of the census keyed on ``isinstance(x, float)`` and
    filed 20 of 24 porous 2D/3D configs as "undecidable" -- a tool bug that read
    as a corpus fact.  This is the accept leg for that fix.
    """
    assert census._num("1e-3") == 1e-3            # unsigned exponent, no plus
    assert census._num("6.0e10") == 6.0e10        # the parkphys Darcy coefficient
    assert census._num(3) == 3.0                  # plain numbers pass through
    assert census._num("1/((1-X)/2.5e6)") is None  # UDF: NOT a number
    assert census._num(None) is None
    assert census._num(True) is None              # bool is not a quantity


def test_census_agrees_with_the_runtime_advisory_on_parkphys():
    """``park_macro_3d_688_parkphys`` is the corpus's one true positive, and the
    census prediction must equal the number the advisory actually printed when
    that case was run (``beta = eps*nu_lu*coefDarcy_lu = 360``, worst drag-bearing
    cell (8, 15, 15)) -- host yaml vs device-side read, one quantity, two paths."""
    rec = census.analyse(CONFIGS / "park_macro_3d_688_parkphys.yaml")
    assert rec["verdict"] == "speaks", rec["notes"]
    assert abs(rec["beta"] - 360.0) < 1.0, rec      # 0.4 * 0.015 * 6e4
    assert rec["worst_zone"] == "particle"


def test_darcy_high_leg_is_bucketed_as_implicit_channel_not_unknown():
    """``park_macro_3d_688_parkphys2`` differs from its sibling only in
    ``porousModel: darcy-high``, which the probe MEASURED as the Pade map.  The
    advisory is structurally blind to it (PORO_MODEL gate), so "undecidable"
    would be a lie: nothing is unknown, the channel is simply not this one."""
    rec = census.analyse(CONFIGS / "park_macro_3d_688_parkphys2.yaml")
    assert rec["verdict"] == "implicit-channel", rec["notes"]
    assert rec["beta"] is None


def test_driver_composed_coefficient_stays_a_named_blind_spot():
    """The pine_bed legs declare ``porousMedia.model: darcy`` but no coefficient:
    the driver script writes ``coefDarcy`` per zone, so no host-only census can
    bound beta.  They must be filed as undecidable (visible), never as silent
    (an all-clear the tool did not earn)."""
    rec = census.analyse(CONFIGS / "pine_bed_3d_A_base.yaml")
    assert rec["verdict"] == "undecidable", rec["notes"]
    assert any("driver script" in n for n in rec["notes"]), rec["notes"]


def test_silent_bucket_never_hides_an_edge_crossing():
    """Self-consistency of the bucket split over the whole tracked corpus:
    every config the census can decide on is filed by the same comparison the
    advisory makes, so a future refactor of the verdict logic cannot quietly
    move an above-edge case into "silent"."""
    edge = census.EDGE_DEFAULT
    records = [census.analyse(p) for p in census.tracked_configs()]
    decided = [r for r in records if r["beta"] is not None]
    assert decided, "census reads nothing -- it is broken, the corpus is not"
    for r in decided:
        assert (r["verdict"] == "speaks") == (r["beta"] >= edge), r
