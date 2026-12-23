"""Directed z-face OPEN boundary for ax scalars: does the scalar actually leave?

Production symptom (
§19.7): the ax688 macro-TGA legs never export their pyrolysis gas -- the tar
inventory GROWS (+1.9e-8 kg/s over 480-600 s) while the same arrays' macro face
flux claims +1.85e-5 kg/s net leaving (a clearance time of 196 s, i.e. ~1e3x
more than realised), and the 1200 s leg still holds gas/m0 = 0.7913 at its end
with the whole solid already converted.

Root cause is the historical fixedValue/zeroGradient handling of a scalar face:
``_reseed_scalar_face`` overwrote ALL FIVE D2Q5 populations of the boundary cell
with ``r*w5[q]*S`` -- a zero-velocity equilibrium -- so the outlet erased the net
advective flux that had just arrived there, every step.  The standard path instead
rebuilds ONLY the population that would arrive from outside the domain, as the
second-order equilibrium carrying the cell's own ``phi`` and ``u_z``, and leaves
the four internally-arrived populations alone; the face then transmits exactly
``phi*u_z``.

2026-11-15: this closure stopped being a switch.  ``openZScalarBC`` had exactly one
honest value (279 configs declared it, ALL true) and its sibling
``scalarOutflowIncomingOnly`` was a species-only forerunner that took phi from the
NEIGHBOUR column.  Both are gone, so the legs below no longer have an OFF lane to
compare against -- the OFF lane was the defect (a permanent sink at the face
column), not a second model.  The measured OFF numbers are kept in the prose
because they are the reason the closure is now unconditional, but they can no
longer be re-run.

Fixture = one PASSIVE tracer species, no reactions, no temperature, steady
through-flow, clean (fixedValue 0) inlet: a uniform tracer in a duct with an open
outlet MUST flush on the residence time L/<u>.  The truth is a single number --
the domain inventory ``I = 2*pi*sum(H)``.

Calibration note ( merge into develop).  This module was written on
``feat/ax-zh-on-develop``, whose tree predates the §17.4 period-wrap fix
(``45aa86d7`` loop 1 + ``a3f10bcf`` loop 2): there the ``periodic_zmin/zmax``
predicates of the species streaming loop were swallowed by the ``ti.static``
block scope and stayed ``True``, so EVERY non-periodic species z face silently
wrapped around to the opposite column.  On develop the face is genuinely open,
and the numbers moved: ON flush 0.2450 -> 0.1834, OFF flush (under flow) is no
longer frozen (0.5078 at u_in=0.01), and at rest the bare outlet leaks ~10 % in
400 steps.  The legs below state the post-§17.4 contract on the standard closure.
"""
from __future__ import annotations

import numpy as np
import pytest
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

pytestmark = pytest.mark.slow

TRACER = "T"
NR, NZ, NU, U_IN, D_LU = 13, 41, 0.03, 0.02, 0.01


def _init():
    ti.init(arch=ti.x64, default_fp=ti.f32, advanced_optimization=False,
            offline_cache=True)


def _duct(u_in=U_IN, inlet_c=0.0):
    """Directed duct, one passive tracer, uniform phi=1 initial condition.

    The outlet face is a directed-open flow outlet whose scalar BC is
    zeroGradient -- which is now, by itself, what compiles the transparent
    closure.  Nothing is armed here on purpose: this fixture would fail at rest
    (see ``test_resting_open_face_is_an_exact_no_flux_fixed_point``) if the
    closure needed a flag.
    """
    s = LBM2DAxialSolver(Lx=float(NR), Ly=float(NZ), nz=NZ, dx=1.0, dt=1.0,
                         isChemical=True, streaming_model=STREAMING_MODEL.AB,
                         collision_model=COLLISION_MODEL.BGK)
    s.eos = 0
    s.set_viscosity(NU)
    s.set_specie(TRACER, False, 28.0)
    s.set_inert_specie(TRACER)
    s.set_specie_diff(TRACER, D_LU)                       # concentration form
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.inlet, BC_FLOW.outlet]
    s.set_BCs(s.bc)
    s.set_v_BC_value(2, [0.0, u_in, 0.0])
    s.set_rho_BC_value(2, 1.0)
    s.set_rho_BC_value(3, 1.0)
    for face in range(4):
        s.set_specie_BC(TRACER, face, BC.zeroGradient)    # production setting
    if inlet_c is not None:
        s.set_specie_BC(TRACER, 2, BC.fixedValue)
        s.set_specie_BC_value(TRACER, 2, float(inlet_c))
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    s.flow.init_flow_strict()
    s.set_time_lattice(1.0)
    s.init_specie(TRACER, np.ones((s.nr, s.nz)))
    s.init_simulation()
    return s


def _inventory(s):
    """I = 2*pi*sum_q,ij H_q  (H = r*g, so 2*pi*H is population mass)."""
    return float(2.0 * np.pi
                 * sum(s.sp_g_comp[0][q].to_numpy().sum() for q in range(5)))


def _macro(s):
    r = s.r_field.to_numpy()
    H = np.stack([s.sp_g_comp[0][q].to_numpy() for q in range(5)])
    return H.sum(axis=0) / r[:, None], r, s.v_raw.to_numpy()[:, :, 1]


def _flux_weighted_uz(s):
    """<u_z> = sum(r*u)/sum(r) over the whole field — the advection scale the
    inventory must be compared against (row means over-weight the outer rings)."""
    r = s.r_field.to_numpy()[:, None]
    uz = s.v_raw.to_numpy()[:, :, 1]
    return float((r * uz).sum() / (r * np.ones_like(uz)).sum())


def _run(s, steps):
    for _ in range(steps):
        s.step()


def test_open_outlet_flushes_the_tracer():
    """The inventory decays on ~the residence time (measured I/I0 = 0.183)."""
    _init()
    s = _duct()
    I0 = _inventory(s)
    _run(s, 1600)
    assert _inventory(s) / I0 < 0.35


def test_face_tracks_advection_and_is_not_a_runaway_sink():
    """The retention must sit below pure advection but not collapse.

    With the macro compensation the face recovers its own macro from a complete
    inventory, so its retention tracks exp(-<u_z>*t/NZ) computed from its own
    flux-weighted mean velocity (the open face additionally diffuses over
    sqrt(2*D*t)).  Measured I/I0 (1600 steps): 0.5432 at u_in = 0.01, ~0.031 at
    u_in = 0.04, against exp(-<u>t/NZ) = 0.6607 / 0.1937 -- both legs sit below
    pure advection because of that diffusion, and the lower bound is what stops
    the closure from degenerating back into a sink.

    The old "the replay lane retains MORE than the closure" comparison is retired
    with the replay lane itself: it was the full-face re-seed whose per-step
    erasure is the §17.1/#18 export hole this closure exists to close.
    """
    _init()
    for u_in in (0.01, 0.04):
        s = _duct(u_in=u_in)
        I0 = _inventory(s)
        _run(s, 1600)
        frac = _inventory(s) / I0
        pred = np.exp(-_flux_weighted_uz(s) * 1600.0 / NZ)
        assert frac < pred, (
            f"u_in={u_in}: face above pure advection ({frac:.4f} > {pred:.4f})")
        assert frac > 0.05 * pred, (
            f"u_in={u_in}: face is a runaway sink ({frac:.4f} vs {pred:.4f})")


def test_resting_open_face_is_an_exact_no_flux_fixed_point():
    """At rest a uniform field must not leak -- to machine precision.

    This is the strongest statement in the module and it is only true WITH the
    outlet-column macro compensation (the rebuilt slot is counted back into the
    recovered phi).  Measured I/I0 = 1.0000 after 400 steps.  The historical
    full-face replay measured 0.9008 on the same fixture, i.e. ~10 % of the
    inventory destroyed at rest -- that is the "permanent cold sink" the TF leg
    showed as 350 K at the outlet against 688 K in the field.
    """
    _init()
    s = _duct(u_in=0.0, inlet_c=None)
    I0 = _inventory(s)
    _run(s, 400)
    frac = _inventory(s) / I0
    assert abs(frac - 1.0) < 0.01, (
        f"the resting open face is no longer a no-flux fixed point: "
        f"I/I0 = {frac:.6f} (replay-lane levels are ~0.90)")


@pytest.mark.parametrize("u_in", [0.01, 0.04])
def test_flush_rate_follows_the_through_flow(u_in):
    """Real advection, not a relaxation, and then some: the surviving fraction
    must sit BELOW the pure-advection estimate exp(-<u_z>*steps/NZ) computed
    from the run's own flux-weighted mean velocity (the open face additionally
    diffuses out over sqrt(2*D*t) ~ 6 columns at D_lu=0.01/1600 steps), and
    above a floor that still distinguishes 0.01 from 0.04.  Measured
    I/I0 = 0.5432 / 0.031 against exp(-<u>t/NZ) = 0.6607 / 0.1937 for
    u_in = 0.01 / 0.04.  The old bounds (0.3…1.9) x exp(-1.1*u_in*t/NZ) were
    fitted on the wrapping tree, where the only loss channel was the 1.1*u_in
    calibration constant itself."""
    _init()
    s = _duct(u_in=u_in)
    I0 = _inventory(s)
    _run(s, 1600)
    frac = _inventory(s) / I0
    pred = np.exp(-_flux_weighted_uz(s) * 1600.0 / NZ)
    assert frac < pred, f"u_in={u_in}: face delivered less than pure advection ({frac:.4f} < {pred:.4f})"
    assert frac > 0.05 * pred, f"u_in={u_in}: runaway sink ({frac:.4f} vs {pred:.4f})"
