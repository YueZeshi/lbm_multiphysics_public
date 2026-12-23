"""ax self-seeding: the lazy first step must reproduce the explicit ``init_simulation()``.

Two entry points seed the distribution lattices from the macroscopic fields:

  * ``init_simulation()``          — the config/runner path (called up-front),
  * ``tLattice == 0`` in ``step()`` — the standalone API path (CONTRIBUTING.md: "ax
    needs no init call").

They must be the *same statements in the same order*, otherwise a script case
and a yaml case that declare the same physics start from different populations.
This is a contract test, not an acceptance test: it says nothing about whether
the physics is right, only that the two seeding paths agree — so it is **not**
skipped for the WIP streaming combinations (the policy keeps
contract/rejection coverage for every format).

The AA-strict leg is the one this test exists for: before the AA
first-step block seeded only the D2Q9 flow lattice and never the D2Q5 scalars,
even though AA drives its temperature/species through the AB scalar pipeline.
A standalone AA thermal run therefore started from unseeded ``g``/``G`` — the
documented "temperature collapses to the floor" signature — while the runner
path (which calls ``init_simulation()``) was fine.
"""
from __future__ import annotations

import numpy as np
import pytest
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

pytestmark = pytest.mark.slow

_STEPS = 12


def _solver(streaming, strict_aa, *, init: bool):
    """Uniform, source-free, adiabatic thermal box on a zero-velocity flow.

    Identical construction for both paths; only the ``init`` flag decides
    whether the seeding happens up-front or inside the first ``step()``.
    """
    s = LBM2DAxialSolver(
        Lx=9.0, Ly=10.0, nz=10, dx=1.0, dt=1.0,
        isThermal=True, isChemical=False, streaming_model=streaming,
        collision_model=COLLISION_MODEL.BGK,
    )
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    for face in range(4):
        s.set_TF_BC(face, BC.zeroGradient)
        s.set_TS_BC(face, BC.zeroGradient)
    s.set_fluid_thermal_diff(0.02)
    s.set_solid_thermal_diff(0.02)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    s.solid.fill(0.0)
    s.TF_S.fill(0.35)
    s.TS_S.fill(0.35)
    if init:
        s.init_simulation()
    return s


def _fields(s):
    return {
        "rho": s.rho.to_numpy(),
        "TF_S": s.TF_S.to_numpy(),
        "TS_S": s.TS_S.to_numpy(),
    }


FORMATS = [
    pytest.param(STREAMING_MODEL.AB, False, id="ab"),
    pytest.param(STREAMING_MODEL.AA, True, id="aa_strict_guo2009"),
]


@pytest.mark.parametrize("streaming,strict_aa", FORMATS)
def test_lazy_first_step_matches_explicit_init(streaming, strict_aa):
    a = _solver(streaming, strict_aa, init=False)
    b = _solver(streaming, strict_aa, init=True)
    for _ in range(_STEPS):
        a.step()
        b.step()

    fa, fb = _fields(a), _fields(b)
    for name in fa:
        assert np.isfinite(fa[name]).all(), f"{name} not finite (lazy path)"
        np.testing.assert_allclose(
            fa[name], fb[name], rtol=0.0, atol=1e-6,
            err_msg=(f"{streaming.name}: lazy seeding diverges from "
                     f"init_simulation() in {name}"),
        )

    # Activity self-check: a frozen (or zeroed) field would make the two paths
    # agree trivially.  The scalar must have been seeded at all — with the D2Q5
    # distributions left unseeded, recovery pulls TF toward the floor instead.
    assert np.abs(fa["TF_S"] - 0.35).max() < 0.05, (
        f"{streaming.name}: TF left the seeded state by more than 0.05 — the "
        "trajectory is not the one the parity claim is about"
    )


def test_unseeded_scalars_would_fail_the_parity_gate():
    """Teeth: skipping the scalar seed must not pass silently.

    Reproduce the pre-fix AA behaviour on the AB pipeline: leave the D2Q5
    distributions unseeded and step.  The recovered temperature has to leave
    the seeded band.  Without this the parity test above could be satisfied by
    a fixture in which seeding is irrelevant.

    The pre-fix block was not "no seeding" - it seeded the flow lattice and
    skipped only the scalar one, so the reproduction has to disable exactly
    that half (the lazy ``tLattice == 0`` block would otherwise seed g/G and
    the probe would measure nothing).
    """
    s = _solver(STREAMING_MODEL.AB, False, init=False)
    s._seed_scalars_from_S = lambda: None
    for _ in range(_STEPS):
        s.step()
    tf = s.TF_S.to_numpy()
    assert np.abs(tf - 0.35).max() > 0.05, (
        "unseeded scalars tracked the seeded state — the parity fixture has "
        "no discriminating power (gate would be vacuous)"
    )
