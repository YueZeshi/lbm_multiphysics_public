"""``basic.stefanFlow`` / ``stefanFlowVelocity`` are RETIRED and have NO legal value.

Same retirement shape as ``pyroMassSourceTCalib`` (see
``test_ax_pyro_mass_tcalib.py``, which this file mirrors): the keys stay in the
loader whitelist so they fail LOUDLY and by name, instead of sliding into the
generic unknown-key path that says nothing about why the knob died.

Why it died, in one line each (all measured; full reasoning in the retirement
record ``tests/docs/experiments/gas_expulsion_carrier_2026-10-12.md`` -- the
loader's pointer to it, and the retirement DATE, were stripped in the 2026-11-01
banner-cleanup, so this docstring and these legs are the pointers now):

* it moves the same physics as the volume-source projection, which over
  1200-s anchor legs read te10/te50/te90/char within 0.12-0.28 % and the flow
  field identical to 6 significant figures -- against an OF gap of +5.2 % on
  te50 at 688 K;
* its magnitude cannot reach the gap: the volatile efflux is 0.057 lu against a
  0.05 lu inlet, and convection is only ~17 % of the incident heat here;
* its premise needed re-derivation -- ``solid`` has a gradient only in the
  surface layer, so ``A_exit = r*|grad solid|`` is not an outlet area for the
  gas produced in the interior, which is most of it;
* zero configs declared it, zero gates, no conservation gate, the 0.1 lu clamp
  uncalibrated against a ~0.17 lu true peak, and its production-leg result was
  never filled in.

The REQUIREMENT (expel the produced gas) stays open; only this carrier is
retired.  These legs exist so that "retired" means it cannot quietly come back
on a default lane nobody exercises.
"""
import logging

import pytest

from LBM.config._config_loader import load_axis_closures


def _bare_ax():
    """A minimal strict ax solver; the loader only needs the surface it touches."""
    import taichi as ti

    from LBM.LBM_ax import LBM2DAxialSolver
    from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

    ti.init(arch=ti.cpu)
    s = LBM2DAxialSolver(
        Lx=1.0, Ly=1.0, nz=4, dx=1.0, dt=1.0,
        isThermal=False, isChemical=False,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK,
    )
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.wall, BC_FLOW.wall]
    s.set_BCs(s.bc)
    return s


@pytest.mark.parametrize("key", ["stefanFlow", "stefanFlowVelocity"])
@pytest.mark.parametrize("value", [True, False, 1, 0, 0.1, -1.0])
def test_the_config_key_is_refused_by_name(key, value):
    """Any VALUE raises -- including ``false``, which is what a config that was
    written to opt IN and later switched off would carry.  A refusal that only
    fired on ``true`` would leave that config loading silently."""
    s = _bare_ax()
    cfg = {"basic": {key: value}}
    with pytest.raises(ValueError) as exc:
        load_axis_closures(cfg, s, logging.getLogger("stefan_retired"))
    msg = " ".join(str(exc.value).split())
    assert f"basic.{key}" in msg
    assert "was retired" in msg, (
        "the raise must state the retirement verb; without it the key reads as a "
        f"generic bad value. Message:\n{msg}")
    assert "Drop the key" in msg, (
        f"the raise must tell the reader what to do with the key. Message:\n{msg}")


def test_the_refusal_names_the_requirement_and_the_measured_reason():
    """The message must say WHY it died, not only that it did.

    A bare "unknown key" tells the next person nothing and invites a re-implementation
    of the same dead premise.  This pins the three things a reader needs: the
    retirement verb, the measurement that killed it, and the fact that the need itself
    survives.  The retirement DATE is deliberately not pinned: the loader message is
    date-free since the 2026-11-01 banner-cleanup (R72), and a gate that demanded one
    would be asserting a field the repository removed.
    """
    s = _bare_ax()
    with pytest.raises(ValueError) as exc:
        load_axis_closures({"basic": {"stefanFlow": True}}, s,
                           logging.getLogger("stefan_retired"))
    msg = " ".join(str(exc.value).split())
    assert "was retired" in msg
    # the measurement that decided it
    assert "significant figures" in msg or "0.12" in msg or "0.3" in msg
    # the need is NOT retired, only this carrier
    assert "carrier is not chosen" in msg or "requirement" in msg


def test_the_refusal_is_specific_not_a_generic_unknown_key():
    """The key must stay RECOGNISED in order to be refused informatively.

    An unrecognised key goes down the generic "did you mean" path, which reads as
    a typo and loses the whole retirement record.  The loader keeps it in
    `_BASIC_KEYS` for exactly this reason.
    """
    s = _bare_ax()
    with pytest.raises(ValueError) as exc:
        load_axis_closures({"basic": {"stefanFlow": True}}, s,
                           logging.getLogger("stefan_retired"))
    msg = " ".join(str(exc.value).split())
    assert "stefanFlow" in msg
    assert "did you mean" not in msg.lower(), (
        "the key fell through to the generic unknown-key path, so it now reads "
        "as a typo instead of a retirement"
    )


def test_the_solver_no_longer_exposes_the_setters():
    """The Python API must be gone too, not just the keys.

    Keeping `set_stefan_flow` would let a script arm the path with no config
    change at all, and the retirement would be a naming convention.
    """
    s = _bare_ax()
    assert not hasattr(s, "set_stefan_flow"), (
        "set_stefan_flow still exists: the retirement is then only a naming "
        "convention and any script can arm the dead path"
    )
    assert not hasattr(s, "set_stefan_velocity"), (
        "set_stefan_velocity still exists: the clamp knob outlived its branch"
    )
    assert not hasattr(s, "_stefan_on"), (
        "_stefan_on still exists: the field outlived the kernel branch that read it"
    )
