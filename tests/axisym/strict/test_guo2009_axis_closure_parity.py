"""Axis-closure keys are path-scoped: strict Guo2009 population paths only.

Parity closure of the handover (``set_wall_mass_projection``
docstring: "AA/SLBM have no projection — four-format parity pending").
The resolution is representational, not implementational:

- SLBM stores no directional populations (blended-density scheme, macro
  velocity-override BCs, no implicit Darcy solve) — there is no NEES stamp
  to project and no drag-velocity seed to compensate.
- plain (Zhou2008) closes the wall with exact halfway bounce-back (mass
  conserving by construction) and its force law has no porous drag at all.

On those paths ``dragSeedCompensation``, ``wallMassProjection`` and
``darcyExactIntegrator`` would silently no-op, which violates the
no-silent-degradation convention, so the setters reject them (ValueError)
and accept only strict AB/AA.  ``darcyExactIntegrator`` joined the table on when it was (briefly) the production default: a key that is ON
without anyone arming it must still be refused on a path that cannot honour it
(otherwise the default would silently describe a drag law plain does not
have — an implicit Darcy solve is exactly what plain's force law lacks).
The default was reverted to the algebraic solve the same day (the
pre-registered ladder judged the flip not shippable, report
```` §6/§11), but the
path-scoping contract stays: the key must still be refused on plain/SLBM
whatever direction the default sits in.
"""

import pytest

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL

# setter → (config key named in the rejection message, field it arms)
KEYS = {
    "set_drag_seed_compensation": ("dragSeedCompensation",
                                   "_drag_seed_compensation"),
    "set_wall_mass_projection": ("wallMassProjection", "_wall_mass_projection"),
    "set_drag_exact_integrator": ("darcyExactIntegrator", "_drag_exact_expint"),
}


def _solver(streaming, *, plain=False, strict=False):
    kwargs = {}
    if streaming == STREAMING_MODEL.AA:
        kwargs["single_buffer_aa"] = True
    s = LBM2DAxialSolver(Lx=7.0, Ly=8.0, nz=8, dx=1.0, dt=1.0,
                         streaming_model=streaming,
                         collision_model=COLLISION_MODEL.BGK, **kwargs)
    if plain:
        s.set_plain_flow(True)
    if strict:
        # The flow-format selector was removed: strict is unconditional on the
        # population-storing models (AB/AA), while SLBM stores no directional
        # populations and therefore reports a non-strict format.  It is no
        # longer a setter refusal — the capability is a read-only property.
        assert s.strict_flow is (streaming != STREAMING_MODEL.SLBM)
    return s


_WIP = pytest.mark.skip(reason="WIP: ax 非 AB+BGK 组合（AA/MRT/SLBM）暂不支持—— 2026-09-20 决策，仅 AB+BGK 为受支持组合")


@pytest.mark.parametrize(
    "streaming,fmt,accepted",
    [
        # The plain-f Zhou2008 format was removed, so the "refused
        # because it is not a strict population path" leg moved to SLBM — the
        # one remaining streaming model that stores no directional populations.
        (STREAMING_MODEL.SLBM, "strict", False),
        (STREAMING_MODEL.AB, "strict", True),
        pytest.param(STREAMING_MODEL.AA, "strict", True, marks=_WIP),
    ],
)
@pytest.mark.parametrize("key", list(KEYS))
def test_closure_key_scoped_to_strict_population_path(streaming, fmt, accepted, key):
    s = _solver(streaming, strict=True)
    cfg_key, flag = KEYS[key]
    if accepted:
        setter = getattr(s, key)
        # Arm the OPPOSITE of the current value: a leg that only ever wrote
        # `True` would pass on a setter that silently no-ops, which is exactly
        # the failure mode this table exists to catch.  It is also immune to
        # the default's direction — `darcyExactIntegrator` was flipped ON and
        # reverted to the algebraic map within one day, and a hard-coded
        # `setter(True)` would have been a tautology in the first tree and a
        # false claim in the second.
        before = getattr(s, flag)
        setter(not before)
        assert getattr(s, flag) is (not before)
        setter(before)
        assert getattr(s, flag) is before
    else:
        with pytest.raises(ValueError, match=cfg_key):
            getattr(s, key)(not getattr(s, flag))


def test_drag_exact_integrator_default_is_the_algebraic_map():
    """A bare strict solver keeps the archived algebraic implicit Darcy solve.

    `darcyExactIntegrator` OFF is the shipping default (introduced; promoted by user ruling, then reverted the same day when the
    pre-registered ladder G2 went red — see
     §6/§11).
    This leg reads the default rather than arms it, so the direction of the
    default is a recorded claim with a gate instead of a comment: archived
    algebraic-lane readings (§34/§35 leg tables, the β census, every NaN step
    number in the interface/eigenmode reports) reproduce without any pin only
    while this stays true.
    """
    s = _solver(STREAMING_MODEL.AB, strict=True)
    assert s._drag_exact_expint is False, (
        "缺省不再是代数隐式映射 ⇒ 本分支归档的 P6/P7 表、census 与所有"
        "「缺省腿 = 代数腿」读数要重新标定；改它须经报告 §6 的预登记阶梯"
        "重新判过/判负，不是顺手改旗标")


def test_rejection_message_names_the_path_and_remedy():
    """The refusal has to say WHICH path refused and what to do about it.

    SLBM is the one streaming model left that the closure keys cannot serve (it
    stores no directional populations), so it carries the "refused" leg that
    plain used to carry.
    """
    s = _solver(STREAMING_MODEL.SLBM, strict=True)
    with pytest.raises(ValueError, match="streaming"):
        s.set_wall_mass_projection(True)
