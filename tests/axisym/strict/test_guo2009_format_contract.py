"""The axisymmetric flow format is no longer a selector: strict is unconditional.

Historic contract (removed): ``set_strict_flow(True)`` selected the strict
transformed Guo 2009 family and refused SLBM, because SLBM stores no
directional populations.  The selector key (``basic.flowFormat``) and the
setters are gone; these legs pin the residual capability surface instead —
nothing can pick a format, AB/AA report strict, and SLBM (the one model
without directional populations) reports non-strict.  The tombstone setters
still name the removal, and the read-only property refuses assignment.
"""

import pytest

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL


def _solver(streaming, collision=COLLISION_MODEL.BGK, **kwargs):
    extra = dict(kwargs)
    if streaming == STREAMING_MODEL.AA:
        extra.setdefault("single_buffer_aa", True)
    return LBM2DAxialSolver(Lx=7.0, Ly=8.0, nz=8, dx=1.0, dt=1.0,
                            streaming_model=streaming,
                            collision_model=collision, **extra)


def test_format_selector_is_gone_everywhere():
    """No caller can pick a format any more: the three setters are absent.

    R86 flip: the leg used to assert ``set_strict_flow(True)`` raises on SLBM;
    now the setter itself must not exist, and the property carries the fact.
    """
    s = _solver(STREAMING_MODEL.AB)
    assert not hasattr(s, "set_strict_flow"), (
        "the format selector is supposed to be deleted, not re-added")
    assert not hasattr(s, "set_guo2009_flow")
    assert not hasattr(s, "set_scalar_stream_mode")
    assert s.strict_flow is True


def test_guo2009_slbm_reports_no_strict_format():
    """SLBM stores no directional populations, so ``strict_flow`` is False."""
    s = _solver(STREAMING_MODEL.SLBM)
    assert not hasattr(s, "set_strict_flow")
    assert s.strict_flow is False


def test_guo2009_tombstones_name_the_removal():
    """The two remaining format setters are raise-only tombstones that name
    the removal and tell the caller to delete the call (they no longer mention
    ``basic.flowFormat`` — that key is rejected by the loader now, see
    ``tests/axisym/test_ax_config_flow_format.py``)."""
    s = _solver(STREAMING_MODEL.AB)
    for tombstone in ("set_plain_flow", "set_zhou2008_flow"):
        assert hasattr(s, tombstone), f"{tombstone} tombstone disappeared"
        with pytest.raises(ValueError, match="removed"):
            getattr(s, tombstone)(True)
        with pytest.raises(ValueError, match="exactly one format"):
            getattr(s, tombstone)(True)


def test_strict_flow_is_a_read_only_property():
    """Tests must read the format, never write it (the loader owns the value)."""
    s = _solver(STREAMING_MODEL.AB)
    with pytest.raises(AttributeError):
        s.strict_flow = False
    assert s.strict_flow is True


@pytest.mark.parametrize("streaming", [STREAMING_MODEL.AB, STREAMING_MODEL.AA])
def test_guo2009_mrt_compatibility_is_available_for_population_models(streaming):
    """MRT + stored populations stays legal; only SLBM is non-strict."""
    s = _solver(streaming, collision=COLLISION_MODEL.MRT)
    assert s.strict_flow is True
    assert not hasattr(s, "set_strict_flow")
