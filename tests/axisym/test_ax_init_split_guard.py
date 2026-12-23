"""Regression guard for the ``_init_params`` / ``_init_async_streams`` split. (develop-sync hotfix): the gitee/develop perf refactor (43e83753,
"CPU-GPU performance optimizations") inserted ``_init_async_streams``' ``def``
in the MIDDLE of ``_init_params``' body -- right after the INCOMPRESSIBLE eos
note -- so the whole tail of ``_init_params`` (eos, the enum validation of
``collision_model`` / ``streaming_model`` / ``single_buffer_aa``, the MRT rate
fields, the pyro flags, ...) silently became ``_init_async_streams``' body.
Those three names are parameters of ``_init_params``, not of
``_init_async_streams``, so every ax construction died with
``UnboundLocalError: cannot access local variable 'collision_model'`` at the
``collision_model is None`` validation.  Caught on the merged tree by
``tests/flow/test_velocity_profile_inlet.py`` (both ax legs); 2D/3D were
unaffected -- their refactor split differently (verified by construction
smoke on the same tree).

The fix relocated the 28-line method to after ``_init_params``, where it was
meant to be.  ``__init__`` calls ``_init_params -> _init_async_streams ->
_init_fields``, so the tail still runs before ``_init_fields`` exactly as
before; only the async setup moves from before-the-tail to after-it, and it
touches nothing but ``_async_mgr`` / ``_enable_async`` (read nowhere in the
tail), so the effective construction order is unchanged.

These gates pin the split both **semantically** (the validation still coerces
a raw int to the enum and still rejects an unknown one) and **structurally**
(the validation lives in ``_init_params`` and the async method stays a
CUDA-only opt-in).  The structural gate is the one with teeth against this
exact failure mode: a mid-body ``def`` insertion is invisible to
``compileall`` and to every behavioural test that happens to construct with
the default BGK -- only the source-location check sees it.
"""
import inspect

import pytest

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.LBM_ax._core import AxialLBMBase
from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL

_NR, _NZ = 15, 40


def _make_ax(collision_model=COLLISION_MODEL.BGK, **kw):
    """The smallest AB/BGK fixture: same shape the integration gate uses."""
    base = dict(
        Lx=float(_NR - 1), Ly=float(_NZ), nz=_NZ, dx=1.0, dt=1.0,
        isThermal=False, streaming_model=STREAMING_MODEL.AB,
        collision_model=collision_model, single_buffer_aa=False,
    )
    base.update(kw)
    return LBM2DAxialSolver(**base)


def test_ax_construction_coerces_the_collision_model_enum():
    """MRT must survive construction as an enum, not crash and not silently
    fall back to BGK (the else-branch of the displaced validation)."""
    s = _make_ax(collision_model=COLLISION_MODEL.MRT)
    assert s.collision_model == COLLISION_MODEL.MRT


def test_ax_construction_rejects_an_unknown_collision_model():
    with pytest.raises(ValueError, match="unknown collision model"):
        _make_ax(collision_model=99)


def test_ax_construction_keeps_the_tail_assignments():
    """The tail of _init_params must still run: eos, streaming model and the
    single-buffer contract are all assigned after the validation."""
    s = _make_ax()
    assert s.streaming_model == STREAMING_MODEL.AB
    assert s._single_buffer_aa is False
    assert s.eos is not None
    # the async method still initialises its own two fields (CPU -> inert)
    assert s._async_mgr is None
    assert s._enable_async is False


def test_enum_validation_lives_in_init_params_not_init_async_streams():
    """Structural tooth against the 43e83753 displacement, pinned directly."""
    async_src = inspect.getsource(AxialLBMBase._init_async_streams)
    for name in ("collision_model", "streaming_model", "single_buffer_aa"):
        assert name not in async_src, (
            f"{name} leaked into _init_async_streams -- the 43e83753 "
            "mid-body def insertion is back"
        )
    params_src = inspect.getsource(AxialLBMBase._init_params)
    assert "collision_model is None" in params_src
    assert "streaming_model is not None" in params_src
