"""``thermalPropertiesSolid.shapeFactor`` is an LBM2D-only knob -- say so by name.

This is the 2D/3D mirror of the LBM_ax ``_MODEL_ATTRS`` rule ("setter 写入名必须
逐字登记"): a name written in one place and read in another can land on a
*different* object, and nothing complains.  ``shapeFactor`` was the worst case
in the repo because two same-named storages existed per format:

    TemperatureSolid.shapeFactor   <- written by ``set_solid_shape_factor``,
                                      read by ``LBM2D/_thermal.py`` conduction
    solver-level ``self.shapeFactor`` <- written by *nobody*, read by the two
                                         gas-solid exchange lines (AB + AA)

so the exchange coefficient silently multiplied by a permanently-1.0 twin, and
LBM3D / LBM_ax carried storage with no reader *and* no setter -- the loader's
call died as a bare ``AttributeError`` that named no mechanism (the ax twin was
worse: never initialised, so it read ``0.0``).

The cleanup removed the unread twins and made the remaining contract explicit:
``SharedIOMixin`` refuses the setter for every format, ``LBM2D/_io.py``
overrides it to write ``TS.shapeFactor``.  ``_config_loader`` only reaches the
setter when the key differs from 1.0, and no config in ``configs/`` sets it --
so the refusal is *not* a regression for any archived leg, it is the guard that
keeps the next person from writing ``shapeFactor: 1.5`` into a 3D case and
getting an silently-unused number.

Raise legs and their paired accept legs (AGENTS: "raise 腿必须配同族的 accept
腿", or a guard written to reject the incomplete form also rejects the
complete one):

    refusal        3D / ax mixin -> NotImplementedError, message names the owner
    override       LBM2D resolves to a *different* function than the mixin
    conduction     pinned by tests/scalar/test_lbm2d_rosseland.py (``cond x
                   shapeFactor``, radiative term additive on top)
    neutral-at-1.0 pinned by scripts/experiments/lbm2d_shape_factor_probe.py
                   (hash leg, run on both trees)

Pure Python: no Taichi, no JIT, so this runs in the default ``-m 'not slow'``
lane.
"""

from __future__ import annotations

import pytest

from LBM.common._shared_io import SharedIOMixin


class _ThreeDStub(SharedIOMixin):
    """Only the mixin is needed: the refusal never touches a field."""

    def __init__(self):
        self.calls = 0


def test_mixin_refuses_by_name():
    """A format with no kernel reader must raise, not accept the value."""
    stub = _ThreeDStub()
    with pytest.raises(NotImplementedError) as exc:
        stub.set_solid_shape_factor(1.5)
    msg = str(exc.value)
    # The message has to be actionable: name the format that *does* support it
    # and name the key the user wrote.
    assert "LBM2D" in msg
    assert "shapeFactor" in msg
    assert "_ThreeDStub" in msg  # type(self).__name__, so the raise is attributable
    assert stub.calls == 0


def test_lbm2d_overrides_the_refusal():
    """The 2D override must actually win the MRO, not sit next to the refusal.

    If someone re-orders the bases of ``LBM2DInput`` so that ``SharedIOMixin``
    comes first, every 2D case with a shape factor would start raising -- and
    that is exactly the wiring mistake this pin exists to catch.
    """
    from LBM.LBM2D._io import LBM2DInput

    assert LBM2DInput.set_solid_shape_factor is not SharedIOMixin.set_solid_shape_factor
    mro = LBM2DInput.__mro__
    assert mro.index(LBM2DInput) < mro.index(SharedIOMixin)


def test_3d_and_ax_resolve_to_the_refusal():
    """The other two formats must land on the mixin's raise.

    A re-added ``shapeFactor`` storage with its own silent setter would pass
    ``hasattr`` and fail this pin -- which is the point: storage without a
    reader is the defect, not the fix.
    """
    from LBM.LBM3D._io import LBM3DInput

    assert LBM3DInput.set_solid_shape_factor is SharedIOMixin.set_solid_shape_factor

    LBM_ax_io = pytest.importorskip("LBM.LBM_ax._io")
    assert LBM_ax_io.AxialInput.set_solid_shape_factor is (
        SharedIOMixin.set_solid_shape_factor
    )


def test_no_unread_shape_factor_storage():
    """The dead twins must stay deleted.

    ``LBM2DBase`` / ``LBM3DBase`` / ``AxialLBMBase`` used to allocate a
    solver-level ``shapeFactor`` that nothing wrote.  They are *instance*
    attributes created inside the initialiser, so a class-level ``hasattr``
    would be vacuously true; the cheapest check that needs no Taichi instance
    is the allocation statement itself in that method's source.  Match the
    assignment, not the bare name -- the initialisers now carry comments that
    *explain* the deletion and mention the old name on purpose.
    """
    import inspect

    from LBM.LBM2D._core import LBM2DBase
    from LBM.LBM3D._core import LBM3DBase

    for cls in (LBM2DBase, LBM3DBase):
        src = inspect.getsource(cls._init_lattice)
        assert "self.shapeFactor = ti.field" not in src, cls.__name__

    from LBM.LBM_ax._core import AxialLBMBase

    src = inspect.getsource(AxialLBMBase._init_scalar_placeholders)
    assert "self.TS_shapeFactor = ti.field" not in src

    # Accept side of the same contract (AGENTS: a raise leg without its accept
    # leg drifts into rejecting the *complete* form): the one storage that must
    # keep existing, with its reader still multiplying by it.
    from LBM.LBM2D._thermal import TemperatureSolid

    assert "self.shapeFactor = ti.field" in inspect.getsource(TemperatureSolid.__init__)
    assert "kappa *= self.shapeFactor[None]" in inspect.getsource(
        TemperatureSolid.conductivity
    )
