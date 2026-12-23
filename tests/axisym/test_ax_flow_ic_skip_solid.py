"""Regression: LBM_ax flow initial-condition with skipSolid (develop 6b64be7c).

``_load_flow_ic`` builds its fluid-cell keep-mask from
``lb.v.to_numpy().shape[:3]``.  The ax solver stores ``v`` as a Taichi
*vector* field on an (nr, nz) grid, so ``to_numpy()`` returns ``(nr, nz, 3)``:
``shape[:3]`` mistook the velocity-component axis for a grid axis and
``keep &= ~solid_mask`` crashed with a broadcast error (``(33,32,3)`` vs
``(33,32)``) for EVERY ax config with a flow IC — a develop-merge regression
(skipSolid default-on) that no test caught because skipSolid had zero test
coverage.  2D/3D ``v.to_numpy()`` is (nx, ny, nz, 3) so their ``shape[:3]``
happened to be the grid shape; the fix routes the mask through
``_field_mask_shape`` (2D/3D behaviour unchanged, ax fixed).
"""
import logging

import numpy as np
import pytest

from LBM.app import _load_flow_ic

_LOG = logging.getLogger("test_ax_flow_ic")
_LOG.addHandler(logging.NullHandler())


class _StubField:
    """Minimal numpy-backed stand-in for a Taichi field."""

    def __init__(self, arr):
        self._arr = np.asarray(arr)

    def to_numpy(self):
        return self._arr

    def fill(self, val):
        self._arr[...] = val


class _StubSolver:
    """Duck-typed solver exposing exactly what _load_flow_ic touches."""

    def __init__(self, shape_2d, vec_axis=True):
        self.v = _StubField(np.zeros(tuple(shape_2d) + ((3,) if vec_axis else ())))
        self.rho = _StubField(np.ones(shape_2d))
        self.solid = _StubField(np.zeros(shape_2d))
        self.porous_fraction = None
        self.init_calls = []

    def init_field(self, field, arr):
        self.init_calls.append((field, np.array(arr, copy=True)))


def _ax_solver(nr=8, nz=6):
    s = _StubSolver((nr, nz))
    # _field_mask_shape's ax marker: r_field + nr/nz attributes.
    s.r_field = np.arange(nr) + 0.5
    s.nr, s.nz = nr, nz
    return s


def test_ax_flow_ic_uniform_velocity_with_solid_mask():
    """skipSolid path must not crash on ax's (nr, nz, 3) v layout."""
    lb = _ax_solver(nr=8, nz=6)
    lb.solid._arr[2, 3] = 1.0
    lb.solid._arr[5, 1] = 1.0
    ic = {"flow": {"rho": 1.0, "velocity": [0.1, 0.0, 0.0], "skipSolid": True}}

    _load_flow_ic(ic, lb, _LOG)

    assert len(lb.init_calls) == 1
    field, arr = lb.init_calls[0]
    assert field is lb.v
    assert arr.shape == (8, 6, 3)
    assert np.all(arr[2, 3] == 0.0), "solid cell must keep v=0 (skipped)"
    assert np.all(arr[5, 1] == 0.0), "solid cell must keep v=0 (skipped)"
    mask = np.ones((8, 6), dtype=bool)
    mask[2, 3] = mask[5, 1] = False
    assert np.all(arr[mask] == [0.1, 0.0, 0.0]), "fluid cells must receive the IC velocity"


def test_ax_flow_ic_zero_velocity_skips_mask_entirely():
    """skipSolid: false + no porous: v.fill fast path (no init_field call)."""
    lb = _ax_solver()
    ic = {"flow": {"rho": 1.0, "velocity": [0, 0, 0], "skipSolid": False}}

    _load_flow_ic(ic, lb, _LOG)

    assert lb.init_calls == []
    assert np.all(lb.v.to_numpy() == 0.0)
    assert np.all(lb.rho.to_numpy() == 1.0)


def test_ax_flow_ic_velocity_field_rejected():
    """ax has no x/y/z expression semantics — must fail loudly, not silently."""
    lb = _ax_solver()
    ic = {"flow": {"rho": 1.0, "velocity": [0, 0, 0],
                   "velocityField": "0.1 * sin(pi * y)"}}

    with pytest.raises(ValueError, match="velocityField"):
        _load_flow_ic(ic, lb, _LOG)


def test_planar_flow_ic_mask_shape_unchanged():
    """2D-shaped solvers ((nx,ny,1) masks, (nx,ny,1,3) v) keep working."""
    s = _StubSolver((10, 8, 1))
    s.nx, s.ny, s.nz = 10, 8, 1
    s.solid._arr[1, 1, 0] = 1.0
    ic = {"flow": {"rho": 1.0, "velocity": [0.2, 0.0, 0.0], "skipSolid": True}}

    _load_flow_ic(ic, s, _LOG)

    assert len(s.init_calls) == 1
    _, arr = s.init_calls[0]
    assert np.all(arr[1, 1, 0] == 0.0)
    assert np.all(arr[0, 0, 0] == [0.2, 0.0, 0.0])
