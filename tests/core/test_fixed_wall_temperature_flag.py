"""Fixed-temperature wall cells (README 8.78): flag semantics and the config key (R16).

A ``geometry.<zone>.fixedWall: <K>`` key turns the solid cells of that zone into a Dirichlet
gas-temperature boundary: they stop solving the solid energy equation (heat capacity = infinite)
and are re-stamped every macro step. Two contracts are unit-testable without Taichi:

* ``LBM3D.set_fixed_wall_temperature`` -- which cells it flags (zone INTERSECT solid, minus the
  domain BC layer), what it stores, and that every malformed request raises (R16);
* ``app._load_fixed_wall_temperature`` -- the key is consumed once, only 3D, explicit Kelvin, one
  shared temperature, unknown zone raises.

Measured motivation (README 8.79): a "solid >= 1" flag ignored the zone, so the particle bed was
pinned to the wall temperature too, and the stamp ran BEFORE the BC tail so the zeroGradient scalar
face BC wrote 2,400 of the 9,600 flagged cells back to 305 K every step.
"""

from __future__ import annotations

import logging
import types

import numpy as np
import pytest

from LBM.app import _load_fixed_wall_temperature
from LBM.LBM3D._initialize import LBM3DInitialization


class _Field:
    """Minimal stand-in for a Taichi field: to_numpy / from_numpy / 0-d item access."""

    def __init__(self, data):
        self.data = np.asarray(data, dtype=float)

    def to_numpy(self):
        return self.data

    def from_numpy(self, array):
        self.data = np.asarray(array)

    def __getitem__(self, index):
        return float(self.data)

    def __setitem__(self, index, value):
        self.data = np.asarray(value, dtype=float)


class _Solver(LBM3DInitialization):
    """3D stand-in: only the fields the flag and the two guards touch."""

    def __init__(self, solid, wall=None, *, v_ref=250.0, v_scale=2050.0,
                 temperature=True, rhos=None):
        solid = np.asarray(solid, dtype=float)
        self.nx, self.ny, self.nz = solid.shape
        self.solid = _Field(solid)
        self.wall_mask = _Field(np.zeros_like(solid) if wall is None else wall)
        self.rhos = _Field(np.zeros_like(solid) if rhos is None else rhos)
        self.tol = 1.0e-12
        self.is_fixed_wall = _Field(np.zeros_like(solid))
        self.fixed_wall_temperature = _Field(0.0)
        self.TS = types.SimpleNamespace(v_ref=v_ref, v_scale=v_scale)
        self.temperature = temperature
        self.chemistry = False
        self._fixed_wall_count = 0
        self._fixed_wall_k = 0.0


def _cube(n=4):
    return np.zeros((n, n, n))


# ---------------------------------------------------------------- flag semantics

def test_mask_flags_only_its_own_solid_cells():
    solid = _cube()
    solid[1, 1, 1] = 1.0      # inside the zone -> flagged
    solid[2, 2, 2] = 1.0      # outside the zone -> must stay untouched (the particle bed)
    zone = _cube()
    zone[1, 1, 1] = 1.0
    solver = _Solver(solid)
    n = solver.set_fixed_wall_temperature(783.0, zone)
    assert n == 1
    flagged = solver.is_fixed_wall.to_numpy().astype(bool)
    assert flagged[1, 1, 1]
    assert not flagged[2, 2, 2]
    assert solver._fixed_wall_count == 1
    assert solver._fixed_wall_k == 783.0


def test_the_stamp_value_is_the_affine_image_of_the_wall_temperature():
    solid = _cube()
    solid[1, 1, 1] = 1.0
    solver = _Solver(solid)
    solver.set_fixed_wall_temperature(783.0)
    assert solver.fixed_wall_temperature[None] == pytest.approx((783.0 - 250.0) / 2050.0)


def test_the_domain_bc_layer_is_never_flagged():
    """A flagged cell on a face would be overwritten by the scalar face BC (README 8.79)."""
    solid = _cube()
    solid[0, 1, 1] = 1.0      # sits on the x = 0 boundary layer
    solid[1, 1, 1] = 1.0
    wall = _cube()
    wall[0, 1, 1] = 1.0
    solver = _Solver(solid, wall)
    assert solver.set_fixed_wall_temperature(783.0) == 1
    flagged = solver.is_fixed_wall.to_numpy().astype(bool)
    assert not flagged[0, 1, 1]
    assert flagged[1, 1, 1]


def test_a_zone_that_is_all_bc_layer_raises():
    solid = _cube()
    solid[0, 1, 1] = 1.0
    wall = _cube()
    wall[0, 1, 1] = 1.0
    with pytest.raises(ValueError, match="covers no solid cell"):
        _Solver(solid, wall).set_fixed_wall_temperature(783.0)


def test_mask_none_flags_every_solid_cell():
    solid = _cube()
    solid[1, 1, 1] = 1.0
    solid[2, 2, 2] = 1.0
    assert _Solver(solid).set_fixed_wall_temperature(783.0) == 2


def test_a_partial_solid_cell_is_not_pinned():
    solid = _cube()
    solid[1, 1, 1] = 0.52      # PLIC interface, not a wall
    with pytest.raises(ValueError, match="covers no solid cell"):
        _Solver(solid).set_fixed_wall_temperature(783.0)


# ---------------------------------------------------------------- loud failures (R16)

def test_a_mismatched_mask_shape_raises():
    with pytest.raises(ValueError, match="does not match the solid mask"):
        _Solver(_cube()).set_fixed_wall_temperature(783.0, np.zeros((2, 2, 2)))


@pytest.mark.parametrize("bad", [0.0, -5.0, float("nan"), float("inf")])
def test_a_non_positive_or_non_finite_temperature_raises(bad):
    solid = _cube()
    solid[1, 1, 1] = 1.0
    with pytest.raises(ValueError, match="positive Kelvin"):
        _Solver(solid).set_fixed_wall_temperature(bad)


def test_a_solver_without_temperature_refuses_the_flag():
    solid = _cube()
    solid[1, 1, 1] = 1.0
    with pytest.raises(ValueError, match="no temperature module"):
        _Solver(solid, temperature=False).set_fixed_wall_temperature(783.0)


# ---------------------------------------------------------------- guard exemption

def test_the_solid_density_guard_skips_flagged_cells():
    """A pinned wall carries no solid density by design -- it must not trip README 8.74.7."""
    solid = _cube()
    solid[1, 1, 1] = 1.0
    solid[2, 2, 2] = 1.0
    solver = _Solver(solid)          # rhos = 0 everywhere
    zone = _cube()
    zone[1, 1, 1] = 1.0
    solver.set_fixed_wall_temperature(783.0, zone)
    with pytest.raises(ValueError, match="carry no solid-phase density"):
        solver._require_solid_density_defined()   # the unflagged cell still fires
    solver.set_fixed_wall_temperature(783.0)      # flag everything solid
    solver._require_solid_density_defined()       # must not raise


# ---------------------------------------------------------------- config key

def _logger():
    return logging.getLogger("test_fixed_wall")


def _config(fixed_wall=783.0, zone="tube"):
    return {"geometry": {zone: {"type": "stl", "path": "x.stl", "fixedWall": fixed_wall}}}


def _geometry(solid):
    return {"tube": (np.asarray(solid, dtype=float), np.zeros_like(solid), np.zeros_like(solid))}


def test_the_loader_flags_the_zone_of_the_key():
    solid = _cube()
    solid[1, 1, 1] = 1.0
    solid[3, 3, 3] = 1.0
    solver = _Solver(solid)
    zone = _cube()
    zone[1, 1, 1] = 1.0
    _load_fixed_wall_temperature(_config(), solver, {"tube": (zone, zone, zone)}, _logger())
    flagged = solver.is_fixed_wall.to_numpy().astype(bool)
    assert flagged[1, 1, 1]
    assert not flagged[3, 3, 3]
    assert solver._fixed_wall_k == 783.0


def test_no_key_is_a_no_op():
    solver = _Solver(_cube())
    _load_fixed_wall_temperature({"geometry": {"tube": {"type": "stl"}}}, solver, {}, _logger())
    assert solver._fixed_wall_count == 0


def test_the_key_must_carry_a_plain_number():
    with pytest.raises(ValueError, match="plain Kelvin temperature"):
        _load_fixed_wall_temperature(_config("783"), _Solver(_cube()), _geometry(_cube()), _logger())
    with pytest.raises(ValueError, match="plain Kelvin temperature"):
        _load_fixed_wall_temperature(_config(True), _Solver(_cube()), _geometry(_cube()), _logger())


def test_a_non_positive_temperature_raises():
    with pytest.raises(ValueError, match="positive Kelvin"):
        _load_fixed_wall_temperature(_config(0.0), _Solver(_cube()), _geometry(_cube()), _logger())


def test_an_unknown_zone_raises():
    with pytest.raises(ValueError, match="geometry mask was not loaded"):
        _load_fixed_wall_temperature(_config(), _Solver(_cube()), {}, _logger())


def test_two_zones_must_agree_on_one_temperature():
    solid = _cube()
    solid[1, 1, 1] = 1.0
    solid[2, 2, 2] = 1.0
    config = {"geometry": {
        "tube": {"type": "stl", "fixedWall": 783.0},
        "shell": {"type": "stl", "fixedWall": 900.0},
    }}
    partner = _cube()
    partner[2, 2, 2] = 1.0
    with pytest.raises(ValueError, match="share one stamped temperature"):
        _load_fixed_wall_temperature(
            config, _Solver(solid), {"tube": (solid, solid, solid), "shell": (partner, partner, partner)},
            _logger(),
        )


def test_two_zones_with_the_same_temperature_share_one_mask():
    solid = _cube()
    solid[1, 1, 1] = 1.0
    solid[2, 2, 2] = 1.0
    config = {"geometry": {
        "tube": {"type": "stl", "fixedWall": 783.0},
        "shell": {"type": "stl", "fixedWall": 783.0},
    }}
    first = _cube()
    first[1, 1, 1] = 1.0
    second = _cube()
    second[2, 2, 2] = 1.0
    solver = _Solver(solid)
    _load_fixed_wall_temperature(
        config, solver, {"tube": (first, first, first), "shell": (second, second, second)}, _logger(),
    )
    assert solver._fixed_wall_count == 2


def test_a_2d_solver_refuses_the_key():
    class _NoSetter:
        nx = ny = 4
        nz = 1

    with pytest.raises(ValueError, match="requires a solver with fixed-temperature wall cells"):
        _load_fixed_wall_temperature(_config(), _NoSetter(), _geometry(_cube()), _logger())
