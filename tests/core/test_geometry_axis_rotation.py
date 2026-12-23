"""Primitive axis-placement contract (inclined ``cylinder`` / ``cone``).

Why this exists
---------------
``geometry.<zone>.axis`` is turned into the ``rotate`` triple that
``StlReader.voxel_stl`` applies.  ``voxel_stl`` applies that triple as
``(rx, ry, rz)`` with the composition ``Rx·Ry·Rz``, so the Euler angles must be
built with ``seq="xyz"``.  ``vectors_to_euler`` defaults to ``seq="zyx"``,
whose ``(z, y, x)`` output silently mismatched the reader: ``axis: [0, 1, 0]``
became a *z* rotation and left the primitive unturned (fixed).

These tests are pure Python/pyvista (no Taichi, no JIT): they transform the
shipped unit primitives exactly like the loader does and check that the solid's
axis and extents really follow the requested direction, which is what the strict
cut-cell geometry then measures.
"""

from __future__ import annotations

import numpy as np
import pytest
import pyvista as pv

from LBM.app import _axis_rotation
from LBM.GEO.STL import StlGenerator

_LOCAL_AXIS = {"cylinder": (0.0, 0.0, 1.0), "cone": (0.0, 0.0, 1.0)}
_RADIUS = 1.5e-3
_HEIGHT = 4.0e-3


def _stl_path(name: str) -> str:
    return getattr(StlGenerator(None), f"create_{name}")()


def _placed(name: str, target_axis) -> pv.PolyData:
    """Reproduce the loader transform: scale -> axis rotation -> translate."""
    mesh = pv.read(_stl_path(name))
    mesh.scale([2 * _RADIUS, 2 * _RADIUS, _HEIGHT], inplace=True)
    rotate = _axis_rotation(list(_LOCAL_AXIS[name]), list(target_axis))
    mesh.rotate_z(float(rotate[2]), inplace=True)
    mesh.rotate_y(float(rotate[1]), inplace=True)
    mesh.rotate_x(float(rotate[0]), inplace=True)
    return mesh


def _interior_points(mesh, samples: int = 41) -> np.ndarray:
    """Sampled interior points of a closed solid (thin shells excluded)."""
    bounds = np.asarray(mesh.bounds, dtype=np.float64).reshape(3, 2)
    pad = 1.0e-3
    axes = [
        np.linspace(bounds[k, 0] - pad, bounds[k, 1] + pad, samples) for k in range(3)
    ]
    xx, yy, zz = np.meshgrid(*axes, indexing="ij")
    points = np.column_stack((xx.ravel(), yy.ravel(), zz.ravel()))
    cloud = pv.PolyData(points)
    inside = np.asarray(
        cloud.select_enclosed_points(mesh, tolerance=0.0, check_surface=True)[
            "SelectedPoints"
        ],
        dtype=bool,
    )
    interior = points[inside]
    assert interior.size > 0
    return interior


def _axis_profile(mesh, axis) -> tuple[float, float]:
    """``(extent along axis, max radius about the axis)`` of the solid.

    The primitives are centred, so the requested axis line passes through the
    sampled centroid; a cylinder/cone then shows the placed height along the
    axis and the placed radius perpendicular to it.
    """
    direction = np.asarray(axis, dtype=np.float64)
    direction /= np.linalg.norm(direction)
    points = _interior_points(mesh)
    centered = points - points.mean(axis=0)
    along = centered @ direction
    radial = np.linalg.norm(centered - np.outer(along, direction), axis=1)
    return float(along.max() - along.min()), float(radial.max())


@pytest.mark.parametrize("name", ["cylinder", "cone"])
@pytest.mark.parametrize(
    "axis",
    [(0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0)],
)
def test_requested_axis_becomes_the_primitive_axis(name, axis):
    """Height must run along the requested axis, radius across it."""
    along, radius = _axis_profile(_placed(name, axis), axis)
    assert along == pytest.approx(_HEIGHT, rel=0.1)
    assert radius == pytest.approx(_RADIUS, rel=0.15)


def test_default_z_axis_is_the_unturned_primitive():
    """``axis`` omitted (3D default Z) must leave the unit mesh untouched."""
    assert np.allclose(_axis_rotation([0, 0, 1], [0, 0, 1]), 0.0)
    extents = _interior_points(_placed("cylinder", (0.0, 0.0, 1.0)))
    assert extents[:, 2].max() - extents[:, 2].min() == pytest.approx(_HEIGHT, rel=0.05)


def test_axis_rotation_is_not_the_zyx_ordering():
    """Regression: the zyx ordering applied as (rx, ry, rz) left axis y unturned."""
    rotate = _axis_rotation([0, 0, 1], [0, 1, 0])
    # z->y is a rotation about x only; under the old (z, y, x) mismatch this came
    # back as ``rotate[2] = -90`` (a z rotation) instead of ``rotate[0] = -90``.
    assert rotate[0] == pytest.approx(-90.0)
    assert rotate[1] == pytest.approx(0.0, abs=1e-9)
    assert rotate[2] == pytest.approx(0.0, abs=1e-9)


# ── Placement reaches the strict measures (axisymmetric convention) ─────────


@pytest.mark.parametrize(
    ("name", "analytic_factor"),
    [("cylinder", 1.0), ("cone", 1.0 / 3.0)],
)
def test_axisymmetric_placement_hits_the_analytic_target(name, analytic_factor):
    """``axis=[0, 1, 0]`` must place the primitive in the ax ``(r, z)`` profile.

    The LBM_ax convention samples the mesh ``z = 0`` plane with the axis along
    mesh ``y``; if the rotation is wrong the revolved target collapses (measured
    ~0.23x for a cone under the old ordering).
    """
    from LBM.GEO.STL import StlReader

    dx, nr, nz = 5.0e-4, 12, 16
    reader = StlReader(nr * dx, nz * dx, dx, dx, 2, None)
    rotate = _axis_rotation(list(_LOCAL_AXIS[name]), [0.0, 1.0, 0.0])
    analytic = np.pi * _RADIUS**2 * _HEIGHT * analytic_factor
    metrics = reader.voxel_stl(
        _stl_path(name),
        scale=[2 * _RADIUS, 2 * _RADIUS, _HEIGHT],
        translate=[0.0, nz * dx / 2.0, 0.0],
        rotate=rotate,
        strict_geometry=True,
        axisymmetric=True,
        # the loader passes the analytic primitive measure as the contract
        target_measure=analytic,
    )[3]

    assert metrics["target_measure"] == pytest.approx(analytic, rel=1e-12)
    assert metrics["integrated_measure"] == pytest.approx(analytic, rel=1e-9)
    assert metrics["interface_area_integrated"] == pytest.approx(
        metrics["interface_area_target"], rel=1e-9
    )
    # Raw PLIC measure is a coarse-grid discretisation, not a renormalised
    # total: measured 0.975 (cylinder) / 0.941 (cone) of the analytic volume at
    # dx = 0.5 mm, i.e. the expected first-order cut-cell deficit.
    assert 0.85 < metrics["raw_measure"] / analytic < 1.0
