"""Strict cut-cell interface-area tests — the real radiating surface pair.

The strict-geometry contract has two halves: ``volumeFraction`` replaces the
binary occupancy with exact cut-cell fractions, and the same PLIC interface
yields the per-cell *real surface area* consumed by
``radiationProperties.surfaceAreaMode: strictGeometry``.  These tests pin the
PLIC patch measures against closed-form geometry (annulus, cube sections),
the area conservation contract (Σ patches = true surface measure), the
aligned-box fallback, and the three-format radiation wiring (2D / ax / 3D).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import pyvista as pv

from LBM.app import _load_radiation_props, _strict_geometry_surface_sv
from LBM.GEO._surface_area import (
    linear_axisymmetric_interface_area,
    linear_cube_interface_area,
    linear_square_interface_length,
    renormalize_interface_area,
)
from LBM.GEO.STL import StlReader

_DATA = Path(__file__).parents[2] / "data" / "stl"
_DX = 1.0e-3

_SQUARE_CORNERS = np.asarray(((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)))
_CUBE_CORNERS = np.asarray(
    [
        (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0), (1.0, 0.0, 1.0), (1.0, 1.0, 1.0), (0.0, 1.0, 1.0),
    ]
)


def _square(values):
    return linear_square_interface_length(np.asarray(values, dtype=np.float64))


def _cube(values):
    return linear_cube_interface_area(np.asarray(values, dtype=np.float64))


# ── PLIC patch measures against closed forms ────────────────────────────────


def test_square_interface_length_analytic():
    assert _square((-0.5, 0.5, 0.5, -0.5)) == pytest.approx(1.0)  # x = 0.5
    assert _square((-0.5, -0.5, 0.5, 0.5)) == pytest.approx(1.0)  # z = 0.5
    assert _square((-1.0, 0.0, 1.0, 0.0)) == pytest.approx(np.sqrt(2.0))  # x+z=1
    assert _square((-1.0, -1.0, -1.0, -1.0)) == 0.0  # full
    assert _square((1.0, 1.0, 1.0, 1.0)) == 0.0  # empty


def test_axisymmetric_patch_equals_revolved_annulus():
    """Pappus on the PLIC segment must reproduce the exact annulus measures."""
    dx, r0 = 0.1, 0.5
    annulus = np.pi * ((r0 + dx) ** 2 - r0**2)
    vertical = linear_axisymmetric_interface_area((-0.5, 0.5, 0.5, -0.5), r0, dx)
    horizontal = linear_axisymmetric_interface_area((-0.5, -0.5, 0.5, 0.5), r0, dx)
    assert vertical == pytest.approx(annulus, rel=1e-14)
    assert horizontal == pytest.approx(annulus, rel=1e-14)


def test_cube_interface_area_analytic_sections():
    def values(func):
        return np.asarray([func(c) for c in _CUBE_CORNERS])

    assert _cube(values(lambda c: c[0] - 0.5)) == pytest.approx(1.0)  # square
    # x+y+z=0.3: equilateral triangle, side 0.3·sqrt(2)
    assert _cube(values(lambda c: sum(c) - 0.3)) == pytest.approx(np.sqrt(3) / 4 * 0.18)
    # x+y+z=1.5: regular hexagon, side sqrt(0.5)
    assert _cube(values(lambda c: sum(c) - 1.5)) == pytest.approx(3.0 * np.sqrt(3.0) / 4.0)
    # x+y=0.9: 1 × sqrt(0.9²+0.9²) rectangle
    assert _cube(values(lambda c: c[0] + c[1] - 0.9)) == pytest.approx(np.sqrt(1.62))
    assert _cube(values(lambda c: -1.0)) == 0.0
    assert _cube(values(lambda c: 1.0)) == 0.0


def test_renormalize_interface_area_conserves_and_raises():
    area = np.array([1.0, 2.0, 0.0, 3.0])
    total = renormalize_interface_area(area, 12.0)
    assert total == pytest.approx(12.0, rel=1e-14)
    assert area[2] == 0.0  # empty cells stay empty
    assert area[0] / area[1] == pytest.approx(0.5)  # distribution preserved
    with pytest.raises(ValueError, match="no interface cells"):
        renormalize_interface_area(np.zeros((2, 2)), 1.0)


# ── Strict geometry end-to-end (real meshes, no Taichi JIT) ─────────────────


def _reader(nx, ny, nz, dimension):
    return StlReader(nx * _DX, ny * _DX, max(nz, 1) * _DX, _DX, dimension, None)


def _transformed(path, scale, translate):
    mesh = pv.read(str(path))
    mesh.scale(scale, inplace=True)
    mesh.translate(translate, inplace=True)
    return mesh


def test_3d_cylinder_interface_area_conserves_mesh_area():
    # cylinder.stl: unit cylinder r=0.5 h=1 → r=1.5 mm, h=5 mm, centered
    radius, height = 1.5e-3, 5.0e-3
    mesh = _transformed(_DATA / "cylinder.stl", [3e-3, 3e-3, 5e-3], [4e-3, 4e-3, 4e-3])
    reader = _reader(8, 8, 8, 3)
    metrics = reader._strict_geometry(mesh)
    interface = metrics["interface_area"]
    analytic = 2.0 * np.pi * radius * height + 2.0 * np.pi * radius**2
    assert interface.sum() == pytest.approx(metrics["interface_area_target"], rel=1e-12)
    assert metrics["interface_area_target"] == pytest.approx(analytic, rel=1e-2)
    assert metrics["interface_area_raw"] < metrics["interface_area_target"]
    alpha = metrics["occupancy"]
    cut = (alpha > 0.0) & (alpha < 1.0)
    assert np.all(interface[~cut] == 0.0)  # patches only on mixed cells
    assert np.count_nonzero(interface) > 0


def test_2d_circle_interface_area_conserves_perimeter():
    radius = 1.5e-3
    mesh = _transformed(_DATA / "cylinder.stl", [3e-3, 3e-3, 5e-3], [4e-3, 4e-3, 0.0])
    reader = _reader(8, 8, 1, 2)
    metrics = reader._strict_geometry(mesh)
    interface = metrics["interface_area"]
    assert interface.sum() == pytest.approx(metrics["interface_area_target"], rel=1e-12)
    assert metrics["interface_area_target"] == pytest.approx(2.0 * np.pi * radius, rel=1e-2)
    assert interface.shape == (8, 8, 1)


def test_ax_cylinder_interface_area_conserves_mesh_area():
    radius, height = 1.5e-3, 5.0e-3
    # ax cloud convention: (r, z_ax, 0) → mesh (x, y, 0), so the cylinder axis
    # runs along mesh y (rotate the z-axis cylinder by 90° about x).
    mesh = _transformed(_DATA / "cylinder.stl", [3e-3, 3e-3, 5e-3], [0.0, 0.0, 0.0])
    mesh.rotate_x(90.0, inplace=True)
    mesh.translate([0.0, 4e-3, 0.0], inplace=True)
    reader = _reader(8, 8, 1, 2)
    metrics = reader._strict_geometry(mesh, axisymmetric=True)
    interface = metrics["interface_area"]
    analytic = 2.0 * np.pi * radius * height + 2.0 * np.pi * radius**2
    assert interface.sum() == pytest.approx(metrics["interface_area_target"], rel=1e-12)
    assert metrics["interface_area_target"] == pytest.approx(analytic, rel=1e-2)
    assert interface.shape == (9, 8)  # (nr, nz) with the axis cell included


def test_aligned_box_uses_staircase_fallback():
    """A box aligned to the grid has no cut cells — faces must carry the area."""
    # data/stl/box.stl spans [-1,0]^3 (corner at the origin), so scaling by
    # size and translating by size lands it exactly on [0,3]x[0,2]x[0,2] mm.
    size = np.asarray([3.0, 2.0, 2.0]) * _DX
    mesh = _transformed(_DATA / "box.stl", size, size)
    reader = _reader(8, 8, 8, 3)
    metrics = reader._strict_geometry(mesh)
    assert metrics["cut_cells"] == 0  # exactly aligned: no mixed cells at all
    interface = metrics["interface_area"]
    assert np.count_nonzero(interface) > 0
    assert interface.sum() == pytest.approx(metrics["interface_area_target"], rel=1e-12)
    # f32 STL vertices: the mesh measure itself carries ~1e-7 relative noise
    assert metrics["interface_area_target"] == pytest.approx(3.2e-5, rel=1e-6)  # 2(6+6+4) mm²


def test_interface_area_converges_with_refinement():
    """Raw PLIC patch sum must approach the true cylinder area as dx shrinks."""
    analytic = 2.0 * np.pi * 1.5e-3 * 5.0e-3 + 2.0 * np.pi * (1.5e-3) ** 2
    errors = []
    for dx in (1.0e-3, 5.0e-4):
        reader = StlReader(8e-3, 8e-3, 8e-3, dx, 3, None)
        mesh = _transformed(_DATA / "cylinder.stl", [3e-3, 3e-3, 5e-3], [4e-3, 4e-3, 4e-3])
        metrics = reader._strict_geometry(mesh)
        errors.append(abs(metrics["interface_area_raw"] / analytic - 1.0))
    assert errors[1] < errors[0]


def test_inclined_cylinder_area_and_volume_are_resolution_stable():
    """Rotated closed STL geometry keeps volume/area targets across grids."""
    mesh_path = _DATA / "cylinder.stl"
    measurements = []
    for dx, n in ((1.0e-3, 12), (5.0e-4, 24)):
        reader = StlReader(n * dx, n * dx, n * dx, dx, 3, None)
        metrics = reader.voxel_stl(
            mesh_path,
            scale=[3e-3, 3e-3, 5e-3],
            translate=[6e-3, 6e-3, 6e-3],
            rotate=[23.0, 17.0, 31.0],
            strict_geometry=True,
        )[3]
        measurements.append((metrics["integrated_measure"], metrics["interface_area_integrated"]))
    mesh_volume, mesh_area = StlReader._triangle_measures(
        _transformed(mesh_path, [3e-3, 3e-3, 5e-3], [6e-3, 6e-3, 6e-3])
    )
    for volume, area in measurements:
        assert volume == pytest.approx(mesh_volume, rel=2e-12)
        assert area == pytest.approx(mesh_area, rel=2e-7)
    assert abs(measurements[1][0] / measurements[0][0] - 1.0) < 2e-6
    assert abs(measurements[1][1] / measurements[0][1] - 1.0) < 2e-6


def test_transform_validation_rejects_nonfinite_or_invalid_scale():
    reader = _reader(8, 8, 8, 3)
    with pytest.raises(ValueError, match="positive"):
        reader.voxel_stl(_DATA / "cylinder.stl", scale=[1.0, 0.0, 1.0], strict_geometry=True)
    with pytest.raises(ValueError, match="finite"):
        reader.voxel_stl(_DATA / "cylinder.stl", rotate=[np.nan, 0.0, 0.0], strict_geometry=True)


# ── Radiation wiring: surfaceAreaMode=strictGeometry per format ─────────────


class _Field:
    def __init__(self, shape):
        self.value = np.zeros(shape, dtype=np.float64)

    def to_numpy(self):
        return self.value.copy()

    def from_numpy(self, value):
        self.value = np.asarray(value, dtype=np.float64).copy()


class _Logger:
    def __init__(self):
        self.messages = []

    def info(self, message):
        self.messages.append(message)


def _ax_metrics_fixture():
    mesh = _transformed(_DATA / "cylinder.stl", [3e-3, 3e-3, 5e-3], [0.0, 0.0, 0.0])
    mesh.rotate_x(90.0, inplace=True)
    mesh.translate([0.0, 4e-3, 0.0], inplace=True)
    reader = _reader(8, 8, 1, 2)
    metrics = reader._strict_geometry(mesh, axisymmetric=True)
    return metrics


def _config(**overrides):
    cfg = {"radiationProperties": {"surfaceAreaMode": "strictGeometry"}}
    cfg["radiationProperties"].update(overrides)
    return cfg


def test_strict_geometry_sv_axisymmetric():
    metrics = _ax_metrics_fixture()
    dx = _DX
    lb = SimpleNamespace(r_field=object(), nr=metrics["occupancy"].shape[0],
                         nz=metrics["occupancy"].shape[1], dx=dx)
    geo_dict = {"bed": (None, None, None, metrics)}
    solid = {"zone": "bed", "emissivity": 0.6}

    local_sv, target, integrated = _strict_geometry_surface_sv(lb, solid, _config(), geo_dict)

    assert integrated == pytest.approx(target, rel=1e-12)
    radius = (np.arange(lb.nr) + 0.5) * dx
    ring_volume = 2.0 * np.pi * radius[:, None] * dx**2
    assert np.sum(local_sv * ring_volume) == pytest.approx(target, rel=1e-12)
    # Stefan-Boltzmann: distributed S/V reproduces εσA·Δ(T⁴)
    power = np.sum(0.6 * 5.670374419e-8 * local_sv * (879.0**4 - 500.0**4) * ring_volume)
    analytic = 0.6 * 5.670374419e-8 * target * (879.0**4 - 500.0**4)
    assert power == pytest.approx(analytic, rel=1e-12)


def test_strict_geometry_sv_2d_and_3d():
    mesh3d = _transformed(_DATA / "cylinder.stl", [3e-3, 3e-3, 5e-3], [4e-3, 4e-3, 4e-3])
    metrics3d = _reader(8, 8, 8, 3)._strict_geometry(mesh3d)
    lb3d = SimpleNamespace(nx=8, ny=8, nz=8, dx=_DX)
    sv3d, target3d, integrated3d = _strict_geometry_surface_sv(
        lb3d, {"zone": "part"}, _config(), {"part": (None, None, None, metrics3d)}
    )
    assert sv3d.shape == (8, 8, 8)
    assert integrated3d == pytest.approx(target3d, rel=1e-12)
    assert np.sum(sv3d) * _DX**3 == pytest.approx(target3d, rel=1e-12)

    mesh2d = _transformed(_DATA / "cylinder.stl", [3e-3, 3e-3, 5e-3], [4e-3, 4e-3, 0.0])
    metrics2d = _reader(8, 8, 1, 2)._strict_geometry(mesh2d)
    lb2d = SimpleNamespace(nx=8, ny=8, nz=1, dx=_DX)
    sv2d, target2d, integrated2d = _strict_geometry_surface_sv(
        lb2d, {"zone": "part"}, _config(), {"part": (None, None, None, metrics2d)}
    )
    assert sv2d.shape == (8, 8, 1)
    assert integrated2d == pytest.approx(target2d, rel=1e-12)
    # 2D S/V·cell volume integrates to the perimeter area per unit depth
    assert np.sum(sv2d * _DX**2) == pytest.approx(target2d, rel=1e-12)
    assert target2d == pytest.approx(2.0 * np.pi * 1.5e-3, rel=1e-2)


def test_strict_geometry_sv_area_fraction():
    metrics = _ax_metrics_fixture()
    lb = SimpleNamespace(r_field=object(), nr=metrics["occupancy"].shape[0],
                         nz=metrics["occupancy"].shape[1], dx=_DX)
    geo_dict = {"bed": (None, None, None, metrics)}
    solid = {"zone": "bed", "radiationSurfaceAreaFraction": 0.25}
    _, target, integrated = _strict_geometry_surface_sv(lb, solid, _config(), geo_dict)
    assert integrated == pytest.approx(target, rel=1e-12)  # both carry the fraction
    assert target == pytest.approx(0.25 * metrics["interface_area_target"], rel=1e-12)
    with pytest.raises(ValueError, match="surfaceAreaFraction"):
        solid["radiationSurfaceAreaFraction"] = 1.5
        _strict_geometry_surface_sv(lb, solid, _config(), geo_dict)


def test_strict_geometry_sv_requires_strict_zone():
    lb = SimpleNamespace(r_field=object(), nr=9, nz=8, dx=_DX)
    stale = {"interface_area": None}
    with pytest.raises(ValueError, match="volumeFraction"):
        _strict_geometry_surface_sv(
            lb, {"zone": "bed"}, _config(), {"bed": (None, None, None, stale)}
        )
    with pytest.raises(ValueError, match="unknown zone"):
        _strict_geometry_surface_sv(lb, {"zone": "ghost"}, _config(), {"bed": (None,) * 4})


def test_strict_geometry_sv_rejects_overlapping_zones():
    metrics = _ax_metrics_fixture()
    lb = SimpleNamespace(r_field=object(), nr=metrics["occupancy"].shape[0],
                         nz=metrics["occupancy"].shape[1], dx=_DX)
    geo_dict = {
        "a": (None, None, None, metrics),
        "b": (None, None, None, metrics),  # same patches → full overlap
    }
    with pytest.raises(ValueError, match="overlap"):
        _strict_geometry_surface_sv(lb, {"zone": ["a", "b"]}, _config(), geo_dict)


def test_loader_writes_axis_radiation_surface_from_strict_geometry():
    from LBM.common._shared_io import SharedIOMixin

    metrics = _ax_metrics_fixture()
    shape = metrics["occupancy"].shape
    dx = _DX
    lb = SimpleNamespace(r_field=object(), nr=shape[0], nz=shape[1], dx=dx)
    lb.TS = SimpleNamespace(radiation_surface=_Field(shape), emissivity=_Field(shape))
    lb.set_radiation_surface = SharedIOMixin.set_radiation_surface.__get__(lb)
    logger = _Logger()

    _load_radiation_props(
        {"zone": "bed", "emissivity": 0.6},
        lb,
        _config(),
        logger,
        np.ones(shape),
        np.zeros(shape),
        np.zeros(shape),
        0.6,
        geo_dict={"bed": (None, None, None, metrics)},
    )

    integrated = np.sum(lb.TS.radiation_surface.value / dx * (2.0 * np.pi
                        * ((np.arange(shape[0]) + 0.5) * dx)[:, None] * dx**2))
    assert integrated == pytest.approx(metrics["interface_area_target"], rel=1e-12)
    assert np.all(lb.TS.emissivity.value[lb.TS.radiation_surface.value > 0.0] == 0.6)
    assert any("strict geometry radiation" in message for message in logger.messages)


# ── Full-chain integration (JIT; explicit --m slow runs only) ───────────────


@pytest.mark.slow
def test_2d_full_chain_strict_geometry_radiation():
    """Config-driven 2D case: strict volume fraction + strictGeometry radiation.

    End-to-end proof that the strict cut-cell occupancy reaches the solid mask
    and the PLIC interface areas reach ``TS.radiation_surface`` through the
    real loaders (load_geometry → set_porous_solid → _load_radiation_props).
    """
    import taichi as ti

    if not ti.lang.impl.current_cfg():
        ti.init(arch=ti.cpu, offline_cache=False)

    from LBM.app import run_case
    from LBM.config._case_factory import build_case

    radius = 3.0e-3
    cfg = build_case(
        dim=2, nx=30, ny=30, nz=1, dx=_DX, dt=1.0e-5,
        viscosity=1.0e-5, temperature=True, porous_media=True, radiation=True,
        geometry={"particle": {"type": "sphere", "center": [0.015, 0.015, 0.0],
                                "radius": radius, "volumeFraction": True}},
        steps=3,
    )
    cfg["radiationProperties"] = {"surfaceAreaMode": "strictGeometry"}
    solid = cfg["initialCondition"]["solid"]["solid1"]
    solid["radiationSurfaceAreaMode"] = "strictGeometry"
    solid["emissivity"] = 0.6

    lb = run_case(cfg, steps=3)
    rad_surface = lb.TS.radiation_surface.to_numpy()
    assert np.count_nonzero(rad_surface) > 0
    assert np.all(np.isfinite(rad_surface))
    # Σ (S/V·dx)·dx = per-unit-depth interface area == the contour perimeter
    assert float(lb.dx) * rad_surface.sum() == pytest.approx(2.0 * np.pi * radius, rel=2e-2)
    emissivity = lb.TS.emissivity.to_numpy()
    assert np.all(emissivity[rad_surface > 0.0] == 0.6)
