"""Strict STL cut-cell geometry contracts."""

from __future__ import annotations

import logging

import numpy as np
import pytest

from LBM.GEO.STL import StlGenerator, StlReader


@pytest.fixture(scope="module")
def primitive_stls():
    return StlGenerator(logging.getLogger("strict-geometry-test"))


def test_strict_reader_3d_exports_conserved_volume_and_surface_area(primitive_stls):
    reader = StlReader(0.020, 0.020, 0.020, 0.002, 3, logging.getLogger("strict"))
    _mesh, _surface, _distance, metrics = reader.voxel_stl(
        primitive_stls.create_box(),
        scale=[0.008, 0.008, 0.008],
        translate=[0.010, 0.010, 0.010],
        strict_geometry=True,
    )
    assert metrics["occupancy"].shape == (10, 10, 10)
    assert metrics["occupancy_min"] >= 0.0
    assert metrics["occupancy_max"] <= 1.0
    assert metrics["integrated_measure"] == pytest.approx(
        metrics["target_measure"], rel=1e-13
    )
    assert metrics["surface_area_m2"] == pytest.approx(6.0 * 0.008**2, rel=1e-6)


def test_strict_reader_2d_exports_cross_section_area(primitive_stls):
    reader = StlReader(0.020, 0.020, 0.002, 0.002, 2, logging.getLogger("strict"))
    _mesh, _surface, _distance, metrics = reader.voxel_stl(
        primitive_stls.create_sphere(),
        scale=[0.006, 0.006, 0.006],
        translate=[0.010, 0.010, 0.001],
        strict_geometry=True,
        axisymmetric=False,
    )
    assert metrics["occupancy"].shape == (10, 10, 1)
    assert metrics["target_measure"] > 0.0
    assert metrics["integrated_measure"] == pytest.approx(
        metrics["target_measure"], rel=1e-13
    )
    assert np.isfinite(metrics["surface_area_m2"])


def test_strict_reader_axisymmetric_exports_revolved_volume(primitive_stls):
    reader = StlReader(0.020, 0.020, 0.020, 0.002, 2, logging.getLogger("strict"))
    _mesh, _surface, _distance, metrics = reader.voxel_stl(
        primitive_stls.create_sphere(),
        scale=[0.006, 0.006, 0.006],
        translate=[0.000, 0.010, 0.000],
        strict_geometry=True,
        axisymmetric=True,
    )
    assert metrics["occupancy"].shape == (11, 10)
    assert metrics["integrated_measure"] == pytest.approx(
        metrics["target_measure"], rel=1e-13
    )


def test_strict_reader_rejects_open_surface(tmp_path):
    import pyvista as pv

    open_mesh = pv.Cylinder(
        center=(0.010, 0.010, 0.010), radius=0.003, height=0.006, capping=False
    )
    path = tmp_path / "open-cylinder.stl"
    open_mesh.save(path)
    reader = StlReader(0.020, 0.020, 0.020, 0.002, 3, logging.getLogger("strict"))
    with pytest.raises(ValueError, match="closed manifold"):
        reader.voxel_stl(path, strict_geometry=True)
