"""Grid-independence contracts for translated eccentric STL aggregates."""

from __future__ import annotations

import logging

import pytest
import pyvista as pv

from LBM.GEO.STL import StlReader


@pytest.fixture(scope="module")
def aggregate_stl(tmp_path_factory):
    root = tmp_path_factory.mktemp("aggregate")
    left = pv.Sphere(
        center=(-0.28, -0.04, 0.0),
        radius=0.18,
        theta_resolution=32,
        phi_resolution=24,
    )
    right = pv.Sphere(
        center=(0.27, 0.13, 0.08),
        radius=0.14,
        theta_resolution=28,
        phi_resolution=20,
    )
    aggregate = left.merge(right).triangulate().clean()
    assert aggregate.is_manifold
    assert aggregate.n_open_edges == 0
    path = root / "eccentric-aggregate.stl"
    aggregate.save(path)
    persisted = pv.read(path)
    return path, float(persisted.volume), float(persisted.area)


def _read(path, dx, translate):
    reader = StlReader(2.0, 2.0, 2.0, dx, 3, logging.getLogger("aggregate"))
    return reader.voxel_stl(
        path,
        translate=translate,
        strict_geometry=True,
    )[3]


def test_translated_eccentric_aggregate_preserves_mesh_properties(aggregate_stl):
    path, expected_volume, expected_area = aggregate_stl
    metrics = [_read(path, dx, shift) for dx, shift in (
        (0.10, [0.80, 0.75, 0.70]),
        (0.05, [0.35, 0.42, 0.38]),
    )]

    for item in metrics:
        assert item["mesh_volume_m3"] == pytest.approx(expected_volume, rel=1e-6)
        assert item["surface_area_m2"] == pytest.approx(expected_area, rel=1e-6)
        assert item["integrated_measure"] == pytest.approx(
            expected_volume, rel=1e-6
        )
        assert 0.0 <= item["occupancy_min"] <= item["occupancy_max"] <= 1.0

    assert metrics[0]["mesh_volume_m3"] == pytest.approx(
        metrics[1]["mesh_volume_m3"], rel=1e-12
    )
    assert metrics[0]["surface_area_m2"] == pytest.approx(
        metrics[1]["surface_area_m2"], rel=1e-12
    )


def test_eccentric_aggregate_alpha_changes_with_grid_but_not_total(aggregate_stl):
    path, expected_volume, _expected_area = aggregate_stl
    coarse = _read(path, 0.10, [0.80, 0.75, 0.70])
    fine = _read(path, 0.05, [0.80, 0.75, 0.70])

    assert coarse["cut_cells"] != fine["cut_cells"]
    assert coarse["raw_measure"] != pytest.approx(expected_volume, rel=1e-3)
    assert fine["raw_measure"] != pytest.approx(expected_volume, rel=1e-4)
    assert coarse["integrated_measure"] == pytest.approx(expected_volume, rel=1e-6)


@pytest.mark.xfail(
    reason="subcell closed-component preservation is not implemented in "
    "_strict_geometry: at dx=0.20 the two closed components occupy 3.5e-2 "
    "m³ but 2 cut cells only provide 1.6e-2 m³ correction capacity — the "
    "capacity guard fires. Contract kept for the pending feature.",
    strict=True,
)
def test_coarse_grid_keeps_subcell_closed_components(aggregate_stl):
    path, expected_volume, _expected_area = aggregate_stl
    reader = StlReader(1.2, 1.2, 1.2, 0.20, 3, logging.getLogger("aggregate-coarse"))
    metrics = reader.voxel_stl(path, strict_geometry=True)[3]
    assert metrics["raw_measure"] < expected_volume * 1.0e-2
    assert metrics["cut_cells"] > 1
    assert metrics["integrated_measure"] == pytest.approx(expected_volume, rel=1e-12)
    assert metrics["occupancy_max"] < 1.0


def test_same_grid_translation_preserves_aggregate_properties(aggregate_stl):
    path, _expected_volume, _expected_area = aggregate_stl
    first = _read(path, 0.05, [0.35, 0.42, 0.38])
    second = _read(path, 0.05, [0.80, 0.75, 0.70])
    for key in ("mesh_volume_m3", "surface_area_m2", "target_measure"):
        assert first[key] == pytest.approx(second[key], rel=1e-12)
