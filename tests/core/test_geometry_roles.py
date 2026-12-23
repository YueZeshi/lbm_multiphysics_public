"""Shared geometry role semantics."""

from __future__ import annotations

import numpy as np
import pytest

from LBM.common._shared_io import _effective_porosity, _merge_geometry_roles


def test_effective_porosity_scales_fractional_porous_occupancy():
    assert np.allclose(
        _effective_porosity(np.array([0.0, 0.5, 1.0]), 0.4),
        [1.0, 0.7, 0.4],
    )


def test_wall_role_has_priority_over_porous_role():
    shape = (2, 2, 1)
    geo = {
        "wall": (np.array([[[0.5], [0.0]], [[0.0], [0.0]]]), None, None,
                 {"material_role": "impermeable_wall"}),
        "porous": (np.array([[[1.0], [0.5]], [[0.0], [1.0]]]), None, None,
                   {"material_role": "porous"}),
    }
    occupancy, porous, wall = _merge_geometry_roles(
        geo, ["wall", "porous"], shape
    )
    assert occupancy[0, 0, 0] == pytest.approx(1.0)
    assert porous[0, 0, 0] == 0.0
    assert porous[0, 1, 0] == pytest.approx(0.5)
    assert wall[0, 0, 0] == 1.0




def test_wall_fractional_mask_is_binary_boundary_and_porous_is_clipped():
    shape = (2, 2, 1)
    geo = {
        "wall": (np.array([[[0.25], [0.0]], [[0.0], [0.0]]]), None, None,
                 {"material_role": "impermeable_wall"}),
        "porous": (np.array([[[1.0], [0.75]], [[0.0], [1.0]]]), None, None,
                   {"material_role": "porous"}),
    }
    _occupancy, porous, wall = _merge_geometry_roles(geo, ["wall", "porous"], shape)
    assert wall[0, 0, 0] == 1.0
    assert porous[0, 0, 0] == 0.0
    assert porous[0, 1, 0] == pytest.approx(0.75)


def test_legacy_geometry_data_defaults_to_porous_role():
    shape = (1, 1, 1)
    geo = {"zone": (np.ones(shape), None, None)}
    _occupancy, porous, wall = _merge_geometry_roles(geo, "zone", shape)
    assert porous[0, 0, 0] == 1.0
    assert wall[0, 0, 0] == 0.0
