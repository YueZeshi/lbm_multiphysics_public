"""A fully solid region with no solid-phase density must fail loudly (R16).

``rhos`` is the sum of the FIX (solid) species densities, so a geometry-only zone
(an STL tube wall, a shell, any ``solid >= 1`` patch with no solid species) ends up
with ``rhos = 0``. The scalar conduction then runs with ``max(rhos, tol)`` and the
D3Q7 populations go NaN on the first step -- measured on a 3D tube wall: 7,200
interior solid cells NaN at step 1, fluids clean (devlog 2026-11-17, README 8.74.7).

The guard lives in ``LBM3D._initialize._require_solid_density_defined`` and only
touches ``self.solid``, ``self.rhos`` and ``self.tol``, so it is unit-testable
without Taichi: the fakes below expose ``to_numpy()``.
"""

from __future__ import annotations

import numpy as np
import pytest

from LBM.LBM3D._initialize import LBM3DInitialization


class _Field:
    def __init__(self, data):
        self._data = data

    def to_numpy(self):
        return self._data


class _Solver(LBM3DInitialization):
    def __init__(self, solid, rhos, tol=1.0e-12):
        self.solid = _Field(np.asarray(solid, dtype=float))
        self.rhos = _Field(np.asarray(rhos, dtype=float))
        self.tol = tol


def test_pure_solid_with_zero_density_is_refused():
    solid = np.zeros((4, 4, 4))
    rhos = np.zeros((4, 4, 4))
    solid[1, 1, 1] = 1.0
    rhos[1, 1, 1] = 0.0
    with pytest.raises(ValueError, match="carry no solid-phase density"):
        _Solver(solid, rhos)._require_solid_density_defined()


def test_the_message_names_the_cell_count_and_the_remedies():
    solid = np.zeros((4, 4, 4))
    rhos = np.zeros((4, 4, 4))
    solid[1:3, 1:3, 1:3] = 1.0  # 8 cells
    with pytest.raises(ValueError) as exc:
        _Solver(solid, rhos)._require_solid_density_defined()
    text = str(exc.value)
    assert "8 cell(s)" in text
    assert "is_solid/FIX" in text           # remedy 1: give the zone a species
    assert "leave a fluid gap" in text      # remedy 2: do not sample it as pure solid


def test_pure_solid_with_density_passes():
    solid = np.zeros((4, 4, 4))
    rhos = np.zeros((4, 4, 4))
    solid[1, 1, 1] = 1.0
    rhos[1, 1, 1] = 600.0  # a solid species supplies the density book
    _Solver(solid, rhos)._require_solid_density_defined()  # must not raise


def test_no_solid_region_passes():
    _Solver(np.zeros((4, 4, 4)), np.zeros((4, 4, 4)))._require_solid_density_defined()


def test_partial_solid_cells_are_allowed():
    """Cut cells (0 < solid < 1) are the normal PLIC interface and must not trip this."""
    solid = np.zeros((4, 4, 4))
    rhos = np.zeros((4, 4, 4))
    solid[1, 1, 1] = 0.52
    _Solver(solid, rhos)._require_solid_density_defined()  # must not raise


class _Specie:
    def __init__(self, data, fix=True):
        self.S = _Field(np.asarray(data, dtype=float))
        self.fix = fix


class _ChemSolver(_Solver):
    """A solver whose wall carries a density but no solid species mass."""

    def __init__(self, solid, rhos, species):
        super().__init__(solid, rhos)
        self.chemistry = True
        self.species = species


def test_solid_without_species_mass_is_refused():
    """A density without a solid species leaves the mixture capacity at 0 (README 8.75)."""
    solid = np.zeros((4, 4, 4))
    rhos = np.zeros((4, 4, 4))
    solid[1:3, 1:3, 1:3] = 1.0
    rhos[1:3, 1:3, 1:3] = 600.0  # density is fine -- the SPECIES mass is what is missing
    empty = _Specie(np.zeros((4, 4, 4)))
    with pytest.raises(ValueError, match="carry no solid species mass"):
        _ChemSolver(solid, rhos, [empty])._require_solid_density_defined()


def test_the_second_message_names_the_capacity_mechanism():
    solid = np.zeros((4, 4, 4))
    rhos = np.zeros((4, 4, 4))
    solid[1:3, 1:3, 1:3] = 1.0
    rhos[1:3, 1:3, 1:3] = 600.0
    with pytest.raises(ValueError) as exc:
        _ChemSolver(solid, rhos, [_Specie(np.zeros((4, 4, 4)))])._require_solid_density_defined()
    text = str(exc.value)
    assert "8 cell(s)" in text
    assert "heat capacity is undefined" in text
    assert "README 8.75" in text


def test_solid_with_species_mass_passes():
    solid = np.zeros((4, 4, 4))
    rhos = np.zeros((4, 4, 4))
    solid[1, 1, 1] = 1.0
    rhos[1, 1, 1] = 600.0
    mass = np.zeros((4, 4, 4))
    mass[1, 1, 1] = 600.0
    _ChemSolver(solid, rhos, [_Specie(mass)])._require_solid_density_defined()  # no raise


def test_chemistry_off_leaves_constant_property_solids_alone():
    """With chemistry off the capacity may be a constant, so the species test is vacuous."""
    solid = np.zeros((4, 4, 4))
    rhos = np.zeros((4, 4, 4))
    solid[1, 1, 1] = 1.0
    rhos[1, 1, 1] = 600.0
    solver = _Solver(solid, rhos)
    solver.chemistry = False
    solver._require_solid_density_defined()  # must not raise

