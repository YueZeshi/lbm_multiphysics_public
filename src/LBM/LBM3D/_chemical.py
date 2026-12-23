"""LBM3D multi-species chemistry module.

Role:
    The 3D species field object: Specie (SpecieMixin over ScalarField) -- one
    transported D3Q7 field per species, with molar mass and FIX / non-FIX role.
Callers:
    LBM3D/_core.py builds solver.species through common/_shared_io.py::add_species;
    Arrhenius kinetics and dS assembly live in common/_reaction_base.py.
"""

import taichi as ti

from ..common._eq import equilibrium_cs4

# Shared Specie methods and @ti.func helpers (identical across 2D/3D)
from ..common._specie_base import SpecieMixin
from ._scalarField import ScalarField


@ti.data_oriented
class Specie(SpecieMixin, ScalarField):  # species mass fraction field — IS a ScalarField
    """D3Q7 species mass fraction field (fluid species advect, solid ones are FIX).

    Mixin first: with ScalarField first, its hardcoded 0.1 diffusivity wins and
    set_specie_diff / Schmidt are silently ignored for 3D species.
    """

    def __init__(self, name, lb3d, FIX=False, Mmass=1.0):
        super().__init__(name, lb3d, FIX)
        self._init_specie_defaults(FIX, Mmass)

    # D3Q7-specific equilibrium (rest lives in SpecieMixin)

    @ti.func
    def geq7(self, k, S, x, y, z):
        u = self.LBM.v[x, y, z]
        return equilibrium_cs4(k, S, u, self.LBM.w7, self.LBM.e7)
