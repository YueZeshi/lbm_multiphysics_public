"""LBM2D multi-species chemistry module.

Role:
    Specie (SpecieMixin over ScalarField): one transported D2Q5 field per
    species, with molar mass, FIX (solid) / non-FIX (gas) role, own storage.
Callers:
    _core.py builds solver.species; the sole construction site is
    common/_shared_io.py::add_species (2D/3D shared, dimension-dispatched).

Reactions, Arrhenius kinetics, enthalpy feedback and dS assembly live in
common/_reaction_base.py; shared Python-layer methods in _specie_base.py.
"""

import taichi as ti

from ..common._specie_base import SpecieMixin
from . import _collision as collision
from ._scalarField import ScalarField


@ti.data_oriented
class Specie(SpecieMixin, ScalarField):  # Species mass-fraction field — IS a ScalarField
    """D2Q5 species mass fraction field.

    Fluid species advect and diffuse; solid (FIX) species are fixed.
    Mixin must come first in MRO: ScalarField-first reads only ``_D_phys`` and
    never ``diff_model``, so Schmidt species degrade to D_lu=0. FIX species
    never touch the mixin-only attributes — every tau/diff_coefficient call
    site is wrapped in ``ti.static(not specie.fix ...)``.
    """

    def __init__(self, name, lb, FIX=False, Mmass=1.0):
        super().__init__(name, lb, FIX)
        self._init_specie_defaults(FIX, Mmass)

    @ti.func
    def geq5(self, k, S, x, y, z):
        u = self.LBM.v[x, y, z]
        r = ti.max(self.LBM.rho[x, y, z], self.LBM.tol)
        if ti.static(self.LBM.species_diffusion_form == "mass_fraction_porous"):
            # Porous mode: inventory R=eps*rho_g, advection u=q/eps.
            u = self.LBM.porous_u[x, y, z]
            r = ti.max(self.LBM.porous_R[x, y, z], self.LBM.tol)
        return r * collision.geq5(k, S, u, self.LBM.w5, self.LBM.e5)
