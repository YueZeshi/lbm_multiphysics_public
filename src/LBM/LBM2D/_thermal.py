"""LBM2D thermal module — fluid and solid temperature transport.

Role:
    TF (pore gas) / TS (solid) temperature fields: radiation, porosity,
    gas-solid exchange hooks and physical-property model resolution.
Callers:
    _core.py::_create_temperature attaches them as solver.TF / solver.TS.

D2Q5-only pieces (geq5, shape-factor conductivity, Rosseland) live here;
shared @ti.func and Python-layer defaults live in common/_thermal_base.py.
"""

import taichi as ti

from ..common._thermal_base import ThermalFluidMixin, ThermalSolidMixin
from ..util.constant import SIGMA
from ..util.flag import CONDUCTIVITY_MODEL, RADIATION_MODEL
from . import _collision as collision
from ._scalarField import ScalarField


@ti.data_oriented
class TemperatureFluid(ThermalFluidMixin, ScalarField):
    """D2Q5 fluid temperature field — IS a ScalarField.
    """

    def __init__(self, name, lb2d, FIX=False):
        super().__init__(name, lb2d, FIX)
        self._init_fluid_defaults()

    @ti.func
    def geq5(self, k, T, x, y, z):
        u = self.LBM.v[x, y, z]
        return collision.geq5(k, T, u, self.LBM.w5, self.LBM.e5)


@ti.data_oriented
class TemperatureSolid(ThermalSolidMixin, ScalarField):
    """D2Q5 solid temperature field — IS a ScalarField (mixin-first MRO)."""

    def __init__(self, name, lb2d, FIX=False, isRadiation=False):
        super().__init__(name, lb2d, FIX)
        self._init_solid_defaults()
        self.Pr = 0.71  # 2D-specific solid Prandtl number (3D solid has none)
        self.Trange = [0.0] * 2  # 2D uses 2-element Trange (3D uses 3)
        self.exchangeCoef = ti.field(float, shape=(self.nx, self.ny, self.nz))
        self.exchangeSurface = ti.field(float, shape=(self.nx, self.ny, self.nz))
        if isRadiation:
            self.isRadiation = True
            self.Tambient = ti.field(float, shape=())
            self.radiation_surface = ti.field(float, shape=(self.nx, self.ny, self.nz))
            # 气相专属辐射表面（`fluidExchangeSurface` 的纯流体份额），与
            # `radiation_surface`（固相累积）分开：合并会让孔隙格把固体与流体
            # 两份 S/V 各吃一次（双计）。3D 同款字段。
            self.fluid_radiation_surface = ti.field(
                float, shape=(self.nx, self.ny, self.nz)
            )
            self.Tambient[None] = 300.0
        # Always present (3D parity): shared code reads it unconditionally.
        self.radiation_model = RADIATION_MODEL.NONE
        self.emissivity = ti.field(float, shape=(self.nx, self.ny, self.nz))
        # bandReemission: on (default, bitwise historical) | off (E = 0 closure).
        self.band_reemission = True
        self.shapeFactor = ti.field(float, shape=())
        self.shapeFactor[None] = 1.0
        # dp=0 disables Rosseland conduction; the switch is `rosseland_model`,
        # set by set_radiation(RADIATION_MODEL.ROSSELAND, dp) (3D/ax parity).
        self.rosseland_particle_dp = 0.0
        self.rosseland_model = False

    @ti.func
    def geq5(self, k, T, x, y, z):
        """D2Q5 equilibrium for solid temperature (zero velocity)."""
        u = ti.Vector([0.0, 0.0, 0.0])
        return collision.geq5(k, T, u, self.LBM.w5, self.LBM.e5)

    @ti.func
    def conductivity(self, i):
        """Solid conductivity, shape-factor corrected.
        """
        kappa = 0.0
        if ti.static(self.conductivity_model == CONDUCTIVITY_MODEL.CONSTANT):
            kappa = self.cond
        elif ti.static(self.conductivity_model == CONDUCTIVITY_MODEL.POLYNOMIAL):
            T = self.physical_value(self.S[i])
            kappa = self.cond_poly[0] + T * (
                self.cond_poly[1]
                + T * (self.cond_poly[2] + T * (self.cond_poly[3] + T * self.cond_poly[4]))
            )
        elif ti.static(self.conductivity_model == CONDUCTIVITY_MODEL.MIXTURE):
            if ti.static(self.LBM.chemistry):
                for specie in ti.static(self.LBM.species):
                    if ti.static(specie.fix):
                        kappa += specie.conductivity(i) * specie.S[i]
                kappa /= ti.max(self.LBM.rhos[i], self.LBM.tol)
        kappa *= self.shapeFactor[None]
        if self.rosseland_model:
            kappa += self.rosseland_conductivity(i)
        return kappa

    @ti.func
    def rosseland_conductivity(self, i):
        """Rosseland conductivity 32·σ·dp·T³ / (9·(1−ε_bed)).
        """
        T = self.physical_value(self.S[i])
        dp = self.rosseland_particle_dp
        solid_frac = self.LBM.solid[i]  # 1 − ε_bed：床体固体份额
        # 必须用 ti.max：f32 + LLVM 重结合会把 `solid+1e-12` 这种加法地板
        # 吞成精确 0。
        return 32.0 * SIGMA * dp * T**3 / (9.0 * ti.max(solid_frac, 1e-12))
