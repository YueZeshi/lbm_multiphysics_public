"""LBM3D thermal module -- fluid and solid temperature transport (D3Q7).

Role:
    The two temperature field objects (ScalarField + shared thermal mixin):
    TF for the pore gas, TS for the solid. Carry the radiation / porosity /
    gas-solid exchange hooks and property-model resolution. No kernels.
Callers:
    _core.py::_create_temperature attaches them as solver.TF / solver.TS.
"""

import taichi as ti

from ..common._eq import equilibrium_cs4
from ..common._thermal_base import ThermalFluidMixin, ThermalSolidMixin
from ..util.constant import SIGMA
from ..util.flag import CONDUCTIVITY_MODEL, RADIATION_MODEL
from ._scalarField import ScalarField


@ti.data_oriented
class TemperatureFluid(ThermalFluidMixin, ScalarField):
    """D3Q7 fluid temperature scalar field (3D) -- IS a ScalarField.

    Mixin first: the model-aware ``diff_coefficient`` must win over ScalarField's
    ``_D_phys`` base, or every configured thermal diffusivity is silently ignored.
    """

    def __init__(self, name, lb3d, FIX=False):
        super().__init__(name, lb3d, FIX)
        self._init_fluid_defaults()

    @ti.func
    def geq7(self, k, T, x, y, z):
        """D3Q7 equilibrium distribution for fluid temperature."""
        u = self.LBM.v[x, y, z]
        return equilibrium_cs4(k, T, u, self.LBM.w7, self.LBM.e7)


@ti.data_oriented
class TemperatureSolid(ThermalSolidMixin, ScalarField):
    """D3Q7 solid temperature scalar field (3D) -- IS a ScalarField.

    Mixin first, same reason as TemperatureFluid.
    """

    SIGMA = 5.67e-8

    def __init__(self, name, lb3d, FIX=False, isRadiation=False):
        super().__init__(name, lb3d, FIX)
        self._init_solid_defaults()
        self.exchangeCoef = ti.field(float, shape=(self.nx, self.ny, self.nz))
        self.exchangeSurface = ti.field(float, shape=(self.nx, self.ny, self.nz))
        if isRadiation:
            self.Tambient = ti.field(float, shape=())
            self.radiation_surface = ti.field(float, shape=(self.nx, self.ny, self.nz))
            # 气相专属辐射表面（fluidExchangeSurface 写入的纯流体份额）。
            # 与 radiation_surface（固相累积）分离，否则孔隙格流体分支双计。
            self.fluid_radiation_surface = ti.field(
                float, shape=(self.nx, self.ny, self.nz)
            )
        self.radiation_model = RADIATION_MODEL.NONE
        self.emissivity = ti.field(float, shape=(self.nx, self.ny, self.nz))
        if isRadiation:
            self.Tambient[None] = 300.0
        self.rosseland_particle_dp = 0.0
        self.rosseland_model = False
        # bandReemission: on (default, bitwise historical) | off (E = 0 closure).
        self.band_reemission = True

    @ti.func
    def geq7(self, k, T, x, y, z):
        """D3Q7 equilibrium for solid temperature (zero velocity)."""
        return self.LBM.w7[k] * T

    @ti.func
    def conductivity(self, i):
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
                        kappa += (
                            specie.conductivity(i)
                            * specie.S[i]
                            / ti.max(self.LBM.rhos[i], self.LBM.tol)
                        )
        if self.rosseland_model:
            kappa += self.rosseland_conductivity(i)
        return kappa

    @ti.func
    def rosseland_conductivity(self, i):
        """Rosseland radiative conductivity: 32 * sigma * dp * T^3 / (9 * (1 - eps)).

        分母是床体固体体积分数（``LBM.solid``，= 1 - eps_bed），不是表面发射率：
        ``emissivity`` 只服务 SURFACE_UNIFORM 表面源，喂进来会让 k_rad 随发射率→∞。
        """
        T = self.physical_value(self.S[i])
        dp = self.rosseland_particle_dp
        solid_frac = self.LBM.solid[i]  # 1 - eps_bed：床体固体份额
        # 地板防 solid->0 除零；必须用 ti.max：f32 + LLVM 重结合会吞掉加法地板。
        return 32.0 * SIGMA * dp * T**3 / (9.0 * ti.max(solid_frac, 1e-12))
