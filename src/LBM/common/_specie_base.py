"""Shared Specie helpers — module-level @ti.func for LBM2D and LBM3D.

Each takes an explicit ``sp`` (Specie object); Taichi inlines module-level @ti.func at
compile time. Used by ``LBM2D/_chemical.py`` and ``LBM3D/_chemical.py`` Specie classes,
which inherit SINGLY from their format's ScalarField.
"""

import taichi as ti

from ..util import constant
from ..util.flag import (
    CONDUCTIVITY_MODEL,
    DIFF_MODEL,
    SPECIE_UNIT,
    THERMO_MODEL,
    VISCOSITY_MODEL,
)


@ti.func
def specie_diff_coefficient(sp, i):
    """Species diffusion coefficient in lattice units: CONSTANT ``diff*dt/dx²`` or
    SCHMIDT ``viscosity/Sc`` (``sp`` provides LBM, diff_model, diff, Sc)."""
    diff = 0.0
    if ti.static(sp.diff_model == DIFF_MODEL.CONSTANT):
        diff += sp.diff * sp.LBM.dt / sp.LBM.dx**2
    elif ti.static(sp.diff_model == DIFF_MODEL.SCHMIDT):
        diff += sp.viscosity(i) / sp.Sc
    return diff



@ti.func
def specie_viscosity(sp, i):
    """Species **kinematic** viscosity ν in lattice units: CONSTANT
    ``visco*dt/dx²`` or SUTHERLAND ``As*T^1.5/(T+Ts)*dt/dx²``.

    Same book as ``LBM2D/_flow.py::viscosity`` / ``LBM3D/_evolution.py::viscosity``
    — the recorded value is in m²/s, so no ρ factor appears here; a dynamic μ needs
    ``rho_g`` on top (``eucken_dynamic_mu`` does that).
    """
    visco = 1e-5
    if ti.static(sp.viscosity_type == VISCOSITY_MODEL.CONSTANT):
        visco = sp.visco * sp.LBM.dt / sp.LBM.dx**2
    elif ti.static(sp.viscosity_type == VISCOSITY_MODEL.SUTHERLAND):
        T = sp.LBM.get_TF(i)
        visco = (
            sp.coefSutherland[0]
            * T**1.5
            / (T + sp.coefSutherland[1])
            * sp.LBM.dt
            / sp.LBM.dx**2
        )
    return visco



@ti.func
def specie_capacity_mole(sp, T):
    """Molar heat capacity at constant pressure [J/(mol·K)]: CONSTANT, POLYNOMIAL
    (Horner) or NASA7 (7-coefficient Cp/R); mass-based inputs are converted."""
    capa = 0.0
    if ti.static(sp.thermo_model == THERMO_MODEL.CONSTANT):
        capa += sp.capa
    elif ti.static(sp.thermo_model == THERMO_MODEL.POLYNOMIAL):
        capa = sp.cm_poly[0] + T * (
            sp.cm_poly[1]
            + T * (sp.cm_poly[2] + T * (sp.cm_poly[3] + T * sp.cm_poly[4]))
        )
    elif ti.static(sp.thermo_model == THERMO_MODEL.NASA7):
        if T < sp.Trange[1]:
            capa = (
                ((sp.NASAcoef[0][4] * T + sp.NASAcoef[0][3]) * T + sp.NASAcoef[0][2]) * T
                + sp.NASAcoef[0][1]
            ) * T + sp.NASAcoef[0][0]
        else:
            capa = (
                ((sp.NASAcoef[1][4] * T + sp.NASAcoef[1][3]) * T + sp.NASAcoef[1][2]) * T
                + sp.NASAcoef[1][1]
            ) * T + sp.NASAcoef[1][0]
        capa *= constant.R
    if ti.static(sp.unit == SPECIE_UNIT.MASS):
        capa *= sp.molemass
    return capa


@ti.func
def specie_enthalpy_mole(sp, T):
    """Molar enthalpy at temperature T [J/mol]: CONSTANT returns the stored value,
    NASA7 the integrated ``h/RT = integral(Cp/R dT) + a6/T``."""
    H = 0.0
    if ti.static(sp.thermo_model == THERMO_MODEL.CONSTANT):
        H += sp.enthalpy
    elif ti.static(sp.thermo_model == THERMO_MODEL.NASA7):
        if T < sp.Trange[1]:
            H = (
                (
                    (
                        (sp.NASAcoef[0][4] * T / 5 + sp.NASAcoef[0][3] / 4) * T
                        + sp.NASAcoef[0][2] / 3
                    )
                    * T
                    + sp.NASAcoef[0][1] / 2
                )
                * T
                + sp.NASAcoef[0][0]
            ) * T + sp.NASAcoef[0][5]
        else:
            H = (
                (
                    (
                        (sp.NASAcoef[1][4] * T / 5 + sp.NASAcoef[1][3] / 4) * T
                        + sp.NASAcoef[1][2] / 3
                    )
                    * T
                    + sp.NASAcoef[1][1] / 2
                )
                * T
                + sp.NASAcoef[1][0]
            ) * T + sp.NASAcoef[1][5]
        H *= constant.R * T
    if ti.static(sp.unit == SPECIE_UNIT.MASS):
        H *= sp.molemass
    return H


@ti.func
def specie_entropy_mole(sp, T):
    # 全仓库无调用方：NASA7 三件套（cp/h/s）中唯一的死访问器，为 API 对称保留。
    """Molar entropy at temperature T [J/(mol·K)]: NASA7 ``S/R = integral(Cp/R/T dT)
    = ... + a0·ln(T) + a6``."""
    S_R = 1.0
    if T < sp.Trange[1]:
        S_R = (
            (
                (
                    (sp.NASAcoef[0][4] * T / 4 + sp.NASAcoef[0][3] / 3) * T
                    + sp.NASAcoef[0][2] / 2
                )
                * T
                + sp.NASAcoef[0][1]
            )
            * T
            + sp.NASAcoef[0][0] * ti.log(T)
            + sp.NASAcoef[0][6]
        )
    else:
        S_R = (
            (
                (
                    (sp.NASAcoef[1][4] * T / 4 + sp.NASAcoef[1][3] / 3) * T
                    + sp.NASAcoef[1][2] / 2
                )
                * T
                + sp.NASAcoef[1][1]
            )
            * T
            + sp.NASAcoef[1][0] * ti.log(T)
            + sp.NASAcoef[1][6]
        )
    return S_R * constant.R


@ti.func
def specie_capacity_m(sp, T):
    return specie_capacity_mole(sp, T) / sp.molemass


@ti.func
def specie_enthalpy_m(sp, T):
    return specie_enthalpy_mole(sp, T) / sp.molemass



@ti.func
def specie_conductivity(sp, i):
    """Thermal conductivity [W/(m·K)]: CONSTANT or POLYNOMIAL (5-coefficient)."""
    cond = 0.0
    if ti.static(sp.cond_model == CONDUCTIVITY_MODEL.CONSTANT):
        cond += sp.cond
    elif ti.static(sp.cond_model == CONDUCTIVITY_MODEL.POLYNOMIAL):
        T = sp.LBM.get_TF(i)
        cond += (
            ((sp.cond_poly[4] * T + sp.cond_poly[3]) * T + sp.cond_poly[2]) * T
            + sp.cond_poly[1]
        ) * T + sp.cond_poly[0]
    return cond


# Python-layer SpecieMixin — shared Python methods for the 2D/3D Specie classes, which
# keep only their lattice-specific __init__ super call + geq5/geq7.


class SpecieMixin:
    """Python-layer Specie defaults, descriptions, and wrappers (2D/3D shared).

    Subclasses inherit ``ScalarField`` AND this mixin, then call
    ``self._init_specie_defaults(FIX, Mmass)`` after the super().__init__."""

    def _init_specie_defaults(self, FIX, Mmass):
        self.molemass = Mmass / 1000
        if not FIX:
            self.viscosity_type = VISCOSITY_MODEL.NONE
            self.visco = 1e-5
            self.coefSutherland = [0.0, 0.0]
            self.diff_model = DIFF_MODEL.CONSTANT
            self.diff = 1e-5
        self.thermo_model = THERMO_MODEL.CONSTANT
        self.enthalpy = 100.0
        self.capa = 100.0
        self.Trange = [0.0, 0.0, 0.0]
        self.NASAcoef = [[0.0] * 7 for _ in range(2)]
        self.Sc = 1.0
        self.cond_model = CONDUCTIVITY_MODEL.CONSTANT
        self.cond = 1.0
        self.cond_poly = [0, 0, 0, 0, 0]
        self.isInert = False
        self.unit = SPECIE_UNIT.MOLE

    def description(self):
        des = f"Specie: {self.name}, FIX={self.fix}, molemass={self.molemass:.4f} kg/mol\n"
        if self.fix:
            des += "  (solid species)\n"
        else:
            des += f"  diff_model={DIFF_MODEL(self.diff_model).name}, diff={self.diff}\n"
        if self.thermo_model == THERMO_MODEL.CONSTANT:
            des += f"  thermo_model={THERMO_MODEL(self.thermo_model).name}, capacity={self.capa}\n"
        elif self.thermo_model == THERMO_MODEL.POLYNOMIAL:
            des += f"  thermo_model={THERMO_MODEL(self.thermo_model).name}, poly_coef={self.cm_poly}\n"
        else:
            des += f"  thermo_model={THERMO_MODEL(self.thermo_model).name}, capacity={self.capa}\n"
        return des

    def __str__(self):
        des = f"{self.name} : \n"
        des += f"        - Molar Mass : {self.molemass} kg/mol\n"
        des += "        - State : "
        des += "SOLID\n" if self.fix else "FLUID\n"
        if not self.fix:
            des += "        - Viscosity model : "
            if self.viscosity_type == VISCOSITY_MODEL.CONSTANT:
                des += f"constant {self.visco}\n"
            elif self.viscosity_type == VISCOSITY_MODEL.SUTHERLAND:
                des += f"sutherland {self.coefSutherland}\n"
            else:
                des += "not valid\n"
        des += "        - Thermodynamic model : "
        if self.thermo_model == THERMO_MODEL.CONSTANT:
            des += f"constant : enthalpy {self.enthalpy}, capacity {self.capa}\n"
        elif self.thermo_model == THERMO_MODEL.NASA7:
            des += f"NASA7 : Trange {self.Trange}, coef {self.NASAcoef}\n"
        elif self.thermo_model == THERMO_MODEL.POLYNOMIAL:
            des += f"polynomial : coef {self.cm_poly}\n"
        else:
            des += "not valid\n"
        des += "        - Conductivity model : "
        if self.cond_model == CONDUCTIVITY_MODEL.CONSTANT:
            des += f"constant : conductivity {self.cond}\n"
        elif self.cond_model == CONDUCTIVITY_MODEL.POLYNOMIAL:
            des += f"polynomial : coef {self.cond_poly}\n"
        else:
            des += "not valid\n"
        return des

    def __repr__(self):
        return self.__str__()


    @ti.func
    def diff_coefficient(self, i):
        return specie_diff_coefficient(self, i)

    @ti.func
    def viscosity(self, i):
        return specie_viscosity(self, i)

    @ti.func
    def capacity_mole(self, T):
        return specie_capacity_mole(self, T)

    @ti.func
    def enthalpy_mole(self, T):
        return specie_enthalpy_mole(self, T)

    @ti.func
    def entropy_mole(self, T):
        return specie_entropy_mole(self, T)

    @ti.func
    def capacity_m(self, T):
        return specie_capacity_m(self, T)

    @ti.func
    def enthalpy_m(self, T):
        return specie_enthalpy_m(self, T)

    @ti.func
    def conductivity(self, i):
        return specie_conductivity(self, i)
