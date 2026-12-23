"""LBM2D solver information module.

Role:
    LBM2DInfo mixin: configuration description blocks, per-step log line,
    validity check. Reads state, changes none.
Callers:
    __init__.py (base of LBM2DSolver); LBM.app and LBM.run.runner call
    description() / log_info() / check_valid() on the solver.
"""

from ..util.flag import BC_FLOW, BC_MODEL, FLUID_STATE_EQUATION, PORO_MODEL, VISCOSITY_MODEL
from ._core import LBM2DBase


class LBM2DInfo(LBM2DBase):
    def __str__(self) -> str:
        return self.description()

    def __repr__(self) -> str:
        return self.__str__()

    def description(self) -> str:
        des = "\n------------------------------------------\n"
        des += self.description_basic() + "\n"
        des += self.description_flow() + "\n"
        des += self.description_porous() + "\n"
        des += self.description_thermal() + "\n"
        des += self.description_chemical() + "\n"
        des += self.description_BC() + "\n"
        des += "------------------------------------------\n\n"
        return des

    def description_flow(self):
        des = "Flow properties : \n"
        des += "    EOS : "
        # Print the enum member, never a second hand-maintained table: a stale
        # table silently prints new EOS values as "unknown".
        try:
            des += FLUID_STATE_EQUATION(self.eos).name.lower()
        except ValueError:
            des += "unknown"
        des += "\n"
        des += "    viscosity model : "
        if self.viscosity_model == VISCOSITY_MODEL.CONSTANT:
            des += f"constant : {self.visco}"
        elif self.viscosity_model == VISCOSITY_MODEL.SUTHERLAND:
            des += f"sutherland : As={self.sutherland_coef[0]}, Ts={self.sutherland_coef[1]}"
        elif self.viscosity_model == VISCOSITY_MODEL.MIXTURE:
            des += "weighted average of components."
        else:
            des += "Not Valid"
        des += "\n"
        return des

    def description_porous(self):
        des = ""
        if self.poro:
            des += f"Porous media model : {self.poro_model}"
            if self.poro_model == PORO_MODEL.SPHERICAL:
                des += ""
            elif self.poro_model == PORO_MODEL.DARCY:
                des += ""
            elif self.poro_model == PORO_MODEL.DARCYFORCHHEIMER:
                des += ""
            elif self.poro_model == PORO_MODEL.ERGUN:
                des += ""
        return des + "\n"

    def description_thermal(self):
        des = ""
        if self.temperature:
            des += self.TF.description()
            des += self.TS.description()
        return des

    def description_chemical(self) -> str:
        """Describe active species and the reaction network."""
        des = "Chemical module: \n"
        if self.chemistry:
            des += "  The species involved are: \n"
            for specie in self.species:
                des += "    " + specie.description()
            des += self.reactions.description()
        return des

    def description_basic(self) -> str:
        """Describe name, nx×ny×nz, dx, dt and the activated modules."""
        des = "Basic information of the LBM simulation:\n"
        des += (
            " name : "
            + self.name
            + f"\n Size : {self.nx} x {self.ny} x {self.nz}\n dx : {self.dx}\n dt : {self.dt}\n"
        )
        des += "Modules activated :\n"
        des += " -flow field\n"
        if self.poro:
            des += " -porous medium\n"
        if self.temperature:
            des += " -thermal transfer\n"
        if self.radiation:
            des += " -radiation\n"
        if self.chemistry:
            des += " -chemical reaction\n"
        return des

    def description_BC(self) -> str:
        des = "Boundary condition model : " + BC_MODEL(self.boundary_condition_model).name + "\n"
        des += "The boundary conditions of the flow field are set to :\n"
        sideName = ["left", "right", "bottom", "top"]
        for i in range(4):
            if self.bc[i] == BC_FLOW.periodic:
                des += "    " + sideName[i] + ": PERIODIC\n"
            if self.bc[i] == BC_FLOW.wall:
                des += "    " + sideName[i] + ": WALL\n"
            if self.bc[i] == BC_FLOW.inlet:
                des += "    " + sideName[i] + ": INLET\n"
            elif self.bc[i] == BC_FLOW.outlet:
                des += "    " + sideName[i] + ": OUTLET PRESSURE\n"
            elif self.bc[i] == BC_FLOW.outlet_convective:
                des += "    " + sideName[i] + ": OUTLET CONVECTIVE\n"
            if self.bc[i] == BC_FLOW.symmetric:
                des += "    " + sideName[i] + ": SYMMETRIC\n"
            if self.bc[i] == BC_FLOW.inlet_flow:
                des += "    " + sideName[i] + ": INLET FLOW\n"
        return des

    def log_info(self):
        """Per-step log line: t(LU), max|v|, and T_min/T_max (K) when thermal."""

        p = f"    t(s):{self.t} t(LU)={self.tLattice} : Max velocity magnitude (LU) : {self.get_max_v():.7f}, "
        if self.temperature:
            p += f"Min temperature: {self.get_min_T():.7f} K, Max temperature : {self.get_max_T():.7f}"
        return p

    def check_valid(self):
        # 惰性组分最多一个：0 = 无惰性组分（合法），>1 = 多个惰性组分（非法）。
        if self.chemistry:
            inert_count = sum(1 for specie in self.species if not specie.fix and specie.isInert)
            if inert_count > 1:
                raise ValueError(
                    f"Invalid LBM configuration: More than one inert specie found. Only one inert specie is allowed. {inert_count} inert species were found."
                )
