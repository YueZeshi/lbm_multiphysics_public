"""LBM3D solver package -- D3Q19 and D3Q7 lattice Boltzmann solver.

Role:
    Package entry point. Owns LBM3DSolver -- the composite of the seven mixins
    below over LBM3DBase. The D3Q19 flow kernels live in _evolution.py (3D has
    no _flow.py); the SLBM worker is composed by _core.py.
Callers:
    LBM.config._config_loader, LBM.app, LBM.DPM._dpm3d and the scripts/ + tests/
    harnesses, via `from LBM.LBM3D import LBM3DSolver`. No module below this
    file imports it.

Module map: _core (base: grid, fields, lattice constants), _step_sources (AA scalar point
kernels), _evolution (step orchestration + D3Q19 flow kernels), _boundary / _bchandler /
_bchandler_scalar (flow and scalar BCs), _io, _initialize, _info, _collision, _slbm,
_pyro_projection, and the D3Q7 field objects _scalarField / _thermal / _chemical.
"""

import taichi as ti

from ..util.flag import COLLISION_MODEL
from ._boundary import LBM3DBoundary
from ._core import LBM3DBase
from ._evolution import LBM3DEvolution
from ._info import LBM3DInfo
from ._initialize import LBM3DInitialization
from ._io import LBM3DInput, LBM3DOutput
from ._pressure import PressureLedger3D
from ._pyro_projection import LBM3DPyroProjection
from ._step_sources import LBM3DStepSources


# @ti.data_oriented belongs HERE (the composed leaf class) and on LBM3DBase, deliberately NOT on
# the mixins: the decorator's __getattribute__ hooks CHAIN, so 8 data-oriented MRO classes cost 8
# hooks per `self.X` read. Leaf + base cuts 8 to 2 (measured 18739 -> 4685 hook calls/step).
@ti.data_oriented
class LBM3DSolver(
    LBM3DStepSources,
    LBM3DPyroProjection,
    PressureLedger3D,
    LBM3DEvolution,
    LBM3DBoundary,
    LBM3DInput,
    LBM3DOutput,
    LBM3DInitialization,
    LBM3DInfo,
    LBM3DBase,
):
    """3D LBM solver composite class.

    The mixins supply I/O, evolution and boundary methods on one object; grid and coordinate axes are
    managed uniformly in `LBM3DBase`. Workflow: construct -> init fields and BCs -> step with export.
    """

    def __init__(
        self,
        X=0.1,
        Y=0.1,
        Z=0.1,
        dx=0.001,
        dt=0.001,
        name="default_LBM",
        isThermal=False,
        isChemical=False,
        isPoro=False,
        isRadiation=False,
        collision_model=None,
        streaming_model=None,
    ):
        """Construct the 3D solver.

        X, Y, Z : axis length (int -> equidistant grid) or a 1D coordinate array/list (-> structured
            grid built from those coordinates). dx, dt : physical units.
        collision_model : default BGK. Methods of a disabled module have no effect or return
            placeholder values.
        """
        if collision_model is None:
            collision_model = COLLISION_MODEL.BGK
        super().__init__(
            X,
            Y,
            Z,
            dx,
            dt,
            name,
            isThermal,
            isChemical,
            isPoro,
            isRadiation,
            collision_model=collision_model,
            streaming_model=streaming_model,
        )

    def enable_ibm(self, model):
        """Enable IBM coupling (3D, AB streaming only).

        model: IBM_MODEL.DIRECT_FORCING, or NONE to disable. AA/SLBM raise loudly: the marker-force
        pre-compensation assumes the AB kernel's force weight, so an unwired step path would accept the
        switch and never deliver the force.
        """
        from ..util.flag import IBM_MODEL, STREAMING_MODEL

        if self.streaming_model != STREAMING_MODEL.AB:
            raise NotImplementedError(
                f"3D IBM requires AB streaming (got {self.streaming_model!r}); "
                "AA phase layout and SLBM need their own derivation")
        if model == IBM_MODEL.NONE:
            self._has_ibm = False
            self.ibm.ibm_model = IBM_MODEL.NONE
        elif model == IBM_MODEL.DIRECT_FORCING:
            self._has_ibm = True
            self.ibm.ibm_model = model
            self.ibm.update_guo_factor()
        else:
            raise ValueError(f"Unknown IBM model: {model}")

    def enable_psc(self):
        """Enable PSC / IMB coupling (3D, AB + BGK only so far).

        Mutually exclusive with IBM; MRT/AA/SLBM are staged and raise loudly so
        an unwired step path can never accept the switch and silently drop the
        solid coupling.
        """
        from ..util.flag import COLLISION_MODEL, STREAMING_MODEL

        if self._has_ibm:
            raise ValueError(
                "PSC and IBM cannot be enabled together: both couple the same "
                "immersed bodies. Choose one (basic.psc vs basic.ibm)."
            )
        if self.streaming_model not in (STREAMING_MODEL.AB, STREAMING_MODEL.SLBM):
            raise NotImplementedError(
                f"3D PSC requires AB or SLBM streaming (got {self.streaming_model!r}); "
                "the AA phase layout needs its own derivation"
            )
        if self.collision_model not in (COLLISION_MODEL.BGK, COLLISION_MODEL.MRT):
            raise NotImplementedError(
                f"3D PSC is implemented for BGK/MRT only so far (got {self.collision_model.name})"
            )
        self.psc.enable()
        self._has_psc = True

    def __str__(self):
        return f"LBM3DSolver: {self.name}, Size: {self.nx} x {self.ny} x {self.nz}, dx: {self.dx}, dt: {self.dt}, Thermal: {self.temperature}, Chemical: {self.chemistry}, Poro: {self.poro}, Radiation: {self.radiation}"

    def __repr__(self):
        return self.__str__()
