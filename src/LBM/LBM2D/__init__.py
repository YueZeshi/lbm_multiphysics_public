"""LBM2D module
================

Role:
    Package entry point. Owns LBM2DSolver -- the composite of seven mixins
    (step sources, evolution, boundary, input, output, initialization, info)
    over LBM2DBase -- and is the composition root for the two flow workers
    self.flow / self.slbm. No module below this file imports it.
Callers:
    LBM.config._config_loader, LBM.app, LBM.DPM._dpm2d and the scripts/ +
    tests/ harnesses, via `from LBM.LBM2D import LBM2DSolver`.
"""

import warnings

import taichi as ti

from ..util.flag import COLLISION_MODEL, STREAMING_MODEL
from ._boundary import LBM2DBoundary
from ._core import LBM2DBase
from ._evolution import LBM2DEvolution
from ._flow import FlowSolver2D, SlbmSolver2D
from ._info import LBM2DInfo
from ._initialize import LBM2DInitialization
from ._interface_heat import LBM2DInterfaceHeat
from ._io import LBM2DInput, LBM2DOutput
from ._pressure import PressureLedger2D
from ._step_sources import LBM2DStepSources


# @ti.data_oriented goes HERE (the composed leaf) and on LBM2DBase, NOT on the
# mixins: the decorator hooks `__getattribute__`, so every data-oriented class in
# the MRO adds a recursive hook to every `self.X` read (8 hooks instead of 2;
# measured -7.7% step time on configs/thick_particle_2d.yaml @16 threads).
@ti.data_oriented
class LBM2DSolver(
    LBM2DStepSources,
    LBM2DEvolution,
    LBM2DBoundary,
    LBM2DInput,
    LBM2DOutput,
    LBM2DInitialization,
    LBM2DInterfaceHeat,
    LBM2DInfo,
    PressureLedger2D,
    LBM2DBase,
):
    """2D LBM solver (Taichi ``@ti.data_oriented``).
    """

    def __init__(
        self,
        X: float = 10,
        Y: float = 10,
        Z: float = 1,
        dx: float = 1,
        dt: float = 1,
        name: str = "default_LBM",
        isThermal: bool = False,
        isChemical: bool = False,
        isPoro: bool = False,
        isRadiation: bool = False,
        collision_model: COLLISION_MODEL = COLLISION_MODEL.BGK,
        streaming_model: STREAMING_MODEL | None = None,
    ):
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
            streaming_model=streaming_model,
        )
        self.collision_model = collision_model
        # MRT defaults to AA; AB must be requested explicitly (MRT+AB is stable
        # for non-periodic BC with s_magic=1.0).
        if collision_model == COLLISION_MODEL.MRT and streaming_model is None:
            self.streaming_model = STREAMING_MODEL.AA
            warnings.warn(
                "MRT auto-set streaming_model=AA (default). "
                "Set streaming_model=AB explicitly for AB+MRT (now stable with s_magic=1.0).",
                RuntimeWarning,
                stacklevel=2,
            )
        # Re-allocate with the real collision_model: LBM2DBase.__init__ used the
        # default BGK value. Per-field scalar MRT rates come later in init_python(),
        # after users have set thermal/species diffusivities.
        self._allocate_fields()
        self.flow = FlowSolver2D(self)
        # SLBM: stores no distribution functions (composition, like FlowSolver2D).
        self.slbm = SlbmSolver2D(self)

    def enable_ibm(self, model):
        from ..util.flag import IBM_MODEL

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
        """Enable the PSC / IMB moving-boundary coupling (2D, compile-time).

        Mutually exclusive with IBM: both model the same immersed bodies and
        double-counting the interface force is not a supported combination.
        Fields are allocated here (lazy) so a solver that never enables PSC
        pays no full-grid storage.
        """
        if self._has_ibm:
            raise ValueError(
                "PSC and IBM cannot be enabled together: both couple the same "
                "immersed bodies. Choose one (basic.psc vs basic.ibm)."
            )
        if self.collision_model not in (COLLISION_MODEL.BGK, COLLISION_MODEL.MRT):
            raise ValueError(
                "PSC is implemented for BGK/MRT only so far; "
                f"got collision_model={self.collision_model.name}. "
                "SLBM is staged in docs/design/psc-moving-boundary.md §9."
            )
        self.psc.enable()
        self._has_psc = True
