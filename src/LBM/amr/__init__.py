"""Fixed (static) block-structured mesh refinement for LBM.

Role:
    Package entry point for static AMR orchestrators. Exposes the 2D flat and
    nested drivers, plus the 3D D3Q19 driver. All levels are independently
    allocated solvers coupled through explicit interface kernels; no existing
    flow kernel is modified (R10/R13).
Callers:
    User scripts and ``tests/amr``. Not yet wired into ``LBM.config`` / ``LBM.app``.

Handoff for future agents: docs/design/fixed_grid_amr_handoff.md (file map,
pitfall table, capability matrix, how to run the gates).
"""

from ._fixed_2d import FixedAMR2D, RefinementRegion
from ._fixed_3d import FixedAMR3D, Region3D
from ._fixed_ax import AxialRegion, FixedAMRAxial
from ._nested_2d import NestedAMR2D

__all__ = [
    "FixedAMR2D", "FixedAMR3D", "FixedAMRAxial", "NestedAMR2D",
    "RefinementRegion", "Region3D", "AxialRegion",
]
