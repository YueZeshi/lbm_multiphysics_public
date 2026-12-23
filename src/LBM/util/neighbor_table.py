"""Neighbor table builder — DENSE → NEIGHBOR_TABLE index mode conversion.

Built once at init so the step needs no ``if solid`` branch. D2Q9 only
(D3Q19 pending); ``solver`` must already have its solid field defined.
"""

from typing import Tuple

import numpy as np
import taichi as ti

from .flag import BC_FLOW


class NB:
    """Neighbor boundary type constants (distinct from BC/BC_FLOW enums)."""

    SOLID = -1  # Solid neighbor (neighbor_idx = -1)
    FLUID = 0  # Normal fluid neighbor (neighbor_idx >= 0)
    PERIODIC = 1  # Periodic boundary (accessed via index wrapping)
    INFLOW = 2  # Inflow boundary
    OUTFLOW = 3  # Outflow boundary
    WALL = 4  # Wall (no-slip/free-slip)


class NeighborTableBuilder:
    """Fill ``solver.neighbor_idx`` (linear index or -1) and
    ``solver.neighbor_bound`` (NB.* type) once, after the solid field exists.

    PERIODIC wraps the index to the in-domain mirror point; SOLID gets -1.
    """

    # D2Q9 direction vectors
    _EX9 = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1], dtype=np.int32)
    _EY9 = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1], dtype=np.int32)
    _EZ9 = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int32)

    def __init__(self, solver):
        """solver should be LBM2DBase (or compatible), with solid field and bc configuration."""
        self.s = solver
        self.nx = solver.nx
        self.ny = solver.ny
        self.nz = solver.nz
        self.bc = solver.bc  # List[BC_FLOW]
        self.bc_v = solver.bc_v  # List[BC]
        self.bc_rho = solver.bc_rho  # List[BC]

    def build(self) -> None:
        s = self.s
        nx, ny, nz = self.nx, self.ny, self.nz

        # 9 directions per grid point: linear index or -1
        s.neighbor_idx = ti.field(dtype=ti.i32, shape=(nx, ny, nz, 9))
        s.neighbor_bound = ti.field(dtype=ti.i32, shape=(nx, ny, nz, 9))

        # Convert to NumPy for fast scanning
        solid_np = s.solid.to_numpy()  # shape (nx, ny, nz)
        if solid_np.ndim == 4:
            solid_np = solid_np[:, :, :, 0]  # (nx, ny, nz) — take z=0

        neighbor_idx_np = np.full((nx, ny, nz, 9), -1, dtype=np.int32)
        neighbor_bound_np = np.full((nx, ny, nz, 9), NB.SOLID, dtype=np.int32)

        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    if solid_np[i, j, k] >= 1.0:
                        continue

                    for q in range(9):
                        ni_ = i + self._EX9[q]
                        nj_ = j + self._EY9[q]
                        nk_ = k + self._EZ9[q]

                        nb_type, nb_idx = self._resolve(ni_, nj_, nk_, solid_np)
                        neighbor_idx_np[i, j, k, q] = nb_idx
                        neighbor_bound_np[i, j, k, q] = nb_type

        s.neighbor_idx.from_numpy(neighbor_idx_np)
        s.neighbor_bound.from_numpy(neighbor_bound_np)

    def _resolve(
        self,
        ni: int,
        nj: int,
        nk: int,
        solid: np.ndarray,
    ) -> Tuple[int, int]:
        """Return (nb_type, neighbor_linear_index) for direction q."""
        nx, ny, nz = self.nx, self.ny, self.nz

        wrapped = False
        if ni < 0:
            if self.bc[0] == BC_FLOW.periodic:
                ni = nx - 1
                wrapped = True
            else:
                return NB.SOLID, -1
        elif ni >= nx:
            if self.bc[1] == BC_FLOW.periodic:
                ni = 0
                wrapped = True
            else:
                return NB.SOLID, -1

        if nj < 0:
            if self.bc[2] == BC_FLOW.periodic:
                nj = ny - 1
                wrapped = True
            else:
                return NB.SOLID, -1
        elif nj >= ny:
            if self.bc[3] == BC_FLOW.periodic:
                nj = 0
                wrapped = True
            else:
                return NB.SOLID, -1

        if nk < 0 or nk >= nz:
            return NB.SOLID, -1

        if wrapped:
            lin_idx = ni * ny * nz + nj * nz + nk
            return NB.PERIODIC, lin_idx

        if solid[ni, nj, nk] >= 1.0:
            return NB.SOLID, -1

        lin_idx = ni * ny * nz + nj * nz + nk
        return NB.FLUID, lin_idx

    def describe(self) -> dict:
        """Return statistics info dict."""
        nb = self.s.neighbor_bound.to_numpy()
        nx, ny, nz = self.nx, self.ny, self.nz
        total = nx * ny * nz
        solid_np = self.s.solid.to_numpy()
        if solid_np.ndim == 4:
            solid_np = solid_np[:, :, :, 0]
        fluid_cells = total - int(np.sum(solid_np >= 1.0))
        counts = {
            "fluid_cells": int(fluid_cells),
            "total_cells": total,
            "sparse_ratio": f"{fluid_cells / total * 100:.1f}%",
            "SOLID": int(np.sum(nb == NB.SOLID)),
            "PERIODIC": int(np.sum(nb == NB.PERIODIC)),
            "FLUID": int(np.sum(nb == NB.FLUID)),
        }
        return counts


__all__ = [
    "NB",
    "NeighborTableBuilder",
]
