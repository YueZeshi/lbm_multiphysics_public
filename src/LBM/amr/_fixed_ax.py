"""Static two-level fixed-grid AMR for the axisymmetric (G = r*f) solver.

Role:
    Couple one coarse ``LBM2DAxialSolver`` to fine axial patches with cached
    device-resident kernels. The r-dependent DDF scaling is carried explicitly
    (``f = G/r``), so restriction/prolongation never confuse the two grids.
Callers:
    ``LBM.amr`` package entry point; standalone axisymmetric AMR tests.

Limits:
    AB streaming only, BGK/MRT collision; no thermal/chemistry on fine levels.
    The axial radial grid is cell-centred and cannot be spatially offset by the
    solver constructor, so the driver rewrites each fine ``r_field`` to the
    coarse-cell frame before ``init_kernel`` (R29).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import taichi as ti

from ..LBM_ax import LBM2DAxialSolver
from ..util.flag import STREAMING_MODEL
from ._layout_exchange import LayoutExchange

_E9 = ((0, 0), (1, 0), (0, 1), (-1, 0), (0, -1),
       (1, 1), (-1, 1), (-1, -1), (1, -1))


@dataclass(frozen=True)
class AxialRegion:
    """Coarse (radial, axial) cell box ``[i0,i1) x [j0,j1)``."""

    i0: int
    i1: int
    j0: int
    j1: int


class FixedAMRAxial:
    """Static axisymmetric AMR driver; uses the strict G-field formulation."""

    def __init__(
        self, Lr, Lz, nz, dx, dt, regions, r=2, halo=1,
        bcs=None, viscosity=None, name="amrax",
    ):
        r = int(r)
        if r not in (2, 3, 4):
            raise ValueError(f"FixedAMRAxial: r must be 2/3/4, got {r}")
        self.r, self.halo = r, int(halo)
        self.regions = tuple(regions)
        self.dx, self.dt = float(dx), float(dt)
        self.nr = int(round(Lr / dx)) + 1
        self.nz = int(nz)
        self.coarse = LBM2DAxialSolver(
            Lr, Lz, nz, dx, dt, f"{name}_coarse",
            streaming_model=STREAMING_MODEL.AB,
        )
        for i, bc in enumerate(bcs or []):
            self.coarse.bc[i] = bc
        if viscosity is not None:
            self.set_viscosity(viscosity)
        self.levels = []
        for reg in self.regions:
            if not (1 <= reg.i0 < reg.i1 < self.nr - 1
                    and 0 < reg.j0 < reg.j1 < self.nz - 1):
                raise ValueError(f"FixedAMRAxial: patch {reg} must be interior (i0>=1)")
            nfi = r * (reg.i1 - reg.i0) + 2 * self.halo
            fine = LBM2DAxialSolver(
                (nfi - 1) * dx / r, (reg.j1 - reg.j0) * dx / r,
                r * (reg.j1 - reg.j0) + 2 * self.halo,
                dx / r, dt / r, f"{name}_fine_{len(self.levels)}",
                streaming_model=STREAMING_MODEL.AB,
            )
            # Fine radial centres are cell-centred in the fine frame (R29):
            # r_fine[a] = (i0*r + (a - halo) + 0.5) * dx/r.
            offset = reg.i0 * r - self.halo
            fine.r_field.from_numpy(
                ((np.arange(fine.nr) + offset + 0.5) * (dx / r)).astype(np.float32)
            )
            for i, bc in enumerate(bcs or []):
                fine.bc[i] = bc
            if viscosity is not None:
                fine.set_viscosity(viscosity)
            self.levels.append({"solver": fine, "region": reg})

        self._exchanges = [
            LayoutExchange(
                lv["solver"], self.coarse, lv["region"], r, self.halo, 2, _E9,
                child_scale=self._scale(lv["solver"]),
                parent_scale=self._scale(self.coarse),
                field_kind="vector",
                shape=(lv["solver"].nr, lv["solver"].nz),
            )
            for lv in self.levels
        ]
        self.t = 0.0
        self._steps = 0
        self._initialized = False

    def _scale(self, solver):
        """Per-cell factor f = G / r_cell."""
        f = ti.field(ti.f32, shape=(solver.nr, solver.nz))
        r = np.asarray(solver.r_field.to_numpy(), dtype=np.float32)
        arr = np.broadcast_to((1.0 / r)[:, None], (solver.nr, solver.nz))
        f.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))
        return f

    def set_viscosity(self, nu):
        self.coarse.set_viscosity(nu)
        for lv in getattr(self, "levels", ()):
            lv["solver"].set_viscosity(nu)

    def init_simulation(self):
        for solver in [self.coarse] + [lv["solver"] for lv in self.levels]:
            solver.set_rho_unity()
            solver.init_kernel()
        for ex in self._exchanges:
            ex.store_pre()
            ex.store_post()
        for ex in self._exchanges:
            ex.overlay(1.0, all_cells=True)
            ex.sync_ab()
        self._initialized = True

    def step(self, n=1):
        if not self._initialized:
            raise RuntimeError("FixedAMRAxial: call init_simulation() before step()")
        for _ in range(n):
            for ex in self._exchanges:
                ex.restrict()
            for ex in self._exchanges:
                ex.store_pre()
            self.coarse.step()
            for ex in self._exchanges:
                ex.store_post()
            for m in range(self.r):
                alpha = (m + 1) / self.r
                for lv, ex in zip(self.levels, self._exchanges):
                    ex.overlay(alpha)
                    ex.sync_ab()
                    lv["solver"].step()
            self.t += self.dt
            self._steps += 1

    def mass(self):
        """Ring-volume mass with patch cells counted once."""
        r = np.asarray(self.coarse.r_field.to_numpy(), dtype=np.float64)
        w = (2.0 * np.pi * r * self.dx * self.dx)[:, None]
        rho_c = np.asarray(self.coarse.rho.to_numpy())
        m = float((rho_c * w).sum())
        for lv in self.levels:
            reg = lv["region"]
            rho = np.asarray(lv["solver"].rho.to_numpy())
            rf = np.asarray(lv["solver"].r_field.to_numpy(), dtype=np.float64)
            wf = (2.0 * np.pi * rf * (self.dx / self.r) ** 2)[:, None]
            m += float((rho[self.halo:-self.halo, self.halo:-self.halo] *
                        wf[self.halo:-self.halo]).sum())
            m -= float((rho_c[reg.i0:reg.i1, reg.j0:reg.j1] *
                        w[reg.i0:reg.i1]).sum())
        return m
