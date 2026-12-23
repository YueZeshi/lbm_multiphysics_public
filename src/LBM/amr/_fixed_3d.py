"""Static two-level fixed-grid AMR for the 3D D3Q19 AB solver.

Role:
    Own one coarse ``LBM3DSolver`` spanning the domain plus fine solvers on
    fixed rectangular patches, with subcycling and cached device-resident
    coarse/fine exchange. Never modifies any existing flow kernel (R10/R13).
Callers:
    ``LBM.amr`` package entry point; standalone 3D AMR tests/scripts.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..LBM3D import LBM3DSolver
from ..util.flag import COLLISION_MODEL, STREAMING_MODEL
from ._layout_exchange import LayoutExchange

_E19 = (
    (0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0),
    (0, 0, 1), (0, 0, -1), (1, 1, 0), (-1, 1, 0), (1, -1, 0),
    (-1, -1, 0), (1, 0, 1), (-1, 0, 1), (1, 0, -1), (-1, 0, -1),
    (0, 1, 1), (0, -1, 1), (0, 1, -1), (0, -1, -1),
)
_W19 = np.array(
    [1.0 / 3.0] + [1.0 / 18.0] * 6 + [1.0 / 36.0] * 12,
    dtype=np.float64,
)


@dataclass(frozen=True)
class Region3D:
    """Coarse-cell box ``[i0,i1) x [j0,j1) x [k0,k1)`` (strictly interior)."""

    i0: int
    i1: int
    j0: int
    j1: int
    k0: int
    k1: int


class FixedAMR3D:
    """Static D3Q19 AMR driver; AB streaming only, BGK or MRT."""

    def __init__(
        self, X, Y, Z, dx, dt, regions, r=2, halo=1,
        bcs=None, viscosity=None,
        collision_model=COLLISION_MODEL.BGK, name="amr3d",
    ):
        r = int(r)
        if r not in (2, 3, 4):
            raise ValueError(f"FixedAMR3D: r must be 2/3/4, got {r}")
        self.r, self.halo = r, int(halo)
        self.regions = tuple(regions)
        self.collision_model = collision_model
        self.streaming_model = STREAMING_MODEL.AB
        self.dx, self.dt = float(dx), float(dt)
        self.nx = int(round(X / dx))
        self.ny = int(round(Y / dx))
        self.nz = int(round(Z / dx))
        self.coarse = LBM3DSolver(
            X, Y, Z, dx, dt, f"{name}_coarse", collision_model=collision_model,
            streaming_model=STREAMING_MODEL.AB,
        )
        for i, bc in enumerate(bcs or []):
            self.coarse.set_BC(i, bc)
        if viscosity is not None:
            self.set_viscosity(viscosity)
        self.levels = []
        for reg in self.regions:
            if not (0 < reg.i0 < reg.i1 < self.nx - 1
                    and 0 < reg.j0 < reg.j1 < self.ny - 1
                    and 0 < reg.k0 < reg.k1 < self.nz - 1):
                raise ValueError(f"FixedAMR3D: patch {reg} must be strictly interior")
            h = self.halo
            nfx = r * (reg.i1 - reg.i0) + 2 * h
            nfy = r * (reg.j1 - reg.j0) + 2 * h
            nfz = r * (reg.k1 - reg.k0) + 2 * h
            fine = LBM3DSolver(
                nfx * dx / r, nfy * dx / r, nfz * dx / r, dx / r, dt / r,
                f"{name}_fine_{len(self.levels)}", collision_model=collision_model,
                streaming_model=STREAMING_MODEL.AB,
            )
            for i, bc in enumerate(bcs or []):
                fine.set_BC(i, bc)
            if viscosity is not None:
                fine.set_viscosity(viscosity)
            self.levels.append({"solver": fine, "region": reg})
        self._exchanges = [
            LayoutExchange(lv["solver"], self.coarse, lv["region"], r, self.halo, 3, _E19)
            for lv in self.levels
        ]
        self.t = 0.0
        self._steps = 0
        self._initialized = False

    def set_viscosity(self, nu):
        self.coarse.set_viscosity(nu)
        for lv in getattr(self, "levels", ()):
            lv["solver"].set_viscosity(nu)

    def init_simulation(self):
        self.coarse.init_simulation()
        for ex in self._exchanges:
            ex.store_pre()
            ex.store_post()
        for lv in self.levels:
            lv["solver"].init_simulation()
        for ex in self._exchanges:
            ex.overlay(1.0, all_cells=True)
            ex.sync_ab()
        self._initialized = True

    def step(self, n=1):
        if not self._initialized:
            raise RuntimeError("FixedAMR3D: call init_simulation() before step()")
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
            # Synchronise the coarse patch with the final fine state so that
            # mass() (coarse minus patch plus fine active cells) is an invariant
            # at every step boundary, not just at the cycle start.
            for ex in self._exchanges:
                ex.restrict()
                ex.sync_parent_ab()
            self.t += self.dt
            self._steps += 1

    def mass(self):
        """Active mass: coarse cells covered by a patch are counted once."""
        rho_c = np.asarray(self.coarse.rho.to_numpy())
        m = float(rho_c.sum())
        for lv in self.levels:
            reg = lv["region"]
            rho = np.asarray(lv["solver"].rho.to_numpy())
            inner = rho[self.halo:-self.halo, self.halo:-self.halo, self.halo:-self.halo]
            # Fine cells have volume (dx/r)^3; coarse rho sums use dx^3 units.
            m += float(inner.sum()) / self.r ** 3
            m -= float(rho_c[reg.i0:reg.i1, reg.j0:reg.j1, reg.k0:reg.k1].sum())
        return m
