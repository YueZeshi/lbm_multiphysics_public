"""Static multi-level (nested) block-structured AMR for 2D D2Q9 LBM.

Role:
    ``NestedAMR2D`` generalizes the flat two-level ``FixedAMR2D`` to an
    arbitrary number of FIXED refinement levels. Every level owns an
    independent ``LBM2DSolver``; parent/child coupling is explicit DDF
    restriction, subcycled halo overlay and coarse-field interpolation. No
    existing flow kernel is modified (R10/R13). Regridding is out of scope.
Callers:
    ``LBM.amr`` package entry point; standalone 2D studies that need nested
    static patches. Not called by the 3D/ax solvers.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import taichi as ti

from ..LBM2D import LBM2DSolver
from ..util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL
from ._fixed_2d import (
    _D2Q9_E,
    _D2Q9_W,
    RefinementRegion,
    _read_scalar,
    _read_vector,
    _write_scalar,
    _write_vector,
)
from ._gpu_exchange import InterfaceExchange


@dataclass
class _Level:
    """One solver level plus its fixed finer children."""

    solver: LBM2DSolver
    parent: _Level | None
    region: RefinementRegion | None
    r: int
    halo: int
    dx: float
    dt: float
    origin_x: float
    origin_y: float
    scale: float
    active_nx: int
    active_ny: int
    nfx: int
    nfy: int
    children: list = field(default_factory=list)
    exchange: object = None

    @property
    def depth(self) -> int:
        return 0 if self.parent is None else self.parent.depth + 1


def _read_f(solver) -> np.ndarray:
    return np.stack([np.asarray(k.to_numpy()) for k in solver.f_comp], axis=0)


def _write_f(solver, f: np.ndarray) -> None:
    for q in range(9):
        solver.f_comp[q].from_numpy(np.ascontiguousarray(f[q], dtype=np.float32))


def _set_macro(solver, rho: np.ndarray, v: np.ndarray) -> None:
    _write_scalar(solver.rho, rho)
    _write_vector(solver.v, v)


class NestedAMR2D:
    """Multi-level fixed-grid AMR orchestrator over independent LBM2D solvers.

    Parameters
    ----------
    regions:
        Top-level :class:`RefinementRegion` objects in root coarse-cell indices.
        A region may carry ``children``: finer regions expressed in that
        region's parent-level cell indices. Every child must leave at least one
        parent cell of margin inside its parent patch; siblings may not overlap.
    r:
        Refinement ratio between consecutive levels (integer 2..4), shared by
        the whole tree. One parent step equals ``r`` child substeps.
    halo:
        Fine ghost cells on each side of every patch (>= 1 for D2Q9).
    """

    def __init__(
        self,
        X: float,
        Y: float,
        dx: float,
        dt: float,
        regions,
        r: int = 2,
        halo: int = 1,
        bcs=None,
        viscosity: float | None = None,
        collision_model=COLLISION_MODEL.BGK,
        name: str = "nested_amr_2d",
    ):
        if int(r) != r or not 2 <= r <= 4:
            raise ValueError(f"NestedAMR2D: r must be an integer in [2, 4], got {r!r}")
        if halo < 1:
            raise ValueError(f"NestedAMR2D: halo must be >= 1, got {halo!r}")
        regions = tuple(regions)
        if not regions:
            raise ValueError("NestedAMR2D: at least one refinement region is required")
        self.r, self.halo = int(r), int(halo)
        self.regions = regions
        self.name = name
        self.collision_model = collision_model
        self.t = 0.0
        self._steps = 0
        self._initialized = False

        root_solver = LBM2DSolver(
            X=X, Y=Y, dx=dx, dt=dt, name=f"{name}_L0",
            streaming_model=STREAMING_MODEL.AB, collision_model=collision_model,
        )
        root_nx, root_ny = int(root_solver.nx), int(root_solver.ny)
        self._validate(regions, self.halo, root_nx, root_ny, 0, 0,
                       root_nx, root_ny, "L0")
        if bcs is None:
            bcs = (BC_FLOW.periodic,) * 4
        if len(bcs) != 4:
            raise ValueError(f"NestedAMR2D: bcs must have 4 entries, got {len(bcs)}")
        self.bcs = tuple(bcs)
        for face, bc in enumerate(self.bcs):
            root_solver.set_BC(face, bc)

        self.root = _Level(
            solver=root_solver, parent=None, region=None, r=self.r, halo=0,
            dx=dx, dt=dt, origin_x=0.0, origin_y=0.0, scale=1.0,
            active_nx=root_nx, active_ny=root_ny, nfx=root_nx, nfy=root_ny,
        )
        self._build(self.root, regions, viscosity, name)
        if viscosity is not None:
            self.set_viscosity(viscosity)
        ti.sync()

    # ----------------------------------------------------------------- tree

    def _validate(self, regions, h, parent_nx, parent_ny, active_x0, active_y0,
                  active_x1, active_y1, path):
        for a, reg in enumerate(regions):
            if not isinstance(reg, RefinementRegion):
                raise TypeError(f"NestedAMR2D {path}: expected RefinementRegion, got {reg!r}")
            if (reg.i0 < active_x0 + 1 or reg.j0 < active_y0 + 1
                    or reg.i1 > active_x1 - 1 or reg.j1 > active_y1 - 1):
                raise ValueError(
                    f"NestedAMR2D {path}: region {reg} must leave one parent cell "
                    f"of margin inside parent patch [{active_x0}:{active_x1}]x"
                    f"[{active_y0}:{active_y1}] (grid {parent_nx}x{parent_ny}, halo {h})"
                )
            for other in regions[:a]:
                if (reg.i0 < other.i1 and other.i0 < reg.i1
                        and reg.j0 < other.j1 and other.j0 < reg.j1):
                    raise ValueError(
                        f"NestedAMR2D {path}: overlapping sibling regions {other} {reg}"
                    )
            if reg.children:
                child_nx = active_x1 - active_x0
                child_ny = active_y1 - active_y0
                self._validate(
                    reg.children, self.halo, h + child_nx, h + child_ny,
                    h, h, h + child_nx, h + child_ny, f"{path}/{a}",
                )

    def _build(self, parent, regions, viscosity, name):
        r, h = self.r, self.halo
        for idx, reg in enumerate(regions):
            active_nx, active_ny = (reg.i1 - reg.i0) * r, (reg.j1 - reg.j0) * r
            nfx, nfy = active_nx + 2 * h, active_ny + 2 * h
            dx, dt = parent.dx / r, parent.dt / r
            solver = LBM2DSolver(
                X=nfx * dx, Y=nfy * dx, dx=dx, dt=dt,
                name=f"{name}_{'L' + str(parent.depth + 1)}_{idx}",
                streaming_model=STREAMING_MODEL.AB,
                collision_model=self.collision_model,
            )
            for face in range(4):
                solver.set_BC(face, BC_FLOW.periodic)
            # Cell-centre coordinates must match FixedAMR2D's index frame:
            # fine cell a (halo h) sits at reg.i0 + (a-h+0.5)/r - 0.5, so the
            # grid origin is reg.i0 - h/r - 0.5 + 0.5/r (NOT reg.i0 - h - ...).
            ox = parent.origin_x + parent.scale * (reg.i0 - h / r - 0.5 + 0.5 / r)
            oy = parent.origin_y + parent.scale * (reg.j0 - h / r - 0.5 + 0.5 / r)
            level = _Level(
                solver=solver, parent=parent, region=reg, r=r, halo=h,
                dx=dx, dt=dt, origin_x=ox, origin_y=oy,
                scale=parent.scale / r,
                active_nx=active_nx, active_ny=active_ny, nfx=nfx, nfy=nfy,
            )
            level.exchange = InterfaceExchange(
                solver, parent.solver, reg, r, h,
            )
            parent.children.append(level)
            if reg.children:
                self._build(level, reg.children, viscosity, name)

    def _levels(self, node=None):
        """Depth-first pre-order walk, root first."""
        if node is None:
            node = self.root
        yield node
        for child in node.children:
            yield from self._levels(child)

    # --------------------------------------------------------------- public

    @property
    def coarse(self):
        """Root solver, kept for API compatibility with ``FixedAMR2D``."""
        return self.root.solver

    @property
    def levels(self):
        """Level-1 child descriptors, compatible with ``FixedAMR2D.levels``."""
        return [
            {
                "solver": lv.solver, "region": lv.region,
                "nfx": lv.nfx, "nfy": lv.nfy,
                "active_nx": lv.active_nx, "active_ny": lv.active_ny,
                "children": lv.children,
            }
            for lv in self.root.children
        ]

    def set_viscosity(self, mu: float) -> None:
        for lv in self._levels():
            lv.solver.set_viscosity(mu)

    def set_BC(self, face: int, bc) -> None:
        if not 0 <= face < 4:
            raise ValueError(f"NestedAMR2D: face must be 0..3, got {face!r}")
        self.bcs = self.bcs[:face] + (bc,) + self.bcs[face + 1:]
        self.root.solver.set_BC(face, bc)

    def init_simulation(self) -> None:
        self.root.solver.init_simulation()
        for lv in self._levels():
            if lv.parent is not None:
                lv.solver.init_simulation()
                lv.exchange.store_pre()
                lv.exchange.store_post()
                lv.exchange.overlay(1.0, all_cells=True)
                lv.exchange.sync_ab()
        self._initialized = True

    def _refresh_snapshots(self) -> None:
        for lv in self._levels():
            for child in lv.children:
                child.exchange.store_pre()
                child.exchange.store_post()
                child.exchange.sync_ab()

    def set_uniform_flow(self, rho: float = 1.0, ux: float = 0.0, uy: float = 0.0) -> None:
        if not self._initialized:
            raise RuntimeError("NestedAMR2D: call init_simulation() before set_uniform_flow()")
        eu = _D2Q9_E[:, 0] * ux + _D2Q9_E[:, 1] * uy
        uu = ux * ux + uy * uy
        feq = (_D2Q9_W * (rho + 3.0 * eu + 4.5 * eu * eu - 1.5 * uu)).astype(np.float32)
        for lv in self._levels():
            nx, ny = int(lv.solver.nx), int(lv.solver.ny)
            for q in range(9):
                block = np.full((nx, ny), feq[q], dtype=np.float32)
                lv.solver.f_comp[q].from_numpy(block)
                if hasattr(lv.solver, "F_comp"):
                    lv.solver.F_comp[q].from_numpy(block)
            _set_macro(lv.solver, np.full((nx, ny), rho, dtype=np.float32),
                       np.stack(np.broadcast_arrays(
                           np.full((nx, ny), ux, dtype=np.float32),
                           np.full((nx, ny), uy, dtype=np.float32),
                           np.zeros((nx, ny), dtype=np.float32)), axis=-1))
        self._refresh_snapshots()

    def set_equilibrium(self, field_fn) -> None:
        """Seed every level with the same analytic field (root-frame indices)."""
        if not self._initialized:
            raise RuntimeError("NestedAMR2D: call init_simulation() before set_equilibrium()")
        for lv in self._levels():
            nx, ny = int(lv.solver.nx), int(lv.solver.ny)
            gi = lv.origin_x + np.arange(nx, dtype=np.float64) * lv.scale
            gj = lv.origin_y + np.arange(ny, dtype=np.float64) * lv.scale
            GI, GJ = np.meshgrid(gi, gj, indexing="ij")
            rho, ux, uy = field_fn(GI, GJ)
            rho = np.broadcast_to(np.asarray(rho, float), GI.shape)
            ux = np.broadcast_to(np.asarray(ux, float), GI.shape)
            uy = np.broadcast_to(np.asarray(uy, float), GI.shape)
            if not (np.all(np.isfinite(rho)) and np.all(np.isfinite(ux))
                    and np.all(np.isfinite(uy))):
                raise ValueError("NestedAMR2D.set_equilibrium: field_fn returned non-finite data")
            if np.any(rho <= 0.0):
                raise ValueError("NestedAMR2D.set_equilibrium: density must be positive")
            eu = (_D2Q9_E[:, 0, None, None] * ux[None]
                  + _D2Q9_E[:, 1, None, None] * uy[None])
            uu = ux * ux + uy * uy
            feq = (_D2Q9_W[:, None, None]
                   * (rho[None] + 3.0 * eu + 4.5 * eu * eu - 1.5 * uu[None]))
            _write_f(lv.solver, feq)
            v = np.stack((ux, uy, np.zeros_like(ux)), axis=-1)
            _set_macro(lv.solver, rho, v)
        self._refresh_snapshots()

    def step(self, n: int = 1) -> None:
        if not self._initialized:
            raise RuntimeError("NestedAMR2D: call init_simulation() before step()")
        for _ in range(n):
            self._advance(self.root)
            self.t += self.root.dt
            self._steps += 1

    def mass(self) -> float:
        return self._integrate(lambda rho, v, gi, gj: rho)

    def x_momentum(self) -> float:
        return self._integrate(lambda rho, v, gi, gj: rho * v[..., 0])

    def fine_solver(self, index: int = 0):
        return self.root.children[index].solver

    def level_solver(self, depth: int, index: int = 0):
        node = self.root
        for _ in range(depth):
            node = node.children[index]
            index = 0
        return node.solver

    # -------------------------------------------------------------- coupling

    def _integrate(self, fn) -> float:
        total = 0.0
        for lv in self._levels():
            rho = _read_scalar(lv.solver.rho)
            v = _read_vector(lv.solver.v)
            mask = np.zeros(rho.shape, dtype=bool)
            h = lv.halo
            mask[h:h + lv.active_nx, h:h + lv.active_ny] = True
            for child in lv.children:
                mask[child.region.i0:child.region.i1,
                     child.region.j0:child.region.j1] = False
            gi = lv.origin_x + np.arange(rho.shape[0]) * lv.scale
            gj = lv.origin_y + np.arange(rho.shape[1]) * lv.scale
            GI, GJ = np.meshgrid(gi, gj, indexing="ij")
            total += float(np.sum(fn(rho, v, GI, GJ)[mask])) * lv.dx ** 2
        return total

    def _restrict(self, parent, child, f_parent) -> None:
        """Average child DDFs into the parent cells covered by the patch."""
        reg, h, r = child.region, child.halo, child.r
        nci, ncj = reg.i1 - reg.i0, reg.j1 - reg.j0
        f_child = _read_f(child.solver)
        children = f_child[:, h:h + r * nci, h:h + r * ncj].reshape(9, nci, r, ncj, r)
        avg = children.mean(axis=(2, 4))
        f_parent[:, reg.i0:reg.i1, reg.j0:reg.j1] = avg
        rho = np.array(_read_scalar(parent.solver.rho), dtype=np.float32, copy=True)
        v = np.array(_read_vector(parent.solver.v), dtype=np.float32, copy=True)
        rho_patch = avg.sum(axis=0)
        rho_safe = np.maximum(rho_patch, 1e-30)
        v[reg.i0:reg.i1, reg.j0:reg.j1, 0] = (
            np.tensordot(_D2Q9_E[:, 0], avg, axes=(0, 0)) / rho_safe)
        v[reg.i0:reg.i1, reg.j0:reg.j1, 1] = (
            np.tensordot(_D2Q9_E[:, 1], avg, axes=(0, 0)) / rho_safe)
        rho[reg.i0:reg.i1, reg.j0:reg.j1] = rho_patch
        _write_f(parent.solver, f_parent)
        _set_macro(parent.solver, rho, v)

    def _overlay(self, child, f_parent, include_active: bool = False) -> None:
        """Write parent DDFs into the child halo and recompute child macro."""
        reg, h, r = child.region, child.halo, child.r
        nfx, nfy = child.nfx, child.nfy
        f_child = _read_f(child.solver)
        mask = np.zeros((nfx, nfy), dtype=bool)
        if include_active:
            mask[:, :] = True
        else:
            mask[:h, :] = mask[-h:, :] = True
            mask[:, :h] = mask[:, -h:] = True
        nx, ny = int(child.parent.solver.nx), int(child.parent.solver.ny)
        ci = np.clip((np.arange(nfx) - h) // r + reg.i0, 0, nx - 1)
        cj = np.clip((np.arange(nfy) - h) // r + reg.j0, 0, ny - 1)
        overlay = f_parent[:, ci[:, None], cj[None, :]]
        f_child[:, mask] = overlay[:, mask]
        rho = f_child.sum(axis=0)
        rho_safe = np.maximum(rho, 1e-30)
        v = np.zeros((nfx, nfy, 3), dtype=np.float32)
        v[..., 0] = np.tensordot(_D2Q9_E[:, 0], f_child, axes=(0, 0)) / rho_safe
        v[..., 1] = np.tensordot(_D2Q9_E[:, 1], f_child, axes=(0, 0)) / rho_safe
        _write_f(child.solver, f_child)
        _set_macro(child.solver, rho, v)

    def _advance(self, level) -> None:
        """Advance one level by one of its own steps, recursing into children.

        Each level uses its OWN pre/post-step DDFs for its children's halo;
        passing ancestor arrays into the recursion would index a finer halo
        with a coarser grid shape (shape mismatch / wrong coupling).
        """
        # Child -> parent restriction and the t snapshot both run on the GPU.
        for child in level.children:
            child.exchange.restrict()
        for child in level.children:
            child.exchange.store_pre()
        level.solver.step()
        for child in level.children:
            child.exchange.store_post()
        for m in range(level.r):
            alpha = (m + 1) / level.r
            for child in level.children:
                child.exchange.overlay(alpha)
                child.exchange.sync_ab()
                self._advance(child)
