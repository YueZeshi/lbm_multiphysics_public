"""Static (fixed-grid) block-structured AMR for the 2D AB/BGK LBM solver.

Role:
    ``FixedAMR2D`` owns a coarse ``LBM2DSolver`` spanning the full domain and
    one or more finer solvers on fixed rectangular patches. It performs r=2/3/4
    subcycling and explicit coarse<->fine DDF coupling through a halo, without
    touching any existing flow kernel (R10/R13: the kernel arithmetic is
    single-sourced and unchanged). The refinement pattern never moves: this is
    deliberately NOT dynamic/adaptive regridding.
Callers:
    ``LBM.amr`` package entry point; standalone scripts/tests that need a
    static refined patch in 2D. Not called by the 3D/ax solvers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import taichi as ti

from ..LBM2D import LBM2DSolver
from ..util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL
from ._gpu_exchange import InterfaceExchange

_D2Q9_E = np.array(
    [[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0],
     [1, 1, 0], [-1, 1, 0], [-1, -1, 0], [1, -1, 0]],
    dtype=np.int64,
)
_D2Q9_W = np.array(
    [4.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0,
     1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0],
    dtype=np.float64,
)


@dataclass(frozen=True)
class RefinementRegion:
    """A fixed rectangular patch expressed in COARSE cell indices.

    ``i0 <= i < i1``, ``j0 <= j < j1``. The patch must be strictly inside the
    coarse domain (at least one coarse cell of margin on every side) so that
    every halo cell maps to a real coarse cell. No dynamic movement is allowed.

    ``children`` is an optional tuple of finer :class:`RefinementRegion` objects
    expressed in THIS patch's cell-index frame; it is consumed by
    ``NestedAMR2D`` for static multi-level refinement (the flat ``FixedAMR2D``
    ignores it).
    """

    i0: int
    i1: int
    j0: int
    j1: int
    children: tuple = ()

    def __post_init__(self):
        for name in ("i0", "i1", "j0", "j1"):
            v = getattr(self, name)
            if not isinstance(v, (int, np.integer)):
                raise TypeError(f"RefinementRegion.{name} must be an integer, got {v!r}")
        if self.i1 <= self.i0 or self.j1 <= self.j0:
            raise ValueError(
                f"RefinementRegion must have i1>i0 and j1>j0, got "
                f"({self.i0}, {self.i1}) x ({self.j0}, {self.j1})"
            )
        if not isinstance(self.children, (tuple, list)):
            raise TypeError("RefinementRegion.children must be a tuple/list of regions")
        for child in self.children:
            if not isinstance(child, RefinementRegion):
                raise TypeError("RefinementRegion.children must contain RefinementRegion objects")
        object.__setattr__(self, "children", tuple(self.children))


def _read_scalar(field) -> np.ndarray:
    """Read a Taichi scalar field placed on the 2D cell root as (nx, ny)."""
    arr = np.asarray(field.to_numpy())
    if arr.ndim == 3 and arr.shape[-1] == 1:
        return arr[..., 0]
    return arr


def _write_scalar(field, arr: np.ndarray) -> None:
    """Write (nx, ny) data back into a scalar field on the 2D cell root."""
    raw = np.asarray(field.to_numpy())
    if raw.ndim == 3 and raw.shape[-1] == 1:
        arr = arr[..., None]
    field.from_numpy(np.ascontiguousarray(arr, dtype=raw.dtype))


def _read_vector(field) -> np.ndarray:
    """Read a 3-component vector field on the 2D cell root as (nx, ny, 3)."""
    arr = np.asarray(field.to_numpy())
    if arr.ndim == 4 and arr.shape[2] == 1:
        return arr[:, :, 0, :]
    return arr


def _write_vector(field, arr: np.ndarray) -> None:
    raw = np.asarray(field.to_numpy())
    if raw.ndim == 4 and raw.shape[2] == 1:
        arr = arr[:, :, None, :]
    field.from_numpy(np.ascontiguousarray(arr, dtype=raw.dtype))


class FixedAMR2D:
    """Two-level fixed-grid AMR orchestrator over independent LBM2D solvers.

    Parameters
    ----------
    X, Y, dx, dt:
        Physical domain size and the COARSE lattice spacing / time step.
    regions:
        Iterable of :class:`RefinementRegion` (coarse cell-index rectangles).
    r:
        Refinement ratio (2, 3 or 4). One coarse step equals r fine substeps;
        the fine halo is interpolated at the substep's physical time.
    halo:
        Number of fine cells outside the active patch used as a Dirichlet halo.
        1 suffices for D2Q9 nearest-neighbour streaming.
    bcs:
        Four coarse ``BC_FLOW`` values (west/east/south/north). Fine patches
        use periodic faces internally; all their boundary data comes from the
        coarse level through the halo.
    viscosity:
        Physical kinematic viscosity [m²/s]; applied to both levels so that
        ``nu_lu_fine = r * nu_lu_coarse`` (same physical diffusion).
    collision_model:
        Same collision model on both levels (BGK default; MRT accepted). The
        streaming model is intentionally pinned to AB: AA relies on a global
        even/odd phase that independent per-level solvers cannot share.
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
        name: str = "fixed_amr_2d",
    ):
        if int(r) != r or not 2 <= r <= 4:
            raise ValueError(f"FixedAMR2D: r must be an integer in [2, 4], got r={r!r}")
        if halo < 1:
            raise ValueError(f"FixedAMR2D: halo must be >= 1, got {halo!r}")
        regions = tuple(regions)
        if not regions:
            raise ValueError("FixedAMR2D: at least one refinement region is required")
        self.r = int(r)
        self.halo = int(halo)
        self.regions = regions
        self.name = name
        self.collision_model = collision_model

        self.coarse = LBM2DSolver(
            X=X, Y=Y, dx=dx, dt=dt, name=f"{name}_L0",
            streaming_model=STREAMING_MODEL.AB,
            collision_model=collision_model,
        )
        nx, ny = int(self.coarse.nx), int(self.coarse.ny)
        for reg in regions:
            if reg.i0 < 1 or reg.j0 < 1 or reg.i1 > nx - 1 or reg.j1 > ny - 1:
                raise ValueError(
                    "FixedAMR2D: refinement region must leave at least one coarse "
                    f"cell of margin on every side; region={reg}, grid={nx}x{ny}"
                )
        for a, ra in enumerate(regions):
            for rb in regions[:a]:
                if (ra.i0 < rb.i1 and rb.i0 < ra.i1
                        and ra.j0 < rb.j1 and rb.j0 < ra.j1):
                    raise ValueError(f"FixedAMR2D: overlapping refinement regions {rb} {ra}")

        if bcs is None:
            bcs = (BC_FLOW.periodic,) * 4
        if len(bcs) != 4:
            raise ValueError(f"FixedAMR2D: bcs must have 4 entries, got {len(bcs)}")
        self.bcs = tuple(bcs)
        for face, bc in enumerate(self.bcs):
            self.coarse.set_BC(face, bc)
        if viscosity is not None:
            self.set_viscosity(viscosity)

        self.levels = []
        for idx, reg in enumerate(regions):
            active_nx = (reg.i1 - reg.i0) * self.r
            active_ny = (reg.j1 - reg.j0) * self.r
            nfx = active_nx + 2 * self.halo
            nfy = active_ny + 2 * self.halo
            fine = LBM2DSolver(
                X=nfx * dx / self.r, Y=nfy * dx / self.r,
                dx=dx / self.r, dt=dt / self.r,
                name=f"{name}_L1_{idx}",
                streaming_model=STREAMING_MODEL.AB,
                collision_model=collision_model,
            )
            for face in range(4):
                fine.set_BC(face, BC_FLOW.periodic)
            if viscosity is not None:
                fine.set_viscosity(viscosity)
            self.levels.append({
                "solver": fine,
                "region": reg,
                "nfx": nfx, "nfy": nfy,
                "active_nx": active_nx, "active_ny": active_ny,
            })

        # Static patch maps are cached once; all stepping-time coupling runs in
        # Taichi kernels on the solver fields (no host DDF round trips).
        self._exchanges = [
            InterfaceExchange(
                lv["solver"], self.coarse, lv["region"], self.r, self.halo,
            )
            for lv in self.levels
        ]
        self._coarse_f_pre = None
        self.t = 0.0
        self._steps = 0
        self._initialized = False
        ti.sync()

    # ------------------------------------------------------------------ API

    def set_viscosity(self, mu: float) -> None:
        self.coarse.set_viscosity(mu)
        for lv in getattr(self, "levels", ()):
            lv["solver"].set_viscosity(mu)

    def set_BC(self, face: int, bc) -> None:
        if not 0 <= face < 4:
            raise ValueError(f"FixedAMR2D: face must be 0..3, got {face!r}")
        self.bcs = self.bcs[:face] + (bc,) + self.bcs[face + 1:]
        self.coarse.set_BC(face, bc)

    def init_simulation(self) -> None:
        """Initialize both levels and seed the fine patch from the coarse state."""
        self.coarse.init_simulation()
        for ex in self._exchanges:
            ex.store_pre()
            ex.store_post()
        for lv in self.levels:
            lv["solver"].init_simulation()
        for lv, ex in zip(self.levels, self._exchanges):
            self._seed_fine(lv, ex)
        # The coarse grid remains fully active everywhere. The fine state is
        # injected into the covered coarse cells before every coarse step, so
        # coarse streaming crosses the interface without a solid-wall bounce
        # (which would dissipate momentum and eventually destabilize).
        self._coarse_f_pre = self._read_coarse_f()
        self._initialized = True

    def step(self, n: int = 1) -> None:
        """Advance ``n`` coarse steps (each with r fine substeps)."""
        if not self._initialized:
            raise RuntimeError("FixedAMR2D: call init_simulation() before step()")
        for _ in range(n):
            # 1) Fine state at time t is injected into the coarse interface
            #    cells before the coarse collision/streaming step (GPU kernel).
            for ex in self._exchanges:
                ex.restrict()
            # 2) Snapshot the coarse DDFs at t, then advance t -> t + dt and
            #    snapshot again at t+dt (both snapshots stay on the GPU).
            for ex in self._exchanges:
                ex.store_pre()
            self.coarse.step()
            for ex in self._exchanges:
                ex.store_post()
            # 3) r fine substeps, with halo DDFs interpolated on the GPU between
            #    the two coarse time layers t and t+dt.
            for m in range(self.r):
                alpha = (m + 1) / self.r
                for lv, ex in zip(self.levels, self._exchanges):
                    ex.overlay(alpha)
                    ex.sync_ab()
                    lv["solver"].step()
            self.t += self.coarse.dt
            self._steps += 1

    def mass(self) -> float:
        """Area-weighted total mass rho*dx^2 (coarse active cells + fine patch)."""
        rho_c = _read_scalar(self.coarse.rho)
        mask = self._coarse_active_mask()
        total = float(np.sum(rho_c[mask])) * self.coarse.dx ** 2
        for lv in self.levels:
            rho_f = _read_scalar(lv["solver"].rho)
            h = self.halo
            sl = (
                slice(h, h + lv["active_nx"]),
                slice(h, h + lv["active_ny"]),
            )
            total += float(np.sum(rho_f[sl])) * (self.coarse.dx / self.r) ** 2
        return total

    def fine_solver(self, index: int = 0) -> LBM2DSolver:
        return self.levels[index]["solver"]

    def set_equilibrium(self, field_fn) -> None:
        """Set a smooth D2Q9 equilibrium initial condition on BOTH levels.

        ``field_fn(gi, gj) -> (rho, ux, uy)`` is evaluated at continuous coarse
        cell-index coordinates ``gi/gj`` (coarse cell centres are integers).
        The fine patch samples the same function at its own cell centres, so the
        two levels are consistent at t=0 without any interpolation guesswork.
        Arrays returned by ``field_fn`` must be finite with ``rho > 0``.
        """
        if not self._initialized:
            raise RuntimeError("FixedAMR2D: call init_simulation() before set_equilibrium()")

        def apply(solver, gi: np.ndarray, gj: np.ndarray) -> None:
            rho, ux, uy = field_fn(gi, gj)
            rho = np.broadcast_to(np.asarray(rho, dtype=np.float64), gi.shape)
            ux = np.broadcast_to(np.asarray(ux, dtype=np.float64), gi.shape)
            uy = np.broadcast_to(np.asarray(uy, dtype=np.float64), gi.shape)
            if not (np.all(np.isfinite(rho)) and np.all(np.isfinite(ux))
                    and np.all(np.isfinite(uy))):
                raise ValueError("FixedAMR2D.set_equilibrium: field_fn returned non-finite data")
            if np.any(rho <= 0.0):
                raise ValueError("FixedAMR2D.set_equilibrium: density must be positive")
            eu = (_D2Q9_E[:, 0, None, None] * ux[None, :, :]
                  + _D2Q9_E[:, 1, None, None] * uy[None, :, :])
            uu = ux * ux + uy * uy
            feq = (_D2Q9_W[:, None, None]
                   * (rho[None, :, :] + 3.0 * eu + 4.5 * eu * eu - 1.5 * uu[None, :, :]))
            for q in range(9):
                block = np.ascontiguousarray(feq[q], dtype=np.float32)
                solver.f_comp[q].from_numpy(block)
                if hasattr(solver, "F_comp"):
                    solver.F_comp[q].from_numpy(block)
            _write_scalar(solver.rho, rho)
            v = np.stack((ux, uy, np.zeros_like(ux)), axis=-1)
            _write_vector(solver.v, v)

        nx, ny = int(self.coarse.nx), int(self.coarse.ny)
        gi, gj = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
        apply(self.coarse, gi.astype(np.float64), gj.astype(np.float64))
        for lv in self.levels:
            # Fine cell centres in the same continuous coarse-index frame:
            # a coarse cell centre is at integer i; its r children sit at
            # i + (k + 0.5)/r - 0.5 (k = 0..r-1).
            ax = (lv["region"].i0
                  + (np.arange(lv["nfx"]) - self.halo + 0.5) / self.r - 0.5)
            by = (lv["region"].j0
                  + (np.arange(lv["nfy"]) - self.halo + 0.5) / self.r - 0.5)
            GI, GJ = np.meshgrid(ax, by, indexing="ij")
            apply(lv["solver"], GI, GJ)
        self._coarse_f_pre = self._read_coarse_f()
        for ex in self._exchanges:
            ex.store_pre()
            ex.store_post()
            ex.sync_ab()

    def set_uniform_flow(self, rho: float = 1.0, ux: float = 0.0, uy: float = 0.0) -> None:
        """Overwrite both levels with the same D2Q9 equilibrium flow.

        This is mainly a deterministic initial condition for AMR tests: it keeps
        the coarse/fine interface consistent at t=0 so that any later mass or
        momentum drift comes from the coupling itself, not from initialization.
        """
        if not self._initialized:
            raise RuntimeError("FixedAMR2D: call init_simulation() before set_uniform_flow()")
        eu = _D2Q9_E[:, 0] * ux + _D2Q9_E[:, 1] * uy
        uu = ux * ux + uy * uy
        feq = (_D2Q9_W * (rho + 3.0 * eu + 4.5 * eu * eu - 1.5 * uu)).astype(np.float32)
        for solver in [self.coarse] + [lv["solver"] for lv in self.levels]:
            for q in range(9):
                block = np.full((int(solver.nx), int(solver.ny)), feq[q], dtype=np.float32)
                solver.f_comp[q].from_numpy(block)
                if hasattr(solver, "F_comp"):
                    solver.F_comp[q].from_numpy(block)
            _write_scalar(solver.rho, np.full((int(solver.nx), int(solver.ny)), rho, dtype=np.float32))
            v = np.zeros((int(solver.nx), int(solver.ny), 3), dtype=np.float32)
            v[..., 0] = ux
            v[..., 1] = uy
            _write_vector(solver.v, v)
        self._coarse_f_pre = self._read_coarse_f()
        for ex in self._exchanges:
            ex.store_pre()
            ex.store_post()
            ex.sync_ab()

    # -------------------------------------------------------------- indexing

    def _coarse_active_mask(self) -> np.ndarray:
        mask = np.ones((int(self.coarse.nx), int(self.coarse.ny)), dtype=bool)
        for reg in self.regions:
            mask[reg.i0:reg.i1, reg.j0:reg.j1] = False
        return mask

    def _fine_to_coarse_index(self, lv, a: int, b: int):
        """Coarse cell index containing fine cell (a, b) of this level."""
        reg = lv["region"]
        return (reg.i0 + (a - self.halo) // self.r,
                reg.j0 + (b - self.halo) // self.r)

    # ------------------------------------------------------------- field I/O

    def _read_coarse_f(self):
        return np.stack([np.asarray(k.to_numpy()) for k in self.coarse.f_comp], axis=0)

    # --------------------------------------------------------------- coupling

    def _fine_to_coarse(self, f_pre=None) -> None:
        """Inject fine DDFs into the coarse cells covered by each patch.

        Delegates to the cached GPU restriction kernel. ``f_pre`` is refreshed
        from the coarse fields for callers that inspect it on the host.

        Averaging all r² fine children of a coarse cell is a conservative
        restriction in DDF space: Σ_q f_coarse = mean(Σ_q f_fine_children).
        The coarse grid stays active (no wall mask), so its streaming carries
        this state across the interface without bounce-back momentum loss.
        """
        for ex in self._exchanges:
            ex.restrict()
        if f_pre is not None:
            f_pre[:, :, :] = self._read_coarse_f()

    def _coarse_to_fine_halo(self, lv, f_int, include_active: bool = False) -> None:
        """Write coarse-interpolated DDFs into the fine halo cells.

        ``include_active=True`` is used once at initialization to seed the whole
        patch; during stepping only the halo is overwritten so the active fine
        cells keep their own evolved state.
        """
        fine = lv["solver"]
        nfx, nfy = lv["nfx"], lv["nfy"]
        halo = self.halo
        f_fine = np.stack([np.asarray(k.to_numpy()) for k in fine.f_comp], axis=0)
        # First overlay the halo with coarse-interpolated DDFs. Active cells
        # keep their own evolved f_comp; during seeding they are overwritten
        # with the coarse state as well (include_active=True).
        mask = np.zeros((nfx, nfy), dtype=bool)
        if include_active:
            mask[:, :] = True
        else:
            # Only the OUTERMOST ghost ring is driven by coarse data. Inner
            # halo cells (when halo > 1) evolve with the fine solver so the
            # coarse-level numerical diffusion cannot reach the active patch.
            edge = halo - 1
            mask[edge, :] = mask[-edge - 1, :] = True
            mask[:, edge] = mask[:, -edge - 1] = True
        nx, ny = int(self.coarse.nx), int(self.coarse.ny)
        ci = np.clip((np.arange(nfx) - halo) // self.r + lv["region"].i0, 0, nx - 1)
        cj = np.clip((np.arange(nfy) - halo) // self.r + lv["region"].j0, 0, ny - 1)
        overlay = f_int[:, ci[:, None], cj[None, :]]
        f_fine[:, mask] = overlay[:, mask]
        # Recompute rho/v for EVERY cell from the current f_comp. Skipping the
        # active cells here would leave rho=0 in the collision kernel and
        # silently destroy mass (the earlier bug: fine mass decayed ~0.6x/step).
        rho_fine = f_fine.sum(axis=0)
        rho_safe = np.maximum(rho_fine, 1e-30)
        v_fine = np.zeros((nfx, nfy, 3), dtype=np.float32)
        v_fine[..., 0] = np.tensordot(_D2Q9_E[:, 0], f_fine, axes=(0, 0)) / rho_safe
        v_fine[..., 1] = np.tensordot(_D2Q9_E[:, 1], f_fine, axes=(0, 0)) / rho_safe
        for q in range(9):
            fine.f_comp[q].from_numpy(np.ascontiguousarray(f_fine[q], dtype=np.float32))
        _write_scalar(fine.rho, rho_fine)
        _write_vector(fine.v, v_fine)

    def _seed_fine(self, lv, ex=None) -> None:
        """Seed every fine cell (halo included) from the cached coarse snapshot.

        Both snapshots are set by ``init_simulation`` to the initial coarse DDFs,
        so ``overlay(alpha=1, all_cells=True)`` reproduces the coarse state and
        recomputes rho/v for every fine cell in the GPU kernel.
        """
        if ex is None:
            ex = self._exchanges[self.levels.index(lv)]
        ex.overlay(1.0, all_cells=True)
        ex.sync_ab()
