"""GPU-resident coarse/fine DDF exchange for static 2D AMR.

Role:
    ``InterfaceExchange`` precomputes the immutable coarse<->fine cell maps of a
    fixed patch once, then performs restriction, parent-DDF snapshotting and
    halo prolongation entirely inside Taichi kernels. No per-cell Python loop
    and no ``to_numpy/from_numpy`` round trip remains in the stepping path.
Callers:
    ``FixedAMR2D`` (flat two-level) and ``NestedAMR2D`` (multi-level). It does
    not modify any existing flow kernel (R10/R13): it only reads/writes the
    solvers' public DDF and macro fields.
"""

import numpy as np
import taichi as ti

# D2Q9 velocities (z component unused); kept local so the kernels do not need
# to close over a host numpy array (Taichi cannot capture runtime numpy data).
_E_X = (0, 1, 0, -1, 0, 1, -1, -1, 1)
_E_Y = (0, 0, 1, 0, -1, 1, 1, -1, -1)


@ti.kernel
def _copy_f(
    f0: ti.template(), f1: ti.template(), f2: ti.template(),
    f3: ti.template(), f4: ti.template(), f5: ti.template(),
    f6: ti.template(), f7: ti.template(), f8: ti.template(),
    dst: ti.template(), nx: ti.i32, ny: ti.i32,
):
    """Copy nine solver DDF fields into a dense (9, nx, ny) GPU snapshot."""
    for i, j in ti.ndrange(nx, ny):
        dst[0, i, j] = f0[i, j]
        dst[1, i, j] = f1[i, j]
        dst[2, i, j] = f2[i, j]
        dst[3, i, j] = f3[i, j]
        dst[4, i, j] = f4[i, j]
        dst[5, i, j] = f5[i, j]
        dst[6, i, j] = f6[i, j]
        dst[7, i, j] = f7[i, j]
        dst[8, i, j] = f8[i, j]


@ti.kernel
def _sync_ab_f(fs: ti.template(), dst: ti.template()):
    """Keep AB's post-stream buffer in phase with an overwritten f field."""
    for q in ti.static(range(len(fs))):
        for i, j in fs[q]:
            dst[q][i, j] = fs[q][i, j]


@ti.kernel
def _restrict(
    c0: ti.template(), c1: ti.template(), c2: ti.template(),
    c3: ti.template(), c4: ti.template(), c5: ti.template(),
    c6: ti.template(), c7: ti.template(), c8: ti.template(),
    p0: ti.template(), p1: ti.template(), p2: ti.template(),
    p3: ti.template(), p4: ti.template(), p5: ti.template(),
    p6: ti.template(), p7: ti.template(), p8: ti.template(),
    rho_p: ti.template(), v_p: ti.template(),
    ci_map: ti.template(), cj_map: ti.template(),
    ai_map: ti.template(), bj_map: ti.template(),
    n: ti.i32, r: ti.i32,
):
    """Average the r*r child DDFs of each covered parent cell (conservative)."""
    for p in range(n):
        ci, cj = ci_map[p], cj_map[p]
        a0, b0 = ai_map[p], bj_map[p]
        rho = 0.0
        ux, uy = 0.0, 0.0
        for q in ti.static(range(9)):
            s = 0.0
            for da in range(r):
                for db in range(r):
                    if q == 0:
                        s += c0[a0 + da, b0 + db]
                    elif q == 1:
                        s += c1[a0 + da, b0 + db]
                    elif q == 2:
                        s += c2[a0 + da, b0 + db]
                    elif q == 3:
                        s += c3[a0 + da, b0 + db]
                    elif q == 4:
                        s += c4[a0 + da, b0 + db]
                    elif q == 5:
                        s += c5[a0 + da, b0 + db]
                    elif q == 6:
                        s += c6[a0 + da, b0 + db]
                    elif q == 7:
                        s += c7[a0 + da, b0 + db]
                    else:
                        s += c8[a0 + da, b0 + db]
            val = s / (r * r)
            if q == 0:
                p0[ci, cj] = val
            elif q == 1:
                p1[ci, cj] = val
            elif q == 2:
                p2[ci, cj] = val
            elif q == 3:
                p3[ci, cj] = val
            elif q == 4:
                p4[ci, cj] = val
            elif q == 5:
                p5[ci, cj] = val
            elif q == 6:
                p6[ci, cj] = val
            elif q == 7:
                p7[ci, cj] = val
            else:
                p8[ci, cj] = val
            rho += val
            if q == 1 or q == 5 or q == 8:
                ux += val
            if q == 3 or q == 6 or q == 7:
                ux -= val
            if q == 2 or q == 5 or q == 6:
                uy += val
            if q == 4 or q == 7 or q == 8:
                uy -= val
        rho_p[ci, cj, 0] = rho
        rs = ti.max(rho, 1e-30)
        v_p[ci, cj, 0] = ti.Vector([ux / rs, uy / rs, 0.0])


@ti.kernel
def _overlay(
    c0: ti.template(), c1: ti.template(), c2: ti.template(),
    c3: ti.template(), c4: ti.template(), c5: ti.template(),
    c6: ti.template(), c7: ti.template(), c8: ti.template(),
    pre: ti.template(), post: ti.template(),
    rho_c: ti.template(), v_c: ti.template(),
    ci_map: ti.template(), cj_map: ti.template(),
    ai_map: ti.template(), bj_map: ti.template(),
    n: ti.i32, alpha: ti.f32,
):
    """Interpolate parent DDF snapshots onto child cells and recompute macro."""
    for p in range(n):
        a, b = ai_map[p], bj_map[p]
        ci, cj = ci_map[p], cj_map[p]
        rho = 0.0
        ux, uy = 0.0, 0.0
        for q in ti.static(range(9)):
            val = (1.0 - alpha) * pre[q, ci, cj] + alpha * post[q, ci, cj]
            if q == 0:
                c0[a, b] = val
            elif q == 1:
                c1[a, b] = val
            elif q == 2:
                c2[a, b] = val
            elif q == 3:
                c3[a, b] = val
            elif q == 4:
                c4[a, b] = val
            elif q == 5:
                c5[a, b] = val
            elif q == 6:
                c6[a, b] = val
            elif q == 7:
                c7[a, b] = val
            else:
                c8[a, b] = val
            rho += val
            if q == 1 or q == 5 or q == 8:
                ux += val
            if q == 3 or q == 6 or q == 7:
                ux -= val
            if q == 2 or q == 5 or q == 6:
                uy += val
            if q == 4 or q == 7 or q == 8:
                uy -= val
        rho_c[a, b, 0] = rho
        rs = ti.max(rho, 1e-30)
        v_c[a, b, 0] = ti.Vector([ux / rs, uy / rs, 0.0])


def _i32_field(values):
    arr = np.ascontiguousarray(values, dtype=np.int32)
    f = ti.field(ti.i32, shape=(arr.size,))
    f.from_numpy(arr)
    return f


class InterfaceExchange:
    """Cached GPU exchange between one parent solver and one child patch.

    The maps are built at construction from the (static) patch rectangle:
    ``restrict_map`` covers r*r child cells per parent cell; ``overlay_map``
    lists outermost ghost-ring cells first, then the remaining child cells,
    so ``overlay(alpha)`` and ``overlay(alpha, all_cells=True)`` share the same
    cached fields.
    """

    def __init__(self, child_solver, parent_solver, region, r: int, halo: int):
        self.child = child_solver
        self.parent = parent_solver
        self.region = region
        self.r = int(r)
        self.halo = int(halo)
        px, py = int(parent_solver.nx), int(parent_solver.ny)
        nx, ny = int(child_solver.nx), int(child_solver.ny)
        self.pre = ti.field(ti.f32, shape=(9, px, py))
        self.post = ti.field(ti.f32, shape=(9, px, py))

        nci, ncj = region.i1 - region.i0, region.j1 - region.j0
        ci = np.repeat(np.arange(region.i0, region.i1), ncj)
        cj = np.tile(np.arange(region.j0, region.j1), nci)
        self._r_ci = _i32_field(ci)
        self._r_cj = _i32_field(cj)
        # First child of each covered coarse cell, in (x, y) order; the
        # r*r children themselves are visited inside the restrict kernel.
        self._r_ai = _i32_field(
            np.repeat(self.halo + np.arange(nci) * self.r, ncj)
        )
        self._r_bj = _i32_field(
            np.tile(self.halo + np.arange(ncj) * self.r, nci)
        )
        self._r_n = nci * ncj

        # Ghost ring first, then all remaining cells (for seeding).
        edge = self.halo - 1
        mask = np.zeros((nx, ny), dtype=bool)
        mask[edge, :] = mask[-edge - 1, :] = True
        mask[:, edge] = mask[:, -edge - 1] = True
        order = np.concatenate((np.argwhere(mask), np.argwhere(~mask)), axis=0)
        a_idx, b_idx = order[:, 0], order[:, 1]
        ci_all = np.clip((a_idx - self.halo) // self.r + region.i0, 0, px - 1)
        cj_all = np.clip((b_idx - self.halo) // self.r + region.j0, 0, py - 1)
        self._o_ci = _i32_field(ci_all)
        self._o_cj = _i32_field(cj_all)
        self._o_ai = _i32_field(a_idx)
        self._o_bj = _i32_field(b_idx)
        self._o_n_ghost = int(mask.sum())
        self._o_n_all = int(nx * ny)
        self._c = tuple(child_solver.f_comp)
        self._p = tuple(parent_solver.f_comp)
        self._c_buffer = tuple(child_solver.F_comp)

    def store_pre(self) -> None:
        _copy_f(*self._p, self.pre, int(self.parent.nx), int(self.parent.ny))

    def store_post(self) -> None:
        _copy_f(*self._p, self.post, int(self.parent.nx), int(self.parent.ny))

    def sync_ab(self) -> None:
        _sync_ab_f(self._c, self._c_buffer)

    def restrict(self) -> None:
        _restrict(
            *self._c, *self._p, self.parent.rho, self.parent.v,
            self._r_ci, self._r_cj, self._r_ai, self._r_bj,
            self._r_n, self.r,
        )

    def overlay(self, alpha: float = 1.0, all_cells: bool = False) -> None:
        _overlay(
            *self._c, self.pre, self.post, self.child.rho, self.child.v,
            self._o_ci, self._o_cj, self._o_ai, self._o_bj,
            self._o_n_all if all_cells else self._o_n_ghost, float(alpha),
        )
