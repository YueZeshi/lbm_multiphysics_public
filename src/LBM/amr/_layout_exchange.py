"""Static coarse/fine exchange kernels shared by the 2D/3D/ax AMR drivers.

Role:
    Provide device-resident restriction/prolongation for arbitrary D2Q9,
    D3Q19 and D2Q9-axial velocity sets. Velocity tables and index maps are
    cached once at construction; no host DDF round trips occur while stepping.
Callers:
    ``FixedAMR3D`` / ``FixedAMRAxial`` in :mod:`LBM.amr`; the 2D driver keeps
    its own specialised exchange for backwards compatibility.
"""

import numpy as np
import taichi as ti


@ti.kernel
def _copy_f_2d(fs: ti.template(), dst: ti.template()):
    for q in ti.static(range(len(fs))):
        for i, j in fs[q]:
            dst[q, i, j] = fs[q][i, j]


@ti.kernel
def _copy_f_3d(fs: ti.template(), dst: ti.template()):
    for q in ti.static(range(len(fs))):
        for i, j, k in fs[q]:
            dst[q, i, j, k] = fs[q][i, j, k]


@ti.kernel
def _sync_ab_2d(fs: ti.template(), dst: ti.template()):
    """Keep the AB post-stream buffer in phase with an overwritten f field."""
    for q in ti.static(range(len(fs))):
        for i, j in fs[q]:
            dst[q][i, j] = fs[q][i, j]


@ti.kernel
def _sync_ab_3d(fs: ti.template(), dst: ti.template()):
    for q in ti.static(range(len(fs))):
        for i, j, k in fs[q]:
            dst[q][i, j, k] = fs[q][i, j, k]


@ti.kernel
def _restrict_2d(
    cfs: ti.template(), pfs: ti.template(), ai: ti.template(), aj: ti.template(),
    ri: ti.template(), rj: ti.template(),
    prho: ti.template(), pv: ti.template(),
    sc: ti.template(), sp: ti.template(), e: ti.template(), r: ti.i32,
):
    for p in range(ai.shape[0]):
        i, j = ai[p], aj[p]
        a0, b0 = ri[p], rj[p]
        rho = 0.0
        ux = 0.0
        uy = 0.0
        for q in ti.static(range(len(e))):
            acc = 0.0
            for da in range(r):
                for db in range(r):
                    acc += cfs[q][a0 + da, b0 + db] * sc[a0 + da, b0 + db]
            val = acc / (r * r) / sp[i, j]
            pfs[q][i, j] = val
            rho += val * sp[i, j]
            ux += ti.static(e[q][0]) * val * sp[i, j]
            uy += ti.static(e[q][1]) * val * sp[i, j]
        inv = 1.0 / ti.max(rho, 1.0e-30)
        prho[i, j] = rho
        pv[i, j] = ti.Vector([ux * inv, uy * inv, 0.0])


@ti.kernel
def _restrict_3d(
    cfs: ti.template(), pfs: ti.template(), ai: ti.template(), aj: ti.template(),
    ak: ti.template(), ri: ti.template(), rj: ti.template(), rk: ti.template(),
    prho: ti.template(), pv: ti.template(),
    sc: ti.template(), sp: ti.template(), e: ti.template(), r: ti.i32,
):
    for p in range(ai.shape[0]):
        i, j, k = ai[p], aj[p], ak[p]
        a0, b0, c0 = ri[p], rj[p], rk[p]
        rho = 0.0
        ux = 0.0
        uy = 0.0
        uz = 0.0
        for q in ti.static(range(len(e))):
            acc = 0.0
            for da in range(r):
                for db in range(r):
                    for dc in range(r):
                        acc += cfs[q][a0 + da, b0 + db, c0 + dc] * sc[a0 + da, b0 + db, c0 + dc]
            val = acc / (r * r * r) / sp[i, j, k]
            pfs[q][i, j, k] = val
            rho += val * sp[i, j, k]
            ux += ti.static(e[q][0]) * val * sp[i, j, k]
            uy += ti.static(e[q][1]) * val * sp[i, j, k]
            uz += ti.static(e[q][2]) * val * sp[i, j, k]
        inv = 1.0 / ti.max(rho, 1.0e-30)
        prho[i, j, k] = rho
        pv[i, j, k] = ti.Vector([ux * inv, uy * inv, uz * inv])


@ti.kernel
def _overlay_2d(
    pre: ti.template(), post: ti.template(), cfs: ti.template(),
    ci: ti.template(), cj: ti.template(), ai: ti.template(), aj: ti.template(),
    mask: ti.template(), crho: ti.template(), cv: ti.template(),
    sc: ti.template(), sp: ti.template(), e: ti.template(),
    alpha: ti.f32, force: ti.i32,
):
    for p in range(ci.shape[0]):
        if mask[p] == 0 and force == 0:
            continue
        a, b = ci[p], cj[p]
        i, j = ai[p], aj[p]
        rho = 0.0
        ux = 0.0
        uy = 0.0
        scale = sp[i, j] / sc[a, b]
        for q in ti.static(range(len(e))):
            val = ((1.0 - alpha) * pre[q, i, j] + alpha * post[q, i, j]) * scale
            cfs[q][a, b] = val
            rho += val * sc[a, b]
            ux += ti.static(e[q][0]) * val * sc[a, b]
            uy += ti.static(e[q][1]) * val * sc[a, b]
        inv = 1.0 / ti.max(rho, 1.0e-30)
        crho[a, b] = rho
        cv[a, b] = ti.Vector([ux * inv, uy * inv, 0.0])


@ti.kernel
def _overlay_3d(
    pre: ti.template(), post: ti.template(), cfs: ti.template(),
    ci: ti.template(), cj: ti.template(), ck: ti.template(),
    ai: ti.template(), aj: ti.template(), ak: ti.template(),
    mask: ti.template(), crho: ti.template(), cv: ti.template(),
    sc: ti.template(), sp: ti.template(), e: ti.template(),
    alpha: ti.f32, force: ti.i32,
):
    for p in range(ci.shape[0]):
        if mask[p] == 0 and force == 0:
            continue
        a, b, c = ci[p], cj[p], ck[p]
        i, j, k = ai[p], aj[p], ak[p]
        rho = 0.0
        ux = 0.0
        uy = 0.0
        uz = 0.0
        scale = sp[i, j, k] / sc[a, b, c]
        for q in ti.static(range(len(e))):
            val = ((1.0 - alpha) * pre[q, i, j, k] + alpha * post[q, i, j, k]) * scale
            cfs[q][a, b, c] = val
            rho += val * sc[a, b, c]
            ux += ti.static(e[q][0]) * val * sc[a, b, c]
            uy += ti.static(e[q][1]) * val * sc[a, b, c]
            uz += ti.static(e[q][2]) * val * sc[a, b, c]
        inv = 1.0 / ti.max(rho, 1.0e-30)
        crho[a, b, c] = rho
        cv[a, b, c] = ti.Vector([ux * inv, uy * inv, uz * inv])


@ti.kernel
def _copy_fv_2d(fs: ti.template(), dst: ti.template(), nq: ti.template()):
    for i, j in fs:
        for q in ti.static(range(nq)):
            dst[q, i, j] = fs[i, j][q]


@ti.kernel
def _restrict_v_2d(
    cfs: ti.template(), pfs: ti.template(), ai: ti.template(), aj: ti.template(),
    ri: ti.template(), rj: ti.template(),
    prho: ti.template(), pv: ti.template(),
    sc: ti.template(), sp: ti.template(), e: ti.template(), r: ti.i32,
):
    for p in range(ai.shape[0]):
        i, j = ai[p], aj[p]
        a0, b0 = ri[p], rj[p]
        rho = 0.0
        ux = 0.0
        uy = 0.0
        out = ti.Vector.zero(ti.f32, 9)
        for q in ti.static(range(len(e))):
            acc = 0.0
            for da in range(r):
                for db in range(r):
                    acc += cfs[a0 + da, b0 + db][q] * sc[a0 + da, b0 + db]
            val = acc / (r * r) / sp[i, j]
            out[q] = val
            rho += val * sp[i, j]
            ux += ti.static(e[q][0]) * val * sp[i, j]
            uy += ti.static(e[q][1]) * val * sp[i, j]
        pfs[i, j] = out
        inv = 1.0 / ti.max(rho, 1.0e-30)
        prho[i, j] = rho
        pv[i, j] = ti.Vector([ux * inv, uy * inv, 0.0])


@ti.kernel
def _overlay_v_2d(
    pre: ti.template(), post: ti.template(), cfs: ti.template(),
    ci: ti.template(), cj: ti.template(), ai: ti.template(), aj: ti.template(),
    mask: ti.template(), crho: ti.template(), cv: ti.template(),
    sc: ti.template(), sp: ti.template(), e: ti.template(),
    alpha: ti.f32, force: ti.i32,
):
    for p in range(ci.shape[0]):
        if mask[p] == 0 and force == 0:
            continue
        a, b = ci[p], cj[p]
        i, j = ai[p], aj[p]
        rho = 0.0
        ux = 0.0
        uy = 0.0
        scale = sp[i, j] / sc[a, b]
        out = ti.Vector.zero(ti.f32, 9)
        for q in ti.static(range(len(e))):
            val = ((1.0 - alpha) * pre[q, i, j] + alpha * post[q, i, j]) * scale
            out[q] = val
            rho += val * sc[a, b]
            ux += ti.static(e[q][0]) * val * sc[a, b]
            uy += ti.static(e[q][1]) * val * sc[a, b]
        cfs[a, b] = out
        inv = 1.0 / ti.max(rho, 1.0e-30)
        crho[a, b] = rho
        cv[a, b] = ti.Vector([ux * inv, uy * inv, 0.0])


@ti.kernel
def _overlay_v_scalar_2d(
    pre: ti.template(), post: ti.template(), dst: ti.template(),
    ci: ti.template(), cj: ti.template(), ai: ti.template(), aj: ti.template(),
    mask: ti.template(), crho: ti.template(), cv: ti.template(),
    sc: ti.template(), sp: ti.template(), e: ti.template(),
    alpha: ti.f32, force: ti.i32,
):
    """Vector-field variant that stages into a scalar (9, nx, ny) field.

    Taichi 1.7.4 crashes when writing a component of a Vector.field through a
    tuple template argument, while reading it is safe. Staging into a scalar
    field and copying back host-side avoids that compiler defect (R16).
    """
    for p in range(ci.shape[0]):
        if mask[p] == 0 and force == 0:
            continue
        a, b = ci[p], cj[p]
        i, j = ai[p], aj[p]
        rho = 0.0
        ux = 0.0
        uy = 0.0
        scale = sp[i, j] / sc[a, b]
        for q in ti.static(range(len(e))):
            val = ((1.0 - alpha) * pre[q, i, j] + alpha * post[q, i, j]) * scale
            dst[q, a, b] = val
            rho += val * sc[a, b]
            ux += ti.static(e[q][0]) * val * sc[a, b]
            uy += ti.static(e[q][1]) * val * sc[a, b]
        inv = 1.0 / ti.max(rho, 1.0e-30)
        crho[a, b] = rho
        cv[a, b] = ti.Vector([ux * inv, uy * inv, 0.0])


class LayoutExchange:
    """Cached static interface between one parent and one child solver.

    ``scale`` is the per-cell factor converting stored populations to physical
    distribution functions (1 for 2D/3D, 1/r for the axial G field). The child
    and parent factors may differ; restriction and prolongation both carry the
    ratio so axial patches remain consistent with ``G = r*f`` (R29/R30).
    """

    def __init__(
        self, child, parent, region, r, halo, ndim, e,
        child_scale=None, parent_scale=None, field_kind="scalar", shape=None,
    ):
        self.child = child
        self.parent = parent
        self.r = int(r)
        self.halo = int(halo)
        self.ndim = int(ndim)
        self.e = tuple(tuple(int(v) for v in row) for row in e)
        nq = len(self.e)
        if shape is None:
            shape = (int(child.nx), int(child.ny))
            if ndim == 3:
                shape = shape + (int(child.nz),)
        self._shape = tuple(int(s) for s in shape)
        self.field_kind = field_kind
        self._cfs = child.G_comp if field_kind == "vector" else tuple(child.f_comp)
        self._pfs = parent.G_comp if field_kind == "vector" else tuple(parent.f_comp)
        self._cfs_buffer = (
            child.G_buffer if field_kind == "vector"
            else tuple(child.F_comp) if hasattr(child, "F_comp") else None
        )
        self._pfs_buffer = (
            parent.G_buffer if field_kind == "vector"
            else tuple(parent.F_comp) if hasattr(parent, "F_comp") else None
        )
        self._crho, self._cv = child.rho, child.v
        self._prho, self._pv = parent.rho, parent.v
        self._sc = child_scale if child_scale is not None else self._ones(child, ndim)
        self._sp = parent_scale if parent_scale is not None else self._ones(parent, ndim)

        pshape = tuple(int(s) for s in parent.rho.shape)
        shape = (nq,) + pshape
        self._pre = ti.field(ti.f32, shape=shape)
        self._post = ti.field(ti.f32, shape=shape)
        # Vector overlay stages into a child-shaped scalar field because the
        # parent snapshot above has a different shape on refined patches.
        self._vector_tmp = (
            ti.field(ti.f32, shape=(nq,) + self._shape)
            if field_kind == "vector" else None
        )

        starts, children, masks = self._build_maps(region)
        self._ai = self._field_1d(starts[0])
        self._aj = self._field_1d(starts[1])
        if ndim == 3:
            self._ak = self._field_1d(starts[2])
        self._ci = self._field_1d(children[0])
        self._cj = self._field_1d(children[1])
        if ndim == 3:
            self._ck = self._field_1d(children[2])
        self._mask = self._field_1d(masks)
        # Dedicated restriction maps: one entry per covered coarse cell, with
        # its parent index and the first fine child index. The overlay maps
        # above are child-major and include halo duplicates, so reusing them
        # for restriction would read the wrong fine cells (and can go OOB).
        r, h = self.r, self.halo
        pi, pj, pk, ri, rj, rk = [], [], [], [], [], []
        for a in range(h, h + r * (region.i1 - region.i0), r):
            for b in range(h, h + r * (region.j1 - region.j0), r):
                ks = (range(h, h + r * (region.k1 - region.k0), r)
                      if ndim == 3 else (None,))
                for c in ks:
                    pi.append(region.i0 + (a - h) // r)
                    pj.append(region.j0 + (b - h) // r)
                    ri.append(a)
                    rj.append(b)
                    if ndim == 3:
                        pk.append(region.k0 + (c - h) // r)
                        rk.append(c)
        f = self._field_1d
        self._pi, self._pj = f(np.asarray(pi, dtype=np.int32)), f(np.asarray(pj, dtype=np.int32))
        self._ri, self._rj = f(np.asarray(ri, dtype=np.int32)), f(np.asarray(rj, dtype=np.int32))
        self._pk = f(np.asarray(pk, dtype=np.int32)) if ndim == 3 else None
        self._rk = f(np.asarray(rk, dtype=np.int32)) if ndim == 3 else None

    @staticmethod
    def _ones(solver, ndim):
        shape = (int(solver.nx), int(solver.ny))
        if ndim == 3:
            shape = shape + (int(solver.nz),)
        f = ti.field(ti.f32, shape=shape)
        f.from_numpy(np.ones(shape, dtype=np.float32))
        return f

    @staticmethod
    def _field_1d(values):
        f = ti.field(ti.i32, shape=(len(values),))
        f.from_numpy(np.asarray(values, dtype=np.int32))
        return f

    def _build_maps(self, region):
        """Return parent first-child indices, child indices and halo masks."""
        r, h = self.r, self.halo
        ai, aj, ak_all, ci, cj, ck_all, mask = [], [], [], [], [], [], []
        for a in range(self._shape[0]):
            for b in range(self._shape[1]):
                if self.ndim == 3:
                    for c in range(self._shape[2]):
                        ii = region.i0 + (a - h) // r
                        jj = region.j0 + (b - h) // r
                        kk = region.k0 + (c - h) // r
                        edge = (
                            a < h or a >= h + r * (region.i1 - region.i0)
                            or b < h or b >= h + r * (region.j1 - region.j0)
                            or c < h or c >= h + r * (region.k1 - region.k0)
                        )
                        ai.append(ii); aj.append(jj); ak_all.append(kk)
                        ci.append(a); cj.append(b); ck_all.append(c)
                        mask.append(int(edge))
                else:
                    ii = region.i0 + (a - h) // r
                    jj = region.j0 + (b - h) // r
                    edge = (
                        a < h or a >= h + r * (region.i1 - region.i0)
                        or b < h or b >= h + r * (region.j1 - region.j0)
                    )
                    ai.append(ii); aj.append(jj)
                    ci.append(a); cj.append(b)
                    mask.append(int(edge))
        starts = [np.asarray(ai, dtype=np.int32), np.asarray(aj, dtype=np.int32)]
        children = [np.asarray(ci, dtype=np.int32), np.asarray(cj, dtype=np.int32)]
        if self.ndim == 3:
            starts.append(np.asarray(ak_all, dtype=np.int32))
            children.append(np.asarray(ck_all, dtype=np.int32))
        return starts, children, np.asarray(mask, dtype=np.int32)

    def store_pre(self):
        self._copy(self._pre)

    def store_post(self):
        self._copy(self._post)

    def _copy(self, dst):
        if self.field_kind == "vector":
            _copy_fv_2d(self._pfs, dst, len(self.e))
        elif self.ndim == 2:
            _copy_f_2d(self._pfs, dst)
        else:
            _copy_f_3d(self._pfs, dst)

    def sync_ab(self):
        """Sync the post-stream buffer with the DDFs just written by overlay.

        AB collision reads ``f_comp`` but macro recovery reads ``F_comp``.
        Overwriting only one side leaves stale populations in cells that no
        neighbour targets, which silently destroys mass on non-uniform fields.
        """
        if self._cfs_buffer is None:
            return
        if self.field_kind == "vector":
            # Writing a Vector.field component through ti.template crashes on
            # Taichi 1.7.4/Windows; a host staging copy is safe here (rare path).
            vals = self._cfs.to_numpy()
            self._cfs_buffer.from_numpy(np.ascontiguousarray(vals))
        elif self.ndim == 2:
            _sync_ab_2d(self._cfs, self._cfs_buffer)
        else:
            _sync_ab_3d(self._cfs, self._cfs_buffer)

    def sync_parent_ab(self):
        """Keep the coarse AB buffer in phase after a late restriction."""
        if self._pfs_buffer is None:
            return
        if self.field_kind == "vector":
            vals = self._pfs.to_numpy()
            self._pfs_buffer.from_numpy(np.ascontiguousarray(vals))
        elif self.ndim == 2:
            _sync_ab_2d(self._pfs, self._pfs_buffer)
        else:
            _sync_ab_3d(self._pfs, self._pfs_buffer)

    def restrict(self):
        if self.field_kind == "vector":
            _restrict_v_2d(self._cfs, self._pfs, self._pi, self._pj,
                           self._ri, self._rj, self._prho, self._pv,
                           self._sc, self._sp, self.e, self.r)
        elif self.ndim == 2:
            _restrict_2d(self._cfs, self._pfs, self._pi, self._pj,
                         self._ri, self._rj, self._prho, self._pv,
                         self._sc, self._sp, self.e, self.r)
        else:
            _restrict_3d(self._cfs, self._pfs, self._pi, self._pj, self._pk,
                         self._ri, self._rj, self._rk, self._prho, self._pv,
                         self._sc, self._sp, self.e, self.r)

    def overlay(self, alpha=1.0, all_cells=False):
        force = 1 if all_cells else 0
        if self.field_kind == "vector":
            _overlay_v_scalar_2d(
                self._pre, self._post, self._vector_tmp,
                self._ci, self._cj, self._ai, self._aj, self._mask,
                self._crho, self._cv, self._sc, self._sp, self.e,
                float(alpha), force,
            )
            vals = self._vector_tmp.to_numpy()
            self._cfs.from_numpy(
                np.ascontiguousarray(np.moveaxis(vals, 0, -1), dtype=np.float32)
            )
        elif self.ndim == 2:
            _overlay_2d(self._pre, self._post, self._cfs, self._ci, self._cj,
                        self._ai, self._aj, self._mask, self._crho, self._cv,
                        self._sc, self._sp, self.e, float(alpha), force)
        else:
            _overlay_3d(self._pre, self._post, self._cfs, self._ci, self._cj,
                        self._ck, self._ai, self._aj, self._ak, self._mask,
                        self._crho, self._cv, self._sc, self._sp, self.e,
                        float(alpha), force)
