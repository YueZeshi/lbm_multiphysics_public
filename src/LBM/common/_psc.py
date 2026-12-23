"""Role: PSC / IMB moving-boundary coupling (partially saturated cells).

    Per-cell solid fraction ``B`` blends the regular LBM collision with a solid
    collision (Noble & Torczynski 1998); momentum exchange gives the force and
    torque on each body. Geometry is integrated analytically (R88), never
    sampled onto the nearest cell.

    Callers: ``LBM2D/_core.py`` (manager), ``LBM2D/_flow.py`` (collision hook),
    ``LBM2D/_evolution.py`` (per-step B update / particle integration).
"""

import numpy as np
import taichi as ti


@ti.func
def _segment_primitive(t: ti.f64, radius: ti.f64) -> ti.f64:
    """Antiderivative of ``sqrt(radius^2 - t^2)`` at ``t`` (f64: see below).

    The primitive is ~R^2*asin(t/R) and neighbouring evaluations are subtracted,
    so f32 asin error (~1e-4 relative) leaks into a cut-cell fraction at the
    1e-3 level and breaks x/y symmetry.  Only boundary cells run this, so f64
    is affordable even on consumer GPUs.
    """
    clipped = ti.max(-radius, ti.min(radius, t))
    return 0.5 * (
        clipped * ti.sqrt(ti.max(radius * radius - clipped * clipped, 0.0))
        + radius * radius * ti.math.asin(clipped / ti.max(radius, 1e-30))
    )


@ti.func
def _slice_integral(
    u: ti.f64, v: ti.f64, cx: ti.f64, radius: ti.f64,
    yl: ti.f64, yh: ti.f64,
) -> ti.f64:
    """Closed-form ``int_u^v [min(yh, ch) - max(yl, -ch)]^+ dx`` (one branch)."""
    mid = 0.5 * (u + v)
    chord = ti.sqrt(ti.max(radius * radius - (mid - cx) * (mid - cx), 0.0))
    du = v - u
    p0 = _segment_primitive(u - cx, radius)
    p1 = _segment_primitive(v - cx, radius)
    value = ti.cast(0.0, ti.f64)
    if chord <= yl or chord <= -yh:
        # Box entirely above (yl >= chord) or below (-yh >= chord) the disc.
        value = 0.0
    elif chord >= yh and chord >= -yl:
        value = (yh - yl) * du
    elif chord <= yh and chord <= -yl:
        value = 2.0 * (p1 - p0)
    elif chord >= yh:
        # lower edge is outside the circle: interval [-chord, yh]
        value = yh * du + (p1 - p0)
    elif chord >= -yl:
        # upper edge is outside the circle: interval [yl, chord]
        value = (p1 - p0) - yl * du
    return value


@ti.func
def _chord_integral(
    a0: ti.f64, a1: ti.f64, b0: ti.f64, b1: ti.f64,
    ca: ti.f64, cb: ti.f64, radius: ti.f64,
) -> ti.f64:
    """Exact ``int_a [min(b1, ch) - max(b0, -ch)]^+ da`` for a disc.

    ``ch(a) = sqrt(R^2 - (a-ca)^2)``; the integrand is closed-form between the
    branch points ``ch = |b0-cb|`` / ``ch = |b1-cb|``.  The sorted breakpoints
    are walked without a dynamic array (Taichi local-vector writes at a
    runtime index are not reliable): each pass takes the smallest point above
    ``cur``.
    """
    total = ti.cast(0.0, ti.f64)
    lo = ti.max(a0, ca - radius)
    hi = ti.min(a1, ca + radius)
    bl = b0 - cb
    bh = b1 - cb
    if hi > lo and bh > bl:
        cur = lo
        guard = 0
        # Runtime walk (not unrolled): the 3D caller inlines this func many
        # times and a fully static expansion made Taichi compilation explode.
        while cur < hi and guard < 8:
            nxt = hi
            if ca > cur and ca < nxt:
                nxt = ca
            t0 = ti.abs(bl)
            if t0 < radius:
                off = ti.sqrt(radius * radius - t0 * t0)
                if ca - off > cur and ca - off < nxt:
                    nxt = ca - off
                if ca + off > cur and ca + off < nxt:
                    nxt = ca + off
            t1 = ti.abs(bh)
            if t1 < radius:
                off = ti.sqrt(radius * radius - t1 * t1)
                if ca - off > cur and ca - off < nxt:
                    nxt = ca - off
                if ca + off > cur and ca + off < nxt:
                    nxt = ca + off
            if nxt > cur:
                total += _slice_integral(cur, nxt, ca, radius, bl, bh)
                cur = nxt
            else:
                cur = hi
            guard += 1
    return ti.max(total, 0.0)


@ti.func
def disc_cell_area(
    cx: ti.f32, cy: ti.f32, radius: ti.f32,
    x0: ti.f32, x1: ti.f32, y0: ti.f32, y1: ti.f32,
) -> ti.f64:
    """Exact area of a disc clipped to an axis-aligned cell (2D control cell)."""
    return _chord_integral(
        ti.cast(x0, ti.f64), ti.cast(x1, ti.f64),
        ti.cast(y0, ti.f64), ti.cast(y1, ti.f64),
        ti.cast(cx, ti.f64), ti.cast(cy, ti.f64), ti.cast(radius, ti.f64),
    )


_GN = (
    -0.8611363115940526, -0.3399810435848563,
    0.3399810435848563, 0.8611363115940526,
)
_GW = (
    0.3478548451374538, 0.6521451548625461,
    0.6521451548625461, 0.3478548451374538,
)


@ti.func
def _sphere_slice_integral(
    u: ti.f64, v: ti.f64, cx: ti.f64, cy: ti.f64, cz: ti.f64, radius: ti.f64,
    y0: ti.f64, y1: ti.f64, z0: ti.f64, z1: ti.f64,
) -> ti.f64:
    """``int_u^v A(x) dx`` for one smooth panel, 4-point Gauss on the disc area."""
    mid = 0.5 * (u + v)
    half = 0.5 * (v - u)
    x = mid + half * _GN[0]
    rho = ti.sqrt(ti.max(radius * radius - (x - cx) * (x - cx), 0.0))
    total = _GW[0] * _chord_integral(y0, y1, z0, z1, cy, cz, rho)
    x = mid + half * _GN[1]
    rho = ti.sqrt(ti.max(radius * radius - (x - cx) * (x - cx), 0.0))
    total += _GW[1] * _chord_integral(y0, y1, z0, z1, cy, cz, rho)
    x = mid + half * _GN[2]
    rho = ti.sqrt(ti.max(radius * radius - (x - cx) * (x - cx), 0.0))
    total += _GW[2] * _chord_integral(y0, y1, z0, z1, cy, cz, rho)
    x = mid + half * _GN[3]
    rho = ti.sqrt(ti.max(radius * radius - (x - cx) * (x - cx), 0.0))
    total += _GW[3] * _chord_integral(y0, y1, z0, z1, cy, cz, rho)
    return total * half


@ti.func
def sphere_cell_volume(
    cx: ti.f32, cy: ti.f32, cz: ti.f32, radius: ti.f32,
    x0: ti.f32, x1: ti.f32, y0: ti.f32, y1: ti.f32, z0: ti.f32, z1: ti.f32,
) -> ti.f64:
    """Exact sphere volume inside a Cartesian cell (``int A(x) dx``).

    ``A(x)`` is the analytic disc/rectangle overlap of the slice; it is smooth
    between the radii where the slice circle touches a box edge or corner, so
    the x axis is split at exactly those points and each panel gets 4-point
    Gauss (the host twin is ``GEO/_volume_fraction.py::_sphere_box_volume``).
    """
    cxd = ti.cast(cx, ti.f64)
    cyd = ti.cast(cy, ti.f64)
    czd = ti.cast(cz, ti.f64)
    rd = ti.cast(radius, ti.f64)
    x0d = ti.cast(x0, ti.f64)
    x1d = ti.cast(x1, ti.f64)
    y0d = ti.cast(y0, ti.f64)
    y1d = ti.cast(y1, ti.f64)
    z0d = ti.cast(z0, ti.f64)
    z1d = ti.cast(z1, ti.f64)
    ry0 = y0d - cyd
    ry1 = y1d - cyd
    rz0 = z0d - czd
    rz1 = z1d - czd
    lo = ti.max(x0d, cxd - rd)
    hi = ti.min(x1d, cxd + rd)
    vol = ti.cast(0.0, ti.f64)
    if hi > lo:
        cur = lo
        guard = 0
        while cur < hi and guard < 24:
            nxt = hi
            if cxd > cur and cxd < nxt:
                nxt = cxd
            t = ti.abs(ry0)
            if t > 0.0 and t < rd:
                off = ti.sqrt(rd * rd - t * t)
                if cxd - off > cur and cxd - off < nxt:
                    nxt = cxd - off
                if cxd + off > cur and cxd + off < nxt:
                    nxt = cxd + off
            t = ti.abs(ry1)
            if t > 0.0 and t < rd:
                off = ti.sqrt(rd * rd - t * t)
                if cxd - off > cur and cxd - off < nxt:
                    nxt = cxd - off
                if cxd + off > cur and cxd + off < nxt:
                    nxt = cxd + off
            t = ti.abs(rz0)
            if t > 0.0 and t < rd:
                off = ti.sqrt(rd * rd - t * t)
                if cxd - off > cur and cxd - off < nxt:
                    nxt = cxd - off
                if cxd + off > cur and cxd + off < nxt:
                    nxt = cxd + off
            t = ti.abs(rz1)
            if t > 0.0 and t < rd:
                off = ti.sqrt(rd * rd - t * t)
                if cxd - off > cur and cxd - off < nxt:
                    nxt = cxd - off
                if cxd + off > cur and cxd + off < nxt:
                    nxt = cxd + off
            t = ti.sqrt(ry0 * ry0 + rz0 * rz0)
            if t > 0.0 and t < rd:
                off = ti.sqrt(rd * rd - t * t)
                if cxd - off > cur and cxd - off < nxt:
                    nxt = cxd - off
                if cxd + off > cur and cxd + off < nxt:
                    nxt = cxd + off
            t = ti.sqrt(ry0 * ry0 + rz1 * rz1)
            if t > 0.0 and t < rd:
                off = ti.sqrt(rd * rd - t * t)
                if cxd - off > cur and cxd - off < nxt:
                    nxt = cxd - off
                if cxd + off > cur and cxd + off < nxt:
                    nxt = cxd + off
            t = ti.sqrt(ry1 * ry1 + rz0 * rz0)
            if t > 0.0 and t < rd:
                off = ti.sqrt(rd * rd - t * t)
                if cxd - off > cur and cxd - off < nxt:
                    nxt = cxd - off
                if cxd + off > cur and cxd + off < nxt:
                    nxt = cxd + off
            t = ti.sqrt(ry1 * ry1 + rz1 * rz1)
            if t > 0.0 and t < rd:
                off = ti.sqrt(rd * rd - t * t)
                if cxd - off > cur and cxd - off < nxt:
                    nxt = cxd - off
                if cxd + off > cur and cxd + off < nxt:
                    nxt = cxd + off
            if nxt > cur:
                vol += _sphere_slice_integral(
                    cur, nxt, cxd, cyd, czd, rd, y0d, y1d, z0d, z1d
                )
                cur = nxt
            else:
                cur = hi
            guard += 1
    return ti.max(vol, 0.0)


@ti.func
def ax_sphere_cell_fraction(
    cr: ti.f32, cz: ti.f32, radius: ti.f32,
    r0: ti.f32, r1: ti.f32, z0: ti.f32, z1: ti.f32,
) -> ti.f64:
    """Sphere volume fraction of an axisymmetric annulus cell.

    For fixed z the sphere occupies ``r <= rho(z)``; the ring integral is
    ``pi*(min(r1,rho)^2 - r0^2)``, split at ``rho = r0`` / ``rho = r1`` and
    integrated over z with 4-point Gauss.
    """
    czd = ti.cast(cz, ti.f64)
    rd = ti.cast(radius, ti.f64)
    r0d = ti.cast(r0, ti.f64)
    r1d = ti.cast(r1, ti.f64)
    z0d = ti.cast(z0, ti.f64)
    z1d = ti.cast(z1, ti.f64)
    pi = 3.141592653589793
    cell_vol = pi * (r1d * r1d - r0d * r0d) * (z1d - z0d)
    acc = ti.cast(0.0, ti.f64)
    lo = ti.max(z0d, czd - rd)
    hi = ti.min(z1d, czd + rd)
    if hi > lo and cell_vol > 0.0:
        cur = lo
        for _ in ti.static(range(6)):
            nxt = hi
            if czd > cur and czd < nxt:
                nxt = czd
            for k in ti.static(range(2)):
                bound = r0d if k == 0 else r1d
                if bound < rd:
                    off = ti.sqrt(rd * rd - bound * bound)
                    for sg in ti.static(range(2)):
                        p = czd - off if sg == 0 else czd + off
                        if p > cur and p < nxt:
                            nxt = p
            if nxt > cur:
                mid = 0.5 * (cur + nxt)
                half = 0.5 * (nxt - cur)
                for g in ti.static(range(4)):
                    z = mid + half * ti.static(_GN[g])
                    rho = ti.sqrt(ti.max(rd * rd - (z - czd) * (z - czd), 0.0))
                    rr = ti.min(r1d, rho)
                    if rr > r0d:
                        acc += ti.static(_GW[g]) * half * pi * (rr * rr - r0d * r0d)
                cur = nxt
    return ti.max(acc / ti.max(cell_vol, 1e-300), 0.0)


@ti.data_oriented
class PSCManager:
    """PSC solid-fraction field, momentum exchange and body dynamics.

    Geometry convention: the fraction of a flow node is the overlap with the
    node-centred control cell (2D/3D: ``[i-0.5, i+0.5]``); LBM_ax is radially
    cell-centred (``[i, i+1]``) and axially node-centred. Body centres are in
    lattice units, the same coordinates the IBM markers use.
    """

    def __init__(self, lbm, max_bodies: int = 8):
        self.lbm = lbm
        self.max_bodies = int(max_bodies)
        self._is_ax = hasattr(lbm, "r_field")
        self._is_3d = (not self._is_ax) and int(getattr(lbm, "nz", 1)) > 1
        if self._is_ax:
            self.nx, self.ny, self.nz = lbm.nr, lbm.nz, 1
        else:
            self.nx = lbm.nx
            self.ny = lbm.ny
            self.nz = int(lbm.nz) if self._is_3d else 1
        self.dt = float(lbm.dt)
        self.dx = float(getattr(lbm, "dx", 1.0))

        self.n_bodies = ti.field(int, shape=())
        self.pos = ti.Vector.field(3, float, shape=(self.max_bodies,))
        self.vel = ti.Vector.field(3, float, shape=(self.max_bodies,))
        self.omega = ti.Vector.field(3, float, shape=(self.max_bodies,))
        self.radius = ti.field(float, shape=(self.max_bodies,))
        self.mass = ti.field(float, shape=(self.max_bodies,))
        self.inertia = ti.field(float, shape=(self.max_bodies,))
        self.ext_force = ti.Vector.field(3, float, shape=(self.max_bodies,))
        self.ext_torque = ti.Vector.field(3, float, shape=(self.max_bodies,))
        self.force = ti.Vector.field(3, float, shape=(self.max_bodies,))
        self.torque = ti.Vector.field(3, float, shape=(self.max_bodies,))
        # Last exchange read-out (the working accumulators are reset each step).
        self.force_last = ti.Vector.field(3, float, shape=(self.max_bodies,))
        self.torque_last = ti.Vector.field(3, float, shape=(self.max_bodies,))
        self.has_particle = ti.field(int, shape=(self.max_bodies,))
        self.moving = ti.field(int, shape=())

        # Allocated by enable(): a disabled PSC must not pay a full-grid field.
        self.b = None
        self.u_s = None
        self.body_id = None
        self._allocated = False
        self._host_bodies = 0
        self._b_dirty = True

    # ------------------------------------------------------------------ setup
    def enable(self):
        """Allocate the per-cell fields. Call once, before the first step."""
        if self._allocated:
            return
        shape = (self.nx, self.ny) if not self._is_3d else (self.nx, self.ny, self.nz)
        self.b = ti.field(float, shape=shape)
        self.u_s = ti.Vector.field(3, float, shape=shape)
        self.body_id = ti.field(int, shape=shape)
        self.n_bodies[None] = 0
        self.moving[None] = 0
        self._allocated = True

    def add_body(self, center, radius, *, mass=1.0, inertia=None,
                 vel=(0.0, 0.0, 0.0), omega=(0.0, 0.0, 0.0), moving=True):
        """Register one spherical body (lattice units). Returns its index."""
        if self._host_bodies >= self.max_bodies:
            raise ValueError(f"PSC bodies exceed max_bodies ({self.max_bodies})")
        m = self._host_bodies
        r = float(radius)
        if r <= 0.0:
            raise ValueError(f"PSC body radius must be positive, got {r}")
        center = [float(v) for v in center]
        if len(center) == 2:
            center = center + [0.0]
        if self._is_ax and center[0] != 0.0:
            raise ValueError(
                "PSC bodies in LBM_ax must be centred on the axis (r = 0), "
                f"got r = {center[0]}"
            )
        self.pos[m] = ti.Vector(center)
        self.vel[m] = ti.Vector([float(vel[0]), float(vel[1]), float(vel[2]) if len(vel) > 2 else 0.0])
        self.omega[m] = ti.Vector([float(omega[0]), float(omega[1]), float(omega[2]) if len(omega) > 2 else 0.0])
        self.radius[m] = r
        self.mass[m] = float(mass)
        if inertia is None:
            # 2D disc I = mR^2/2; 3D / ax sphere I = 2mR^2/5.
            inertia = (0.4 if (self._is_3d or self._is_ax) else 0.5) * float(mass) * r * r
        self.inertia[m] = float(inertia)
        self.ext_force[m] = ti.Vector([0.0, 0.0, 0.0])
        self.ext_torque[m] = ti.Vector([0.0, 0.0, 0.0])
        self.force[m] = ti.Vector([0.0, 0.0, 0.0])
        self.torque[m] = ti.Vector([0.0, 0.0, 0.0])
        self.has_particle[m] = 0
        self._host_bodies += 1
        self.n_bodies[None] = self._host_bodies
        self._b_dirty = True
        if moving:
            self.moving[None] = 1

    def enable_particle(self, body=0, *, mass=None, inertia=None):
        """Let body ``body`` move under the exchanged force/torque."""
        if mass is not None:
            self.mass[body] = float(mass)
        if inertia is not None:
            self.inertia[body] = float(inertia)
        self.has_particle[body] = 1

    # ------------------------------------------------------- collision helper
    @ti.func
    def omega_s(self, f_pre: ti.f32, feq_s: ti.f32, tau: ti.f32) -> ti.f32:
        """Noble-Torczynski solid collision term for one direction.

        ``(feq_s - f) + (1 - 1/tau)(f - feq_s)`` collapses to
        ``(feq_s - f)/tau``; kept as the collapsed form (one mul less).
        """
        return (feq_s - f_pre) / tau

    # --------------------------------------------------------------- kernels
    @ti.kernel
    def _update_b_2d(self):
        """Rebuild B, wall velocity and body id (2D, node-centred cells)."""
        for i, j in ti.ndrange(self.nx, self.ny):
            b = ti.cast(0.0, ti.f64)
            bid = -1
            us = ti.Vector([0.0, 0.0, 0.0])
            for m in range(self.n_bodies[None]):
                cx = self.pos[m][0]
                cy = self.pos[m][1]
                rad = self.radius[m]
                if (
                    ti.cast(i, ti.f32) - 0.5 < cx + rad
                    and ti.cast(i, ti.f32) + 0.5 > cx - rad
                    and ti.cast(j, ti.f32) - 0.5 < cy + rad
                    and ti.cast(j, ti.f32) + 0.5 > cy - rad
                ):
                    frac = disc_cell_area(
                        cx, cy, rad,
                        ti.cast(i, ti.f32) - 0.5, ti.cast(i, ti.f32) + 0.5,
                        ti.cast(j, ti.f32) - 0.5, ti.cast(j, ti.f32) + 0.5,
                    )
                    if frac > b:
                        b = frac
                        bid = m
                        rx = ti.cast(i, ti.f32) - cx
                        ry = ti.cast(j, ti.f32) - cy
                        w = self.omega[m][2]
                        us = ti.Vector([
                            self.vel[m][0] - w * ry,
                            self.vel[m][1] + w * rx,
                            0.0,
                        ])
            self.b[i, j] = ti.cast(b, ti.f32)
            self.u_s[i, j] = us
            self.body_id[i, j] = bid

    @ti.kernel
    def _update_b_3d(self):
        """Rebuild B, wall velocity and body id (3D, node-centred cubes)."""
        for i, j, k in ti.ndrange(self.nx, self.ny, self.nz):
            b = ti.cast(0.0, ti.f64)
            bid = -1
            us = ti.Vector([0.0, 0.0, 0.0])
            for m in range(self.n_bodies[None]):
                cx = self.pos[m][0]
                cy = self.pos[m][1]
                cz = self.pos[m][2]
                rad = self.radius[m]
                if (
                    ti.cast(i, ti.f32) - 0.5 < cx + rad
                    and ti.cast(i, ti.f32) + 0.5 > cx - rad
                    and ti.cast(j, ti.f32) - 0.5 < cy + rad
                    and ti.cast(j, ti.f32) + 0.5 > cy - rad
                    and ti.cast(k, ti.f32) - 0.5 < cz + rad
                    and ti.cast(k, ti.f32) + 0.5 > cz - rad
                ):
                    frac = sphere_cell_volume(
                        cx, cy, cz, rad,
                        ti.cast(i, ti.f32) - 0.5, ti.cast(i, ti.f32) + 0.5,
                        ti.cast(j, ti.f32) - 0.5, ti.cast(j, ti.f32) + 0.5,
                        ti.cast(k, ti.f32) - 0.5, ti.cast(k, ti.f32) + 0.5,
                    )
                    if frac > b:
                        b = frac
                        bid = m
                        rx = ti.cast(i, ti.f32) - cx
                        ry = ti.cast(j, ti.f32) - cy
                        rz = ti.cast(k, ti.f32) - cz
                        om = self.omega[m]
                        us = self.vel[m] + ti.Vector([
                            om[1] * rz - om[2] * ry,
                            om[2] * rx - om[0] * rz,
                            om[0] * ry - om[1] * rx,
                        ])
            self.b[i, j, k] = ti.cast(b, ti.f32)
            self.u_s[i, j, k] = us
            self.body_id[i, j, k] = bid

    @ti.kernel
    def _update_b_ax(self):
        """Rebuild B, wall velocity and body id (ax meridional plane)."""
        for i, j in ti.ndrange(self.nx, self.ny):
            b = ti.cast(0.0, ti.f64)
            bid = -1
            us = ti.Vector([0.0, 0.0, 0.0])
            for m in range(self.n_bodies[None]):
                cr = self.pos[m][0]
                cz = self.pos[m][1]
                rad = self.radius[m]
                if (
                    ti.cast(i, ti.f32) < cr + rad
                    and ti.cast(i, ti.f32) + 1.0 > cr - rad
                    and ti.cast(j, ti.f32) - 0.5 < cz + rad
                    and ti.cast(j, ti.f32) + 0.5 > cz - rad
                ):
                    frac = ax_sphere_cell_fraction(
                        cr, cz, rad,
                        ti.cast(i, ti.f32), ti.cast(i, ti.f32) + 1.0,
                        ti.cast(j, ti.f32) - 0.5, ti.cast(j, ti.f32) + 0.5,
                    )
                    if frac > b:
                        b = frac
                        bid = m
                        us = self.vel[m]
            self.b[i, j] = ti.cast(b, ti.f32)
            self.u_s[i, j] = us
            self.body_id[i, j] = bid

    @ti.kernel
    def _clear_exchange(self):
        for m in range(self.n_bodies[None]):
            self.force[m] = ti.Vector([0.0, 0.0, 0.0])
            self.torque[m] = ti.Vector([0.0, 0.0, 0.0])

    @ti.kernel
    def _step_particles(self):
        """Newton update of the bodies, then reset the exchange book."""
        for m in range(self.n_bodies[None]):
            if self.has_particle[m] == 1:
                acc = (self.force[m] + self.ext_force[m]) / ti.max(self.mass[m], 1e-30)
                self.vel[m] += acc * self.dt
                if ti.static(self._is_ax):
                    # On-axis sphere: axial translation only (the meridional
                    # plane has no meaningful in-plane rotation for a sphere).
                    self.pos[m][1] += self.vel[m][1] * self.dt
                    self.omega[m] = ti.Vector([0.0, 0.0, 0.0])
                else:
                    ang = (self.torque[m] + self.ext_torque[m]) / ti.max(self.inertia[m], 1e-30)
                    self.omega[m] += ang * self.dt
                    self.pos[m] += self.vel[m] * self.dt
            self.force_last[m] = self.force[m]
            self.torque_last[m] = self.torque[m]
            self.force[m] = ti.Vector([0.0, 0.0, 0.0])
            self.torque[m] = ti.Vector([0.0, 0.0, 0.0])

    # ----------------------------------------------------------- orchestration
    def pre_step(self):
        """Refresh the body geometry and clear the exchange book."""
        if not self._allocated:
            return
        if self.moving[None] == 1 or self._b_dirty:
            self._update_b()
            self._b_dirty = False
        self._clear_exchange()

    def post_step(self):
        """Integrate the bodies after the flow update."""
        if not self._allocated:
            return
        self._step_particles()

    def initialise_b(self):
        """Build B once for stationary bodies."""
        if self._allocated:
            self._update_b()
            self._b_dirty = False

    def _update_b(self):
        if self._is_ax:
            self._update_b_ax()
        elif self._is_3d:
            self._update_b_3d()
        else:
            self._update_b_2d()

    def body_force(self, body=0) -> np.ndarray:
        return np.asarray(self.force_last[body], dtype=np.float64)
