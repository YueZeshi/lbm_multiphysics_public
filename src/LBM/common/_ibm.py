"""Immersed Boundary Method (IBM) — direct forcing via the Guo force term.

Couples Lagrangian markers to the Eulerian grid: interpolate u* grid→marker, then
penalty force F = rho·(u_desired - u_lag)/(dt·W), spread back with the φ4 delta, and
the LBM collision picks up f_ibm through the Guo force term (no post-processing).
Particle dynamics (sum f_ibm → Newton) exists on 2D/ax only; 3D is stationary.

W is the momentum weight the ACTIVE flow kernel applies to a body force
(_kernel_force_weight); the 1/W pre-compensation makes the marker velocity exactly
u_desired, and hydro-force recovery must multiply the volume-weighted Σf_ibm back by
W. That weight is 1 per cell on 2D/3D (unit depth, dx=1) but **2π·r_i,lu on
LBM_ax**, where a meridional cell stands for a ring — the unweighted meridional sum
is a line integral, not a force.

Dimensions: 2D markers (x, y) / 4×4 φ4 / f_ibm (nx, ny, 1); 3D (x, y, z) / 4×4×4,
detected via ``lbm.nz > 1`` (AA/SLBM reject in ``enable_ibm``); ax (r, z) on the
(nr, nz) meridional plane, detected via ``lbm.r_field``.
Reference: Feng & Michaelides (2004), Kang & Hassan (2011)
"""

import numpy as np
import taichi as ti

from ..util.constant import SLBM_TAU_FLOOR
from ..util.flag import IBM_MODEL, STREAMING_MODEL


@ti.func
def _phi4(r: ti.f32) -> ti.f32:
    r_abs = ti.abs(r)
    result = 0.0
    if r_abs <= 2.0:
        result = 0.25 * (1.0 + ti.cos(ti.math.pi * r * 0.5))
    return result


@ti.func
def _delta_2d(rx: ti.f32, ry: ti.f32) -> ti.f32:
    return _phi4(rx) * _phi4(ry)


@ti.func
def _delta_3d(rx: ti.f32, ry: ti.f32, rz: ti.f32) -> ti.f32:
    return _phi4(rx) * _phi4(ry) * _phi4(rz)


@ti.func
def _support_origin(p: ti.f32, cell_centred: ti.template()) -> ti.i32:
    """Index of the node whose left side hosts the 4-pt support of ``p``.

    ``cell_centred`` = the direction's nodes sit at ``(i + 0.5)·dx`` (LBM_ax radial
    only); the stencil is then centred on ``p − 0.5`` so every node keeps
    ``|offset| < 2``."""
    if ti.static(cell_centred):
        return ti.cast(ti.floor(p - 0.5), ti.i32)
    return ti.cast(ti.floor(p), ti.i32)


@ti.func
def _node_position(i: ti.i32, cell_centred: ti.template()) -> ti.f32:
    """Position of lattice node ``i`` in lattice units (see _support_origin).

    LBM_ax is CELL-centred radially — ``r_field[i] = (i + 0.5)·dx``, axis at the
    LEFT FACE of row 0 — so an ax marker's radial coordinate is a *physical* radius
    in lattice units and the φ4 argument must measure to the node CENTRE. Without
    the +0.5 the interface sits half a cell outward (sphere pole markers at r = 0
    land on row 0). 2D/3D are node-centred, so the constant is never emitted."""
    if ti.static(cell_centred):
        return ti.cast(i, ti.f32) + 0.5
    return ti.cast(i, ti.f32)


@ti.data_oriented
class IBManager:
    """IBM — direct forcing with optional (2D/ax) particle dynamics.

    Stationary body (2D/3D/ax): ``enable_ibm`` → ``set_markers(pos, vel=zeros)`` →
    ``step()``. Moving particle (2D/ax only): additionally ``enable_particle(mass=…)``
    and set ``particle_ext_force[None]``; ``step()`` auto-integrates the particle
    after collision."""

    def __init__(self, lbm, max_markers: int = 1000):
        self.lbm = lbm
        self.max_markers = max_markers
        # Axisymmetric solver (LBM_ax): 2D (nr, nz) fields, scalar viscosity.
        self._is_ax = hasattr(lbm, "r_field")
        # True 3D solver: real nz depth (LBM2D carries nz==1 / no nz attr).
        self._is_3d = (not self._is_ax) and int(getattr(lbm, "nz", 1)) > 1
        if self._is_ax:
            self.nx = lbm.nr
            self.ny = lbm.nz
            self.nz = 1
        else:
            self.nx = lbm.nx
            self.ny = lbm.ny
            self.nz = int(lbm.nz) if self._is_3d else 1
        self.dt = float(lbm.dt)
        # Lattice spacing, only meaningful on LBM_ax (the ring-volume weighting of the
        # hydro-force readout needs r in *lattice* units; r_field is in metres).
        self.dx = float(getattr(lbm, "dx", 1.0))

        # Markers are 3-vectors everywhere (2D/ax keep z=0) so kernels stay shape-stable.
        self.marker_pos = ti.Vector.field(3, float, shape=(max_markers,))
        self.marker_vel = ti.Vector.field(3, float, shape=(max_markers,))
        self.marker_force = ti.Vector.field(3, float, shape=(max_markers,))
        # Per-marker φ4 weight sum over the marker's own support. Computed in the
        # marker-force kernel and reused by the spread kernel so interpolation and
        # spreading divide by the same Σw (consistent weighted average when clipped).
        self.marker_w_sum = ti.field(float, shape=(max_markers,))
        self.n_markers = ti.field(int, shape=())
        if self._is_ax:
            self.f_ibm = ti.Vector.field(3, float, shape=(self.nx, self.ny))
        else:
            self.f_ibm = ti.Vector.field(3, float, shape=(self.nx, self.ny, self.nz))

        # Kernel momentum weight W applied to a body force (see _kernel_force_weight).
        self.guo_factor = ti.field(float, shape=())
        # W for the ACTIVE flow kernel, refreshed per step in Python
        # (`_update_force_weight`) so the marker-force kernel needs no attribute
        # access. Kept separate from guo_factor (particle dynamics uses enable-time).
        self._force_weight = ti.field(float, shape=())
        self._has_particle = ti.field(int, shape=())
        self.particle_mass = ti.field(float, shape=())
        self.particle_vel = ti.Vector.field(3, float, shape=())
        self.particle_pos = ti.Vector.field(3, float, shape=())
        self.particle_ext_force = ti.Vector.field(3, float, shape=())

        self.ibm_model = IBM_MODEL.NONE
        self._initialized = False


    def set_markers(self, pos, vel=None):
        """Set Lagrangian marker positions and optional velocities.

        ``pos`` is (N, 2) on 2D/ax or (N, 3) on 3D; (N, 2) input is padded with z=0."""
        N = pos.shape[0]
        if N > self.max_markers:
            raise ValueError(f"Markers ({N}) exceed max_markers ({self.max_markers})")
        pos = np.asarray(pos, dtype=np.float32)
        if pos.shape[1] == 2:
            pos = np.column_stack([pos, np.zeros(N, dtype=np.float32)])
        self.marker_pos.from_numpy(pos)
        if vel is not None:
            vel = np.asarray(vel, dtype=np.float32)
            if vel.shape[1] == 2:
                vel = np.column_stack([vel, np.zeros(N, dtype=np.float32)])
            self.marker_vel.from_numpy(vel)
        else:
            self.marker_vel.fill([0.0, 0.0, 0.0])
        self.n_markers[None] = N
        self._initialized = True

    def _visco(self):
        """Kinematic viscosity (lattice): scalar on LBM_ax, field[None] on 2D/3D."""
        v = self.lbm.visco
        if hasattr(v, "shape"):
            return float(v[None])
        return float(v)

    def _slbm_kernel_weight(self) -> float:
        """Momentum weight the **SLBM** flow kernel applies to a body force.

        SLBM has no single convention across formats:
          - LBM2D / LBM3D: full weight ``1.0`` — the `guo_shift=False` escape
            hatch (1 − 0.5·w_pull) was removed with R21/R86 because the legacy
            trapezoid under-injected by 0.23076·g.
          - LBM_ax: ``1.0`` if ``_force_full_weight`` else
            ``1 − 0.5/max(3ν+0.5, SLBM_TAU_FLOOR)`` (still an opt-in).
        Using the ax formula on 2D/3D pre-compensates by 1/W ≈ 1.9×. The
        format discriminator is `r_field` (ax only), not the removed flag."""
        lbm = self.lbm
        if hasattr(lbm, "r_field"):
            # LBM_ax SLBM — unreachable today (ax _has_ibm is never True), not unused.
            if getattr(lbm, "_force_full_weight", False):
                return 1.0
            return 1.0 - 0.5 / max(3.0 * self._visco() + 0.5, SLBM_TAU_FLOOR)
        return 1.0

    def _kernel_force_weight(self) -> float:
        """Momentum weight W the ACTIVE flow kernel applies to a body force F.

        The marker force is pre-compensated by 1/W so the kernel injects the exact
        no-slip force; Σf_ibm·W recovers the physical hydro force. Conventions mirror
        the flow kernels (must stay in sync with them):
          - 2D/3D BGK: feq-shift ωF/2 + source (1−ω/2)F = F ⇒ W = 1.
          - 2D MRT: source 1.0·F ⇒ W = 1; 3D MRT: moment-space per-mode
            trapezoid, conserved modes margin 1 ⇒ W = 1
            (the `guo_shift=False` legacy trapezoid was removed, R21/R86).
          - SLBM: per format — see `_slbm_kernel_weight`.
          - LBM_ax strict: `_acceleration` shifts u0 by a/2 and carries the full
            acceleration in the source ⇒ W = 1.
        """
        sm = getattr(self.lbm, "streaming_model", None)
        if sm == STREAMING_MODEL.SLBM:
            return self._slbm_kernel_weight()
        if self._is_ax or hasattr(self.lbm, "r_field"):
            # ax strict `_acceleration`: u0 + a/2 shift + full-weight source.
            return 1.0
        return 1.0

    def update_guo_factor(self):
        """Recompute guo_factor (= kernel force weight W). Call after set_viscosity."""
        self.guo_factor[None] = self._kernel_force_weight()

    def _update_force_weight(self):
        """Refresh _force_weight for the ACTIVE kernel (called once per step).

        Wrong convention over-compensates: SLBM at τ=0.56 gives the AB-style igm=9.33
        against the kernel's 0.524 ⇒ gain ≈4.9 → NaN."""
        self._force_weight[None] = self._kernel_force_weight()


    def ring_volume_weight_lu(self) -> np.ndarray:
        """Radius of each meridional row in LATTICE units (LBM_ax only).

        ``r_field`` is in metres (``(i+0.5)·dx``); any formula turning an ax
        ``G = r·f`` quantity into a lattice-unit force must divide it out."""
        if not self._is_ax:
            raise NotImplementedError(
                "ring_volume_weight_lu is an LBM_ax concept (2πr ring volumes)")
        return self.lbm.r_field.to_numpy() / self.dx

    def hydro_force(self) -> np.ndarray:
        """Total force the body exerts on the fluid, as a 3-vector in LU units.

        The marker force is pre-compensated by ``1/W``, so the momentum the kernel
        actually receives per step is ``W`` times the spread total — that is what this
        returns. The hydrodynamic force ON the body is its negative (drag = ``-F[z]``
        on ax, ``-F[x]`` on 2D/3D).

        2D/3D weight 1 per cell (unit depth / volume at dx=1) ⇒ plain cell sum. On
        **ax** the meridional cell (i,j) stands for the ring volume 2π·r_i,lu·dx², so
        the physical force is the ring-weighted sum ``2π·Σ_ij r_i,lu·f_ibm[i,j]``,
        which equals ``2π·Σ_m r_m·F_m`` because the coupling weights are normalised per
        marker. The unweighted meridional sum is a line integral: it survives a sign
        check but can never be compared with Stokes/Haberman-Sayre numbers."""
        f = self.f_ibm.to_numpy().astype(np.float64)
        if self._is_ax:
            r_lu = self.ring_volume_weight_lu().astype(np.float64)
            total = 2.0 * np.pi * np.einsum("i,ijk->k", r_lu, f)
        else:
            axes = tuple(range(f.ndim - 1))
            total = f.sum(axis=axes)
        return total * float(self._force_weight[None])


    def enable_particle(self, mass, initial_vel=None, initial_pos=None, guo_f=None):
        """Enable particle dynamics with Newton integration (2D plane; z stays 0).

        Args: mass (physical units), initial_vel [vx, vy], initial_pos [x, y],
        guo_f = kernel momentum weight W (1.0 on 2D/3D; ax uses its own
        convention); auto-computed from the ACTIVE kernel if None."""
        self._has_particle[None] = 1
        self.particle_mass[None] = float(mass)
        if guo_f is None:
            guo_f = self._kernel_force_weight()
        self.guo_factor[None] = float(guo_f)
        v0 = [0.0, 0.0, 0.0] if initial_vel is None else list(initial_vel[:2]) + [0.0]
        self.particle_vel[None] = ti.Vector(v0)
        if initial_pos is not None:
            self.particle_pos[None] = ti.Vector(list(initial_pos[:2]) + [0.0])
        else:
            px = 0.0
            py = 0.0
            n = self.n_markers[None]
            for m in range(n):
                px += self.marker_pos[m][0]
                py += self.marker_pos[m][1]
            px /= float(n)
            py /= float(n)
            self.particle_pos[None] = ti.Vector([px, py, 0.0])


    @ti.kernel
    def _ibm_clear_f(self):
        if ti.static(self._is_ax):
            for i, j in ti.ndrange(self.nx, self.ny):
                self.f_ibm[i, j] = ti.Vector([0.0, 0.0, 0.0])
        else:
            for i, j, k in ti.ndrange(self.nx, self.ny, self.nz):
                self.f_ibm[i, j, k] = ti.Vector([0.0, 0.0, 0.0])

    @ti.kernel
    def _ibm_compute_marker_force(self):
        """Phase 1: interpolate grid velocity to markers, compute per-marker force.

        Parallel over markers — no shared writes. F = rho·(u_des − u_lag)/(dt·W) so
        the marker velocity is exactly u_desired after kernel application. The φ4
        weights do not sum to 1 when the support is clipped near a boundary, so both
        the interpolated velocity and the force are divided by Σw to make the
        interpolation a true weighted average (no-slip holds at the marker)."""
        n = self.n_markers[None]
        inv_dt = 1.0 / self.dt
        # Momentum weight W of the ACTIVE flow kernel, refreshed once per step in Python.
        # Wrong W over-compensates: SLBM at τ=0.56 gives AB-style igm=9.33 vs 0.524 ⇒ NaN.
        igm = 1.0 / self._force_weight[None]
        for m in range(n):
            px = self.marker_pos[m][0]
            py = self.marker_pos[m][1]
            pz = self.marker_pos[m][2]
            ud = self.marker_vel[m]
            # Radial direction is cell-centred on LBM_ax only (see _node_position).
            i0 = _support_origin(px, ti.static(self._is_ax))
            j0 = ti.cast(ti.floor(py), ti.i32)
            k0 = ti.cast(ti.floor(pz), ti.i32)

            u_lag = ti.Vector([0.0, 0.0, 0.0])
            rho_lag = 0.0
            w_sum = 0.0
            if ti.static(self._is_3d):
                for di in range(4):
                    ii = i0 - 1 + di
                    if 0 <= ii < self.nx:
                        for dj in range(4):
                            jj = j0 - 1 + dj
                            if 0 <= jj < self.ny:
                                for dk in range(4):
                                    kk = k0 - 1 + dk
                                    if 0 <= kk < self.nz:
                                        rx = ti.cast(ii, ti.f32) - px
                                        ry = ti.cast(jj, ti.f32) - py
                                        rz = ti.cast(kk, ti.f32) - pz
                                        w = _delta_3d(rx, ry, rz)
                                        u_ij = self.lbm.ibm_read_v(ii, jj, kk)
                                        u_lag += u_ij * w
                                        rho_lag += self.lbm.ibm_read_rho(ii, jj, kk) * w
                                        w_sum += w
            else:
                for di in range(4):
                    ii = i0 - 1 + di
                    if 0 <= ii < self.nx:
                        for dj in range(4):
                            jj = j0 - 1 + dj
                            if 0 <= jj < self.ny:
                                rx = _node_position(ii, ti.static(self._is_ax)) - px
                                ry = ti.cast(jj, ti.f32) - py
                                w = _delta_2d(rx, ry)
                                u_ij = self.lbm.ibm_read_v(ii, jj, 0)
                                u_lag += u_ij * w
                                rho_lag += self.lbm.ibm_read_rho(ii, jj, 0) * w
                                w_sum += w

            # Coupling normalization: divide by the actual Σw so the interpolation stays
            # a proper weighted average when the support is clipped; store Σw for spread.
            if w_sum > 1e-12:
                u_lag /= w_sum
                rho_lag /= w_sum
            self.marker_w_sum[m] = w_sum
            rho_eff = ti.max(rho_lag, 1e-6)
            # Pre-compensated penalty: exact velocity cancellation in one step
            self.marker_force[m] = rho_eff * (ud - u_lag) * inv_dt * igm

    @ti.kernel
    def _ibm_spread_force(self):
        """Phase 2: spread per-marker forces to the Eulerian grid.

        Marker-centric scatter (atomic adds): each marker writes its own 4×4(×4) φ4
        support, O(N_markers·4^nd) instead of the cell-centric gather's
        O(N_cells·N_markers), which dominated whole steps at 3D sizes. Race safety via
        ``ti.atomic_add``; the per-cell sum is order-nondeterministic in f32 (last-ulp
        drift only). Each marker's weights are divided by its OWN Σw (marker_w_sum), so
        Σ_cells w·F = F exactly and interpolation/spreading stay consistent."""
        n = self.n_markers[None]
        if ti.static(self._is_3d):
            for m in range(n):
                px = self.marker_pos[m][0]
                py = self.marker_pos[m][1]
                pz = self.marker_pos[m][2]
                i0 = ti.cast(ti.floor(px), ti.i32)
                j0 = ti.cast(ti.floor(py), ti.i32)
                k0 = ti.cast(ti.floor(pz), ti.i32)
                w_sum = self.marker_w_sum[m]
                if w_sum > 1e-12:
                    fm = self.marker_force[m]
                    for di in range(4):
                        ii = i0 - 1 + di
                        if 0 <= ii < self.nx:
                            for dj in range(4):
                                jj = j0 - 1 + dj
                                if 0 <= jj < self.ny:
                                    for dk in range(4):
                                        kk = k0 - 1 + dk
                                        if 0 <= kk < self.nz:
                                            rx = ti.cast(ii, ti.f32) - px
                                            ry = ti.cast(jj, ti.f32) - py
                                            rz = ti.cast(kk, ti.f32) - pz
                                            w = _delta_3d(rx, ry, rz) / w_sum
                                            ti.atomic_add(self.f_ibm[ii, jj, kk], fm * w)
        else:
            for m in range(n):
                px = self.marker_pos[m][0]
                py = self.marker_pos[m][1]
                i0 = _support_origin(px, ti.static(self._is_ax))
                j0 = ti.cast(ti.floor(py), ti.i32)
                w_sum = self.marker_w_sum[m]
                if w_sum > 1e-12:
                    fm = self.marker_force[m]
                    for di in range(4):
                        ii = i0 - 1 + di
                        if 0 <= ii < self.nx:
                            for dj in range(4):
                                jj = j0 - 1 + dj
                                if 0 <= jj < self.ny:
                                    rx = _node_position(ii, ti.static(self._is_ax)) - px
                                    ry = ti.cast(jj, ti.f32) - py
                                    w = _delta_2d(rx, ry) / w_sum
                                    if ti.static(self._is_ax):
                                        ti.atomic_add(self.f_ibm[ii, jj], fm * w)
                                    else:
                                        ti.atomic_add(self.f_ibm[ii, jj, 0], fm * w)

    @ti.kernel
    def _ibm_particle_integrate(self):
        """Compute hydro force on particle from f_ibm, then Newton integration.

        2D-plane dynamics (z stays 0). On LBM_ax the reduction is the ring-weighted one
        (``2π·r_i,lu``), matching ``hydro_force()``; the unweighted meridional sum is a
        line integral and would accelerate the particle with a dimensionally
        inconsistent force. The r-direction wrap inherited from the 2D plane is not
        meaningful here: ax particle dynamics is sound only for axial translation with
        the centre held on the axis."""
        if self._has_particle[None] == 1:
            f_total = ti.Vector([0.0, 0.0, 0.0])
            if ti.static(self._is_ax):
                ring = 2.0 * ti.math.pi / self.dx
                for i, j in ti.ndrange(self.nx, self.ny):
                    f_total += self.f_ibm[i, j] * (ring * self.lbm.r_field[i])
            else:
                for i, j, k in ti.ndrange(self.nx, self.ny, self.nz):
                    f_total += self.f_ibm[i, j, k]

            gf = self.guo_factor[None]
            dt_f = self.dt
            mass = self.particle_mass[None]

            # Force from fluid on particle = -W * f_total (Newton's 3rd law + weight recovery)
            ext = self.particle_ext_force[None]
            F_net_x = ext[0] - gf * f_total[0]
            F_net_y = ext[1] - gf * f_total[1]

            # Update particle velocity (semi-implicit Euler); z stays 0
            self.particle_vel[None][0] += F_net_x * dt_f / mass
            self.particle_vel[None][1] += F_net_y * dt_f / mass

            vp = self.particle_vel[None]
            dp = ti.Vector([vp[0] * dt_f, vp[1] * dt_f, 0.0])
            self.particle_pos[None] += dp

            # Periodic wrap particle center (domain: 0..nx, 0..ny)
            nx_f = ti.cast(self.nx, ti.f32)
            ny_f = ti.cast(self.ny, ti.f32)
            cx = self.particle_pos[None][0]
            cy = self.particle_pos[None][1]
            if cx >= nx_f:
                self.particle_pos[None][0] -= nx_f
            if cx < 0.0:
                self.particle_pos[None][0] += nx_f
            if cy >= ny_f:
                self.particle_pos[None][1] -= ny_f
            if cy < 0.0:
                self.particle_pos[None][1] += ny_f

            # Move all markers and update their velocities
            n = self.n_markers[None]
            for m in range(n):
                self.marker_pos[m] += dp
                # Wrap each marker
                mx = self.marker_pos[m][0]
                my = self.marker_pos[m][1]
                if mx >= nx_f:
                    self.marker_pos[m][0] -= nx_f
                if mx < 0.0:
                    self.marker_pos[m][0] += nx_f
                if my >= ny_f:
                    self.marker_pos[m][1] -= ny_f
                if my < 0.0:
                    self.marker_pos[m][1] += ny_f
                self.marker_vel[m] = vp
