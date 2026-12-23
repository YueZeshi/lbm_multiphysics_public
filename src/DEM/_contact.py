"""Contact laws and the pair sweep of the DEM sub-system (Taichi only).

Role:
    Implements the linear spring-dashpot normal law with a Tsuji damping ratio,
    the Cundall-Strack tangential spring with a Coulomb cap, the rolling
    friction torque, the uniform-grid counting sort and the pair sweep. Every
    routine receives the owning ``DEMSystem`` as a ``ti.template`` argument and
    never imports an LBM solver, so the contact physics can be exercised and
    reviewed without a fluid.
Callers:
    DEM._core._advance_kernel
"""

import taichi as ti

F64 = ti.f64
I32 = ti.i32

# The 3x3(x3) stencil is walked as a runtime loop over a flat offset count so
# the pair sweep is inlined once instead of 9/27 times.  With the unrolled form
# the Taichi AST pass spent minutes on a single 3D kernel.
OFFSETS_2D = 9
OFFSETS_3D = 27


@ti.func
def zeros(n: ti.template()):
    """Zero vector of compile-time length ``n``."""
    return ti.Vector([ti.cast(0.0, F64)] * n)


@ti.func
def normal_magnitude(kn, zeta, m_eff, delta, approach):
    """Magnitude of the normal force of one overlapping pair.

    ``delta`` is the overlap, ``approach`` the closing speed (positive when the
    pair is approaching). A vanishing damping ratio gives the exactly elastic
    response ``kn * delta`` that the restitution gate pins down.
    """
    gamma = 2.0 * zeta * ti.sqrt(kn * m_eff)
    return kn * delta + gamma * approach


@ti.func
def clip_tangential(magnitude, normal_mag, friction):
    """Coulomb cap on the tangential magnitude; also reports saturation."""
    cap = friction * ti.abs(normal_mag)
    return ti.min(magnitude, cap), magnitude > cap


@ti.func
def build_cells(sys: ti.template()):
    """Counting sort of the live particles into the uniform grid.

    Counting and slot allocation use atomics so the pass is order independent;
    the prefix sum stays serial (it is an exclusive scan, not a reduction). This
    narrow scan is intentionally serial on *both* backends: a parallel scan
    would need a second field and its own correctness gate, which cannot be
    exercised on a host without a GPU. It does not serialise the particle sweeps.
    ``items`` order is therefore not bit-reproducible across thread counts, so
    contact sums are reproducible only in f64 tolerance, not bitwise.
    """
    for c in range(sys.cell.n_cells):
        sys.cell.counts[c] = 0
    for i in range(sys.max_particles):
        if sys.active[i] != 0:
            ci = sys.cell.cell_of(sys.pos[i], ti.static(sys.ndim))
            ti.atomic_add(sys.cell.counts[ci], 1)
    ti.loop_config(serialize=True)
    total = 0
    for c in range(sys.cell.n_cells):
        sys.cell.starts[c] = total
        sys.cell.cursor[c] = total
        total += sys.cell.counts[c]
    sys.cell.starts[sys.cell.n_cells] = total
    for i in range(sys.max_particles):
        if sys.active[i] != 0:
            ci = sys.cell.cell_of(sys.pos[i], ti.static(sys.ndim))
            slot = ti.atomic_add(sys.cell.cursor[ci], 1)
            sys.cell.items[slot] = i


@ti.func
def scan_cell(sys: ti.template(), i, cell_index, dt_sub):
    """Visit the partners stored in one cell, each pair exactly once."""
    for slot in range(sys.cell.starts[cell_index], sys.cell.starts[cell_index + 1]):
        j = sys.cell.items[slot]
        if j > i:
            pair_force(sys, i, j, dt_sub)


@ti.func
def pair_force(sys: ti.template(), i, j, dt_sub):
    """Normal plus tangential plus rolling contact of one overlapping pair.

    The tangential spring ``xi`` is stored once per particle, on the lower index
    of the pair, so a particle with two simultaneous contacts shares one spring
    state between two different contact normals (documented v1 limitation, see
    ``docs/design/dem-module.md``). The pair above the particle count keeps the
    single-contact gates exact.
    """
    delta_pos = sys.pos[j] - sys.pos[i]
    dist2 = delta_pos.dot(delta_pos)
    r_sum = sys.radius[i] + sys.radius[j]
    if dist2 < r_sum * r_sum and dist2 > 1e-30:
        dist = ti.sqrt(dist2)
        normal = delta_pos / dist
        overlap = r_sum - dist
        m_eff = sys.mass[i] * sys.mass[j] / (sys.mass[i] + sys.mass[j])
        v_rel = sys.vel[i] - sys.vel[j]
        v_n = v_rel.dot(normal)
        f_n = normal_magnitude(sys.kn[None], sys.zeta[None], m_eff, overlap, v_n)
        for axis in ti.static(range(sys.ndim)):
            ti.atomic_add(sys.force[i][axis], -f_n * normal[axis])
            ti.atomic_add(sys.force[j][axis], f_n * normal[axis])
        sys.contact_flag[i] = 1
        sys.contact_flag[j] = 1

        v_t = v_rel - v_n * normal
        xi = sys.xi[i] + v_t * dt_sub
        gamma_t = 2.0 * sys.zeta[None] * ti.sqrt(sys.kt[None] * m_eff)
        f_t = -(sys.kt[None] * xi + gamma_t * v_t)
        f_t_norm = f_t.norm()
        f_t_clipped, saturated = clip_tangential(f_t_norm, f_n, sys.mu[None])
        if saturated:
            f_t = f_t * (f_t_clipped / ti.max(f_t_norm, 1e-30))
            xi = -f_t / sys.kt[None]
        sys.xi[i] = xi
        for axis in ti.static(range(sys.ndim)):
            ti.atomic_add(sys.force[i][axis], f_t[axis])
            ti.atomic_add(sys.force[j][axis], -f_t[axis])

        # Contact lever arms: +r_i*n on i, -r_j*n on j, so the two torques share
        # direction but not magnitude.
        lever_i = sys.radius[i] * normal
        lever_j = sys.radius[j] * normal
        if ti.static(sys.ndim == 2):
            spin_i = lever_i[0] * f_t[1] - lever_i[1] * f_t[0]
            spin_j = lever_j[0] * f_t[1] - lever_j[1] * f_t[0]
            ti.atomic_add(sys.torque[i][2], spin_i)
            ti.atomic_add(sys.torque[j][2], spin_j)
        else:
            tau_i = lever_i.cross(f_t)
            tau_j = lever_j.cross(f_t)
            for axis in ti.static(range(3)):
                ti.atomic_add(sys.torque[i][axis], tau_i[axis])
                ti.atomic_add(sys.torque[j][axis], tau_j[axis])

        if sys.mu_r[None] > 0.0:
            for side in ti.static(range(2)):
                body = i if side == 0 else j
                spin_vec = sys.omega[body]
                spin_norm = spin_vec.norm()
                if spin_norm > 1e-12:
                    cap = sys.mu_r[None] * sys.radius[body] * ti.abs(f_n)
                    for axis in ti.static(range(3)):
                        ti.atomic_add(sys.torque[body][axis], -(cap / spin_norm) * spin_vec[axis])


@ti.func
def contact_forces(sys: ti.template(), dt_sub):
    """Zero the accumulators, seed gravity and sweep every candidate pair."""
    ndim = ti.static(sys.ndim)
    for i in range(sys.max_particles):
        if sys.active[i] != 0:
            sys.force[i] = sys.mass[i] * sys.gravity[None]
            sys.torque[i] = ti.Vector([ti.cast(0.0, F64)] * 3)
            sys.contact_flag[i] = 0
    n_off = ti.static(OFFSETS_2D if sys.ndim == 2 else OFFSETS_3D)
    for cell_index in range(sys.cell.n_cells):
        ix = cell_index % sys.cell.ncx
        iy = (cell_index // sys.cell.ncx) % sys.cell.ncy
        iz = cell_index // (sys.cell.ncx * sys.cell.ncy)
        for slot in range(sys.cell.starts[cell_index], sys.cell.starts[cell_index + 1]):
            i = sys.cell.items[slot]
            for k in range(n_off):
                ox = k % 3 - 1
                oy = (k // 3) % 3 - 1
                oz = ti.cast(0, I32)
                if ti.static(ndim == 3):
                    oz = k // 9 - 1
                nx = ix + ox
                ny = iy + oy
                nz = iz + oz
                if sys.cell.in_range(nx, ny, nz):
                    scan_cell(sys, i, sys.cell.linear(nx, ny, nz), dt_sub)
    for i in range(sys.max_particles):
        if sys.active[i] != 0 and sys.contact_flag[i] == 0:
            sys.xi[i] = zeros(ndim)
