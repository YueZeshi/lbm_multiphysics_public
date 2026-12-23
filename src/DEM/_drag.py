"""Fluid-particle drag exchange of the DEM sub-system (Taichi only).

Role:
    Samples the fluid velocity at the cell holding the particle centre, applies
    the Schiller-Naumann drag and, for two-way coupling, scatters the equal and
    opposite impulse back onto the same cell. Receives the owning ``DEMSystem``
    as a ``ti.template`` argument and never imports an LBM solver: the sampled
    field is a plain template.
Callers:
    DEM._core._advance_kernel
"""

import taichi as ti

F64 = ti.f64
I32 = ti.i32


@ti.func
def exchange(sys: ti.template(), dt_sub, u_field: ti.template(), reaction: ti.template(),
             gnx, gny, gnz, inv_dx, two_way, fluid_density, fluid_viscosity):
    """Schiller-Naumann drag from a sampled fluid velocity, plus the reaction.

    The stencil is the cell holding the centre (nearest neighbour). A trilinear
    stencil was tried first and trips a Taichi scalarizer assertion
    (``ScalarizePointers::visit: offset < scalarized_alloca_stmts.size()``), so
    v1 keeps the cheaper form; the impulse ledger is exact either way because
    the scattered impulse is the momentum the particle really gained.
    """
    ndim = ti.static(sys.ndim)
    scale_u = sys.dx / sys.dt
    for i in range(sys.max_particles):
        if sys.active[i] != 0:
            cx = ti.max(0, ti.min(ti.cast(sys.pos[i][0] * inv_dx, I32), gnx - 1))
            cy = ti.max(0, ti.min(ti.cast(sys.pos[i][1] * inv_dx, I32), gny - 1))
            cz = ti.cast(0, I32)
            if ti.static(ndim == 3):
                cz = ti.max(0, ti.min(ti.cast(sys.pos[i][2] * inv_dx, I32), gnz - 1))
            ux = ti.cast(u_field[cx, cy, cz][0], F64) * scale_u
            uy = ti.cast(u_field[cx, cy, cz][1], F64) * scale_u
            uz = ti.cast(0.0, F64)
            if ti.static(ndim == 3):
                uz = ti.cast(u_field[cx, cy, cz][2], F64) * scale_u
            vx = ux - sys.vel[i][0]
            vy = uy - sys.vel[i][1]
            vz = ti.cast(0.0, F64)
            if ti.static(ndim == 3):
                vz = uz - sys.vel[i][2]
            speed = ti.sqrt(vx * vx + vy * vy + vz * vz)
            diameter = 2.0 * sys.radius[i]
            re = fluid_density * speed * diameter / ti.max(fluid_viscosity, 1e-30)
            cd = ti.cast(24.0, F64) / ti.max(re, 1e-12)
            if re >= 1.0:
                cd = cd * (1.0 + 0.15 * ti.pow(re, 0.687))
            if re >= 1000.0:
                cd = ti.cast(0.44, F64)
            area = ti.math.pi * sys.radius[i] * sys.radius[i]
            weight = 0.5 * fluid_density * cd * area * speed
            inv_mass = dt_sub / sys.mass[i]
            sys.vel[i][0] += weight * vx * inv_mass
            sys.vel[i][1] += weight * vy * inv_mass
            if ti.static(ndim == 3):
                sys.vel[i][2] += weight * vz * inv_mass
            if two_way != 0:
                ix = -weight * vx * dt_sub
                iy = -weight * vy * dt_sub
                iz = -weight * vz * dt_sub
                reaction[cx, cy, cz] += ti.Vector([ix, iy, iz])
