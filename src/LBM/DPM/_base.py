"""Dim-generic Lagrangian particle base (DPM) — unified Taichi kernels.

DPMParticleBase carries every field and kernel; DPM2D/DPM3D set NDIM and inherit. All particle
state is in LU; the host API converts SI <-> LU via dx/dt. Boundary pass is fused into the step
kernel; two-way feedback books the ACTUAL per-step momentum change.
"""

import numpy as np
import taichi as ti

from LBM.util.constant import kB as BOLTZMANN  # noqa: N814


@ti.data_oriented
class DPMParticleBase:
    NDIM = 2  # subclass override

    def __init__(self, lbm, max_particles=10000):
        self.lbm = lbm
        self.max_particles = max_particles
        nd = self.NDIM

        self.nx = lbm.nx
        self.ny = lbm.ny
        self.nz = lbm.nz
        self.dx = lbm.dx
        self.dt = lbm.dt

        self.pos = ti.Vector.field(nd, float, shape=(max_particles))
        self.vel = ti.Vector.field(nd, float, shape=(max_particles))
        self.diameter = ti.field(float, shape=(max_particles))
        self.density_p = ti.field(float, shape=(max_particles))
        self.active = ti.field(ti.i32, shape=(max_particles))
        self.n_active = ti.field(ti.i32, shape=())

        self.rho_f = ti.field(float, shape=())
        self.mu_f = ti.field(float, shape=())
        self.gravity = ti.Vector.field(nd, float, shape=())

        self.use_gravity = ti.field(ti.i32, shape=())
        self.use_brownian = ti.field(ti.i32, shape=())
        self.use_drw = ti.field(ti.i32, shape=())

        self.turb_intensity = ti.field(float, shape=())
        self.T_ref = ti.field(float, shape=())

        self.wall_bc_type = ti.field(ti.i32, shape=())
        self.restitution = ti.field(float, shape=())

        # the flow Guo-force term is a 3-component vector in every format
        self.momentum_src = ti.Vector.field(3, float,
                                            shape=(self.nx, self.ny, self.nz))
        self.coupling_mode = ti.field(ti.i32, shape=())

        self.mfp = ti.field(float, shape=())

        self._default_init()

    def _default_init(self):
        self.n_active[None] = 0
        self.rho_f[None] = 1.225
        self.mu_f[None] = 1.8e-5
        for d in range(self.NDIM):
            self.gravity[None][d] = 0.0
        if self.NDIM >= 2:
            self.gravity[None][1] = -9.81
        self.use_gravity[None] = 1
        self.use_brownian[None] = 0
        self.use_drw[None] = 0
        self.turb_intensity[None] = 0.1
        self.T_ref[None] = 300.0
        self.wall_bc_type[None] = 0
        self.restitution[None] = 0.9
        self.coupling_mode[None] = 0
        self.mfp[None] = 0.0


    def set_fluid_density(self, rho):
        self.rho_f[None] = rho

    def set_fluid_viscosity(self, mu):
        self.mu_f[None] = mu

    def set_mean_free_path(self, lam):
        self.mfp[None] = lam

    def enable_brownian(self, T_ref=300.0):
        self.use_brownian[None] = 1
        self.T_ref[None] = T_ref

    def enable_drw(self, turb_intensity=0.1):
        self.use_drw[None] = 1
        self.turb_intensity[None] = turb_intensity

    def set_wall_bc(self, bc_type):
        self.wall_bc_type[None] = bc_type

    def set_restitution(self, e):
        self.restitution[None] = e

    def set_coupling(self, mode):
        self.coupling_mode[None] = mode


    def inject_particles(self, positions, velocities, diameters, densities):
        """positions/velocities in SI (m, m/s); converts to LU."""
        n = len(positions)
        start = self.n_active[None]
        actual_n = min(n, self.max_particles - start)
        if actual_n <= 0:
            return
        pos_lu = (np.array(positions[:actual_n]) / self.dx).astype(np.float32)
        vel_lu = (np.array(velocities[:actual_n]) * self.dt / self.dx).astype(np.float32)
        diam = np.array(diameters[:actual_n], dtype=np.float32)
        dens = np.array(densities[:actual_n], dtype=np.float32)
        self._inject_kernel(start, actual_n, pos_lu, vel_lu, diam, dens)
        self.n_active[None] = start + actual_n

    @ti.kernel
    def _inject_kernel(self, start: ti.i32, n: ti.i32,
                       pos: ti.types.ndarray(), vel: ti.types.ndarray(),
                       diam: ti.types.ndarray(), dens: ti.types.ndarray()):
        for i in range(n):
            idx = start + i
            if idx < self.max_particles:
                for d in ti.static(range(self.NDIM)):
                    self.pos[idx][d] = pos[i, d]
                    self.vel[idx][d] = vel[i, d]
                self.diameter[idx] = diam[i]
                self.density_p[idx] = dens[i]
                self.active[idx] = 1

    def clear_particles(self):
        self.n_active[None] = 0
        self._reset_kernel()

    @ti.kernel
    def _reset_kernel(self):
        for i in range(self.max_particles):
            self.active[i] = 0
            for d in ti.static(range(self.NDIM)):
                self.pos[i][d] = 0.0
                self.vel[i][d] = 0.0
            self.diameter[i] = 0.0
            self.density_p[i] = 0.0
        for I in ti.grouped(self.momentum_src):
            self.momentum_src[I] = [0.0, 0.0, 0.0]


    @ti.func
    def _interpolate_velocity(self, p):
        """Bilinear/trilinear velocity interpolation at LU position p."""
        v_out = ti.Vector([0.0] * self.NDIM)
        for d in ti.static(range(self.NDIM)):
            dim_n = ti.static((self.nx if d == 0 else (self.ny if d == 1 else self.nz)))
            v_out[d] = ti.max(0.5, ti.min(p[d], dim_n - 1.5))
        return v_out

    @ti.func
    def _interpolate_velocity_full(self, p):
        nd = ti.static(self.NDIM)
        pc = self._interpolate_velocity(p)
        base = ti.cast(pc, ti.i32)
        vel = ti.Vector([0.0] * nd)
        for c in ti.static(range(2 ** nd)):
            w = 1.0
            idx = [0] * nd
            for d in ti.static(range(nd)):
                bit = (c >> d) & 1
                w *= (pc[d] - base[d]) if bit else (base[d] + 1.0 - pc[d])
                idx[d] = base[d] + bit
            if ti.static(nd == 2):
                vel += w * ti.Vector([self.lbm.v[idx[0], idx[1], 0][0],
                                      self.lbm.v[idx[0], idx[1], 0][1]])
            else:
                vel += w * ti.Vector([self.lbm.v[idx[0], idx[1], idx[2]][0],
                                      self.lbm.v[idx[0], idx[1], idx[2]][1],
                                      self.lbm.v[idx[0], idx[1], idx[2]][2]])
        return vel

    @ti.func
    def _is_in_solid(self, p):
        idx = [0] * self.NDIM
        for d in ti.static(range(self.NDIM)):
            idx[d] = ti.max(0, ti.min(ti.cast(ti.round(p[d]), ti.i32),
                                      (self.nx if d == 0 else (self.ny if d == 1 else self.nz)) - 1))
        if ti.static(self.NDIM == 2):
            return self.lbm.solid[idx[0], idx[1], 0] >= 1.0
        else:
            return self.lbm.solid[idx[0], idx[1], idx[2]] >= 1.0

    @ti.func
    def _drag_coefficient(self, Re_p):
        C_D = 24.0 / (Re_p + 1e-10)
        if Re_p >= 1.0 and Re_p < 1000.0:
            C_D = 24.0 / Re_p * (1.0 + 0.15 * ti.pow(Re_p, 0.687))
        elif Re_p >= 1000.0:
            C_D = 0.44
        return C_D

    @ti.func
    def _cunningham_slip(self, d_p):
        lam = self.mfp[None]
        ratio = 2.0 * lam / (d_p + 1e-30)
        return 1.0 + ratio * (1.257 + 0.4 * ti.exp(-1.1 * d_p / (2.0 * lam + 1e-30)))

    @ti.kernel
    def _reset_momentum_src(self):
        for I in ti.grouped(self.momentum_src):
            self.momentum_src[I] = [0.0, 0.0, 0.0]


    @ti.kernel
    def _step_fused_kernel(self):
        """Transport + wall handling + two-way momentum bookkeeping in one launch."""
        dx = self.dx
        dt = self.dt
        rho_f = self.rho_f[None]
        mu_f = self.mu_f[None]

        for p in range(self.max_particles):
            if self.active[p] == 0:
                continue

            d_p = self.diameter[p]
            rho_p = self.density_p[p]
            pos_p = self.pos[p]
            vel_p = self.vel[p]

            v_f_lu = self._interpolate_velocity_full(pos_p)
            v_f_phys = v_f_lu * dx / dt
            v_p_phys = vel_p * dx / dt

            v_rel = v_f_phys - v_p_phys
            v_rel_mag = ti.max(v_rel.norm(), 1e-12)

            Re_p = rho_f * d_p * v_rel_mag / mu_f
            C_D = self._drag_coefficient(Re_p)

            tau_p = rho_p * d_p * d_p / (18.0 * mu_f + 1e-30)
            tau_p_eff = tau_p * 24.0 / (C_D * Re_p + 1e-10)

            exp_factor = ti.exp(-dt / (tau_p_eff + 1e-30))

            a_non_drag = ti.Vector([0.0] * self.NDIM)
            if self.use_gravity[None] == 1:
                a_non_drag += self.gravity[None] * (1.0 - rho_f / rho_p)

            if self.use_brownian[None] == 1:
                C_c = self._cunningham_slip(d_p)
                nu_f = mu_f / (rho_f + 1e-30)
                T = self.T_ref[None]
                S_0 = 216.0 * nu_f * BOLTZMANN * T / (
                    ti.math.pi ** 2 * rho_f * ti.pow(d_p, 5) *
                    ti.pow(rho_p / (rho_f + 1e-30), 2) * C_c + 1e-30)
                sigma = ti.sqrt(ti.math.pi * S_0 / (dt + 1e-30))
                m_p = rho_p * ti.math.pi * d_p ** 3 / 6.0
                rand = ti.Vector([ti.randn() for _ in ti.static(range(self.NDIM))])
                a_non_drag += rand * sigma / (m_p + 1e-30)

            if self.use_drw[None] == 1:
                u_prime = self.turb_intensity[None] * v_rel_mag
                rand = ti.Vector([ti.randn() for _ in ti.static(range(self.NDIM))])
                a_non_drag += rand * u_prime / (dt + 1e-30)

            v_p_new_phys = v_f_phys + (v_p_phys - v_f_phys) * exp_factor
            v_p_new_phys += a_non_drag * dt

            vel_p_new = v_p_new_phys * dt / dx
            pos_p_new = pos_p + vel_p_new

            # two-way feedback from the ACTUAL momentum change (construction-level
            # conservation; re-deriving a steady-drag force measured R=1.28 asymmetry).
            if self.coupling_mode[None] == 1:
                m_p = rho_p * ti.math.pi * d_p ** 3 / 6.0
                dp_mom = m_p * (v_p_new_phys - v_p_phys)  # kg*m/s
                cell_volume = dx * dx if self.NDIM == 2 else dx * dx * dx
                i_cell = ti.cast(ti.floor(pos_p_new[0]), ti.i32)
                j_cell = ti.cast(ti.floor(pos_p_new[1]), ti.i32)
                i_cell = ti.max(0, ti.min(i_cell, self.nx - 1))
                j_cell = ti.max(0, ti.min(j_cell, self.ny - 1))
                ti.atomic_add(self.momentum_src[i_cell, j_cell, 0][0],
                              -dp_mom[0] / cell_volume)
                ti.atomic_add(self.momentum_src[i_cell, j_cell, 0][1],
                              -dp_mom[1] / cell_volume)

            bc_type = self.wall_bc_type[None]
            e_rest = self.restitution[None]
            escaped = 0

            if self._is_in_solid(pos_p_new):
                pos_back = pos_p_new - vel_p_new
                if self._is_in_solid(pos_back):
                    escaped = 1
                else:
                    pos_p_new = pos_back
                    vel_p_new = -vel_p_new * e_rest

            for d in ti.static(range(self.NDIM)):
                hi = (self.nx if d == 0 else (self.ny if d == 1 else self.nz)) - 1.5
                if pos_p_new[d] < 0.5:
                    if bc_type == 0:
                        pos_p_new[d] = 1.0 - pos_p_new[d]
                        vel_p_new[d] = abs(vel_p_new[d]) * e_rest
                    elif bc_type == 1:
                        escaped = 1
                    elif bc_type == 2:
                        pos_p_new[d] = 0.5
                        vel_p_new[d] = 0.0
                elif pos_p_new[d] > hi:
                    if bc_type == 0:
                        pos_p_new[d] = 2.0 * hi - pos_p_new[d]
                        vel_p_new[d] = -abs(vel_p_new[d]) * e_rest
                    elif bc_type == 1:
                        escaped = 1
                    elif bc_type == 2:
                        pos_p_new[d] = hi
                        vel_p_new[d] = 0.0

            if escaped:
                self.active[p] = 0
            else:
                for d in ti.static(range(self.NDIM)):
                    self.pos[p][d] = pos_p_new[d]
                    self.vel[p][d] = vel_p_new[d]

    def step(self):
        if self.coupling_mode[None] == 1:
            self._reset_momentum_src()
        self._step_fused_kernel()


    def export_state(self, path):
        np.savez(
            path,
            pos=self.pos.to_numpy()[: self.max_particles],
            vel=self.vel.to_numpy()[: self.max_particles],
            diameter=self.diameter.to_numpy()[: self.max_particles],
            density=self.density_p.to_numpy()[: self.max_particles],
            active=self.active.to_numpy()[: self.max_particles],
            n_active=int(self.n_active[None]),
        )

    def import_state(self, path):
        data = np.load(path)
        n = int(data["n_active"])
        self.pos.from_numpy(data["pos"])
        self.vel.from_numpy(data["vel"])
        self.diameter.from_numpy(data["diameter"])
        self.density_p.from_numpy(data["density"])
        self.active.from_numpy(data["active"].astype(np.int32))
        self.n_active[None] = n

    def get_particle_data(self):
        n = self.n_active[None]
        if n == 0:
            return {
                "position": np.zeros((0, self.NDIM), dtype=np.float32),
                "velocity": np.zeros((0, self.NDIM), dtype=np.float32),
                "diameter": np.zeros(0, dtype=np.float32),
                "density": np.zeros(0, dtype=np.float32),
                "active": np.zeros(0, dtype=np.int32),
            }
        return {
            "position": self.pos.to_numpy()[:n] * self.dx,
            "velocity": (self.vel.to_numpy()[:n] * self.dx / self.dt),
            "diameter": self.diameter.to_numpy()[:n],
            "density": self.density_p.to_numpy()[:n],
            "active": self.active.to_numpy()[:n],
        }

    def get_n_active(self):
        return int(self.n_active[None])
