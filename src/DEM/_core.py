"""Discrete-element granular state container and its single-step kernel.

Role:
    Owns every Taichi field of the DEM sub-system (positions, velocities, the
    contact accumulators and the material scalars), parses nothing, imports no
    LBM solver and advances one frame with one fused kernel: a contact sweep at
    the current positions, a serial loop of velocity-Verlet sub-steps with a
    projected wall clamp (box by default, optional analytic 2-D S-pipe), and one
    drag exchange at the frame cadence.
Callers:
    DEM.__init__, DEM.__main__, LBM.config._dem_loader,
    LBM.run.runner, DEM._couple.LbmCoupler, tests/dem/_api
"""

import math

import numpy as np
import taichi as ti

from DEM import _contact, _drag
from DEM._backend import ensure_taichi
from DEM._io import FIELDS, read_state, write_state
from DEM._neighbor import CellList, grid_shape
from DEM._wall import wall_project_2d

F64 = ti.f64
I32 = ti.i32

COUPLING_MODES = ("off", "one-way", "two-way")
WALL_MODES = {"project": 1, "reflect": 1, "none": 0, "open": 0}
SUBSTEP_PERIOD_FRACTION = 0.05
CELL_SIZE_FACTOR = 3.0


def damping_ratio(restitution):
    """Tsuji damping ratio that reproduces ``restitution`` in a free impact."""
    e = min(max(float(restitution), 1e-9), 1.0)
    if e >= 1.0:
        return 0.0
    log_e = math.log(e)
    return -log_e / math.sqrt(math.pi * math.pi + log_e * log_e)


@ti.data_oriented
class DEMSystem:
    """Granular assembly of spheres (3D) or disks of unit depth (2D)."""

    def __init__(self, *, ndim=2, max_particles=1024, dt=1e-5, dx=None, seed=0,
                 substeps=0, arch=None):
        # ``arch=None`` inherits an existing Taichi runtime (e.g. the LBM
        # solver's ``basic.arch``) and otherwise keeps the historical CPU
        # default.  ``ensure_taichi`` rejects a silent GPU->CPU fallback.
        resolved = ensure_taichi(arch)
        # Compile-time switch for the sub-step loop's serial ordering: CPU
        # keeps the historical serial order; a GPU runtime drops it so the
        # particle sweeps are not forced onto one thread. The cell-list
        # prefix sum stays a narrow serial scan on both backends.
        self._backend_serial = "x64" in resolved.lower() or "cpu" in resolved.lower()
        if ndim not in (2, 3):
            raise ValueError(f"DEM supports ndim 2 or 3, got {ndim}")
        if max_particles <= 0:
            raise ValueError(f"max_particles must be positive, got {max_particles}")
        if dt <= 0.0:
            raise ValueError(f"dt must be positive, got {dt}")
        if dx is not None and dx <= 0.0:
            raise ValueError(f"dx must be positive, got {dx}")
        if int(substeps) < 0:
            raise ValueError(f"substeps must be non-negative (0 = auto), got {substeps!r}")
        self.ndim = int(ndim)
        self.max_particles = int(max_particles)
        self.dt = float(dt)
        self.dx = float(dx) if dx is not None else 1.0
        self.seed = int(seed)
        # ``demModel.timeStep.substeps``: 0 selects the stability floor, a
        # positive count only refines it (``_substeps`` rejects a coarser one).
        self.substeps = int(substeps)
        self._rng = np.random.default_rng(self.seed)
        self._n_particles = 0
        self._min_mass = 1.0
        self._max_radius = 0.0
        self._cell_size = 0.0
        self._lo = np.zeros(3, dtype=np.float64)
        self._hi = np.ones(3, dtype=np.float64)
        self.cell = None
        self._coupler = None
        self._null_slots = None

        n = self.max_particles
        nd = self.ndim
        self.pos = ti.Vector.field(nd, F64, shape=(n,))
        self.vel = ti.Vector.field(nd, F64, shape=(n,))
        self.vhalf = ti.Vector.field(nd, F64, shape=(n,))
        self.force = ti.Vector.field(nd, F64, shape=(n,))
        self.accel = ti.Vector.field(nd, F64, shape=(n,))
        self.xi = ti.Vector.field(nd, F64, shape=(n,))
        self.omega = ti.Vector.field(3, F64, shape=(n,))
        self.torque = ti.Vector.field(3, F64, shape=(n,))
        self.radius = ti.field(F64, shape=(n,))
        self.density = ti.field(F64, shape=(n,))
        self.mass = ti.field(F64, shape=(n,))
        self.inertia = ti.field(F64, shape=(n,))
        self.active = ti.field(I32, shape=(n,))
        self.contact_flag = ti.field(I32, shape=(n,))
        self.n_active = ti.field(I32, shape=())
        self.time = ti.field(F64, shape=())
        self.gravity = ti.Vector.field(nd, F64, shape=())
        self.lo3 = ti.Vector.field(3, F64, shape=())
        self.hi3 = ti.Vector.field(3, F64, shape=())
        self.wall_mode = ti.field(I32, shape=())
        self.wall_geometry = ti.field(I32, shape=())
        self.pipe_params = ti.Vector.field(7, F64, shape=())
        self.e_rest = ti.field(F64, shape=())
        self.mu = ti.field(F64, shape=())
        self.mu_r = ti.field(F64, shape=())
        self.kn = ti.field(F64, shape=())
        self.kt = ti.field(F64, shape=())
        self.zeta = ti.field(F64, shape=())
        self.inv_dx = ti.field(F64, shape=())
        self.n_active[None] = 0
        self.time[None] = 0.0
        self.delay = 0.0
        self.gravity[None] = ti.Vector([0.0] * nd)
        self.lo3[None] = ti.Vector([0.0, 0.0, 0.0])
        self.hi3[None] = ti.Vector([1.0, 1.0, 1.0])
        self.inv_dx[None] = 1.0 / self.dx
        self.wall_mode[None] = 1
        self.wall_geometry[None] = 0
        self.pipe_params[None] = ti.Vector([0.0] * 7)
        self.set_material()

    # ------------------------------------------------------------ material
    def set_material(self, restitution=0.5, friction=0.3, rolling_friction=0.0,
                     normal_stiffness=1e5, tangential_stiffness=None):
        """Set the contact law coefficients (SI units, all scalars)."""
        if tangential_stiffness is None:
            tangential_stiffness = 0.4 * float(normal_stiffness)
        if not 0.0 <= float(restitution) <= 1.0:
            raise ValueError(f"restitution must be in [0, 1], got {restitution}")
        if float(friction) < 0.0:
            raise ValueError(f"friction must be non-negative, got {friction}")
        if float(rolling_friction) < 0.0:
            raise ValueError(f"rolling_friction must be non-negative, got {rolling_friction}")
        if float(normal_stiffness) <= 0.0:
            raise ValueError(f"normal_stiffness must be positive, got {normal_stiffness}")
        if float(tangential_stiffness) <= 0.0:
            raise ValueError(f"tangential_stiffness must be positive, got {tangential_stiffness}")
        self.e_rest[None] = float(restitution)
        self.zeta[None] = damping_ratio(restitution)
        self.mu[None] = float(friction)
        self.mu_r[None] = float(rolling_friction)
        self.kn[None] = float(normal_stiffness)
        self.kt[None] = float(tangential_stiffness)

    def set_gravity(self, gravity):
        """Set the body acceleration vector in SI units."""
        values = np.asarray(gravity, dtype=np.float64).reshape(-1)
        if values.size < self.ndim:
            raise ValueError(
                f"gravity needs {self.ndim} components, got {values.size}"
            )
        self.gravity[None] = ti.Vector([float(values[a]) for a in range(self.ndim)])

    def set_delay(self, delay):
        """Delay particle physics by ``delay`` SI seconds (no motion before then)."""
        if isinstance(delay, bool):
            raise ValueError(f"delay must be a non-negative number, got {delay!r}")
        value = float(delay)
        if value < 0.0 or not math.isfinite(value):
            raise ValueError(f"delay must be non-negative and finite, got {delay!r}")
        self.delay = value

    def set_domain(self, lower, upper):
        """Set the axis-aligned box the particles live in (SI metres)."""
        lo = np.asarray(lower, dtype=np.float64).reshape(-1)
        hi = np.asarray(upper, dtype=np.float64).reshape(-1)
        if lo.size < self.ndim or hi.size < self.ndim:
            raise ValueError(
                f"domain needs {self.ndim} components, got {lo.size} and {hi.size}"
            )
        span = hi[: self.ndim] - lo[: self.ndim]
        if np.any(span <= 0.0):
            raise ValueError(f"domain must have a positive span, got {span}")
        self._lo = np.zeros(3, dtype=np.float64)
        self._hi = np.ones(3, dtype=np.float64)
        for axis in range(self.ndim):
            self._lo[axis] = float(lo[axis])
            self._hi[axis] = float(hi[axis])
        self.lo3[None] = ti.Vector([float(self._lo[0]), float(self._lo[1]), float(self._lo[2])])
        self.hi3[None] = ti.Vector([float(self._hi[0]), float(self._hi[1]), float(self._hi[2])])
        self._cell_size = 0.0

    def set_wall_bc(self, mode="project"):
        """Select the wall treatment: ``project`` clamps, ``none`` lets particles out."""
        if isinstance(mode, str):
            key = mode.strip().lower()
            if key not in WALL_MODES:
                raise ValueError(
                    f"unknown wall mode {mode!r}; use one of {sorted(WALL_MODES)}"
                )
            code = WALL_MODES[key]
        else:
            code = int(mode)
            if code not in (0, 1):
                raise ValueError(f"unknown wall mode code {mode!r}; use 0 or 1")
        self.wall_mode[None] = code

    def set_wall_geometry(self, spec=None):
        """Select the analytic 2-D pipe wall, or ``None`` for the box default.

        The box path (``wall_geometry == 0``) is byte-for-byte the original
        clamp, so existing cases are unchanged; the pipe requires
        ``set_wall_bc('project')``.
        """
        from DEM._wall import prepare_geometry

        code, values = prepare_geometry(spec, self.ndim, int(self.wall_mode[None]))
        self.wall_geometry[None] = code
        if values is not None:
            self.pipe_params[None] = ti.Vector(values)

    # ----------------------------------------------------------- particles
    def add_particles(self, *, pos, vel, radius, density, omega=None):
        """Append particles; every input is SI and the arrays are ``(k, ndim)``."""
        pos_arr = np.asarray(pos, dtype=np.float64)
        vel_arr = np.asarray(vel, dtype=np.float64)
        rad_arr = np.asarray(radius, dtype=np.float64).reshape(-1)
        if pos_arr.ndim != 2 or pos_arr.shape[1] != self.ndim:
            raise ValueError(
                f"pos must be (k, {self.ndim}), got {pos_arr.shape}"
            )
        count = pos_arr.shape[0]
        if vel_arr.shape != pos_arr.shape:
            raise ValueError(f"vel must be {pos_arr.shape}, got {vel_arr.shape}")
        if rad_arr.size != count:
            raise ValueError(f"radius must have {count} entries, got {rad_arr.size}")
        if np.any(rad_arr <= 0.0):
            raise ValueError("radius must be positive")
        rho_arr = np.asarray(density, dtype=np.float64).reshape(-1)
        if rho_arr.size == 1:
            rho_arr = np.full(count, float(rho_arr[0]))
        elif rho_arr.size != count:
            raise ValueError(
                f"density must be a scalar or have {count} entries, got {rho_arr.size}"
            )
        if np.any(rho_arr <= 0.0):
            raise ValueError(f"density must be positive, got {rho_arr.min()!r}")
        if omega is None:
            omega_arr = np.zeros((count, 3), dtype=np.float64)
        else:
            omega_arr = np.asarray(omega, dtype=np.float64).reshape(count, -1)
            if omega_arr.shape[1] < 3:
                padded = np.zeros((count, 3), dtype=np.float64)
                padded[:, : omega_arr.shape[1]] = omega_arr
                omega_arr = padded
            else:
                omega_arr = omega_arr[:, :3]
        start = self._n_particles
        if start + count > self.max_particles:
            raise ValueError(
                f"adding {count} particles would exceed max_particles="
                f"{self.max_particles} (already {start})"
            )
        if self.ndim == 2:
            mass = rho_arr * math.pi * rad_arr * rad_arr
            inertia = 0.5 * mass * rad_arr * rad_arr
        else:
            mass = rho_arr * (4.0 / 3.0) * math.pi * rad_arr ** 3
            inertia = 0.4 * mass * rad_arr * rad_arr
        stop = start + count
        self._write(self.pos, start, stop, pos_arr)
        self._write(self.vel, start, stop, vel_arr)
        self._write(self.omega, start, stop, omega_arr)
        self._write(self.radius, start, stop, rad_arr)
        self._write(self.density, start, stop, rho_arr)
        self._write(self.mass, start, stop, mass)
        self._write(self.inertia, start, stop, inertia)
        self._write(self.active, start, stop, np.ones(count, dtype=np.int32))
        self._write(self.xi, start, stop, np.zeros((count, self.ndim)))
        self._write(self.force, start, stop, np.zeros((count, self.ndim)))
        self._write(self.accel, start, stop, np.zeros((count, self.ndim)))
        self._n_particles = stop
        self.n_active[None] = stop
        self._min_mass = float(np.min(mass)) if count else self._min_mass
        self._max_radius = max(self._max_radius, float(np.max(rad_arr)))
        self._cell_size = 0.0

    @staticmethod
    def _write(field, start, stop, values):
        """Overwrite ``field[start:stop]`` without disturbing the other slots."""
        block = np.asarray(field.to_numpy())
        block[start:stop] = values
        field.from_numpy(block)

    # --------------------------------------------------------------- setup
    def _substeps(self):
        """Sub-steps per frame: the stability floor, or the configured count.

        The floor keeps the stiffest contact at ``1/SUBSTEP_PERIOD_FRACTION`` of a
        contact period.  ``demModel.timeStep.substeps`` may refine that count but
        never coarsen it: a count below the floor is a real aliasing hazard, not a
        preference, so it raises (R16) instead of being silently promoted.
        """
        period = 0.0
        needed = 1
        if self.kn[None] > 0.0 and self._min_mass > 0.0:
            omega = math.sqrt(float(self.kn[None]) / self._min_mass)
            period = 2.0 * math.pi / omega
            # dt_sub must stay a small fraction of the contact period, so the
            # count is dt / (fraction * period) -- not the inverse ratio.
            needed = max(1, int(math.ceil(self.dt / (SUBSTEP_PERIOD_FRACTION * period))))
        if self.substeps <= 0:
            return needed
        if self.substeps < needed:
            raise ValueError(
                f"demModel.timeStep.substeps={self.substeps} is below the contact "
                f"stability floor {needed} (dt={self.dt:.3e} s, contact period "
                f"{period:.3e} s, floor dt/({SUBSTEP_PERIOD_FRACTION}*period)); "
                f"use substeps >= {needed} or 'auto'"
            )
        return self.substeps

    def _ensure_cell_list(self):
        """Build the uniform grid when the particle set or the domain changed.

        The cell size is the coarser of

        * ``CELL_SIZE_FACTOR`` radii, which keeps the ``3^ndim`` stencil covering
          the contact range with margin, and
        * a resolution of about ``(2 n)^(1/ndim)`` cells per axis, i.e. roughly
          two cells per particle.

        The second bound is a cost bound, not a physics one: ``build_cells`` runs
        a serial prefix sum over *every* cell, twice per frame, so a box that is
        a thousand radii wide costs more in bookkeeping than the contact sweep it
        organises.
        """
        span = self._hi - self._lo
        if np.any(span <= 0.0):
            raise ValueError("set_domain must be called before stepping")
        radius = self._max_radius if self._max_radius > 0.0 else 1.0
        target = max(4.0, (2.0 * max(1, self._n_particles)) ** (1.0 / self.ndim))
        size = max(CELL_SIZE_FACTOR * radius, float(np.max(span[: self.ndim])) / target)
        if self.cell is not None and abs(size - self._cell_size) <= 1e-15:
            return
        shape = grid_shape(self._lo, self._hi, size)
        ncx = int(shape[0])
        ncy = int(shape[1]) if self.ndim > 1 else 1
        ncz = int(shape[2]) if self.ndim > 2 else 1
        self.cell = CellList(self.max_particles, ncx * ncy * ncz)
        self.cell.configure(self._lo, self._hi, size, self.ndim)
        self._cell_size = size

    def set_coupler(self, coupler):
        """Attach the fluid coupler (``NullCoupler`` stands alone)."""
        self._coupler = coupler
        if coupler is not None:
            attach = getattr(coupler, "attach", None)
            if attach is not None:
                attach(self)

    # ----------------------------------------------------------------- step
    def step(self, n=1):
        """Advance ``n`` frames of ``self.dt`` seconds each."""
        n = int(n)
        if n <= 0:
            return
        self._ensure_cell_list()
        n_sub = self._substeps()
        dt_sub = self.dt / n_sub
        u_field, reaction, grid, inv_dx = self._coupler_slots()
        coupled = 0 if self._coupler is None else int(bool(self._coupler.coupled))
        two_way = 0 if self._coupler is None else int(bool(self._coupler.two_way))
        rho_f = 1.2 if self._coupler is None else float(self._coupler.fluid_density)
        mu_f = 1.8e-5 if self._coupler is None else float(self._coupler.fluid_viscosity)
        for _ in range(n):
            if self.time[None] >= self.delay:
                self._advance_kernel(
                    n_sub, dt_sub, u_field, reaction,
                    int(grid[0]), int(grid[1]), int(grid[2]),
                    float(inv_dx), coupled, two_way, rho_f, mu_f,
                )
            self.time[None] += self.dt
            if self._coupler is not None:
                self._coupler.after_step()

    def _coupler_slots(self):
        """The ``(u_field, reaction, grid, inv_dx)`` quartet the kernel reads."""
        if self._coupler is not None:
            return (
                self._coupler.u_field,
                self._coupler.reaction,
                self._coupler.grid,
                self._coupler.inv_dx,
            )
        if self._null_slots is None:
            from DEM._couple import NullCoupler

            self._null_slots = NullCoupler()
        null = self._null_slots
        return null.u_field, null.reaction, null.grid, null.inv_dx

    @ti.kernel
    def _advance_kernel(self, n_sub: ti.i32, dt_sub: ti.f64,
                        u_field: ti.template(), reaction: ti.template(),
                        gnx: ti.i32, gny: ti.i32, gnz: ti.i32,
                        inv_dx: ti.f64, coupled: ti.i32, two_way: ti.i32,
                        fluid_density: ti.f64, fluid_viscosity: ti.f64):
        half = 0.5 * dt_sub
        _contact.build_cells(self)
        _contact.contact_forces(self, dt_sub)
        for i in range(self.max_particles):
            if self.active[i] != 0:
                self.accel[i] = self.force[i] * (1.0 / self.mass[i])
        if ti.static(self._backend_serial):
            ti.loop_config(serialize=True)
        for _sub in range(n_sub):
            for i in range(self.max_particles):
                if self.active[i] != 0:
                    vx = self.vel[i][0] + self.accel[i][0] * half
                    vy = self.vel[i][1] + self.accel[i][1] * half
                    px = self.pos[i][0] + vx * dt_sub
                    py = self.pos[i][1] + vy * dt_sub
                    # ``set_wall_bc("none")`` must actually switch the clamp
                    # off.  This block used to run unconditionally, so an
                    # "open" box still bounced every particle off its faces
                    # with the bulk restitution (measured: a 0.1 m/s particle
                    # came back at -0.09 m/s after 100 frames, and the coupling
                    # ledger booked that reversal as 7e-4 kg*m/s of particle
                    # momentum the fluid never saw).
                    px, py, vx, vy = wall_project_2d(
                        px, py, vx, vy, self.radius[i],
                        self.e_rest[None], self.mu[None],
                        self.wall_mode[None], self.wall_geometry[None],
                        self.lo3[None][0], self.lo3[None][1],
                        self.hi3[None][0], self.hi3[None][1],
                        self.pipe_params[None],
                    )
                    self.pos[i][0] = px
                    self.pos[i][1] = py
                    self.vhalf[i][0] = vx
                    self.vhalf[i][1] = vy
                    if ti.static(self.ndim == 3):
                        vz = self.vel[i][2] + self.accel[i][2] * half
                        pz = self.pos[i][2] + vz * dt_sub
                        if self.wall_mode[None] == 1:
                            low = self.lo3[None][2] + self.radius[i]
                            high = self.hi3[None][2] - self.radius[i]
                            if pz < low:
                                pz = low
                                if vz < 0.0:
                                    vz = -self.e_rest[None] * vz
                            elif pz > high:
                                pz = high
                                if vz > 0.0:
                                    vz = -self.e_rest[None] * vz
                        self.pos[i][2] = pz
                        self.vhalf[i][2] = vz
            _contact.build_cells(self)
            _contact.contact_forces(self, dt_sub)
            for i in range(self.max_particles):
                if self.active[i] != 0:
                    accel = self.force[i] * (1.0 / self.mass[i])
                    self.vel[i] = self.vhalf[i] + accel * half
                    self.accel[i] = accel
                    self.omega[i] += self.torque[i] * (dt_sub / self.inertia[i])
        if coupled != 0:
            _drag.exchange(self, dt_sub * n_sub, u_field, reaction,
                           gnx, gny, gnz, inv_dx, two_way,
                           fluid_density, fluid_viscosity)

    # ------------------------------------------------------------------- io
    def save(self, path):
        """Write the full state to ``path`` (npz, exact f64 round trip)."""
        write_state(
            path,
            ndim=self.ndim,
            n_active=self.n_active[None],
            time=self.time[None],
            dt=self.dt,
            arrays={name: np.asarray(getattr(self, name).to_numpy()) for name in FIELDS},
        )

    def load(self, path):
        """Restore a state written by :meth:`save`; a mismatched schema raises."""
        payload = read_state(path, ndim=self.ndim, capacity=self.max_particles)
        for name in FIELDS:
            getattr(self, name).from_numpy(payload["arrays"][name])
        count = int(payload["n_active"])
        self._n_particles = count
        self.n_active[None] = count
        self.time[None] = payload["time"]
        live = np.asarray(self.mass.to_numpy(), dtype=np.float64)[: max(count, 1)]
        live = live[live > 0.0]
        self._min_mass = float(np.min(live)) if live.size else 1.0
        radii = np.asarray(self.radius.to_numpy(), dtype=np.float64)[: max(count, 1)]
        self._max_radius = float(np.max(radii)) if radii.size else 0.0
        self._cell_size = 0.0
