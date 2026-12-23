"""Couplers binding the DEM assembly to a flow solver.

Role:
    The only module of the package allowed to import an LBM solver.
    ``NullCoupler`` is a fluid-free stand-in so a pure DEM run needs no solver
    at all; ``LbmCoupler`` samples ``lb.v`` and books the reaction impulse into
    the ``momentum_src`` field the LBM force hook reads, with the lattice-unit
    conversion applied once in :meth:`LbmCoupler._flush_kernel`.
Callers:
    DEM.__init__, DEM._core (coupler slots), LBM.config._dem_loader,
    tests/dem/_api
"""

import numpy as np
import taichi as ti

from DEM._core import COUPLING_MODES

F32 = ti.f32
F64 = ti.f64

# Smallest relative increment an f32 accumulator can carry: the LBM force slot is
# added to velocities of order 0.1, so anything below ``EPS32 * 0.1`` is rounded
# away. Kept public so a gate can prove it operates above the floor.
EPS32 = float(np.finfo(np.float32).eps)


class NullCoupler:
    """Fluid-free coupler: no sampling, no reaction, no LBM import."""

    coupled = False
    two_way = False
    fluid_density = 1.2
    fluid_viscosity = 1.8e-5
    grid = (1, 1, 1)
    inv_dx = 1.0

    def __init__(self):
        self.u_field = ti.Vector.field(3, F32, shape=(1, 1, 1))
        self.reaction = ti.Vector.field(3, F64, shape=(1, 1, 1))

    def after_step(self):
        """Nothing to flush: the null coupler owns no fluid."""
        return


@ti.data_oriented
class LbmCoupler:
    """Two-way (or one-way) coupling to an ``LBM2D``/``LBM3D`` solver.

    The impulse bookkeeping is exact by construction: the reaction booked for a
    particle is ``-m*(v_after - v_before)``, the momentum the particle really
    gained from the fluid in that sub-step. Only the lattice-unit conversion is
    model-dependent, and it is confined to ``_flush_kernel``.
    """

    def __init__(self, lb, mode="two-way", fluid_density=1.2, fluid_viscosity=1.8e-5):
        key = str(mode).strip().lower()
        if key not in COUPLING_MODES:
            raise ValueError(
                f"unknown DEM coupling mode {mode!r}; supported: {list(COUPLING_MODES)}"
            )
        module = type(lb).__module__
        if "LBM2D" in module:
            ndim = 2
        elif "LBM3D" in module:
            ndim = 3
        else:
            raise ValueError(
                f"DEM coupling supports LBM2D/LBM3D, got {module}; axisymmetric runs "
                f"are not supported"
            )
        if int(getattr(lb, "tLattice", 0)) != 0:
            raise ValueError(
                "attach the DEM coupler before the first lb.step(); the LBM force hook "
                "is compiled into the step kernel"
            )
        if float(fluid_density) <= 0.0:
            raise ValueError(f"fluid_density must be positive, got {fluid_density!r}")
        self.lb = lb
        self.dem = None
        self.ndim = ndim
        self.mode = key
        self.coupled = key != "off"
        self.two_way = key == "two-way"
        self.fluid_density = float(fluid_density)
        self.fluid_viscosity = float(fluid_viscosity)

        nx, ny, nz = int(lb.nx), int(lb.ny), int(lb.nz)
        self.grid = (nx, ny, nz)
        self.inv_dx = 1.0 / float(lb.dx)
        self.u_field = lb.v
        self.reaction = ti.Vector.field(3, F64, shape=(nx, ny, nz))
        # f32 on purpose: the LBM force accumulator is built from default-precision
        # literals, so an f32 source keeps the hook free of down-casts. The price is
        # the representability floor reported by :meth:`impulse_floor`.
        self.momentum_src = ti.Vector.field(3, F32, shape=(nx, ny, nz))
        self.impulse = ti.field(F64, shape=())
        # a_lu = J_si * dt^2 / (rho_si * dx^(ndim+1) * dt_frame); with one DEM frame
        # per LBM step (enforced in :meth:`attach`) dt_frame == dt, so the factor is
        # J_si * dt / (rho_si * dx^(ndim+1)).
        self.scale = float(lb.dt) / (self.fluid_density * float(lb.dx) ** (ndim + 1))
        self.impulse[None] = 0.0
        lb.dem = self
        lb._has_dem = True

    def attach(self, dem):
        """Bind the particle system and reject a mismatched frame clock."""
        lb_dt = float(self.lb.dt)
        dem_dt = float(dem.dt)
        if abs(dem_dt - lb_dt) > 1e-12 * max(abs(lb_dt), abs(dem_dt)):
            raise ValueError(
                f"DEM dt ({dem_dt!r} s) must equal the LBM dt ({lb_dt!r} s): the reaction "
                f"impulse is booked per frame, so a different particle clock would scale "
                f"the momentum source by dt_frame/dt"
            )
        self.dem = dem

    def impulse_floor(self):
        """Smallest per-frame impulse [N s] that survives the f32 force slot.

        The slot holds a lattice acceleration that is added to a velocity of
        order ``u ~ 0.1``; an increment below ``EPS32 * 0.1`` rounds to zero. The
        conversion ``F_lu = J * scale`` then gives
        ``J_floor = EPS32 * 0.1 * rho_si * dx**(ndim+1) / dt``.
        """
        return EPS32 * 0.1 / self.scale

    def after_step(self):
        """Flush the accumulated reaction into the LBM force slot."""
        self._flush_kernel(1 if self.two_way else 0)

    def exchange_impulse_si(self):
        """Total impulse handed to the fluid so far (N s, x component)."""
        return float(self.impulse[None])

    @ti.kernel
    def _flush_kernel(self, book: ti.i32):
        """Publish the per-cell reaction and clear it.

        Units: the LBM force slot is a lattice acceleration (``u = v + F/2`` in
        the Guo shift), so a cell receives
        ``a_lu = J_si * dt^2 / (rho_si * dx^(ndim+1) * dt_frame)``.
        """
        for cell in ti.grouped(self.reaction):
            impulse = self.reaction[cell]
            if book != 0:
                # explicit down-cast: the slot is f32 by construction, and the
                # representability limit is measured by :meth:`impulse_floor`
                self.momentum_src[cell] = ti.cast(impulse * self.scale, F32)
                ti.atomic_add(self.impulse[None], impulse[0])
            self.reaction[cell] = ti.Vector([0.0, 0.0, 0.0])
