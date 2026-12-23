"""Conservative face-flux diffusion for a solid temperature field (3D, AB thermal).

Role:
    SolidFvConduction: an explicit finite-volume Laplacian with one stored flux per
    face, so the flux a face hands to one cell is exactly the flux it takes from the
    other.  The D3Q7 scalar step cannot do this: it relaxes each cell on its own
    `D_i = k_i / (cp*rhos)_i`, so a capacity step makes heat flow uphill at equal
    temperature and `sum(cp*rhos*T)` drifts with zero sources (audit 5.45, AGENTS L23).
Callers:
    `LBM3DEvolution.solid_fv_step` builds `SolidFvConduction3D` on the first AB thermal step
    and runs it at the top of the step (seed) and after the scalar macro + solid stamps
    (advance).  The solver-side flag and `set_solid_conduction_face_flux()` are removed;
    the thermal solid conduction key is a compatibility no-op carrying only the capacity-floor
    factor (AGENTS L23).  The bare operator is also exercised by
    tests/scalar/test_solid_fv_conduction.py.

Book: `T` is PHYSICAL temperature (K).  A face carries `F = k_f*dx*(T_j - T_i)` watts,
positive into the cell that owns it; the update is `T_i += dt*div(F)/(C_i*dx^3)`.
Capacity may be floored at `floor_factor * max(C)` so the explicit stability window
(`dt <= dx^2*C/(6k)`) does not collapse onto the nearly-empty skin cells (3D 1 mm park6
needs 89 sub-steps unfloored and 1 at `3e-3`, audit 5.51).  The floor is a STABILITY
device, not the fix: flooring alone leaves the temperature-form drift at 99.93 %
(audit 5.52.3), because the drift lives in the symmetric part the floor does not touch.
"""

import taichi as ti

from ..util.flag import BC

BC_ZERO_GRADIENT = 0
BC_FIXED_VALUE = 1
STABILITY_SAFETY = 1.1


@ti.data_oriented
class SolidFvConduction:
    """Stored-face-flux Laplacian for one scalar temperature field."""

    def __init__(self, nx, ny, nz, dx, dt, floor_factor=3.0e-3):
        self.nx, self.ny, self.nz = int(nx), int(ny), int(nz)
        self.dx = float(dx)
        self.dt = float(dt)
        self.floor_factor = float(floor_factor)
        shape = (self.nx, self.ny, self.nz)
        # One flux per face, owned by the cell on the LOW side of that face:
        # flux[d][i] is the face between i and i+e_d.  No face exists at i = n-1.
        self.flux = [ti.field(float, shape=shape) for _ in range(3)]
        self.T = ti.field(float, shape=shape)      # physical temperature
        self.cap_raw = ti.field(float, shape=shape)
        self.cap = ti.field(float, shape=shape)    # floored capacity
        self.cond = ti.field(float, shape=shape)   # conductivity, same units as cap*k
        self.live = ti.field(ti.i32, shape=shape)  # 1 = participates in conduction; 0 = dead (gas, flow wall)
        self.pin = ti.field(ti.i32, shape=shape)   # 1 = reservoir: T held by the solver stamp, no book
        self.c_max = ti.field(float, shape=())
        self.bc_kind = ti.field(ti.i32, shape=(6))   # -x, +x, -y, +y, -z, +z
        self.bc_value = ti.field(float, shape=(6))
        for f in range(6):
            self.bc_kind[f] = BC_ZERO_GRADIENT
            self.bc_value[f] = 0.0
        self.live.fill(1)
        self.pin.fill(0)
        self.c_max[None] = 0.0

    def set_bc(self, face, kind, value=0.0):
        """face: 0..5 = -x, +x, -y, +y, -z, +z."""
        self.bc_kind[face] = int(kind)
        self.bc_value[face] = float(value)

    def load(self, temperature, capacity, conductivity):
        """Copy host arrays into the operator (physical K, C [J/(m^3 K)], k [W/(m K)])."""
        self.T.from_numpy(temperature)
        self.cap_raw.from_numpy(capacity)
        self.cond.from_numpy(conductivity)

    def temperature(self):
        return self.T.to_numpy()

    @ti.func
    def _harmonic(self, a, b):
        return 2.0 * a * b / ti.max(a + b, 1e-30)

    @ti.kernel
    def prepare(self):
        """Floor the capacity at `floor_factor * max(C)` and cache that maximum."""
        self.c_max[None] = 0.0
        for i in ti.grouped(self.cap_raw):
            ti.atomic_max(self.c_max[None], self.cap_raw[i])
        floor = self.floor_factor * self.c_max[None]
        for i in ti.grouped(self.cap_raw):
            self.cap[i] = ti.max(self.cap_raw[i], floor)

    @ti.kernel
    def flux_pass(self):
        """Store one flux per interior face; boundary faces use this cell's k and the BC."""
        for i in ti.grouped(self.T):
            for d in ti.static(range(3)):
                if i[d] + 1 < self.T.shape[d]:
                    nb = i
                    nb[d] = i[d] + 1
                    if self.live[i] == 1 and self.live[nb] == 1:
                        kf = self._harmonic(self.cond[i], self.cond[nb])
                        self.flux[d][i] = kf * self.dx * (self.T[nb] - self.T[i])
                    else:
                        self.flux[d][i] = 0.0
                else:
                    hi = 2 * d + 1
                    if self.live[i] == 1 and self.bc_kind[hi] == BC_FIXED_VALUE:
                        self.flux[d][i] = self.cond[i] * self.dx * (self.bc_value[hi] - self.T[i])
                    else:
                        self.flux[d][i] = 0.0

    @ti.func
    def _lo_flux(self, i, d: ti.template()):
        """Heat entering cell i across its LOW face in direction d (0 at the domain edge unless Dirichlet)."""
        out = 0.0
        if self.live[i] == 0:
            out = 0.0
        elif i[d] == 0:
            lo = 2 * d
            if self.bc_kind[lo] == BC_FIXED_VALUE:
                # Same sign as flux[d][i-1]: positive means the ghost is losing heat to i.
                out = self.cond[i] * self.dx * (self.T[i] - self.bc_value[lo])
        else:
            nb = i
            nb[d] = i[d] - 1
            out = self.flux[d][nb]
        return out

    @ti.kernel
    def book_pass(self, dt_sub: float):
        """T += dt_sub*div(F)/(C*dx^3).  Every interior face moves exactly the same watts twice."""
        for i in ti.grouped(self.T):
            if self.live[i] == 1 and self.pin[i] == 0:
                div = 0.0
                for d in ti.static(range(3)):
                    div += self.flux[d][i] - self._lo_flux(i, d)
                self.T[i] += dt_sub * div / (self.cap[i] * self.dx ** 3)

    def recommended_substeps(self):
        """Explicit-stability sub-step count from the floored capacities (host side)."""
        cap = self.cap.to_numpy()
        cond = self.cond.to_numpy()
        ratio = float((cond / cap).max()) if cap.size else 0.0
        need = STABILITY_SAFETY * 6.0 * ratio * self.dt / self.dx ** 2
        return max(1, int(need) + (1 if need % 1.0 > 0.0 else 0))

    def total_enthalpy(self):
        """sum(C*T*dx^3) over live, non-pinned cells [J]; the stored side of the Q4 ledger.

        Only meaningful as a difference over a window in which the capacity field barely
        moves: `cap` is refreshed from the instantaneous composition every step, so once
        pyrolysis eats the wood the stored enthalpy falls even where T rises (audit 5.66.6).
        """
        cap = self.cap.to_numpy()
        temp = self.T.to_numpy()
        live = (self.live.to_numpy() == 1) & (self.pin.to_numpy() == 0)
        return float((cap * temp * self.dx ** 3 * live).sum())

    def step(self, n_sub=1):
        """Advance the field by exactly one macro `dt`, split into `n_sub` stable sub-steps.

        The sub-steps exist only for explicit stability, so they must not advance the clock:
        each one books `dt/n_sub` (a sub-step that booked the full `dt` would run the field
        `n_sub` times too fast while still conserving enthalpy, which no drift leg can see).
        """
        n = max(1, int(n_sub))
        dt_sub = self.dt / n
        for _ in range(n):
            self.flux_pass()
            self.book_pass(dt_sub)


@ti.data_oriented
class SolidFvConduction3D:
    """Adapter: run `SolidFvConduction` on a LBM3DSolver, solid cells only.

    The scalar D3Q7 step is left running: it is a shadow whose only remaining job is to
    hand the exchange/radiation source a temperature within one diffusion step of the FV
    state.  Every step this adapter (1) loads physical T plus this step's booked `dS` from
    the solver, (2) advances the conservative operator, (3) writes `TS.S` back and re-seeds
    `g_comp`/`G_comp` at the equilibrium of the new S so the shadow cannot drift away, and
    (4) zeroes `dS` because it has been applied here.

    Cells with `solid == 0` are dead (gas: no solid energy), and `is_fixed_wall` /
    `wall_mask` cells are dead too (the wall is a reservoir, re-stamped by the solver).
    """

    def __init__(self, lb, floor_factor=3.0e-3):
        self.lb = lb
        self.op = SolidFvConduction(lb.nx, lb.ny, lb.nz, lb.dx, lb.dt, floor_factor)
        self.ratio = ti.field(float, shape=())
        self.booked = ti.field(float, shape=())
        self.n_sub = 1
        self.ratio[None] = 0.0
        self.booked[None] = 0.0
        self._seeded = False

    def seed(self):
        """Take the initial temperature from TS.S once; after this the operator owns T.

        Reading TS.S back every step would re-import the shadow step's asymmetric diffusion,
        which is exactly the leak this operator exists to stop.

        The seeded flag is set HERE, not in `step()`: the solver calls seed(seed_only=True) at the
        top of the step and `step()` later in the same step. Setting it only inside `step()`
        re-seeded from the POST-macro TS.S -- after the D3Q7 shadow had already diffused the
        capacity step -- which read as a one-off 5.5e-3 enthalpy loss on step 1 alone (audit 5.61).
        """
        self._seed_kernel()
        self._seeded = True

    @ti.kernel
    def _seed_kernel(self):
        for i in ti.grouped(self.op.T):
            self.op.T[i] = self.lb.TS.physical_value(self.lb.TS.S[i])

    @ti.kernel
    def refresh(self):
        """Per-step live/pin masks + capacity + conductivity (instantly evolving on pyrolysis).

        A `fixedWall` cell is a temperature reservoir, NOT a dead cell: the bed next to it is
        heated through exactly that face, so it has to stay in the flux stencil.  It is marked
        `pin = 1` instead -- its temperature is re-read from the solver stamp every step and
        `book_pass` never updates it, so it behaves as an infinite-capacity boundary.
        """
        for i in ti.grouped(self.op.T):
            ok = 0
            pin = 0
            if self.lb.solid[i] > 0.0:
                if self.lb.wall_mask[i] < 1.0:
                    ok = 1
                    if self.lb.is_fixed_wall[i] == 1:
                        pin = 1
            self.op.live[i] = ok
            self.op.pin[i] = pin
            if pin == 1:
                # the stamp ran just before this call: TS.S holds the reservoir temperature
                self.op.T[i] = self.lb.TS.physical_value(self.lb.TS.S[i])
            self.op.cap_raw[i] = self.lb.TS.volumetric_heat_capacity(i)
            self.op.cond[i] = self.lb.TS.conductivity(i)

    @ti.kernel
    def apply_sources(self):
        """Add this step's booked dS (exchange + radiation + interface flux) and clear it.

        The energy added is also accumulated into `booked`: dS is a temperature increment, so
        `dS * v_scale * C_raw * dx^3` is exactly the joules the solver booked on the solid
        (`C_raw`, not the floored capacity: the interface computed q with the physical capacity,
        so a floored cell stores more than it was handed -- that gap is the floor's share, and
        it must stay visible instead of being booked away).  Pinned (reservoir) cells are
        excluded: their stamp is not an interface booking.
        """
        for i in ti.grouped(self.op.T):
            if self.op.live[i] == 1:
                if self.op.pin[i] == 0:
                    dtemp = self.lb.TS.dS[i] * self.lb.TS.v_scale
                    self.booked[None] += self.op.cap_raw[i] * self.lb.dx ** 3 * dtemp
                    self.op.T[i] += dtemp
                self.lb.TS.dS[i] = 0.0

    @ti.kernel
    def _max_ratio(self):
        self.ratio[None] = 0.0
        for i in ti.grouped(self.op.T):
            if self.op.live[i] == 1:
                ti.atomic_max(self.ratio[None],
                              self.op.cond[i] / ti.max(self.op.cap[i], 1e-30))

    @ti.kernel
    def write_back(self):
        """Publish the FV temperature, clear the applied dS, and re-seed the shadow field."""
        for i in ti.grouped(self.op.T):
            if self.op.live[i] == 1 and self.op.pin[i] == 0:
                s = (self.op.T[i] - self.lb.TS.v_ref) / self.lb.TS.v_scale
                self.lb.TS.S[i] = s
                self.lb.TS.dS[i] = 0.0
                for k in ti.static(range(7)):
                    g = self.lb.TS.geq7(k, s, i[0], i[1], i[2])
                    ti.static(self.lb.TS.g_comp[k])[i[0], i[1], i[2]] = g
                    ti.static(self.lb.TS.G_comp[k])[i[0], i[1], i[2]] = g

    def _apply_bc(self):
        """Map the six TS scalar faces onto the FV boundary faces (0..5 = -x,+x,-y,+y,-z,+z).

        A fixedValue scalar face is a Dirichlet reservoir: without this mapping the operator
        would zero-gradient that face and then write_back would overwrite the solver stamp,
        so a heated wall would silently stop heating (R16: no silent fallback).
        """
        for face in range(6):
            if int(self.lb.TS.BC[face]) == int(BC.periodic):
                raise ValueError(
                    "thermalPropertiesSolid.solidConduction = faceFlux does not implement a "
                    f"periodic scalar face (face {face}); the D3Q7 temperature form does. "
                    "Give that face an explicit wall/inlet/outlet scalar BC, or keep "
                    "solidConduction: temperature."
                )
            if int(self.lb.TS.BC[face]) == int(BC.fixedValue):
                value = self.lb.TS.get_physical_value(self.lb.TS.s_BC[face])
                self.op.set_bc(face, BC_FIXED_VALUE, value)
            else:
                self.op.set_bc(face, BC_ZERO_GRADIENT, 0.0)
    def enthalpy(self):
        """Stored solid enthalpy sum(C*T*dx^3) [J] -- the stored side of the Q4 ledger."""
        return self.op.total_enthalpy()

    def booked_energy(self):
        """Joules the solver has booked on the solid through dS since construction [J]."""
        return float(self.booked[None])

    def substeps(self):
        """Sub-step count from the worst floored cell (one device->host scalar read)."""
        need = STABILITY_SAFETY * 6.0 * float(self.ratio[None]) * self.op.dt / self.op.dx ** 2
        self.n_sub = max(1, int(need) + (1 if need % 1.0 > 0.0 else 0))
        return self.n_sub

    def step(self):
        if not self._seeded:
            self.seed()
            self._seeded = True
        self.refresh()
        self.apply_sources()
        self._apply_bc()
        self.op.prepare()
        self._max_ratio()
        self.op.step(self.substeps())
        self.write_back()
