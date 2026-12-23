"""Conservative face-flux diffusion for a solid temperature field (axisymmetric, AB thermal).

Role:
    SolidFvConductionAx: the axisymmetric twin of `LBM3D/_solid_fv.SolidFvConduction`.  A stored-
    face-flux Laplacian on the (nr, nz) ring mesh, so the watts a face hands to one ring are
    exactly the watts it takes from the other.  The ax scalar step relaxes each cell on its own
    `D_i = k_i / (cp*rhos)_i`, so a capacity step makes heat flow uphill at equal temperature and
    `sum(cp*rhos*T)` drifts with zero sources (AGENTS L23, audit 5.45 / 5.66).
    Geometry is the ax convention of R29: cell centres at `r = (i+0.5)*dr`, ring volume
    `V_i = 2*pi*r_c*dr*dz`, r-face area `A_r = 2*pi*r_f*dz` with `r_f = i*dr` (so the axis face
    `i = 0` has literally zero area), z-face area `A_z = 2*pi*r_c*dr`.
Callers:
    `AxialLBMBase` builds `SolidFvConductionAxAdapter` for AB thermal; the ax evolution calls
    it at the top of the step (`seed_only=True`) and after the scalar macro + solid stamps
    (audit 5.67 Q4).  The solver-side flag and setter are removed; the thermal solid conduction
    key is a compatibility no-op carrying only the capacity-floor factor.  The bare operator
    is also exercised by tests/axisym/test_solid_fv_axisym.py.

Book: `T` is PHYSICAL temperature (K).  A face carries `F = k_f*A*(T_j - T_i)/dx` watts, positive
into the cell that owns it; the update is `T_i += dt*div(F)/(C_i*V_i)`.  Capacity may be floored
at `floor_factor*max(C)` for the explicit stability window, exactly as in 3D; the floor is a
stability device, not the fix (audit 5.52.3).
"""

import logging

import taichi as ti

from ..util.flag import BC, BC_FLOW
from ._collision import solid_capacity_model

logger = logging.getLogger(__name__)

BC_ZERO_GRADIENT = 0
BC_FIXED_VALUE = 1
STABILITY_SAFETY = 1.1
TWO_PI = 6.283185307179586


@ti.data_oriented
class SolidFvConductionAx:
    """Stored-face-flux Laplacian on the axisymmetric ring mesh."""

    def __init__(self, nr, nz, dr, dz=None, dt=1.0, floor_factor=3.0e-3):
        self.nr = int(nr)
        self.nz = int(nz)
        self.dr = float(dr)
        self.dz = float(dr if dz is None else dz)
        self.dt = float(dt)
        self.floor_factor = float(floor_factor)
        shape = (self.nr, self.nz)
        # flux[d][i, j] is the face between (i, j) and (i, j) + e_d, owned by the low side.
        self.flux = [ti.field(float, shape=shape) for _ in range(2)]
        self.T = ti.field(float, shape=shape)
        self.cap_raw = ti.field(float, shape=shape)
        self.cap = ti.field(float, shape=shape)
        self.cond = ti.field(float, shape=shape)
        self.live = ti.field(ti.i32, shape=shape)
        self.pin = ti.field(ti.i32, shape=shape)
        self.c_max = ti.field(float, shape=())
        # faces: 0 = -r (axis), 1 = +r (outer), 2 = -z, 3 = +z
        self.bc_kind = ti.field(ti.i32, shape=(4))
        self.bc_value = ti.field(float, shape=(4))
        for f in range(4):
            self.bc_kind[f] = BC_ZERO_GRADIENT
            self.bc_value[f] = 0.0
        self.live.fill(1)
        self.pin.fill(0)
        self.c_max[None] = 0.0

    def set_bc(self, face, kind, value=0.0):
        """face: 0..3 = -r (axis), +r (outer), -z, +z."""
        if int(face) == 0 and int(kind) == BC_FIXED_VALUE:
            raise ValueError(
                "SolidFvConductionAx: the -r face (face 0) is the symmetry axis and has zero "
                "area; a fixedValue BC there cannot move any heat. Give that face a zero-gradient "
                "BC instead."
            )
        self.bc_kind[face] = int(kind)
        self.bc_value[face] = float(value)

    def load(self, temperature, capacity, conductivity):
        """Copy host arrays (nr, nz) in: physical K, C [J/(m^3 K)], k [W/(m K)]."""
        self.T.from_numpy(temperature)
        self.cap_raw.from_numpy(capacity)
        self.cond.from_numpy(conductivity)

    def temperature(self):
        return self.T.to_numpy()

    @ti.func
    def _harmonic(self, a, b):
        return 2.0 * a * b / ti.max(a + b, 1e-30)

    @ti.func
    def _r_face(self, i):
        """Radius of the face between ring i-1 and ring i (face index i in 0..nr)."""
        return float(i) * self.dr

    @ti.func
    def _r_centre(self, i):
        return (float(i) + 0.5) * self.dr

    @ti.func
    def _vol(self, i0):
        """Ring volume: 2*pi*r_centre(i0)*dr*dz."""
        return TWO_PI * (i0 + 0.5) * self.dr * self.dr * self.dz

    @ti.func
    def _area_r_hi(self, i0):
        """Area of the r-face on the HIGH side of ring i0: 2*pi*r_face(i0+1)*dz."""
        return TWO_PI * (i0 + 1.0) * self.dr * self.dz

    @ti.func
    def _area_z_hi(self, i0):
        """Area of the z-face of ring i0: 2*pi*r_centre(i0)*dr."""
        return TWO_PI * (i0 + 0.5) * self.dr * self.dr

    @ti.kernel
    def prepare(self):
        """Floor the capacity at floor_factor*max(C) and cache that maximum."""
        self.c_max[None] = 0.0
        for i in ti.grouped(self.cap_raw):
            ti.atomic_max(self.c_max[None], self.cap_raw[i])
        floor = self.floor_factor * self.c_max[None]
        for i in ti.grouped(self.cap_raw):
            self.cap[i] = ti.max(self.cap_raw[i], floor)

    @ti.kernel
    def flux_pass(self):
        """Store one flux per interior face; boundary faces use this cell k and the BC."""
        for i in ti.grouped(self.T):
            for d in ti.static(range(2)):
                if i[d] + 1 < self.T.shape[d]:
                    nb = i
                    nb[d] = i[d] + 1
                    if self.live[i] == 1 and self.live[nb] == 1:
                        kf = self._harmonic(self.cond[i], self.cond[nb])
                        if ti.static(d == 0):
                            self.flux[d][i] = (kf * self._area_r_hi(i[0]) *
                                               (self.T[nb] - self.T[i]) / self.dr)
                        else:
                            self.flux[d][i] = (kf * self._area_z_hi(i[0]) *
                                               (self.T[nb] - self.T[i]) / self.dz)
                    else:
                        self.flux[d][i] = 0.0
                else:
                    hi = 2 * d + 1
                    if self.live[i] == 1 and self.bc_kind[hi] == BC_FIXED_VALUE:
                        if ti.static(d == 0):
                            self.flux[d][i] = (self.cond[i] * self._area_r_hi(i[0]) *
                                               (self.bc_value[hi] - self.T[i]) / self.dr)
                        else:
                            self.flux[d][i] = (self.cond[i] * self._area_z_hi(i[0]) *
                                               (self.bc_value[hi] - self.T[i]) / self.dz)
                    else:
                        self.flux[d][i] = 0.0

    @ti.func
    def _lo_flux(self, i, d: ti.template()):
        """Heat entering cell i across its LOW face in direction d (0 at a zero-gradient edge)."""
        out = 0.0
        if self.live[i] == 0:
            out = 0.0
        elif i[d] == 0:
            lo = 2 * d
            if self.bc_kind[lo] == BC_FIXED_VALUE:
                if ti.static(d == 0):
                    out = (self.cond[i] * (TWO_PI * self._r_face(0) * self.dz) *
                           (self.T[i] - self.bc_value[lo]) / self.dr)
                else:
                    out = (self.cond[i] * (TWO_PI * (i[0] + 0.5) * self.dr * self.dr) *
                           (self.T[i] - self.bc_value[lo]) / self.dz)
        else:
            nb = i
            nb[d] = i[d] - 1
            out = self.flux[d][nb]
        return out

    @ti.kernel
    def book_pass(self, dt_sub: float):
        """T += dt_sub*div(F)/(C*V).  Every interior face moves exactly the same watts twice."""
        for i in ti.grouped(self.T):
            if self.live[i] == 1 and self.pin[i] == 0:
                div = 0.0
                for d in ti.static(range(2)):
                    div += self.flux[d][i] - self._lo_flux(i, d)
                self.T[i] += dt_sub * div / (self.cap[i] * self._vol(i[0]))

    def recommended_substeps(self):
        """Explicit-stability sub-step count from the floored capacities (host side)."""
        cap = self.cap.to_numpy()
        cond = self.cond.to_numpy()
        ratio = float((cond / cap).max()) if cap.size else 0.0
        scale = min(self.dr, self.dz)
        need = STABILITY_SAFETY * 6.0 * ratio * self.dt / (scale ** 2)
        return max(1, int(need) + (1 if need % 1.0 > 0.0 else 0))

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

    def total_enthalpy(self):
        """sum(C*T*V) over live, non-pinned rings [J]; the operator invariant (host side)."""
        import numpy as np

        cap = self.cap.to_numpy()
        temp = self.T.to_numpy()
        live = (self.live.to_numpy() == 1) & (self.pin.to_numpy() == 0)
        nr, nz = cap.shape
        r_c = (np.arange(nr) + 0.5) * self.dr
        vol = TWO_PI * r_c[:, None] * self.dr * self.dz
        return float((cap * temp * vol * live).sum())

@ti.data_oriented
class SolidFvConductionAxAdapter:
    """Adapter: run `SolidFvConductionAx` on the axial solver, solid rings only.

    Mirrors `LBM3D/_solid_fv.SolidFvConduction3D`: the D2Q5 (axial D5Q) temperature shadow
    keeps running and is re-seeded from the FV state every step, so its asymmetric diffusion
    cannot accumulate.  Each step this adapter (1) loads the physical temperature plus the
    booked `TS_dS` from the solver, (2) advances the conservative operator, (3) writes `TS_S`
    back and re-seeds `TS_g_comp` at the equilibrium of the new S, and (4) zeroes `TS_dS`
    because it has been applied here.

    Rings with `solid == 0` are dead (gas carries no solid energy).  The fixed-temperature
    solid zone stamp (`flowProperties.solidInteriorTemperature`) is NOT compatible: it
    rewrites every solid ring each step, which would fight the operator -- refused loudly by
    `AxialLBMBase.set_solid_conduction_face_flux` instead of silently winning.
    """

    def __init__(self, lb, floor_factor=3.0e-3):
        self.lb = lb
        self.op = SolidFvConductionAx(lb.nr, lb.nz, lb.dx, lb.dx, lb.dt, floor_factor)
        self.ratio = ti.field(float, shape=())
        self.booked = ti.field(float, shape=())
        self.n_sub = 1
        self.ratio[None] = 0.0
        self.booked[None] = 0.0
        self._seeded = False
        self._bc_warned = False

    def seed(self):
        """Take the initial temperature from TS_S once; after this the operator owns T."""
        self._seed_kernel()
        self._seeded = True

    @ti.kernel
    def _seed_kernel(self):
        for i, j in ti.ndrange(self.op.nr, self.op.nz):
            self.op.T[i, j] = self.lb.TS_v_ref + self.lb.TS_S[i, j] * self.lb.TS_v_scale

    @ti.kernel
    def refresh(self):
        """Per-step live mask + capacity + conductivity (instantly evolving on pyrolysis)."""
        for i, j in ti.ndrange(self.op.nr, self.op.nz):
            ok = 0
            if self.lb.solid[i, j] > 0.0:
                ok = 1
            self.op.live[i, j] = ok
            self.op.pin[i, j] = 0
            cp = ti.max(solid_capacity_model(self.lb, self.op.T[i, j], i, j), 1e-30)
            rhos = ti.max(self.lb.rhos[i, j], self.lb.tol)
            self.op.cap_raw[i, j] = cp * rhos
            self.op.cond[i, j] = self.lb.scalar._solid_conductivity(self.op.T[i, j], i, j)

    @ti.kernel
    def apply_sources(self):
        """Add this step's booked TS_dS (exchange + radiation + interface flux) and clear it.

        The energy added is accumulated into `booked` (joules on the ring volume
        `V = 2*pi*r_c*dr*dz`): dS is a temperature increment, so `dS*v_scale*C_raw*V` is
        exactly what the solver booked on the solid (`C_raw`, not the floored capacity: the
        interface computed q with the physical capacity, so a floored ring stores more than it
        was handed -- that gap is the floor's share and must stay visible).
        """
        for i, j in ti.ndrange(self.op.nr, self.op.nz):
            if self.op.live[i, j] == 1:
                dtemp = self.lb.TS_dS[i, j] * self.lb.TS_v_scale
                dvol = self.op._vol(i)
                self.booked[None] += self.op.cap_raw[i, j] * dvol * dtemp
                self.op.T[i, j] += dtemp
                self.lb.TS_dS[i, j] = 0.0

    @ti.kernel
    def _max_ratio(self):
        self.ratio[None] = 0.0
        for i, j in ti.ndrange(self.op.nr, self.op.nz):
            if self.op.live[i, j] == 1:
                ti.atomic_max(self.ratio[None],
                              self.op.cond[i, j] / ti.max(self.op.cap[i, j], 1e-30))

    @ti.kernel
    def write_back(self):
        """Publish the FV temperature, clear the applied dS, and re-seed the shadow field."""
        for i, j in ti.ndrange(self.op.nr, self.op.nz):
            if self.op.live[i, j] == 1:
                s = (self.op.T[i, j] - self.lb.TS_v_ref) / self.lb.TS_v_scale
                self.lb.TS_S[i, j] = s
                self.lb.TS_dS[i, j] = 0.0
                r = self.lb.r_field[i]
                for q in ti.static(range(5)):
                    seed = r * self.lb.w5[q] * s
                    # BOTH lattices: the D2Q5 macro recovery sums TS_G_comp and copies it into
                    # TS_g_comp, so seeding only the latter is discarded one launch later.
                    ti.static(self.lb.TS_g_comp[q])[i, j] = seed
                    ti.static(self.lb.TS_G_comp[q])[i, j] = seed

    def _apply_bc(self):
        """Map the four TS scalar faces onto the FV faces (0..3 = -r, +r, -z, +z).

        A fixedValue solid face is a Dirichlet reservoir.  A face the FLOW treats as periodic is
        refused: the operator has no periodic stencil, and treating it as zero-gradient would
        silently insulate a face the case declared open to its neighbour (R16).
        """
        lb = self.lb
        implied = []
        for face in range(4):
            if int(lb.bc_TS[face]) == int(BC.fixedValue):
                value = lb.TS_v_ref + float(lb.bc_TS_val[face]) * lb.TS_v_scale
                self.op.set_bc(face, BC_FIXED_VALUE, value)
            elif int(lb.bc[face]) == int(BC_FLOW.periodic):
                raise ValueError(
                    "thermalPropertiesSolid.solidConduction = faceFlux does not implement a "
                    f"periodic solid face (face {face}); the D2Q5 temperature form does. "
                    "Give that flow face a non-periodic BC, or keep "
                    "solidConduction: temperature."
                )
            else:
                self.op.set_bc(face, BC_ZERO_GRADIENT, 0.0)
                if int(lb.bc_TS[face]) == int(BC.periodic):
                    # A thermalSolid: none leaves the scalar BC at its periodic constructor
                    # default; the D2Q5 form then wraps across a face whose flow is a wall or
                    # an inlet. The operator has no wrap stencil, so the face is insulated.
                    # Say so once instead of reinterpreting the case silently (R16).
                    implied.append(face)
        if implied and not self._bc_warned:
            logger.warning(
                "solidConduction = faceFlux: solid face(s) %s have no explicit thermalSolid BC "
                "(scalar BC left at its periodic default) on a non-periodic flow face; treating "
                "them as zero-gradient (insulated). The D2Q5 temperature form wraps them instead.",
                implied,
            )
            self._bc_warned = True

    def enthalpy(self):
        """Stored solid enthalpy sum(C*T*V) over live rings [J] -- stored side of Q4."""
        return self.op.total_enthalpy()

    def booked_energy(self):
        """Joules the solver has booked on the solid through dS since construction [J]."""
        return float(self.booked[None])

    def substeps(self):
        """Sub-step count from the worst floored ring (one device->host scalar read)."""
        scale = min(self.op.dr, self.op.dz)
        need = STABILITY_SAFETY * 6.0 * float(self.ratio[None]) * self.op.dt / (scale ** 2)
        self.n_sub = max(1, int(need) + (1 if need % 1.0 > 0.0 else 0))
        return self.n_sub

    def step(self):
        if not self._seeded:
            self.seed()
        self.refresh()
        self.apply_sources()
        self._apply_bc()
        self.op.prepare()
        self._max_ratio()
        self.op.step(self.substeps())
        self.write_back()
