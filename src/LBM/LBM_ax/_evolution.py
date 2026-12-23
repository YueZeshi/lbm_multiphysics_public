"""LBM_ax._evolution — Step: AB (fused collide+stream → macro → swap) or AA.

Role:
    Step orchestration and the composition root of the kernel workers: owns step() dispatch
    (AB / AA / SLBM), scalar sub-cycle arming, evolution-field refresh, checkpoint hooks --
    and creates self.flow / self.scalar / self.slbm.
Callers:
    __init__.py (first base of LBM2DAxialSolver). Everything else is reached through the
    solver instance, never imported.

The one @ti.kernel here is the conversion-field refresh, deliberately STANDALONE so the
Taichi 1.7.4 "UDF inside the drag path" guard holds without touching the step path.
There is exactly ONE streaming FORMAT: strict transformed Guo2009. No runtime format flag,
and the plain-f Zhou (2008) path must not come back: ``basic.flowFormat`` is a removed key,
so an old case fails loudly instead of silently running strict under a stale label. ET
streaming on ax raises rather than silently running AB.
The D2Q5 temperature/species transaction is NOT part of ``AxialFlowSolver``:
``AxialEvolution`` composes it as ``self.scalar`` -- keep it as ONE handle (TF, TS and
species share the fused source/stream/macro kernels).
"""

import warnings

import numpy as np
import taichi as ti

from ..common._pressure_ledger import ledger_source_weight
from ..util.ax_swap_fold import AX_SWAP_FOLD
from ..util.constant import EPS
from ..util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL, TEMPERATURE_PROFILE
from ..util.gpu_block_config import GPU_BLOCK_DIM
from ._flow import AxialFlowSolver, pyro_lattice_increment
from ._slbm import SlbmAxialSolver
from ._solid_fv_ax import SolidFvConductionAxAdapter
from ._step_sources import AxialScalarSolver

# z-face BC types that carry a prescribed direction/state and therefore need the
# explicit boundary-column enforcement (apply_flow_BC). periodic/wall keep the
# in-kernel handling so validated configs stay bit-identical.
_Z_DIRECTED = frozenset({
    int(BC_FLOW.inlet),
    int(BC_FLOW.inlet_flow),
    int(BC_FLOW.outlet),
    int(BC_FLOW.outlet_convective),
    int(BC_FLOW.pressure_inlet),
})


@ti.data_oriented
class AxialEvolution:

    def __init__(self):
        self.flow = AxialFlowSolver(self)
        # TF / TS / species; split out of the flow class so it cannot reach thermal state.
        self.scalar = AxialScalarSolver(self)
        # Stateless handle (holds only ``self.LBM``); built unconditionally so it is never None.
        self.slbm = SlbmAxialSolver(self)

    # Fused data-movement launches. ax is LAUNCH-bound (the largest single host item
    # is Taichi's per-launch field argument extraction), so the lever is fewer launches -- NOT
    # fewer arithmetic passes. Fusing A into B is safe iff A and B write DISJOINT field sets AND
    # neither reads a neighbour cell. Three adjacents that look fusable and are NOT:
    # ``reset_scalar_G`` + ``step_ab_scalar_sources`` (a SCATTER into G_comp[i±1, j]);
    # ``swap_scalar_G`` + ``sync_scalar_g_at_boundary``; ``apply_scalar_BC`` + ``swap_scalar_G``.

    @ti.kernel
    def pyro_inject_and_reset_scalar_G(self):
        """``flow.ab_inject_pyro_mass`` + ``scalar.reset_scalar_G`` in one pass.

        Disjoint: the former reads+clears ``drho[i, j]`` and accumulates into the flow
        ``G_buffer[i, j]``; the latter zero-fills the scalar ``*_G_comp``. Each half sits
        behind its own ``ti.static`` so a run with only one of them keeps its launches.
        """
        for i, j in self.rho:
            if ti.static(self.strict_flow):
                drho_local = self.drho[i, j]
                self.drho[i, j] = 0.0
                if drho_local != 0.0:
                    r = self.r_field[i]
                    # Single shared definition with `_flow.ab_inject_pyro_mass` and with
                    # the projection demand -- three sites, one conversion; a drift
                    # between the injected and the projected volume is a real failure.
                    drho_local = pyro_lattice_increment(self, i, j, drho_local)
                    for k in ti.static(range(9)):
                        w_k = self.w9[k]
                        if ti.static(self._pres_on and self._pres_source_momentum):
                            # MOMENTUM-CARRYING SOURCE (basic.pressureEvolution +
                            # pressureSourceMomentum): the historical injection adds the
                            # equilibrium weight alone, i.e. mass with ZERO momentum, so the
                            # newborn gas dilutes the local velocity by drho/rho. Injecting the
                            # linear part of feq instead -- w (1 + 3 e.u), with 3*cs^2 = 1 --
                            # gives the same mass and exactly `drho * u` of momentum.
                            u_l = self.v[i, j]
                            eu = self.e9[k][0] * u_l[0] + self.e9[k][1] * u_l[1]
                            # shared with LBM2D (common/_pressure_ledger.py)
                            w_k *= ledger_source_weight(1.0, eu, 1.0)
                        self.G_buffer[i, j][k] += r * drho_local * w_k
            if ti.static(self.temperature or self.chemistry):
                if ti.static(self.temperature):
                    for s in ti.static(range(5)):
                        self.TF_G_comp[s][i, j] = 0.0
                        self.TS_G_comp[s][i, j] = 0.0
                if ti.static(self.chemistry):
                    for sp_idx in ti.static(range(len(self.sp_S))):
                        for s in ti.static(range(5)):
                            ti.static(self.sp_G_comp[sp_idx][s])[i, j] = 0.0

    @ti.kernel
    def swap_flow_and_scalar_G(self):
        """``flow.swap_G`` + ``scalar.swap_scalar_G`` in one pass.

        Disjoint field sets: the flow D2Q9 ``G_buffer -> G_comp`` copy and the scalar D2Q5
        ``*_G_comp -> *_g_comp`` copy (plus zeroing the source buffers); bit-identical.
        """
        if ti.static(GPU_BLOCK_DIM > 0):
            ti.loop_config(block_dim=GPU_BLOCK_DIM)
        for _c_ in ti.grouped(self.G_comp):
            i, j = _c_[0], _c_[1]
            # Rollover fold (LBM_AX_SWAP_FOLD, default ON): ab_macro_from_G already
            # wrote G_comp from the same G_buffer value this step; skip the duplicate
            # copy. LBM_AX_SWAP_FOLD=0 restores the original per-cell copy.
            if ti.static(not AX_SWAP_FOLD):
                self.G_comp[i, j] = self.G_buffer[i, j]
            if ti.static(self.temperature or self.chemistry):
                if ti.static(self.temperature):
                    for s in ti.static(range(5)):
                        self.TF_g_comp[s][i, j] = self.TF_G_comp[s][i, j]
                        self.TS_g_comp[s][i, j] = self.TS_G_comp[s][i, j]
                        self.TF_G_comp[s][i, j] = 0.0
                        self.TS_G_comp[s][i, j] = 0.0
                if ti.static(self.chemistry):
                    for sp_idx in ti.static(range(len(self.sp_S))):
                        for s in ti.static(range(5)):
                            gv = ti.static(self.sp_G_comp[sp_idx][s])[i, j]
                            ti.static(self.sp_g_comp[sp_idx][s])[i, j] = gv
                            ti.static(self.sp_G_comp[sp_idx][s])[i, j] = 0.0

    def update_temperature_BCs(self, t: float):
        """Update boundary temperatures based on time-temperature profiles (4 faces: r=0, r=R, z=0, z=L).

        Host-side on purpose: the arithmetic runs in f64 Python and writes one scalar per
        face per step, so moving it on-device would re-baseline every archived thermal
        leg's rounding of ``bc_TF_val``.
        """
        if not self.temperature:
            return
        for face in range(4):
            p = self.TF_profile[face]
            if p == TEMPERATURE_PROFILE.FIXED:
                pass
            elif p == TEMPERATURE_PROFILE.LINEAR_RAMP:
                T = self.TF_bc_start[face] + self.TF_bc_rate[face] * t
                if T > self.TF_bc_end[face]:
                    T = self.TF_bc_end[face]
                self.set_TF_BC_value(face, T)
            elif p == TEMPERATURE_PROFILE.STEP:
                if t >= self.TF_bc_tstep[face]:
                    self.set_TF_BC_value(face, self.TF_bc_end[face])
            elif p == TEMPERATURE_PROFILE.CONSTANT_RATE:
                T = self.TF_bc_start[face] + self.TF_bc_rate[face] * t
                self.set_TF_BC_value(face, T)
            elif p == TEMPERATURE_PROFILE.PIECEWISE_LINEAR:
                n = self.TF_bc_seg_count[face]
                T_cur = self.TF_bc_seg_temps[face, n - 1]
                t_end_prev = 0.0
                T_prev = self.TF_bc_seg_temps[face, 0]
                for i in range(n):
                    t_end_i = self.TF_bc_seg_times[face, i]
                    if t < t_end_i:
                        T_i = self.TF_bc_seg_temps[face, i]
                        if t_end_i > t_end_prev:
                            frac = (t - t_end_prev) / (t_end_i - t_end_prev)
                            T_cur = T_prev + (T_i - T_prev) * frac
                        else:
                            T_cur = T_i
                        break
                    t_end_prev = t_end_i
                    T_prev = self.TF_bc_seg_temps[face, i]
                self.set_TF_BC_value(face, T_cur)
            # Solid temperature
            p_s = self.TS_profile[face]
            if p_s == TEMPERATURE_PROFILE.FIXED:
                pass
            elif p_s == TEMPERATURE_PROFILE.LINEAR_RAMP:
                T = self.TS_bc_start[face] + self.TS_bc_rate[face] * t
                if T > self.TS_bc_end[face]:
                    T = self.TS_bc_end[face]
                self.set_TS_BC_value(face, T)
            elif p_s == TEMPERATURE_PROFILE.STEP:
                if t >= self.TS_bc_tstep[face]:
                    self.set_TS_BC_value(face, self.TS_bc_end[face])
            elif p_s == TEMPERATURE_PROFILE.CONSTANT_RATE:
                T = self.TS_bc_start[face] + self.TS_bc_rate[face] * t
                self.set_TS_BC_value(face, T)
            elif p_s == TEMPERATURE_PROFILE.PIECEWISE_LINEAR:
                n = self.TS_bc_seg_count[face]
                T_cur = self.TS_bc_seg_temps[face, n - 1]
                t_end_prev = 0.0
                T_prev = self.TS_bc_seg_temps[face, 0]
                for i in range(n):
                    t_end_i = self.TS_bc_seg_times[face, i]
                    if t < t_end_i:
                        T_i = self.TS_bc_seg_temps[face, i]
                        if t_end_i > t_end_prev:
                            frac = (t - t_end_prev) / (t_end_i - t_end_prev)
                            T_cur = T_prev + (T_i - T_prev) * frac
                        else:
                            T_cur = T_i
                        break
                    t_end_prev = t_end_i
                    T_prev = self.TS_bc_seg_temps[face, i]
                self.set_TS_BC_value(face, T_cur)

    def _seed_scalars_from_S(self):
        """Seed the D2Q5 temperature/species distributions from the S fields.

        No-op for an isothermal, chemistry-free run. Callers own any ``ti.sync``, so this
        stays a pure statement pair.
        """
        if self.temperature or self.chemistry:
            self.scalar.init_scalar_g_from_S()
            self.scalar.copy_scalar_g_to_G()

    def _seed_flow(self):
        """Seed the D2Q9 flow lattice for the active flow format."""
        self.flow.init_flow_strict()

    # Reference-state guard thresholds. The usable condition is
    # (relative residual floor) * Theta/n << 1: the floor is ~5e-4 and Theta/n multiplies
    # it into an absolute fake pressure that must stay far below the dynamic signal. At
    # Theta/n = 4830 (the DYNAMIC-pressure book) that is 0.05 % of the signal; at
    # Theta/n = 4.9e6 (1 atm in the zeroth moment) it is physically impossible.
    # Two tiers: WARN above 1e3, RAISE above 1e4.
    _PRESSURE_RATIO_WARN = 1.0e3
    _PRESSURE_RATIO_MAX = 1.0e4
    # Relative residual floor of the pressure arm (480 ppm seed cancellation).
    _PRESSURE_RESIDUAL_FLOOR = 5.0e-4
    # Per-step pressure-impulse window: the split arm's drive reaches the momentum book
    # as a zeroth-moment impulse c = cs^2*grad(Theta)/n per step, with c ~ (1/3)*dTheta/n.
    # c << 1 is the faithful regime (measured on the dp/darcy leg: c = 1.6e-3 reproduces
    # the Darcy velocity, c = 16 collapses the zeroth-moment book on step 2). In physical
    # units  Lambda = 3*p'/(rho_ref*u_ref^2),  c = Lambda/nz,  u_ref = dx/dt.
    _PRESSURE_IMPULSE_MAX = 0.25

    # Accuracy window: even INSIDE the stability window the split arm lacks the
    # mass constraint the density arm gets from its own rho book, so the two arms
    # agree only while the relative pressure span stays small (measured 1.00x /
    # 1.03x / 5.5x of the density arm at span 0.019 / 0.19 / 1.9). Written on the
    # SPAN, not the impulse: the failure is an accuracy loss, not a collapse.
    _PRESSURE_SPAN_MAX = 0.5

    def _check_pressure_arm_gauge(self) -> None:
        """R16 guard: the pressure arm's zeroth moment carries GAUGE pressure.

        ``Theta = sum_k f_k / r`` is the mass carrier, so it must live on the SAME SCALE as
        the momentum carrier ``n``: gauge bookkeeping is Theta = n + p'/cs^2, i.e.
        Theta/n = 1 + O(1e-3), while shoving the ABSOLUTE pressure in leaves
        Theta/n ~ 1e4..1e6, where the closure residual floor reads as a fake pressure.
        A REFERENCE-STATE check, not a tunable. Only the ``eqSplit: pressure`` branch is
        inspected; the density arm is bitwise invariant.
        """
        lbm = self.flow.LBM
        if not lbm._p_eq_split_pressure:
            return
        n_ref = float(lbm._p_eq_rho0)
        if not np.isfinite(n_ref) or n_ref <= 0.0:
            raise ValueError(
                "flowProperties.eqRefDensity: must be a positive finite carrier, "
                "got %r -- the pressure arm's momentum book divides by it "
                "(mass = r*n, momentum = r*n*u)" % (n_ref,)
            )
        theta_max = float(np.max(self.rho.to_numpy()))
        if not np.isfinite(theta_max):
            raise ValueError(
                "flowProperties.eqSplit: pressure arm initialized with a "
                "non-finite zeroth moment (Theta_max = %r); the initial rho field "
                "is the pressure carrier Theta = n + p'/cs^2" % (theta_max,)
            )
        ratio = theta_max / n_ref
        if ratio > self._PRESSURE_RATIO_MAX:
            raise ValueError(
                "flowProperties.eqSplit: pressure -- absolute/reference pressure "
                "leaked into the zeroth moment (Theta_max/n = %.3e, Theta_max = "
                "%.6g, eqRefDensity = %.6g).  The zeroth moment must carry only "
                "the GAUGE/dynamic pressure: Theta = n + p'/cs^2 with "
                "eqRefDensity = n the momentum carrier (p_abs stays in "
                "flowProperties.gasState -> EOS).  Usable condition: "
                "(residual floor 5e-4) * Theta/n << 1; Theta/n = 4830 is the "
                "100 Pa dynamic-pressure book, Theta/n >= 1e4 is the absolute "
                "book.  See the ax reaudit (pressure-format arm, 8.19 19)/21)." % (ratio, theta_max, n_ref)
            )
        if ratio > self._PRESSURE_RATIO_WARN:
            rho_ref = self._pressure_reference_density()
            u_ref = self._pressure_reference_velocity()
            fake_pa = (self._PRESSURE_RESIDUAL_FLOOR * (1.0 / 3.0) * ratio
                       * rho_ref * u_ref * u_ref)
            warnings.warn(
                "flowProperties.eqSplit: pressure -- Theta_max/n = %.3e is above "
                "the gauge band (1 + O(1e-3)); the pressure arm's 5e-4 residual "
                "floor then reads as an absolute fake pressure of ~%.3g Pa "
                "(cs^2=1/3, rho_ref=%.6g, u_ref=%.6g).  Still below the 1e4 "
                "hard limit, so the run proceeds; check the delta-p readout "
                "against this number." % (ratio, fake_pa, rho_ref, u_ref),
                stacklevel=2,
            )
        # The Lambda criterion written in lattice terms, so it fires on the
        # GRADIENT, not on the absolute level (a uniform gauge/dynamic book always
        # passes: measured, 4 points from Theta = 1 to 4.9e6 all run).
        theta_lo = float(np.min(self.rho.to_numpy()))
        nz = int(getattr(lbm, "nz", 0) or 0)
        if np.isfinite(theta_lo) and nz > 1:
            impulse = (theta_max - theta_lo) / (3.0 * nz * n_ref)
            if impulse > self._PRESSURE_IMPULSE_MAX:
                u_ref = self._pressure_reference_velocity()
                rho_ref = self._pressure_reference_density()
                dp_pa = ((theta_max - theta_lo) * (1.0 / 3.0)
                         * rho_ref * u_ref * u_ref)
                raise ValueError(
                    "flowProperties.eqSplit: pressure -- outside the pressure "
                    "impulse window: the imposed zeroth-moment drop is "
                    "Theta_max-Theta_min = %.6g over nz = %d cells with carrier "
                    "n = %.6g, i.e. a per-step impulse c = (1/3)*dTheta_cell/n = "
                    "%.4g (limit %.3g).  This is ~%.3g Pa at rho_ref = %.6g, "
                    "u_ref = dx/dt = %.6g m/s, i.e. Lambda = 3*p'/(rho_ref*u_ref^2)"
                    " = %.4g with c = Lambda/nz.  The pressure arm is weakly "
                    "compressible with rho_ref*u_ref^2 as its pressure scale: "
                    "either shrink timeControl.DT (Lambda ~ dt^2; measured window "
                    "edge on the dp/darcy leg is DT <= 2.5e-5 s for a 40 Pa / 40 mm "
                    "leg), raise the velocity scale, or keep the leg on the density "
                    "arm.  See the ax reaudit (pressure-format arm, 8.33)." % (
                        theta_max - theta_lo, nz, n_ref, impulse,
                        self._PRESSURE_IMPULSE_MAX, dp_pa, rho_ref, u_ref,
                        (theta_max - theta_lo) / n_ref),
                )
        if np.isfinite(theta_lo):
            span = theta_max - theta_lo
            if span > self._PRESSURE_SPAN_MAX:
                u_ref = self._pressure_reference_velocity()
                rho_ref = self._pressure_reference_density()
                dp_pa = span * (1.0 / 3.0) * rho_ref * u_ref * u_ref
                raise ValueError(
                    "flowProperties.eqSplit: pressure -- outside the pressure "
                    "accuracy window: the imposed zeroth-moment span is "
                    "Theta_max-Theta_min = %.6g (limit %.3g) with carrier n = "
                    "%.6g, i.e. Lambda = span/n = %.6g and %.3g Pa at rho_ref = "
                    "%.6g, u_ref = dx/dt = %.6g m/s.  The split arm has no mass "
                    "constraint of its own (the density arm gets it from its rho "
                    "book), so it tracks the density arm only while the relative "
                    "span is small: measured 1.00x / 1.03x / 5.5x of the "
                    "density-arm velocity at span 0.019 / 0.19 / 1.9.  Raise "
                    "timeControl.DT (Lambda ~ dt^2 shrinks the span), reduce the "
                    "imposed pressure drop, or keep the leg on the density arm.  "
                    "See  "
                    "8.38." % (span, self._PRESSURE_SPAN_MAX, n_ref,
                               span / n_ref, dp_pa, rho_ref, u_ref),
                )

    def _pressure_reference_density(self) -> float:
        """rho_ref = p0/(R*T_ref) from ``flowProperties.gasState`` (or 1.0)."""
        lbm = self.flow.LBM
        p0 = float(getattr(lbm, "_gas_p0", 0.0) or 0.0)
        r_gas = float(getattr(lbm, "_gas_R", 0.0) or 0.0)
        t_ref = float(getattr(lbm, "_gas_T_ref", 0.0) or 0.0)
        if p0 > 0.0 and r_gas > 0.0 and t_ref > 0.0:
            return p0 / (r_gas * t_ref)
        return 1.0

    def _pressure_reference_velocity(self) -> float:
        """u_ref = dx/dt (the lattice-to-physical velocity scale)."""
        lbm = self.flow.LBM
        dx = float(getattr(lbm, "dx", 0.0) or 0.0)
        dt = float(getattr(lbm, "dt", 0.0) or 0.0)
        if dx > 0.0 and dt > 0.0:
            return dx / dt
        return 1.0

    def init_simulation(self):
        """Initialize the full simulation state (runner/config parity with LBM2D/3D).

        LBM_ax self-initializes on the first ``step()`` (gated on ``tLattice == 0``), so this is
        idempotent. ``_seed_flow`` seeds the flow format's distribution state and
        ``_seed_scalars_from_S`` the D2Q5 temperature/species distributions.
        """
        self.init_python()
        self._seed_moisture_front()
        self._check_pressure_arm_gauge()
        # No-silent-degradation guard (NOT hygiene debt): derivedK's solidFraction
        # scaling reads the solid0 snapshot, which only porosity evolution takes;
        # without it k would be scaled by a stale fraction, silently.
        if getattr(self, "TS_derived_k_solid_fraction", False) and not self.poro_evo:
            raise ValueError(
                "thermalPropertiesSolid.thermalDiff.derivedK: solidFraction "
                "requires initialCondition.solid.particle.porosityEvolution: "
                "true (the k scaling uses the solid0 snapshot, which is only "
                "taken by porosity evolution)"
            )
        self._seed_scalars_from_S()
        if self.temperature or self.chemistry:
            self.flow.ab_step_fluid()
            ti.sync()  # Batch: combine with next operations

    def _ibm_pre_collision(self):
        """IBM pre-collision pass (no-op unless IBM is active). Same sequence
        as LBM2D: refresh ω → clear grid force → marker force → spread."""
        if self._has_ibm:
            self.ibm._update_force_weight()
            self.ibm._ibm_clear_f()
            self.ibm._ibm_compute_marker_force()
            self.ibm._ibm_spread_force()

    @property
    def time_lattice(self):
        """Physical time the next step starts at (Python mirror of ``t[None]``).

        ``t[None]`` is a 0-D field: reading it is a device sync (~120 us on site),
        and the old step did read-modify-write on it every step. The Python float is
        authoritative here; the field is only rewritten so that kernels and
        checkpoints see the same value.
        """
        return self._t_host

    def set_time_lattice(self, value):
        """Set the lattice clock from the host side (tests and restart paths)."""
        self._t_host = float(value)
        self.t[None] = self._t_host

    def _advance_time(self):
        """Advance the clock without a device read-modify-write (same rounding)."""
        np_dt = np.float32 if ti.cfg.default_fp == ti.f32 else np.float64
        nxt = float(np_dt(np_dt(self._t_host) + self.dt))
        self._t_host = nxt
        self.t[None] = nxt

    def _advance_even_step(self):
        """Flip the AA phase on the host; the field only has to carry the value."""
        self._even_step_host = not self._even_step_host
        self.even_step[None] = int(self._even_step_host)

    def _advance_chem_step(self):
        """Increment the chemistry-step counter on the host (writers only)."""
        self._chem_counter_host += 1
        self._chem_step_counter[None] = self._chem_counter_host

    def step(self):
        # Chemistry subcycling: reactions advance by interval*dt only on the
        # active lattice step; scalar species transport remains every step.
        if self.chemistry:
            # Host mirrors: reading the 0-D fields here cost a device->host copy plus
            # a forced sync every step (~120 us on site) for values that only change
            # when a setter or a checkpoint restore writes them.
            interval = max(1, int(getattr(self, "_chem_subcycle_host", 1)))
            active = int(
                self.time_lattice >= getattr(self, "_chem_delay_host", 0.0)
                and self._chem_counter_host % interval == 0
            )
            self._chem_active_host = active
            self._chem_active[None] = active
        self._sync_mrt_shear_rates()
        if self._fire_once("chemistry_T_domain"):
            # One-shot load-time guard (same hook as the porous CFL advisory): the
            # direct Arrhenius law needs a positive declared temperature floor
            # (`_io.py::_check_chemistry_T_domain`), and it raises before any kernel
            # of this step runs, so a rejected config leaves no half-applied chemistry.
            self._check_chemistry_T_domain()
        if self._fire_once("axis_face_bc"):
            # One-shot guard on the same hook: a face-0 flow BC the
            # distribution-carrying formats cannot honour must raise, not be
            # silently ignored (`_io._check_axis_face_bc`).
            self._check_axis_face_bc()
        if self._fire_once("bgk_omega_bound"):
            # One-shot advisory on the same hook: a DIRECT `s.visco = X` bypasses
            # the load-time refusal in `set_viscosity` and the kernel's omega cap
            # would silently inflate nu (warns, does not refuse).
            self._advise_bgk_omega_bound()
        # One-shot host-side advisory on the FIRST flow step (where the scalar
        # closure CFL advisory lives): pure Python + field reads, zero statement
        # change to the step kernels, and the only loud signal for the eps <= 0.1
        # advective-instability window the solver cannot predict for itself.
        if self.poro and self._fire_once("porous_advective_window"):
            self._warn_porous_advective_window()
        # Capability limits are reported ahead of parameter limits, so the SLBM
        # tau-floor check lives INSIDE `_step_slbm` after the structural checks
        # rather than in this shared hook, where it shadowed them.
        # Guarded: the ARGUMENT is evaluated before the callee early-returns, so
        # the unguarded form paid a device scalar read on every non-thermal step.
        if self.temperature:
            self.update_temperature_BCs(self.time_lattice)
        if self.temperature and self._fixed_wall_count > 0 and self.tLattice == 0:
            # One-shot host refresh: the setter may have run before TS's v_ref/v_scale
            # were final. Same role as LBM3D `init_simulation` -> refresh.
            self._refresh_fixed_wall_temperature()
        if ti.static(self.streaming_model == STREAMING_MODEL.AB):
            self._step_ab()
        elif ti.static(self.streaming_model == STREAMING_MODEL.AA):
            self._step_aa()
        elif ti.static(self.streaming_model == STREAMING_MODEL.SLBM):
            self._step_slbm()
        else:
            # ET exists only on LBM2D; the axisymmetric solver must not run it
            # silently as AB (no-silent-degradation rule).
            raise NotImplementedError(
                f"streaming model {self.streaming_model!r} has no axisymmetric "
                "step; use AB, AA (strict) or SLBM"
            )
        # Conversion-driven field refresh (porosityEvolution / darcyUdf) runs in its OWN
        # kernel after the step -- the production step kernels are never touched (a UDF
        # branch inside the drag path diverged rho to 1e17 in 2000 steps).
        # DEVICE-ONLY: do not add a host-numpy twin (it cost 5.21 ms/step). Throttling stays
        # opt-in (N>1); tLattice is a Python int, so the throttle check is device-sync free.
        if self.poro_evo or self.darcy_udf_on or self._ab_refresh_rhos:
            if self.tLattice % self.evo_refresh_interval == 0:
                self.refresh_evolution_fields()
                # The refresh is the only writer of `rhos` after load, and the
                # radial-substep bound reads `rhos` through `_min_solid_density`,
                # so its cache has to be dropped exactly here -- decided from a
                # HOST flag, never from a field read (no `to_numpy()`).
                if getattr(self, "_seeded_rhos_envelope", False) or self.poro_evo:
                    self.invalidate_scalar_substep_cache()

    @ti.kernel
    def refresh_evolution_fields(self):
        """Device-side refresh of the conversion-driven fields.

        Preserves the Taichi 1.7.4 miscompile guard (``LBM.common._udf``): a UDF call may only
        live in a standalone kernel, never inlined into the drag / step path. Ordering: porosity
        first (solid + rhos from the solid-phase FIX species sum), then the Darcy UDF on the
        UPDATED solid.
        """
        for i, j in self.solid0:
            env = self._evo_mask[i, j] > 0
            s0 = self.solid0[i, j]
            s = self.solid[i, j]
            if ti.static(self.poro_evo or self._ab_refresh_rhos):
                rho_sol = 0.0
                for k in ti.static(range(len(self.sp_fix_is_solid))):
                    if ti.static(self.sp_fix_is_solid[k]):
                        rho_sol += ti.static(self.sp_FIX_S)[k][i, j]
                if env:
                    # EPS floor is load-bearing: rho_matrix is 0 outside the
                    # evolution zones and the unfloored ratio `0/0` is NaN, which
                    # `ti.min(NaN, 1.0)` passes into `self.solid` -- and a NaN is
                    # not `> 0`, so that cell silently drops out of every
                    # `solid > 0` test downstream.
                    if ti.static(self.poro_evo):
                        # [0, 1] is the physical domain; a positive floor would freeze
                        # 1 % solid after complete pyrolysis (2D inline path did 0.01
                        # until 2026-11-10 -- see tests/core/test_solid_fraction_domain.py).
                        s = ti.max(0.0, ti.min(rho_sol / ti.max(self.rho_matrix[i, j], EPS), 1.0))
                        self.solid[i, j] = s
                    # rhos follows the solid FIX book whenever the refresh runs AND `env`
                    # holds; three heat books divide by it, so a frozen value makes all three
                    # wrong by the burn-down factor. The POROSITY write above stays gated, so
                    # this arm isolates the divisor. `env` is `_evo_mask > 0`, written only by
                    # the evolution setters.
                    self.rhos[i, j] = rho_sol
            if ti.static(self.darcy_udf_on):
                if env:
                    X = ti.min(ti.max(1.0 - s / ti.max(s0, EPS), 0.0), 1.0)
                    dc_si = self.TS_darcy_udf(X, ti.max(1.0 - s, EPS))
                    self.coefDarcy[i, j] = dc_si * self.dx**2
                # outside the evolution zones: keep the current lattice coefficient (no write).

    def _has_impermeable_solid(self) -> bool:
        """True when the mask contains at least one ``solid>=1`` cell.

        Loop-invariant HOST flag, computed once. It gates the interface-flux launch:
        the kernel is a full-grid pass that does nothing where no gas/solid pair
        exists, so a solid-free leg must not pay for it. This is a property of the
        MASK, not a config switch -- porosity evolution only ever shrinks `solid`
        (gamma -> 0), so a one-time snapshot cannot go stale in the "grew a wall"
        direction.
        """
        cached = getattr(self, "_impermeable_cached", None)
        if cached is None:
            cached = bool((self.solid.to_numpy() >= 1.0).any())
            self._impermeable_cached = cached
        return cached

    def _z_face_directed(self) -> bool:
        """True when an axial face carries a DIRECTED BC (inlet/outlet/...).

        Loop-invariant host flag: the BC table is not part of the evolving state, so the answer
        is computed once and cached instead of reading two DEVICE scalars per step.
        """
        cached = getattr(self, "_z_directed_cached", None)
        if cached is None:
            cached = (int(self.bc[2]) in _Z_DIRECTED
                      or int(self.bc[3]) in _Z_DIRECTED)
            self._z_directed_cached = cached
        return cached

    def _aa_z_closes(self, face: int) -> bool:
        """Whether this directed z face gets the AA Zou-He reconstruction.

        Same set the AB closure serves: inlet/inlet_flow/outlet (outlet_pressure
        is the outlet alias), plus the convective outlet only when its
        mass-conserving closure is armed.  The rest stays a loud refusal in
        ``_step_aa`` rather than a silent periodic wrap.
        """
        bc = int(self.bc[face])
        if bc in (int(BC_FLOW.inlet), int(BC_FLOW.inlet_flow), int(BC_FLOW.outlet)):
            return True
        return (bc == int(BC_FLOW.outlet_convective)
                and bool(self._outlet_convective_mass_conserving))

    def _step_ab(self):
        """AB: fused collide+stream → macro → scalar → swap."""
        if self._has_psc:
            self.psc.pre_step()
        # IBM force computation (pre-collision — feeds Guo force term)
        self._ibm_pre_collision()
        # Lazy first-step init (standalone fallback -- ax init is not required).
        # `init_simulation()` covers the runner path up-front and is idempotent with this block
        # by design. Gated on the tLattice Python int, NOT t[None]: a field read here would
        # force a device sync every step. Checkpoints restore tLattice, so a restarted run
        # skips re-seeding and keeps the restored g/G.
        if self.tLattice == 0:
            self._seed_scalars_from_S()
            if ti.static(self.temperature or self.chemistry):
                ti.sync()
            self._seed_flow()
            ti.sync()
            if self._pres_on:
                # Same first-use rule as the expansion history below: p = P0 must
                # be taken from the IC, not from the pre-IC field the loader had.
                self._ensure_pressure_seeded()
            if self._pyro_projection and self._pyro_expansion:
                # Seed the temperature HISTORY here, not in the setter: the loader
                # calls `set_pyro_projection` long before `initialCondition` stamps
                # TF_S, so a setter-time copy stores the pre-IC field and the first
                # step's DT becomes the whole temperature (NaN by step 1000).
                self._pyro_T_prev.copy_from(self.TF_S)
        self.flow.ab_step_fluid()
        ti.sync()
        # Axial (z-face) inlet/outlet enforcement for the strict path. Gated on a DIRECTED
        # z-face BC (inlet/outlet/convective): periodic and wall z-faces keep the in-kernel
        # handling, so validated configs stay bit-identical. Do NOT add a plain-flow rejection
        # here -- that format is physically gone, so such a guard would be dead code.
        if self._z_face_directed():
            self.flow.apply_flow_BC()
            ti.sync()
        # Fused launch: `flow.ab_inject_pyro_mass` + `scalar.reset_scalar_G`
        # (bit-identical to the separate two-launch form). Gas mass source into the
        # post-streamed buffer, before the macroscopic readout.
        # VINTAGE: chemistry writes ``drho`` in step_ab_macro_scalar, which runs LATER in this
        # same step, so what is consumed here is the source the previous step set down.
        # Dispatch is the UNION of the two halves' needs, NOT the pyro half's: the zero-fill
        # half is what every scalar case needs.
        if ti.static(self.temperature or self.chemistry or self.strict_flow):
            if self._pyro_projection:
                # Read the demand BEFORE the injection zeroes `drho`:
                #   "residual" (archived): d = drho - div(rho*u)  -> re-project the field
                #   "source"             : d = the injected volume -> carry the source
                if self._pyro_projection_demand == "source":
                    self.flow.ab_pyro_projection_prepare_source()
                else:
                    self.flow.ab_pyro_projection_prepare()
            self.pyro_inject_and_reset_scalar_G()
            if self._pyro_projection:
                # Give the newborn gas a velocity: solve div(rho*grad phi) = d and
                # write du = grad(phi) back with Guo's second-order form, so
                # div(rho*u) carries this step's injected volume. Without it the
                # newborn gas is momentum-less and the weak-compressible pressure
                # carrier absorbs the whole imbalance (rho_max -> 2.6, NaN).
                self.flow.ab_pyro_projection_solve_apply(
                    int(self._pyro_projection_iters))
            ti.sync()
        if ti.static(self.temperature or self.chemistry):
            # Conservative face-flux solid conduction (AGENTS L23 / audit 5.60, 5.67): take
            # ownership of the solid temperature BEFORE the D2Q5 shadow diffuses the capacity
            # step. `seed_only` is a no-op after the first call.
            if self.temperature:
                self.solid_fv_step(seed_only=True)
                ti.sync()
            # Refresh the radial-substep counts BEFORE the fused booking reads them (host-only).
            self._prepare_scalar_substeps()
            # TWO launches on purpose: the scatter PUSHES into the NEIGHBOUR's
            # G_comp, so a concurrent clear of the destination wipes populations
            # already pushed, and Taichi has no in-loop barrier. Measured cost of
            # the fused single-pass form: an interior fluid cell kept 2/3 of
            # Sum(H) and the axis row 5/6 -- a ~1/6-per-step energy sink.
            self.scalar.reset_and_step_ab_scalar_sources()
            # Substeps 1..m-1 of the radial-FV closure (no-op when every scalar is
            # inside the explicit-CFL window, m=1).
            self.step_radial_substeps()
            ti.sync()
        self.flow.ab_macro_from_G()
        ti.sync()
        if ti.static(self.temperature or self.chemistry):
            self.scalar.step_ab_macro_scalar()
            ti.sync()
            self.scalar.apply_scalar_BC()
            ti.sync()
            if self._pres_on:
                # EXPLICIT absolute-pressure / real-density update (basic.pressureEvolution).
                # Runs AFTER the scalar macro: it reads this step's chemistry source
                # `drho` (the documented one-step vintage) and this step's temperature.
                self.ab_pressure_evolution_step()
                ti.sync()
        # Fused: flow D2Q9 swap + scalar D2Q5 swap (disjoint field sets, both
        # per-cell). The scalar boundary re-seed stays a separate launch -- it
        # reads the NEIGHBOUR column that the swap writes, so folding it in races.
        # With LBM_AX_SWAP_FOLD (default ON) and pure flow (no scalar transaction)
        # the swap kernel is a no-op: the flow rollover was folded into
        # ab_macro_from_G and there is no scalar D2Q5 copy to perform. Skip the
        # launch entirely. Scalar cases still run it for their D2Q5 copies.
        # LBM_AX_SWAP_FOLD=0 restores the original unconditional call.
        if ti.static(not AX_SWAP_FOLD or self.temperature or self.chemistry):
            self.swap_flow_and_scalar_G()
            ti.sync()
        if ti.static(self.temperature or self.chemistry):
            self.scalar.sync_scalar_g_at_boundary()
            ti.sync()
            if ti.static(getattr(self, "_solid_gas_ts_from_wall", False)):
                # 内部固相取环境温度（= r=R 壁热边界，含 ramp）。必须在
                # swap 之后（写的是 swap 后的 g，与 sync_scalar_g_at_boundary
                # 同侧），否则被 swap 覆盖。
                self.scalar.apply_solid_zone_temperature()
                ti.sync()
            if self.temperature:
                # After the scalar macro + fixed-temperature stamp (so a Dirichlet reservoir
                # stays pinned) and BEFORE the interface-flux booking, mirroring 3D. The
                # operator applies this step's booked dS itself and re-seeds the shadow.
                self.solid_fv_step()
                ti.sync()
            if self._fixed_wall_count > 0:
                # 定温壁水库盖章：时相与 2D/3D 相同（宏量恢复+BC 之后、界面面通道
                # 之前），墙格钉温并重播种 5 个 D2Q5 分布，相邻气格记解析面通量。
                # 放在 solidInteriorTemperature / solid_fv 之后 ⇒ 钉住的 S 是最后写入。
                self.scalar._stamp_fixed_wall_temperature()
                ti.sync()
            if self._has_impermeable_solid():
                # 内边界气固界面热流。晚于温度盖章 ⇒ 读到的 TS_S 是本步定型值；
                # 本 kernel 只写本格的 dS，邻居只读不写，因此没有调度相关。
                # 判据是**掩膜**（有没有 solid>=1），不是配置开关：没有不可透固相
                # 的算例连这次 launch 都没有，有的一律记这笔唯一的界面通道。
                self.scalar.apply_solid_interface_flux()
                ti.sync()
        # IBM particle dynamics (post-correction — integrates particle motion)
        if self._has_ibm:
            self.ibm._ibm_particle_integrate()
        if self._has_psc:
            self.psc.post_step()
        # The macro kernel has just produced reaction sources for the next scalar
        # collision; carry only the active-step marker (skipped steps clear the
        # source fields in step_ab_macro_scalar).
        if self.chemistry:
            self._chem_source_active[None] = self._chem_active_host
            self._advance_chem_step()
        self._advance_time()
        self.tLattice += 1

    def solid_fv_step(self, seed_only=False):
        """One conservative face-flux solid-conduction step (opt-in, AGENTS L23).

        `seed_only=True` runs at the TOP of the step, before the D2Q5 shadow: the shadow owns
        `TS_S` until the operator takes it over, and its first collision would diffuse the
        capacity step asymmetrically before the operator ever saw the initial field (the same
        one-off loss measured in 3D, audit 5.61).
        """
        if self.solid_fv is None:
            self.solid_fv = SolidFvConductionAxAdapter(
                self, self.solid_conduction_floor_factor)
        if seed_only:
            self.solid_fv.seed()
        else:
            self.solid_fv.step()

    def _step_aa(self):
        """Even-odd AA on the strict Guo2009 one-lattice layout.

        Guo2009 alternates canonical and twisted layouts across user steps; wall
        postcollision links are finalized before their consuming phase.
        """
        # Strict one-field AA alternates canonical→twisted local reversal and
        # twisted→canonical neighbor scatter across user steps; no format branch
        # (strict is the only AA layout). `_z_face_directed()` is cached host-side.
        # Directed z faces are served by the AA twin of the AB Zou-He stamp, armed
        # per face here (plain bools read by ti.static in the kernels): the gather
        # side runs before phase B's collision, the canonical side before phase A's.
        self.flow._aa_z_close_2 = self._aa_z_closes(2)
        self.flow._aa_z_close_3 = self._aa_z_closes(3)
        for _face in (2, 3):
            if (int(self.bc[_face]) in _Z_DIRECTED
                    and not self._aa_z_closes(_face)):
                raise NotImplementedError(
                    f"LBM_ax strict AA has no directed z-face closure for "
                    f"bc={BC_FLOW(int(self.bc[_face])).name!r} on face {_face}: "
                    "the Zou-He reconstruction covers inlet/inlet_flow/outlet "
                    "(outlet_pressure is the outlet alias) and outlet_convective "
                    "only when outletConvectiveMassConserving is armed. Use "
                    "STREAMING_MODEL.AB for this boundary."
                )
        if self.tLattice == 0:  # Python int — no per-step device read
            # AA drives its D2Q5 scalars through the AB pipeline, so it must seed
            # them like AB and SLBM do -- without this a standalone AA thermal run
            # starts from unseeded g/G (the "temperature collapses to the floor"
            # signature). The trailing barrier below covers both seedings.
            self._seed_scalars_from_S()
            self._seed_flow()
            self._even_step_host = False
            self.even_step[None] = 0
            ti.sync()
        if not self._even_step_host:
            self.flow.aa_fused_wall_and_collide()
            ti.sync()
            self.flow.aa_macro_from_twisted()
            self._advance_even_step()
        else:
            self.flow.aa_fused_wall_and_scatter()
            ti.sync()
            if self._z_face_directed():
                # AB-equivalent stamp on the canonical state: phase A's collision
                # and the boundary macro readout both consume it.
                self.flow.aa_z_face_stamp()
                ti.sync()
            self.flow.aa_macro_from_comp()
            self._advance_even_step()
        ti.sync()
        if ti.static(self.temperature or self.chemistry):
            # Scalar populations retain their conservative AB D2Q5 transaction;
            # AA's memory optimization applies to the D2Q9 flow lattice only.
            self._prepare_scalar_substeps()
            self.scalar.reset_and_step_ab_scalar_sources()
            self.step_radial_substeps()
            self.scalar.step_ab_macro_scalar()
            ti.sync()
            self.scalar.apply_scalar_BC()
            self.scalar.swap_scalar_G()
            self.scalar.sync_scalar_g_at_boundary()
            ti.sync()
            if self._fixed_wall_count > 0:
                # 与 AB 同一时相：swap + 边界重播种之后盖章。
                self.scalar._stamp_fixed_wall_temperature()
                ti.sync()
            if self._has_impermeable_solid():
                # AA 此前缺这步：AB 有的内边界面通道在 AA 也必须记（同一物理、
                # 同一 dS 流水线；否则 AA 工况边界换热静默缺失）。
                self.scalar.apply_solid_interface_flux()
                ti.sync()
        if self.chemistry:
            self._chem_source_active[None] = self._chem_active_host
            self._advance_chem_step()
        self._advance_time()
        self.tLattice += 1
        return

    def _step_slbm(self):
        """SLBM: reconstruct → BC (no distribution storage); D2Q5 scalars use the AB pipeline."""
        # Capability validation runs ONCE, on the first step: it reads constructor/config state
        # only, so a config that would be rejected is still rejected at step 1 -- and it removes
        # a full-field device->host copy per step (`solid.to_numpy()`, measured 0.58 ms for 110k
        # cells). A checkpoint restart (tLattice > 0) inherits the verdict of its run.
        if self.tLattice == 0:  # Python int — no per-step device read
            if self.solid is not None:
                solid_max = float(self.solid.to_numpy().max())
                if solid_max > 0.0:
                    raise NotImplementedError(
                        "SLBM interior solid geometry is unsupported because SLBM stores no distributions"
                    )
            if (self.bc[2] == BC_FLOW.periodic) != (self.bc[3] == BC_FLOW.periodic):
                raise ValueError("SLBM requires paired periodic axial faces")
            for face in (0, 1, 2, 3):
                if self.bc[face] == BC_FLOW.wall and any(
                    abs(float(v)) > 0.0 for v in self.bc_v[face]
                ):
                    raise NotImplementedError(
                        "SLBM moving wall is unsupported because SLBM stores no distributions"
                    )
        # Parameter check LAST, after the capability checks above: a solver that
        # cannot run at all must hear about THAT, not about its viscosity. It
        # lives here because the CONSTRUCTOR default visco = 1/6 = 0.16667 already
        # sits below the floor, so a default-built SLBM solver would otherwise
        # slip through without ever calling set_viscosity.
        if not getattr(self, "_slbm_tau_floor_checked", False):
            self._slbm_tau_floor_checked = True
            self._check_slbm_tau_floor()
        # Init rho to 1.0 on first step (SLBM has no f_comp buffer to recover from)
        if self.tLattice == 0:  # Python int — no per-step device read
            self._seed_scalars_from_S()
            self.set_rho_unity()
        if self._has_psc:
            self.psc.pre_step()
        if ti.static(self.collision_model == COLLISION_MODEL.MRT):
            self.slbm.step_mrt()
        elif ti.static(self.collision_model == COLLISION_MODEL.BGK):
            self.slbm.step_bgk()
        else:
            raise NotImplementedError(
                "SLBM supports BGK/MRT collision models only"
            )
        ti.sync()
        if self._has_psc:
            self.psc.post_step()
        # D2Q5 scalar transport (AB pipeline, compatible with SLBM flow)
        if ti.static(self.temperature or self.chemistry):
            self._prepare_scalar_substeps()
            self.scalar.reset_and_step_ab_scalar_sources()
            self.step_radial_substeps()
            ti.sync()
        # No trailing barrier here: the SLBM step just above already synchronized,
        # and the scalar pipeline (when active) synchronized again immediately above.
        # A third back-to-back ti.sync() adds a full device barrier per step with no
        # intervening kernel or host-side read, so it is pure overhead (R34: no
        # kernel statement changes; host launch ordering is unchanged).
        # t[None] and tLattice advanced inside slbm.step_bgk/step_mrt
        if self.chemistry:
            self._chem_source_active[None] = self._chem_active_host
            self._advance_chem_step()
        if ti.static(self.temperature or self.chemistry):
            self.scalar.step_ab_macro_scalar()
            self.scalar.apply_scalar_BC()
            self.scalar.swap_scalar_G()
            self.scalar.sync_scalar_g_at_boundary()
            ti.sync()
