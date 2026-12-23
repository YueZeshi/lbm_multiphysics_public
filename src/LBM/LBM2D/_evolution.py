"""LBM2D step orchestration — AB/AA/ET/SLBM dispatch.

Role:
    LBM2DEvolution mixin: the single step() entry point -- streaming-mode
    dispatch (AB / AA / ET / SLBM), collision-model dispatch, prologue
    boundaries, macro sync. Owns the per-step sequence.
Callers:
    __init__.py (base of LBM2DSolver); LBM.app / runner call solver.step().
"""

import warnings

import numpy as np
import taichi as ti

from ..common._thermal_base import analytic_exchange_heat
from ..util.constant import EPS, TAU_MIN, TAU_SCALAR_MIN
from ..util.flag import (
    BC_FLOW,
    BC_MODEL,
    COLLISION_MODEL,
    FLUID_STATE_EQUATION,
    STREAMING_MODEL,
    TEMPERATURE_PROFILE,
    VISCOSITY_MODEL,
)
from ..util.gpu_block_config import GPU_BLOCK_DIM, auto_block_dim
from ..util.sync_policy import STEP_SYNC_INTERVAL
from . import _collision as collision
from ._core import LBM2DBase

# Measured per-kernel launch defaults (see util/gpu_block_config.py): the 2D AA
# and ET main loops are 1.37x / 1.25x faster at 1024 threads.  Only used when
# LBM_GPU_BLOCK_DIM is unset and the kernel compiles small (pure flow); the
# thermal/chemistry variants carry the scalar closure inline and would spill.
_AA_MAIN_AUTO_BLOCK_DIM = auto_block_dim("2d_aa_main")
_ET_MAIN_AUTO_BLOCK_DIM = auto_block_dim("2d_et_main")


class LBM2DEvolution(LBM2DBase):
    """Evolution part of LBM2D."""

    # MRT setup methods (Python level, not kernel). NOTE (variable-viscosity +
    # MRT): s_mrt / s_mrt_q5 are DEVICE fields read every step, so re-calling these
    # setters takes effect immediately (no re-JIT) — but there is NO automatic
    # per-step refresh for variable-ν models (Sutherland/MIXTURE): call
    # setup_mrt_rates() manually after changing viscosity.
    def setup_mrt_rates(self, tau=None, tau_bulk=None, s_magic=1.0):
        """Configure D2Q9 MRT relaxation rates.
        Non-conserved high-order moments (m1, m2, m4, m6) relax at
        ``max(s_magic, omega)`` — never slower than the hydrodynamic shear rate.
        That floor keeps MRT at least as stable as BGK (which relaxes ALL modes at
        omega); callers may still over-relax (s_magic>omega, up to ~1.95).
        """
        # Guard: MRT active with no tau and no viscosity to auto-compute from would
        # leave s_mrt[7]=s_mrt[8]=0 → shear moments never relax → viscosity=∞.
        # This check must run AFTER the auto-compute branch below: the common
        # setup_mrt_rates(s_magic=1.0) call (no tau) is configured there.
        omega = None
        if tau is not None:
            # Derived floor, not the old min(1/tau, 1.95) magic cap: floor tau, do
            # not clamp omega — same rule as the scalar path below and _scalarField.
            omega = 1.0 / max(tau, TAU_MIN)
            self.s_mrt[7] = omega  # pxx — determines kinematic viscosity ν
            self.s_mrt[8] = omega  # pxy — shear stress
        elif self.s_mrt[7] == 0.0 and self.s_mrt[8] == 0.0:
            if self.viscosity_model == VISCOSITY_MODEL.CONSTANT:
                nu_lu = self.visco[None]  # pre-converted to LU by set_viscosity()
            else:
                nu_lu = self.visco[None] * self.dt / self.dx**2  # phys → LU
            if nu_lu <= 0.0:
                warnings.warn(
                    "D2Q9 MRT: s_mrt[7]=s_mrt[8]=0 and viscosity unset (ν≤0) — "
                    "shear relaxation not configured. Call setup_mrt_rates(tau) "
                    "or set_viscosity() first.",
                    RuntimeWarning,
                )
            else:
                tau_val = 3.0 * nu_lu + 0.5
                omega = 1.0 / max(tau_val, TAU_MIN)  # derived floor, not a 1.95 cap
                self.s_mrt[7] = omega
                self.s_mrt[8] = omega

        self.s_mrt[0] = 0.0  # m0 (ρ) — conserved moment
        self.s_mrt[3] = 0.0  # m3 (jx) — conserved moment
        self.s_mrt[5] = 0.0  # m5 (jy) — conserved moment
        # Ghost (non-hydrodynamic) moments m1(e), m2(ε), m4(qx), m6(qy): relax at
        # least as fast as the shear rate omega. The legacy s_magic=1.0 default
        # UNDER-damps these vs BGK once omega>1 — strongly forced IBM/airfoil flows
        # went NaN at exactly the omega where BGK was stable (NACA0012 IBM Re=400,
        # omega=1.786: NaN at s_magic=1.0, stable and BGK-matching at
        # s_magic>=omega under the default NEE wall BC).
        s_ghost = float(s_magic)
        if omega is not None:
            s_ghost = max(s_ghost, omega)
        self.s_mrt[1] = s_ghost  # m1 (e)
        self.s_mrt[2] = s_ghost  # m2 (ε)
        self.s_mrt[4] = s_ghost  # m4 (qx)
        self.s_mrt[6] = s_ghost  # m6 (qy)

        # D2Q5 scalar rates are set separately by setup_mrt_q5_rates(): the scalar
        # tau differs from the flow tau and must not be mixed in. As above, the
    # rates are device fields — re-call that setter after a diffusivity change.
    def setup_mrt_q5_rates(self, tau_scalar=None, s_magic=1.0):
        """Configure D2Q5 scalar field MRT relaxation rates.
        """
        if tau_scalar is None:
            raise ValueError(
                "setup_mrt_q5_rates() requires tau_scalar. "
                "Use per-field _init_mrt_rates() (auto-called) instead, "
                "or provide tau_scalar explicitly."
            )
        # Same scalar τ floor as ScalarField.tau (ω ≤ 1.95 by construction): a τ
        # below it is the exact-critical f32 NaN regime, so it is floored too.
        tau_scalar = max(tau_scalar, TAU_SCALAR_MIN)
        omega_scalar = 1.0 / tau_scalar
        self.s_mrt_q5[0] = 0.0  # m0 — conserved moment
        self.s_mrt_q5[1] = float(omega_scalar)  # m1 (x flux) — sets physical diffusion
        self.s_mrt_q5[2] = float(omega_scalar)  # m2 (y flux) — sets physical diffusion
        self.s_mrt_q5[3] = float(s_magic)  # m3 (energy-like) — critical damping
        self.s_mrt_q5[4] = float(s_magic)  # m4 (diagonal stress) — critical damping

    def update_temperature_BCs(self, t: float):
        """Update temperature boundary values from the time profile (Python level,
        called before step()).
        """
        if not self.temperature:
            return
        for face in range(4):

            p = self.TF_profile[face]
            if p == TEMPERATURE_PROFILE.FIXED:
                pass  # s_BC already fixed at initialization
            elif p == TEMPERATURE_PROFILE.LINEAR_RAMP:
                T = self.TF_bc_start[face] + self.TF_bc_rate[face] * t
                if T > self.TF_bc_end[face]:
                    T = self.TF_bc_end[face]
                self.TF.set_s_BC_value(face, T)
            elif p == TEMPERATURE_PROFILE.STEP:
                if t >= self.TF_bc_tstep[face]:
                    self.TF.set_s_BC_value(face, self.TF_bc_end[face])
            elif p == TEMPERATURE_PROFILE.CONSTANT_RATE:
                T = self.TF_bc_start[face] + self.TF_bc_rate[face] * t
                self.TF.set_s_BC_value(face, T)
            elif p == TEMPERATURE_PROFILE.PIECEWISE_LINEAR:
                n = self.TF_bc_seg_count[face]
                T_cur = self.TF_bc_seg_temps[face, n - 1]  # default: last segment temp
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
                self.TF.set_s_BC_value(face, T_cur)

            p_s = self.TS_profile[face]
            if p_s == TEMPERATURE_PROFILE.FIXED:
                pass
            elif p_s == TEMPERATURE_PROFILE.LINEAR_RAMP:
                T = self.TS_bc_start[face] + self.TS_bc_rate[face] * t
                if T > self.TS_bc_end[face]:
                    T = self.TS_bc_end[face]
                self.TS.set_s_BC_value(face, T)
            elif p_s == TEMPERATURE_PROFILE.STEP:
                if t >= self.TS_bc_tstep[face]:
                    self.TS.set_s_BC_value(face, self.TS_bc_end[face])
            elif p_s == TEMPERATURE_PROFILE.CONSTANT_RATE:
                T = self.TS_bc_start[face] + self.TS_bc_rate[face] * t
                self.TS.set_s_BC_value(face, T)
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
                self.TS.set_s_BC_value(face, T_cur)

    # --- lattice clock -------------------------------------------------------
    # Advancing the clock used to be a device read-modify-write
    # (``self.t[None] += self.dt``): a float32 read, a host add and a float32 write
    # per step, ~120 us on this machine and independent of the grid.  The clock
    # therefore lives in a Python float (`_t_host`) and the device field is only
    # written when something actually reads it: the AA/ET step kernels take
    # `t_phys = self.t[None]`, and the temperature / chemistry /
    # time-dependent-BC paths consume it through `t_phys`.
    def _advance_time(self) -> float:
        """Advance one step, bit-identically to ``self.t[None] += self.dt``
        (float32 read-modify-write), without the device round trip when no
        kernel consumes the lattice clock."""
        cur = getattr(self, "_t_host", None)
        if cur is None:
            cur = float(self.t[None])
        # The device field uses the run's default_fp (f32 on the GPU probes,
        # f64 when a case asks for double); mirror that dtype so the clock
        # accumulates exactly like the old read-modify-write did.
        np_dt = getattr(self, "_t_np", None)
        if np_dt is None:
            np_dt = np.float32 if ti.cfg.default_fp == ti.f32 else np.float64
            self._t_np = np_dt
        nxt = float(np_dt(np_dt(cur) + self.dt))
        self._t_host = nxt
        # Publish every step.  The expensive half of the old
        # ``self.t[None] += self.dt`` was the device->host read (~120 us plus a
        # forced sync); the write is asynchronous.  Keeping the field current
        # preserves the public contract that ``t[None]`` is the lattice clock
        # for kernels, tests and external scripts.
        self.t[None] = nxt
        return nxt

    def _publish_chem_active(self, active):
        """Publish ``_chem_active`` to the device only when it changes.

        Every scalar/reaction kernel reads this 0-D field.  Writing it from
        Python is a device->host read plus a write (~120 us per step on this
        GPU) even when the value is unchanged; the host mirror
        ``_chem_active_host`` keeps the compare on the host side.  Code that
        writes the field directly (tests, restore paths) must refresh the
        mirror afterwards, otherwise the next publish may be skipped.
        """
        active = 1 if active else 0
        if active != getattr(self, "_chem_active_host", -1):
            self._chem_active[None] = active
            self._chem_active_host = active

    def sync_chem_active_to_device(self):
        """Force ``_chem_active`` onto the device and refresh the mirror."""
        active = 1 if self._chem_active_host else 0
        self._chem_active[None] = active
        self._chem_active_host = active

    def sync_time_to_device(self) -> None:
        """Push the Python-side clock into ``self.t`` (checkpoint / export)."""
        self.t[None] = float(getattr(self, "_t_host", self.t[None]))

    @property
    def time_lattice(self) -> float:
        """Lattice-time clock (steps * dt) without a device read."""
        host = getattr(self, "_t_host", None)
        return float(host) if host is not None else float(self.t[None])

    def _advance_even_step(self) -> None:
        """Toggle the AA/ET step parity (``_even_step_host`` is authoritative).

        The old form, ``self.even_step[None] = not self.even_step[None]``, was a
        device read (a full sync, ~120 us on site) plus a write, every step, and
        only the AA/ET/SLBM kernels ever read the field.
        """
        self._even_step_host = not self._even_step_host
        self.even_step[None] = self._even_step_host

    def _advance_mrt_reset(self) -> None:
        """Advance the MRT periodic-reset counter; the field keeps the value the
        kernel reads (``mrt_reset_counter[None]``), the host keeps the truth."""
        self._mrt_reset_host = (
            int(getattr(self, "_mrt_reset_host", 0)) + 1
        ) % self.mrt_reset_interval
        self.mrt_reset_counter[None] = self._mrt_reset_host

    # step() must stay a pure Python wrapper: Taichi 1.7.x inserts
    # _BoundedDifferentiableMethod wrappers before self.* field access in
    # @ti.data_oriented classes, so a step() that touched self.t[None] would turn
    # the self.update_bc() kernel launch inside it into "Kernels cannot call other
    # kernels". step() therefore reads no Ti fields (only the streaming_model enum).
    def step(self):
        """Unified entry: dispatch to the streaming-mode step functions (each branches
        on collision_model internally via Python if/else; BC update factored into
        _update_step_bcs).
        NOTE: species diffusion-form / boundary-contract validation lives in
        init_python() (one-time), NOT here — the config cannot change after kernels
        compile, so re-running it per step only costs Python loops and a device
        scalar read. The one exception is the porous-drag advisory below: coefDarcy
        and solid are only final at the first step, and it is once-latched."""
        if self.poro and not self._drag_stability_checked:
            self._warn_explicit_drag_stability()
        # t_phys is read ONCE and shared by the prologue and the step body, and only
        # when something consumes it (~40 us per device scalar read on the x64
        # build): the temperature BC profiles, the chemistry delay, and the
        # time-dependent BC callbacks. A pure-flow run therefore skips the read; t
        # itself still advances inside the step body.
        if self.temperature or self.chemistry or self.UpdateBCfunc:
            t_phys = self.time_lattice
        else:
            t_phys = 0.0
        self._update_step_bcs(t_phys)
        if self.streaming_model == STREAMING_MODEL.AB:
            self._step_ab(t_phys)
        elif self.streaming_model == STREAMING_MODEL.AA:
            self._step_aa(t_phys)
        elif self.streaming_model == STREAMING_MODEL.ET:
            self._step_et(t_phys)
        elif self.streaming_model == STREAMING_MODEL.SLBM:
            self._step_slbm()
        self.maybe_refresh_evolution()
        # Opt-in launch/sync policy: default interval=1 keeps the historical
        # every-step ti.sync (L12); larger intervals let GPU steps queue.
        # No physics change — only when the host waits for queued kernels.
        if self._step_sync_ticker.due(STEP_SYNC_INTERVAL):
            ti.sync()

    def _update_step_bcs(self, t_phys):
        """Common prologue: refresh time-dependent BC values (all streaming modes).
        t_phys comes from step()'s single device→host read — nothing writes t
        between the prologue and the step body, so sharing it is bit-identical and
        saves one full-device sync. The temperature refresh is gated on
        self.temperature so a flow-only run never pays the t read."""
        if self.temperature:
            self.update_temperature_BCs(t_phys)
        self.update_bc(t_phys)

    def _ibm_pre_collision(self):
        if self._has_ibm:
            self.ibm._update_force_weight()
            self.ibm._ibm_clear_f()
            self.ibm._ibm_compute_marker_force()
            self.ibm._ibm_spread_force()

    def _ibm_post_collision(self):
        if self._has_ibm:
            self.ibm._ibm_particle_integrate()



    @ti.kernel
    def _reset_inlet_density(self):
        """Stamp rho = 1.0 on the inlet column (x=0), z=0.
        """
        for j in ti.ndrange(self.ny):
            self.rho[0, j, 0] = 1.0

    def _step_ab(self, t_phys):
        """AB: D2Q5 collision ONCE per timestep.
        Order: D2Q9 collide → D2Q5 collide(ONCE) → ab_macro_flow → BC(flow+scalar)
        → D2Q5 macro (scalar BC must land on G_comp before macro reads it) → advance.
        """
        do_temp = self.temperature and (
            t_phys >= self._TF_delay_host or t_phys >= self._TS_delay_host
        )
        do_chem = self.chemistry and t_phys >= self._chem_delay_host
        chem_reaction_step = do_chem and (
            self._chem_step_counter_host % self._chem_subcycle_host == 0
        )
        if self.collision_model == COLLISION_MODEL.BGK and self.chemistry:
            # Flow and species must consume the same pending source time layer.
            self._publish_chem_active(chem_reaction_step)
        # Runtime corruption net for mass_fraction transport: the kernels set
        # _species_transport_error flags and these checks turn them into a hard error
        # instead of silently propagating invalid composition. Per-step on purpose
        # (cheap: one scalar read, AB path only).
        if self.compiled_species_diffusion_form in ("mass_fraction", "mass_fraction_porous"):
            self._validate_species_transport_state()
            self._check_species_transport_error()
        if self._pres_on and self.tLattice == 0:
            # pressureEvolution: stamp p/rho_g from the initial condition before the
            # first evolved step (seeding in the setter would be one step stale).
            self._ensure_pressure_seeded()
        if self._has_psc:
            self.psc.pre_step()
        self._ibm_pre_collision()
        self.flow.ab_step_fluid()
        # 2) D2Q5 scalar collision+streaming (always runs with chemistry or
        # temperature). Species advection-diffusion runs every step; only the
        # reaction-source booking skips steps (booking every step would multiply the
        # reaction time by chem_subcycle_interval).
        if do_temp or do_chem:
            if do_chem:
                self._publish_chem_active(chem_reaction_step)
            self.step_ab_scalar_sources()
            self._check_species_transport_error()
            # Solid→fluid species streaming runs in a SEPARATE kernel AFTER the
            # point-wise collision+streaming: a fluid cell's bounce-back and a
            # neighbouring solid cell's stream into the same slot otherwise race
            # inside one parallel kernel (thread-scheduling dependent winner). The
            # sequential order makes the solid stream deterministically win.
            self.step_ab_solid_stream()
        self.flow.ab_macro_flow()
        # R13 mirror of the 3D gate: NEE + all-periodic + pure flow makes every
        # face/corner call in `boundary_condition_nee` compile-time skipped and
        # `_sync_macro_faces` is periodic-guarded on all four faces, so the BC
        # launch is empty.  Skip it; ES/REG/BOUZIDI and scalar BCs keep it.
        if not (
            self.boundary_condition_model == BC_MODEL.NEE
            and all(int(b) == int(BC_FLOW.periodic) for b in self.bc)
            and not (do_temp or do_chem)
        ):
            self.flow.apply_boundary_model()
        if self._has_ibm:
            self._ibm_post_collision()
        if self._has_psc:
            self.psc.post_step()
        # Inlet density reset: prevent periodic-y + compressibility NaN. Applies only
        # when face 0 is a fixed-velocity inlet AND the y-faces are periodic (hot
        # outlet fluid wraps to the inlet corner, the weakly-compressible EOS feeds
        # ρ back → NaN). Gated so it never overrides a user-set inlet density.
        if (self.bc[0] == BC_FLOW.inlet
                and (self.bc[2] == BC_FLOW.periodic or self.bc[3] == BC_FLOW.periodic)
                and self.boundary_condition_model not in (
                    BC_MODEL.NEE, BC_MODEL.REGULARIZED, BC_MODEL.BOUZIDI)):
            # NEBB/ES do not run sync_macro_from_f, so their inlet row reset stays a
            # kernel of its own. NEE/REGULARIZED/BOUZIDI fold it into the sync pass
            # (same plane, same order, one launch less per step).
            # Kernel, NOT a Python per-cell write loop: a host-issued
            # `rho[i, j, k] = v` is its own device round trip (~70 us on the x64
            # build), so the old `for j in range(self.ny)` form cost ny*70 us/step.
            # Measured on 256x64: 5.871 ms/step with the loop vs 1.175 ms/step without
            # the BC branch — the loop, not the physics, was 80 % of the step.
            self._reset_inlet_density()
        # 5) D2Q5 scalar macro recovery (G→g→S, computes dS). Runs AFTER the scalar
        # BC so G_comp reflects boundary corrections. Species recovery always runs;
        # reaction sources (update_dS) only on active chemistry steps.
        if do_temp or do_chem:
            if do_chem and self.compiled_species_diffusion_form in (
                    "mass_fraction", "mass_fraction_porous"):
                self._snapshot_mass_fraction_boundary()
                self._apply_mass_fraction_boundary()
            self.step_ab_macro_scalar()
            self._check_species_transport_error()
        # 5b) Fixed-temperature walls + the resolved solid/gas interface flux.
        # Runs after the scalar macro recovery (S is final for this step) and
        # books dS for the NEXT step's collision, matching LBM3D's order.
        self._boundary_heat_post_step()
        # 6) pressureEvolution ledger: publish p_abs / rho_g / div(u) from the fresh
        #    rho (step 3) and T (step 5). OFF by default; armed by
        #    basic.pressureEvolution.
        if self._pres_on:
            self.ab_pressure_ledger_step()

        self._advance_time()
        if self.chemistry:
            self._chem_step_counter_host += 1
            self._chem_step_counter[None] = self._chem_step_counter_host
        # MRT feq periodic reset: when the counter wraps to 0 the MRT flow kernel
        # rebuilds f from equilibrium instead of applying the MRT matrix, which breaks
        # float32 matrix-roundoff accumulation over long runs (see _flow.py
        # `do_reset`). The counter only advances here; the kernel reads it per cell.
        if self.collision_model == COLLISION_MODEL.MRT and self.mrt_reset_interval > 0:
            self._advance_mrt_reset()
        if self.flow._ab_pingpong_active():
            self._ab_parity ^= 1
        self.tLattice += 1

    def _step_aa(self, t_phys):
        """AA shared pipeline — single array, in place.
        Post-kernel NEE: applies boundary f_comp corrections after the AA kernel
        writes. Known limitation (L01): 0.3-0.7% systematic velocity deviation in
        wall-bounded flows from the 1-half-step delay. Not fixable without a
        dual-buffer AA architecture — pre-kernel NEE alone worsens it to 3.3% and
        pre+post double-correction to 3.8%.
        """
        if self._has_psc:
            self.psc.pre_step()
        self._ibm_pre_collision()
        # Chemistry subcycle gate (mirrors _step_ab): _aa_scalar_point books
        # reaction sources only on active steps and the AA flow collision retains
        # pending drho on skip steps (otherwise the reaction clock is multiplied by
        # chem_subcycle_interval).
        if self.chemistry:
            do_chem = t_phys >= self._chem_delay_host
            self._publish_chem_active(
                do_chem
                and self._chem_step_counter_host % self._chem_subcycle_host == 0
            )
        if self.collision_model == COLLISION_MODEL.MRT:
            self.aa_step_mrt()
        else:
            self.aa_step_bgk()
        if self.boundary_condition_model == BC_MODEL.NEE:
            self._apply_boundary_NEE_AA()
        elif self.boundary_condition_model == BC_MODEL.NEBB:
            self._apply_boundary_NEBB_AA()
        elif self.boundary_condition_model == BC_MODEL.ES:
            self._apply_boundary_ES()
        elif self.boundary_condition_model == BC_MODEL.REGULARIZED:
            self._apply_boundary_Regularized_AA()
        elif self.boundary_condition_model == BC_MODEL.BOUZIDI:
            self._apply_boundary_BOUZIDI_AA()
        if self._has_ibm:
            self._ibm_post_collision()
        if self._has_psc:
            self.psc.post_step()
        # Fixed-temperature walls + resolved solid/gas interface flux, mirrors
        # the AB hook: the AA kernel has already written S for this step.
        self._boundary_heat_post_step()
        self._advance_even_step()
        self._advance_time()
        if self.chemistry:
            self._chem_step_counter_host += 1
            self._chem_step_counter[None] = self._chem_step_counter_host
        if self.collision_model == COLLISION_MODEL.MRT and self.mrt_reset_interval > 0:
            self._advance_mrt_reset()
        self.tLattice += 1

    def _step_et(self, t_phys):
        """ET (Esoteric Pull, Lehmann 2022 Listing A5) shared pipeline — single
        array f_comp, slot layout twisted by step parity.
        Post-kernel boundary correction:
          - NEE model: full post-kernel BC (wall NEE, inlet ES, outlet 3-direction
            NEE, symmetric, corners) writing ET twisted slots.
          - Other models (NEBB/ES/Regularized/Bouzidi): not implemented for the ET
            slot layout → fall back to the in-kernel treatment (implicit bounce-back
            at walls, velocity override at inlets, stored-macro override + interior
            clamp at outlets) with a one-time warning.
        """
        self._ibm_pre_collision()
        # Snapshot the first interior layer before the in-place ET kernel: non-wall
        # clamp reads must see start-of-half values or they race with interior cells
        # streaming into the clamped column/row.
        self._et_snapshot_strips()
        if self.chemistry:
            do_chem = t_phys >= self._chem_delay_host
            self._publish_chem_active(
                do_chem
                and self._chem_step_counter_host % self._chem_subcycle_host == 0
            )
        if self.collision_model == COLLISION_MODEL.MRT:
            self.et_step_mrt()
        else:
            self.et_step_bgk()

        if self.boundary_condition_model == BC_MODEL.NEE:
            self._apply_boundary_NEE_ET()
        elif not getattr(self, "_et_bc_warned", False):
            self._et_bc_warned = True
            warnings.warn(
                "ET streaming: boundary_condition_model != NEE is not yet "
                "implemented for the twisted ET slot layout; using the "
                "in-kernel boundary treatment (wall bounce-back, inlet "
                "velocity override, outlet stored-macro override).",
                RuntimeWarning,
            )
        if self._has_ibm:
            self._ibm_post_collision()
        self._advance_even_step()
        self._advance_time()
        if self.chemistry:
            self._chem_step_counter_host += 1
            self._chem_step_counter[None] = self._chem_step_counter_host
        if self.collision_model == COLLISION_MODEL.MRT and self.mrt_reset_interval > 0:
            self._advance_mrt_reset()
        self.tLattice += 1

    def _step_slbm(self):
        if self._has_psc:
            self.psc.pre_step()
        self._ibm_pre_collision()
        if self.collision_model == COLLISION_MODEL.MRT:
            self.slbm.step_mrt()
        else:
            self.slbm.step_bgk()
        if self._has_ibm:
            self._ibm_post_collision()
        if self._has_psc:
            self.psc.post_step()

    @ti.func
    def _aa_scalar_temperature_d2q5(
        self,
        idx,
        g_comp_list: ti.template(),
        S_field: ti.template(),
        dS_field: ti.template(),
        scalar_obj: ti.template(),
        even_step,
        v_local,
        w5: ti.template(),
        e5: ti.template(),
        solid_field: ti.template(),
    ):
        """D2Q5 AA scalar transport for one temperature field (TF or TS).
        Read g_comp[neighbor] (EVEN) / g_comp[LR reversed] (ODD) → BGK collision →
        write g_comp. Parameterized by the g_comp/S/dS fields and the scalar object
        (for tau()), so the structurally identical TF/TS blocks share one body."""
        g_local = ti.Vector([0.0] * 5)
        g_collided = ti.Vector([0.0] * 5)
        nx, ny = self.nx, self.ny
        for q in ti.static(range(5)):
            e = e5[q]
            if even_step:
                # Periodic-aware read: wrap at periodic boundaries, clamp to interior otherwise
                nb = idx - e
                if nb[0] < 0:
                    if ti.static(self.bc[0] == BC_FLOW.periodic):
                        nb[0] = nx - 1
                    else:
                        nb[0] = 1
                elif nb[0] >= nx:
                    if ti.static(self.bc[1] == BC_FLOW.periodic):
                        nb[0] = 0
                    else:
                        nb[0] = nx - 2
                if nb[1] < 0:
                    if ti.static(self.bc[2] == BC_FLOW.periodic):
                        nb[1] = ny - 1
                    else:
                        nb[1] = 1
                elif nb[1] >= ny:
                    if ti.static(self.bc[3] == BC_FLOW.periodic):
                        nb[1] = 0
                    else:
                        nb[1] = ny - 2
                g_local[q] = ti.static(g_comp_list[q])[nb[0], nb[1]]
            else:
                g_local[q] = ti.static(g_comp_list[self.LR[q]])[idx[0], idx[1]]
        S_local = 0.0
        for q in ti.static(range(5)):
            S_local += g_local[q]
        # Trange is a LINEAR MAP ( 2D/3D parity with ax ):
        # no [0,1] clamp on the recovered state — see step_ab_macro_scalar.
        S_field[idx] = S_local
        dS_local = dS_field[idx]
        # Direction order is STANDARD on both parities: the odd-step read
        # g_comp[LR[q]][idx] exactly undoes the even-step write
        # g_comp[LR[q]][idx+e_q], so g_local[q] is the direction-q streamed
        # population (the un-permuted odd-step BGK path relies on it too). No parity
        # remap for MRT: the old remap scrambled q1↔q2 / q3↔q4 on odd steps
        # (alternating moment error, AA+MRT scalar overshoot).
        g_for_collision = g_local
        u_coll = v_local
        if ti.static(solid_field):
            u_coll = ti.Vector([0.0, 0.0, 0.0])
        tau_local = scalar_obj.tau(idx)
        if ti.static(self.collision_model == COLLISION_MODEL.MRT
                    or self._scalar_mrt5):
            g_collided = collision.mrt_collide_D2Q5(
                g_for_collision,
                S_local,
                u_coll,
                tau_local,
                dS_local,
                w5,
                e5,
                self.M5,
                self.invM5,
                scalar_obj.s_mrt_q5,
                ti.static(scalar_obj._mrt_local_flux_rate),
            )
        else:
            g_collided = collision.bgk_collide_D2Q5(
                g_local, S_local, u_coll, tau_local, dS_local, w5, e5
            )
        for q in ti.static(range(5)):
            e = e5[q]
            if even_step:
                ip = idx + e
                ip_write = ip
                if ip_write[0] < 0:
                    if ti.static(self.bc[0] == BC_FLOW.periodic):
                        ip_write[0] = nx - 1
                    else:
                        ip_write = idx
                elif ip_write[0] >= nx:
                    if ti.static(self.bc[1] == BC_FLOW.periodic):
                        ip_write[0] = 0
                    else:
                        ip_write = idx
                if ip_write[1] < 0:
                    if ti.static(self.bc[2] == BC_FLOW.periodic):
                        ip_write[1] = ny - 1
                    else:
                        ip_write = idx
                elif ip_write[1] >= ny:
                    if ti.static(self.bc[3] == BC_FLOW.periodic):
                        ip_write[1] = 0
                    else:
                        ip_write = idx
                # Solid-interface handling (mirrors AB _split_temperature_point):
                # TF bounces back at solid neighbours (fluid heat cannot leak into the
                # solid), TS bounces back at fluid-only neighbours (solid == 0).
                if ti.static(not solid_field):
                    if self.solid[ip_write] >= 1:
                        ip_write = idx
                else:
                    if self.solid[ip_write] == 0:
                        ip_write = idx
                ti.static(g_comp_list[self.LR[q]])[ip_write[0], ip_write[1]] = g_collided[q]
            else:
                ti.static(g_comp_list[q])[idx[0], idx[1]] = g_collided[q]

    @ti.func
    def _aa_scalar_species_d2q5(
        self,
        idx,
        specie: ti.template(),
        even_step,
        v_local,
        rho_local,
        w5: ti.template(),
        e5: ti.template(),
    ):
        """D2Q5 AA scalar transport for one gas-phase species.
        Read g_comp[neighbor] (EVEN) / g_comp[LR reversed] (ODD) → BGK collision +
        clipping → write g_comp; returns φ = Σg for the inert-species balance. Uses
        self.flow._pbc for periodic wrapping (same as D2Q9 AA flow)."""
        g_local = ti.Vector([0.0] * 5)
        g_collided = ti.Vector([0.0] * 5)
        nx, ny = self.nx, self.ny
        for q in ti.static(range(5)):
            e = e5[q]
            if even_step:
                # Periodic-aware read: wrap at periodic boundaries, clamp to interior otherwise
                nb = idx - e
                if nb[0] < 0:
                    if ti.static(self.bc[0] == BC_FLOW.periodic):
                        nb[0] = nx - 1
                    else:
                        nb[0] = 1
                elif nb[0] >= nx:
                    if ti.static(self.bc[1] == BC_FLOW.periodic):
                        nb[0] = 0
                    else:
                        nb[0] = nx - 2
                if nb[1] < 0:
                    if ti.static(self.bc[2] == BC_FLOW.periodic):
                        nb[1] = ny - 1
                    else:
                        nb[1] = 1
                elif nb[1] >= ny:
                    if ti.static(self.bc[3] == BC_FLOW.periodic):
                        nb[1] = 0
                    else:
                        nb[1] = ny - 2
                g_local[q] = ti.static(specie.g_comp[q])[nb[0], nb[1]]
            else:
                g_local[q] = ti.static(specie.g_comp[self.LR[q]])[idx[0], idx[1]]
        phi_local = 0.0
        for q in ti.static(range(5)):
            phi_local += g_local[q]
        r = ti.max(rho_local, EPS)
        specie.S[idx] = phi_local / r
        dS_local = specie.dS[idx]
        # Direction order is STANDARD on both parities (the odd read
        # g_comp[LR[q]][idx] undoes the even write g_comp[LR[q]][idx+e_q]). The former
        # odd-step parity remap scrambled q1↔q2 / q3↔q4 for MRT.
        g_for_collision = g_local
        tau_local = specie.tau(idx)
        if ti.static(self.collision_model == COLLISION_MODEL.MRT
                    or self._scalar_mrt5):
            g_collided = collision.mrt_collide_D2Q5(
                g_for_collision,
                phi_local,
                v_local,
                tau_local,
                dS_local,
                w5,
                e5,
                self.M5,
                self.invM5,
                specie.s_mrt_q5,
                ti.static(specie._mrt_local_flux_rate),
            )
        else:
            g_collided = collision.bgk_collide_D2Q5(
                g_local, phi_local, v_local, tau_local, dS_local, w5, e5
            )
        # Mass-conserving clip: negative moving populations are pushed into the rest
        # slot (same as AB in _split_chemistry_point). The clip touches ONLY moving
        # slots q≥1 — clipping q=0 too would flatten the rest population's own
        # negative value in place, injecting |g₀| (measured +27.3 % on an AA species
        # blob). Rest-slot negatives are kept as-is (transport does not clamp).
        # Clip and write-back are separate loops: the write-back must still cover all
        # 5 slots, else slot 0 freezes at its initial value.
        for q in ti.static(range(1, 5)):
            if g_collided[q] < 0.0:
                g_collided[0] += g_collided[q]
                g_collided[q] = 0.0
        for q in ti.static(range(5)):
            e = e5[q]
            if even_step:
                ip = idx + e
                ip_write = ip
                if ip_write[0] < 0:
                    if ti.static(self.bc[0] == BC_FLOW.periodic):
                        ip_write[0] = nx - 1
                    else:
                        ip_write = idx
                elif ip_write[0] >= nx:
                    if ti.static(self.bc[1] == BC_FLOW.periodic):
                        ip_write[0] = 0
                    else:
                        ip_write = idx
                if ip_write[1] < 0:
                    if ti.static(self.bc[2] == BC_FLOW.periodic):
                        ip_write[1] = ny - 1
                    else:
                        ip_write = idx
                elif ip_write[1] >= ny:
                    if ti.static(self.bc[3] == BC_FLOW.periodic):
                        ip_write[1] = 0
                    else:
                        ip_write = idx
                ti.static(specie.g_comp[self.LR[q]])[ip_write[0], ip_write[1]] = g_collided[q]
            else:
                ti.static(specie.g_comp[q])[idx[0], idx[1]] = g_collided[q]
        return phi_local

    @ti.func
    def _aa_species_update(self, idx, even_step, v_local, rho_local, t_local, chem_delay,
                           solid_local, rhos_local):
        """AA D2Q5 species transport + normalization; returns the updated rhos_local.
        rhos_local is re-derived as the FIX-species mass sum once reactions are
        active (it feeds the exchange/radiation denominators and the poro solid
        update). Passed in and returned so the caller keeps the pre-chemistry value
        when the chemistry gate is not entered."""
        if ti.static(self.chemistry):
            if t_local >= chem_delay:
                rhos_local = 0.0
                for specie in ti.static(list(self.species)):
                    if ti.static(specie.fix):
                        rhos_local += specie.S[idx]
                u_corr = ti.Vector([0.0, 0.0, 0.0])
                if ti.static(getattr(self, "_correction_needed", True)):
                    u_corr = self._species_correction_velocity(idx)
                for specie in ti.static(list(self.species)):
                    if ti.static(self.transports_species(specie)):
                        if solid_local < 1:
                            self._aa_scalar_species_d2q5(
                                idx, specie, even_step, v_local + u_corr, rho_local,
                                self.w5, self.e5
                            )
                        else:
                            dS_local = specie.dS[idx]
                            specie.S[idx] = ti.max(specie.S[idx] + dS_local, 0.0)
                for specie in ti.static(list(self.species)):
                    if ti.static(specie.fix):
                        dS_local = specie.dS[idx]
                        specie.S[idx] = ti.max(specie.S[idx] + dS_local, 0.0)
                self.rhos[idx] = rhos_local
        return rhos_local

    @ti.func
    def _aa_temperature_sources(self, idx, t_local, tf_delay, ts_delay, solid_local, rhos_local, rho_local):
        """AA temperature source terms: fluid↔solid exchange + radiation.
        Does NOT zero or re-book TF.dS/TS.dS reaction heat — _aa_scalar_point zeroes
        dS after the scalar collisions consumed it and reactions.update_dS books
        fresh heat afterwards (ordering mirrored from AB / LBM3D). Zeroing here
        erased the reaction heat the same step it was produced."""
        if ti.static(self.temperature):
            if t_local >= tf_delay and t_local >= ts_delay:
                # rhos_local > tol = the solid mass really exists (same gate as AB
                # step_ab_macro_scalar and LBM3D). Testing solid_local > 0 alone let
                # geometry-smoothing denormal residue through, and the volume source
                # divides by cp·rhos → dividing by the tol floor is a fake blow-up.
                if solid_local > 0 and rhos_local > self.tol:
                    if solid_local < 1:
                        TS_phys = self.TS.physical_value(self.TS.S[idx])
                        TF_phys = self.TF.physical_value(self.TF.S[idx])
                        h_sav = self.TS.exchangeCoef[idx] * self.TS.exchangeSurface[idx]
                        dT = TF_phys - TS_phys
                        # Energy-conserving analytic exchange: the temperature gap
                        # decays as exp(−a) and q is booked on both sides (identical
                        # to the old explicit first order for a≪1). TF heat is
                        # normalized on the lattice rho (see _split_macro_temperature).
                        dH = analytic_exchange_heat(
                            dT,
                            h_sav,
                            self.dt,
                            self.TF.capacity_m(idx)
                            * ti.max(rho_local, self.tol),
                            self.TS.capacity_m(idx) * ti.max(rhos_local, self.tol),
                        )
                        self.TS.dS[idx] += (
                            dH
                            / self.TS.capacity_m(idx)
                            / ti.max(rhos_local, self.tol)
                            / self.TS.v_scale
                        )
                        self.TF.dS[idx] += (
                            -dH
                            / self.TF.capacity_m(idx)
                            / ti.max(rho_local, self.tol)
                            / self.TF.v_scale
                        )
                    if ti.static(self.radiation):
                        self.TS.dS[idx] += (
                            self.TS.radiation(idx)
                            * self.dt
                            / self.TS.capacity_m(idx)
                            / ti.max(rhos_local, self.tol)
                            / self.TS.v_scale
                        )

    @ti.func
    def _aa_scalar_point(self, idx, v_local, rho_local, solid_local,
                         even_step, t_local, tf_delay, ts_delay, chem_delay, chem_active):
        """D2Q5 AA scalar transport for one grid cell (TF + TS + species + sources).
        Order: TF(g_comp) → TS(g_comp) → species(g_comp) → sources; unused scalar
        modules are dropped at compile time via ti.static. Shared by the AA and SLBM
        paths. v_local / rho_local / solid_local are hoisted by the caller (saves 3
        global reads per cell per step), and even_step / t_local / delays /
        chem_active are hoisted once per kernel (uniform across cells)."""
        rhos_local = 0.0
        if ti.static(self.poro or self.chemistry or self.temperature):
            rhos_local = self.rhos[idx]
        if ti.static(self.temperature):
            if t_local >= tf_delay:
                if solid_local < 1:
                    self._aa_scalar_temperature_d2q5(
                        idx, self.TF.g_comp, self.TF.S, self.TF.dS, self.TF,
                        even_step, v_local, self.w5, self.e5, False,
                    )
            if t_local >= ts_delay:
                if solid_local > 0:
                    self._aa_scalar_temperature_d2q5(
                        idx, self.TS.g_comp, self.TS.S, self.TS.dS, self.TS,
                        even_step, v_local, self.w5, self.e5, True,
                    )
            # Zero temperature dS right after both scalar collisions consumed it;
            # reactions.update_dS below then books fresh reaction heat on top
            # (mirrors AB, where the zeroing in step_ab_macro_scalar comes first).
            self.TS.dS[idx] = 0.0
            self.TF.dS[idx] = 0.0
        # Species update (AA). Reaction sources are computed BEFORE species
        # application: the FIX/non-FIX update below must apply the CURRENT step's
        # dS[N] (matches AB, where update_dS precedes the FIX S += dS). Running
        # update_dS after instead applies dS[N-1] — a one-step-lagged explicit Euler
        # that decayed Wood 7% slower than analytical exp(-kt) (chemical-2d-aa
        # rel_err 0.07 vs AB 6.6e-7).
        if ti.static(self.chemistry):
            if t_local >= chem_delay and chem_active == 1:
                self.reactions.update_dS(idx)
        rhos_local = self._aa_species_update(
            idx, even_step, v_local, rho_local, t_local, chem_delay, solid_local, rhos_local
        )

        self._aa_temperature_sources(idx, t_local, tf_delay, ts_delay, solid_local, rhos_local, rho_local)
        if ti.static(self.poro):
            if self.rho1[idx] > 0:
                self.solid[idx] = ti.max(0.0, ti.min(1.0, rhos_local / self.rho1[idx]))

    @ti.kernel
    def aa_step_bgk(self):
        even_step = self.even_step[None]
        t_phys = self.t[None]
        tf_delay = 0.0
        ts_delay = 0.0
        chem_delay = 0.0
        chem_active = 0
        if ti.static(self.temperature):
            tf_delay = self.TF_delay[None]
            ts_delay = self.TS_delay[None]
        if ti.static(self.chemistry):
            chem_delay = self.chemistry_field_delay[None]
            chem_active = self._chem_active[None]
        aa_inline_nee = 0
        if ti.static(self.streaming_model == STREAMING_MODEL.AA):
            aa_inline_nee = self._aa_inline_nee[None]
        if ti.static(GPU_BLOCK_DIM > 0):
            ti.loop_config(block_dim=GPU_BLOCK_DIM)
        elif ti.static(
            _AA_MAIN_AUTO_BLOCK_DIM > 0 and not (self.temperature or self.chemistry)
        ):
            ti.loop_config(block_dim=_AA_MAIN_AUTO_BLOCK_DIM)
        for idx in ti.grouped(self._sparse_iter):
            if idx[0] >= self.nx or idx[1] >= self.ny or idx[2] >= self.nz:
                continue
            solid_local = self.solid[idx]
            if solid_local < 1.0:
                self.flow._flow_point_bgk(idx, even_step, chem_active, aa_inline_nee)
            v_local = self.v[idx]
            rho_local = self.rho[idx]
            self._aa_scalar_point(idx, v_local, rho_local, solid_local,
                                  even_step, t_phys, tf_delay, ts_delay, chem_delay, chem_active)

    @ti.kernel
    def aa_step_mrt(self):
        even_step = self.even_step[None]
        t_phys = self.t[None]
        tf_delay = 0.0
        ts_delay = 0.0
        chem_delay = 0.0
        chem_active = 0
        do_reset = False
        if ti.static(self.temperature):
            tf_delay = self.TF_delay[None]
            ts_delay = self.TS_delay[None]
        if ti.static(self.chemistry):
            chem_delay = self.chemistry_field_delay[None]
            chem_active = self._chem_active[None]
        if ti.static(self.mrt_reset_interval > 0):
            do_reset = self.mrt_reset_counter[None] == 0
        aa_inline_nee = 0
        if ti.static(self.streaming_model == STREAMING_MODEL.AA):
            aa_inline_nee = self._aa_inline_nee[None]
        if ti.static(GPU_BLOCK_DIM > 0):
            ti.loop_config(block_dim=GPU_BLOCK_DIM)
        elif ti.static(
            _AA_MAIN_AUTO_BLOCK_DIM > 0 and not (self.temperature or self.chemistry)
        ):
            ti.loop_config(block_dim=_AA_MAIN_AUTO_BLOCK_DIM)
        for idx in ti.grouped(self._sparse_iter):
            if idx[0] >= self.nx or idx[1] >= self.ny or idx[2] >= self.nz:
                continue
            solid_local = self.solid[idx]
            if solid_local < 1.0:
                self.flow._flow_point_mrt(idx, even_step, chem_active, do_reset, aa_inline_nee)
            v_local = self.v[idx]
            rho_local = self.rho[idx]
            self._aa_scalar_point(idx, v_local, rho_local, solid_local,
                                  even_step, t_phys, tf_delay, ts_delay, chem_delay, chem_active)

    @ti.kernel
    def _et_snapshot_strips(self):
        """Copy the first interior layer (x=1, x=nx-2, y=1, y=ny-2) into the ET
        strip snapshots BEFORE the in-place ET kernel runs.
        The kernel's non-wall clamp reads hit slots that interior cells overwrite
        during the same kernel — a cross-cell race in the single-buffer layout. The
        snapshot gives those reads start-of-half values (equivalent to a two-phase
        kernel) and makes the kernel race-free under any thread count.
        """
        for y in range(self.ny):
            for k in ti.static(range(9)):
                self._et_strip_x0[k, y] = ti.static(self.f_comp[k])[1, y]
                self._et_strip_x1[k, y] = ti.static(self.f_comp[k])[self.nx - 2, y]
        for x in range(self.nx):
            for k in ti.static(range(9)):
                self._et_strip_y0[k, x] = ti.static(self.f_comp[k])[x, 1]
                self._et_strip_y1[k, x] = ti.static(self.f_comp[k])[x, self.ny - 2]

    @ti.kernel
    def et_step_bgk(self):
        even_step = self.even_step[None]
        t_phys = self.t[None]
        tf_delay = 0.0
        ts_delay = 0.0
        chem_delay = 0.0
        chem_active = 0
        if ti.static(self.temperature):
            tf_delay = self.TF_delay[None]
            ts_delay = self.TS_delay[None]
        if ti.static(self.chemistry):
            chem_delay = self.chemistry_field_delay[None]
            chem_active = self._chem_active[None]
        if ti.static(GPU_BLOCK_DIM > 0):
            ti.loop_config(block_dim=GPU_BLOCK_DIM)
        elif ti.static(
            _ET_MAIN_AUTO_BLOCK_DIM > 0 and not (self.temperature or self.chemistry)
        ):
            ti.loop_config(block_dim=_ET_MAIN_AUTO_BLOCK_DIM)
        for idx in ti.grouped(self._sparse_iter):
            if idx[0] >= self.nx or idx[1] >= self.ny or idx[2] >= self.nz:
                continue
            solid_local = self.solid[idx]
            if solid_local < 1.0:
                self.flow._flow_point_bgk(idx, even_step, chem_active, 0)
            v_local = self.v[idx]
            rho_local = self.rho[idx]
            self._aa_scalar_point(idx, v_local, rho_local, solid_local,
                                  even_step, t_phys, tf_delay, ts_delay, chem_delay, chem_active)

    @ti.kernel
    def et_step_mrt(self):
        even_step = self.even_step[None]
        t_phys = self.t[None]
        tf_delay = 0.0
        ts_delay = 0.0
        chem_delay = 0.0
        chem_active = 0
        do_reset = False
        if ti.static(self.temperature):
            tf_delay = self.TF_delay[None]
            ts_delay = self.TS_delay[None]
        if ti.static(self.chemistry):
            chem_delay = self.chemistry_field_delay[None]
            chem_active = self._chem_active[None]
        if ti.static(self.mrt_reset_interval > 0):
            do_reset = self.mrt_reset_counter[None] == 0
        if ti.static(GPU_BLOCK_DIM > 0):
            ti.loop_config(block_dim=GPU_BLOCK_DIM)
        elif ti.static(
            _ET_MAIN_AUTO_BLOCK_DIM > 0 and not (self.temperature or self.chemistry)
        ):
            ti.loop_config(block_dim=_ET_MAIN_AUTO_BLOCK_DIM)
        for idx in ti.grouped(self._sparse_iter):
            if idx[0] >= self.nx or idx[1] >= self.ny or idx[2] >= self.nz:
                continue
            solid_local = self.solid[idx]
            if solid_local < 1.0:
                self.flow._flow_point_mrt(idx, even_step, chem_active, do_reset, 0)
            v_local = self.v[idx]
            rho_local = self.rho[idx]
            self._aa_scalar_point(idx, v_local, rho_local, solid_local,
                                  even_step, t_phys, tf_delay, ts_delay, chem_delay, chem_active)

    @ti.kernel
    def _enforce_wall_f(self):
        """Enforce wall BC via NEE reconstruction for out-of-bounds directions.
        """
        if ti.static(self.bc[0] == BC_FLOW.wall):
            for j in ti.ndrange(self.ny):
                self._enforce_wall_cell_nee(0, j, 0, self.v_BC[0], 1, j)
        if ti.static(self.bc[1] == BC_FLOW.wall):
            for j in ti.ndrange(self.ny):
                self._enforce_wall_cell_nee(self.nx - 1, j, 0, self.v_BC[1], self.nx - 2, j)
        if ti.static(self.bc[2] == BC_FLOW.wall):
            for i in range(1, self.nx - 1):
                self._enforce_wall_cell_nee(i, 0, 0, self.v_BC[2], i, 1)
        if ti.static(self.bc[3] == BC_FLOW.wall):
            for i in range(1, self.nx - 1):
                self._enforce_wall_cell_nee(i, self.ny - 1, 0, self.v_BC[3], i, self.ny - 2)

    @ti.func
    def _enforce_wall_cell_nee(self, i, j, k, ub, ni, nj):
        """Set f_comp at boundary cell (i,j,k) via the NEE formula.
        """
        rho_b = self.rho[i, j, k]
        un = self.v[ni, nj, k]
        rho_n = self.rho[ni, nj, k]
        for q in ti.static(range(9)):
            nb_x = i - self.e9[q][0]
            nb_y = j - self.e9[q][1]
            if nb_x >= 0 and nb_x < self.nx and nb_y >= 0 and nb_y < self.ny:

                if self.even_step[None]:
                    ti.static(self.f_comp[q])[i, j] = ti.static(self.f_comp[q])[nb_x, nb_y]
                else:
                    ti.static(self.f_comp[q])[i, j] = ti.static(self.f_comp[self.LR[q]])[i, j]
            else:

                eu_b = self.e9[q].dot(ub)
                uv_b = ub.dot(ub)
                eu_n = self.e9[q].dot(un)
                uv_n = un.dot(un)

                f_opp_interior = ti.static(self.f_comp[self.LR[q]])[ni, nj]
                if ti.static(self.eos == FLUID_STATE_EQUATION.INCOMPRESSIBLE):
                    feq_b = self.w9[q] * rho_b + self.w9[q] * (
                        3.0 * eu_b + 4.5 * eu_b * eu_b - 1.5 * uv_b
                    )
                    feq_n = self.w9[q] * rho_n + self.w9[q] * (
                        3.0 * eu_n + 4.5 * eu_n * eu_n - 1.5 * uv_n
                    )
                    ti.static(self.f_comp[q])[i, j] = feq_b + (f_opp_interior - feq_n)
                else:
                    feq_b = rho_b * self.w9[q] * (1.0 + 3.0 * eu_b + 4.5 * eu_b * eu_b - 1.5 * uv_b)
                    feq_n = rho_n * self.w9[q] * (1.0 + 3.0 * eu_n + 4.5 * eu_n * eu_n - 1.5 * uv_n)
                    ti.static(self.f_comp[q])[i, j] = feq_b + (f_opp_interior - feq_n)

    @ti.kernel
    def _apply_boundary_NEBB(self):

        self.boundary_condition_nebb()

    @ti.kernel
    def _apply_boundary_NEE(self, f_prev: ti.template(), f_cur: ti.template()):

        self.boundary_condition_nee(f_prev, f_cur)

    @ti.kernel
    def _apply_boundary_ES(self):

        self.boundary_condition_es()

    @ti.kernel
    def _apply_boundary_BOUZIDI(self):

        self.boundary_condition_bouzidi()

    @ti.kernel
    def _apply_boundary_Regularized(self):

        self.boundary_condition_regularized()

    @ti.kernel
    def _apply_boundary_Regularized_AA(self):

        self.boundary_condition_regularized_aa()

    @ti.kernel
    def _apply_boundary_NEE_AA(self):

        self.boundary_condition_nee_aa()

    @ti.kernel
    def _apply_boundary_NEE_ET(self):
        self.boundary_condition_nee_et()

    @ti.kernel
    def _apply_boundary_NEBB_AA(self):

        self.boundary_condition_nebb_aa()

    @ti.kernel
    def _apply_boundary_BOUZIDI_AA(self):

        self.boundary_condition_bouzidi_aa()



    @ti.func
    def get_TF(self, i):
        TF = 273.15
        if ti.static(self.temperature):
            TF = self.TF.physical_value(self.TF.S[i])
        return TF

    @ti.func
    def get_TS(self, i):
        TS = 273.15
        if ti.static(self.temperature):
            TS = self.TS.physical_value(self.TS.S[i])
        return TS
