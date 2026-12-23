"""LBM3D step orchestration — AB/AA dispatch.

Role:
    LBM3DEvolution mixin: the step() entry point -- AB / AA dispatch, collision-model dispatch
    (BGK / MRT), prologue BC updates, source bookkeeping, and the D3Q19 flow collide + stream kernels.
Callers:
    __init__.py (base of LBM3DSolver); LBM.app / runner call solver.step().
"""

import warnings

import numpy as np
import taichi as ti

from ..common._eq import equilibrium_cs3_eos, equilibrium_cs4
from ..common._thermal_base import (
    analytic_exchange_heat,
    analytic_wall_heat,
    quartic_exchange,
    series_interface_factor,
)
from ..util.ab_pingpong import FORCE_COPY, PINGPONG_ENABLED
from ..util.constant import EPS, INV_POROSITY_MAX, OMEGA_BGK_MAX, SIGMA, VELOCITY_LIMIT
from ..util.flag import (
    BC_FLOW,
    BC_MODEL,
    COLLISION_MODEL,
    FLUID_STATE_EQUATION,
    PORO_MODEL,
    RADIATION_MODEL,
    STREAMING_MODEL,
    TEMPERATURE_PROFILE,
    VISCOSITY_MODEL,
)
from ..util.gpu_block_config import GPU_BLOCK_DIM, auto_block_dim
from ..util.sync_policy import STEP_SYNC_INTERVAL
from . import _collision as collision
from ._core import LBM3DBase
from ._solid_fv import SolidFvConduction3D

# Measured per-kernel launch default (see util/gpu_block_config.py): on
# 128x64x64 D3Q19 AB both top-level loops are faster at 1024 threads (74.9 ->
# 90.2 MLUPS whole step).  Only used when LBM_GPU_BLOCK_DIM is unset and the
# kernel compiles small (pure flow); thermal/chemistry variants would spill.
_AB_FLOW_AUTO_BLOCK_DIM = auto_block_dim("3d_ab_flow")

# limit_velocity 定义在 _collision.py：_core→_slbm→_evolution 的导入顺序要求它不在本文件，否则循环导入。


# NOTE: intentionally NOT @ti.data_oriented -- only LBM3DSolver + LBM3DBase carry the
# binding hook (each data-oriented MRO class adds a __getattribute__ hop); see __init__.py.
class LBM3DEvolution(LBM3DBase):
    """LBM3D evolution orchestrator (mixin inheriting LBM3DBase).

    Step entry per streaming mode: AB ``ab_step_fluid()`` (f_comp↔F_comp alternating, D3Q19 flow +
    D3Q7 scalar on independent pipelines), AA ``_step_aa()`` (single-array in place), SLBM (see _slbm.py).
    """

    def _copy_mrt_matrices(self):
        """Copy module-level MRT matrices to instance ti.field (from_numpy requires ti.init already called)."""
        self.M19.from_numpy(np.array(collision._REF_M19_DATA, dtype=np.float64))
        self.invM19.from_numpy(np.array(collision._REF_invM19_DATA, dtype=np.float64))

    def setup_mrt_rates(self, tau=None, tau_bulk=None, s_magic=1.0):
        """Configure D3Q19 MRT relaxation rates (Python-level, matching LBM2D).

        Conserved s=0, the 7 shear moments s=omega, the 8 ghost moments s=s_magic. s_magic=1.0 is critical
        damping (safe under non-periodic BC); 1.5~1.95 over-relaxes and is pure-periodic only. tau_bulk unused.
        """
        if tau is not None:
            omega = 1.0 / tau
        elif tau is None and self.s_mrt_D3Q19[2] == 0.0:
            # Auto-compute tau from stored viscosity; NONE stores physical (m²/s), CONSTANT stores LU.
            if self.viscosity_model == VISCOSITY_MODEL.CONSTANT:
                nu_lu = self.visco[None]
            else:
                nu_lu = self.visco[None] * self.dt / self.dx**2
            tau_val = 3.0 * nu_lu + 0.5
            omega = 1.0 / tau_val
        else:
            omega = None
        if omega is not None:
            # Conserved m0,m1,m3,m9 (s=0); shear m2,m4,m6,m8,m10,m12,m14 (s=ω); other 8 = s_magic.
            s_np = np.full(19, s_magic, dtype=np.float64)
            s_np[0] = 0.0
            s_np[1] = 0.0
            s_np[3] = 0.0
            s_np[9] = 0.0
            s_np[2] = omega
            s_np[4] = omega
            s_np[6] = omega
            s_np[8] = omega
            s_np[10] = omega
            s_np[12] = omega
            s_np[14] = omega
            # Ghost moments (m5,m7,m11,m13,m15,m16,m17,m18) keep s_magic
            self.s_mrt_D3Q19.from_numpy(s_np)

    def update_temperature_BCs(self, t: float):
        """Update boundary temperatures based on time-temperature profiles (6 faces)."""
        if not self.temperature:
            return
        for face in range(6):
            p = self.TF_profile[face]
            if p == TEMPERATURE_PROFILE.FIXED:
                pass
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
            # Solid temperature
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
    # Same contract as LBM2D: the clock lives in a Python float and the device
    # field `t` is only written when a kernel or BC path reads it (AA/SLBM
    # scalar recovery, temperature profiles, chemistry delay, time-dependent BC
    # callbacks).  Replaces a per-step device read-modify-write (~120 us).
    def _advance_time(self) -> float:
        """Advance one step, bit-identically to ``self.t[None] += self.dt``."""
        cur = getattr(self, "_t_host", None)
        if cur is None:
            cur = float(self.t[None])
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

    def sync_time_to_device(self) -> None:
        """Push the Python-side clock into ``self.t`` (checkpoint / export)."""
        self.t[None] = float(getattr(self, "_t_host", self.t[None]))

    @property
    def time_lattice(self) -> float:
        """Lattice-time clock (steps * dt) without a device read."""
        host = getattr(self, "_t_host", None)
        return float(host) if host is not None else float(self.t[None])

    def _advance_even_step(self) -> None:
        """Toggle the AA step parity (``_even_step_host`` is authoritative).

        The old form, ``self.even_step[None] = 1 - self.even_step[None]``, was a
        device read (a full sync, ~120 us on site) plus a write, every step, and
        only the AA kernels read the field.
        """
        self._even_step_host = not self._even_step_host
        self.even_step[None] = self._even_step_host

    def _ab_pingpong_active(self):
        """True when this AB step alternates the two population buffers.

        Opt-in via ``LBM_AB_PINGPONG=1`` (shared with 2D).  Restricted to the plain
        fully-periodic flow path: periodic faces launch no boundary kernel that
        writes populations, and temperature/chemistry/IBM keep per-step state in
        ``f_comp`` by name.  Copy mode is the default and is unchanged.
        """
        if not PINGPONG_ENABLED or FORCE_COPY:
            return False
        if self.temperature or self.chemistry or getattr(self, "_has_ibm", False):
            return False
        if all(int(b) == int(BC_FLOW.periodic) for b in self.bc):
            return True
        # NEE is parameterized to edit the canonical buffer (boundary_condition_nee
        # takes f_buf).  Other boundary models still name f_comp/F_comp directly.
        return self.boundary_condition_model == BC_MODEL.NEE

    def _ab_buffers(self):
        """(collision input, streaming target) for the next AB step.

        Copy mode is always (f_comp, F_comp); ping-pong alternates them so the
        streamed buffer becomes the next step's input and the copy disappears.
        """
        if self._ab_pp_active and self._ab_parity:
            return self._buf_F, self._buf_f
        return self._buf_f, self._buf_F

    @ti.kernel
    def _ab_normalize_kernel(self, src: ti.template()):
        """Copy ``src`` into ``f_comp`` so exports/checkpoints see the canonical state."""
        for i in ti.grouped(self._sparse_iter):
            if i[0] >= self.nx or i[1] >= self.ny or i[2] >= self.nz:
                continue
            for s in ti.static(range(19)):
                ti.static(self.f_comp[s])[i[0], i[1], i[2]] = ti.static(src[s])[
                    i[0], i[1], i[2]
                ]

    def ab_normalize(self):
        """Make ``f_comp`` canonical again (ping-pong mode only; no-op otherwise).

        Ping-pong leaves the latest streamed state in the buffer the next
        collision reads, so an export between steps must copy it back before
        anything reads ``f_comp`` by name (checkpoint mirror sync).
        """
        if not self._ab_pp_active:
            return
        f_in, _f_out = self._ab_buffers()
        self._ab_normalize_kernel(f_in)
        self._ab_parity = 0

    def step(self):
        """Advance one lattice step (BC update + streaming-mode dispatch + time advance)."""
        # Porous-drag stability advisory (host numpy, once per run): only here do coefDarcy and solid both hold final values.
        if self.poro and not self._drag_stability_checked:
            self._warn_explicit_drag_stability()
        # 非热算例避免 t[None] 的 device→host 读取（参数求值本身即同步）；热算例的时温剖面需要每步 t。
        if self.temperature:
            self.update_temperature_BCs(self.time_lattice)
        # update_bc_kernel 体全静态分支：无 inlet_flow 配置时为空发射（~85µs/步，ax bench 口径）。
        if BC_FLOW.inlet_flow in self.bc:
            self.update_bc(self.t)
        if self.streaming_model == STREAMING_MODEL.AA:
            if ti.static(self.temperature or self.chemistry):
                if self.tLattice == 0:  # Python int — no per-step device read (t[None] syncs)
                    self.init_scalar_g_comp()
            self._step_aa()
            if ti.static(self.temperature or self.chemistry):
                self.aa_macro_recovery()
            # Gas/solid heat channel on `solid>=1` faces (audit B1): same pipeline position as the
            # volumetric exchange -- booked into dS right after the macro recovery zeroed it, so the
            # next step's scalar collision consumes it. Host census keeps solid-free cases untouched.
            if self.temperature and self._ensure_solid_face_exchange():
                self._apply_solid_interface_flux()
            self._advance_time()
        elif self.streaming_model == STREAMING_MODEL.SLBM:
            if ti.static(self.temperature or self.chemistry):
                if self.tLattice == 0:  # Python int — no per-step device read (t[None] syncs)
                    self.init_scalar_g_comp()
            if self._has_psc:
                self.psc.pre_step()
            self.slbm.step()
            if self._has_psc:
                self.psc.post_step()
            if ti.static(self.temperature or self.chemistry):
                self.slbm_macro_recovery()
        else:
            # IBM force (pre-collision — feeds the Guo force term), mirroring LBM2D's AB sequencing.
            # Take ownership of the solid temperature BEFORE the shadow diffuses it (solid_fv_step).
            if self.temperature:
                self.solid_fv_step(seed_only=True)
            if self._has_psc:
                self.psc.pre_step()
            self._ibm_pre_collision()
            # 语义顺序（= 拆分前的融合顺序）：流体 collide+stream → 固体 collide+stream → 标量宏量（G→g）
            # → BC 尾核（NEE 面盖章在宏量拷贝之后才能存活）。mass_fraction 相位（form 门控）：① 步首校验网
            # 在 ab_step_fluid 消费并清零 drho 之前；② 固定值物种面重建在流宏量恢复之后、_ab_macro_scalar_dense
            # 之前（它把 G_comp 抄成 g_comp）；3D 用「NEE 前」的 rho/v（2D 是 NEE 后），见
            # tests/scalar/test_mass_fraction_3d.py。pyroVolumeProjection 需求在 drho 被消费前备好。
            if ti.static(self._pyro_proj_armed):
                if self.tLattice == 0:  # Python int — checkpoint 恢复 tLattice>0 后跳过重播种
                    if ti.static(self._pyro_expansion):
                        self._pyro_projection_seed_T_prev()
                self._pyro_projection_prepare_demand()
            if self.compiled_species_diffusion_form in (
                    "mass_fraction", "mass_fraction_porous"):
                self._prepare_species_transport_step()
                self._check_species_transport_error()
            self._ab_pp_active = self._ab_pingpong_active()
            self._ab_in, self._ab_out = self._ab_buffers()
            # Canonical buffer after the macro pass: the streamed one in ping-pong
            # mode, f_comp (the copy target) in copy mode.  The BC tail edits it.
            self._ab_bc = self._ab_out if self._ab_pp_active else self._ab_in
            self.ab_step_fluid(self._ab_in, self._ab_out, not self._ab_pp_active)
            # 纯流算例跳过标量空 kernel 启动（镜像 AA 门控）；bc_tail 是流动 NEE 盖章，必须无条件。
            if self.temperature or self.chemistry:
                self.step_ab_solid_stream()
                if self._species_fixed_face_present():
                    self._snapshot_mass_fraction_boundary()
                    self._apply_mass_fraction_boundary()
                self.step_ab_macro_scalar()
            # The NEE BC tail is a compile-time no-op when all six faces are
            # periodic and there is no scalar BC work: `_nee_3d_face_*` guards
            # every flow call on `bc[face] != periodic`, `_nee_ab_corner_3d`
            # returns when its three faces are periodic, and `sync_macro_from_f`
            # guards all six planes the same way.  Skip the empty host launch
            # in that subset (same class as the `update_bc` gate at step() top).
            # Keep the kernel and its `_kernel` tail intact (R12); ES/REG and
            # temperature/chemistry keep the launch because their face helpers
            # have no periodic guard.  R13: 2D `_step_ab` gates the identical
            # empty launch; ax uses the strict Guo BC pipeline (R40), not this
            # tail, so no third arm exists.
            if not (
                self.boundary_condition_model == BC_MODEL.NEE
                and all(int(b) == int(BC_FLOW.periodic) for b in self.bc)
                and not (self.temperature or self.chemistry)
            ):
                self.step_ab_bc_tail(self._ab_bc)
            # Fixed-temperature wall cells (README 8.78): re-stamp AFTER the BC tail, i.e. as the last
            # scalar write of the step. The scalar face BC extrapolates TS across the domain faces
            # (zeroGradient) and would otherwise overwrite the pin on every flagged cell that sits on
            # a face -- measured 2,400 of 9,600 cells back at the 305 K initial value (README 8.79).
            # Python-side guard: with no flagged cell the kernel is never launched, so a case without
            # the key stays bit-identical (README 8.78 acceptance 3).
            if self._fixed_wall_count > 0:
                self._stamp_fixed_wall_temperature()
            # Conservative face-flux solid conduction (AGENTS L23 / audit 5.60): opt-in, after the
            # fixed-wall stamp so a Dirichlet reservoir stays pinned, and it applies this step's booked
            # dS itself -- the D3Q7 shadow is re-seeded from the result, so the leak cannot accumulate.
            if self.temperature:
                self.solid_fv_step()
            # Gas/solid heat channel on `solid>=1` faces (audit B1): ax parity for a wall that is NOT
            # a fixed-temperature reservoir. Excludes `is_fixed_wall` on both sides, so it never
            # double counts the stamp above; booked into dS after the macro recovery zeroed it.
            if self.temperature and self._ensure_solid_face_exchange():
                self._apply_solid_interface_flux()
            # Absolute pressure / real gas density ledger (basic.pressureEvolution): a
            # standalone publish kernel AFTER the macro scalar recovery, so it sees this
            # step's rho and TF. Inert unless the loader armed it (default OFF).
            if self._pres_on:
                self._ensure_pressure_seeded()
                self.ab_pressure_evolution_step()
            # IBM particle dynamics (post-correction — no-op for stationary 3D bodies)
            self._ibm_post_collision()
            if self._ab_pp_active:
                self._ab_parity ^= 1
            if self._has_psc:
                self.psc.post_step()
            self._advance_time()
        if self.chemistry:
            # 化学隔步调度计数器：门控在各 update_dS 调用点 (counter % interval == 0)，此处每步恰 +1。
            self._chem_step_counter_host += 1
            self._chem_step_counter[None] = self._chem_step_counter_host
        self.tLattice += 1
        # conversion-driven property refresh (porosityEvolution/darcyUdf/emissivityUdf): host-numpy path, kernels untouched.
        self.maybe_refresh_evolution()
        # PHASE 2: host-side barrier at end of step phase for batching. Its cadence is
        # opt-in (LBM_STEP_SYNC_INTERVAL, default 1 preserves the historical per-step sync).
        # No kernel statement or launch order changes; only how often the host waits (R34).
        if self._step_sync_ticker.due(STEP_SYNC_INTERVAL):
            ti.sync()

    def solid_fv_step(self, seed_only=False):
        """One conservative face-flux solid-conduction step (opt-in, AGENTS L23).

        `seed_only=True` runs at the TOP of the step, before the D3Q7 shadow: the shadow owns
        `TS.S` until the operator takes it over, and its first collision would diffuse the
        capacity step asymmetrically before the operator ever saw the initial field -- measured
        5.5e-3 of the enthalpy lost in step 1 alone (the operator itself holds 3e-7).
        """
        if self.solid_fv is None:
            self.solid_fv = SolidFvConduction3D(self, self.solid_conduction_floor_factor)
        if seed_only:
            self.solid_fv.seed()
        else:
            self.solid_fv.step()

    @ti.func
    def _aa_read_nb(self, idx, e):
        """Boundary-aware AA even-step read neighbor: wrap at periodic faces, clamp to the interior
        neighbor otherwise. Unconditional _pbc wrapping would create wall-to-wall contamination → NaN."""
        nb = idx - e
        if nb[0] < 0:
            if ti.static(self.bc[0] == BC_FLOW.periodic):
                nb[0] = self.nx - 1
            else:
                nb[0] = 1
        elif nb[0] >= self.nx:
            if ti.static(self.bc[1] == BC_FLOW.periodic):
                nb[0] = 0
            else:
                nb[0] = self.nx - 2
        if nb[1] < 0:
            if ti.static(self.bc[2] == BC_FLOW.periodic):
                nb[1] = self.ny - 1
            else:
                nb[1] = 1
        elif nb[1] >= self.ny:
            if ti.static(self.bc[3] == BC_FLOW.periodic):
                nb[1] = 0
            else:
                nb[1] = self.ny - 2
        if nb[2] < 0:
            if ti.static(self.bc[4] == BC_FLOW.periodic):
                nb[2] = self.nz - 1
            else:
                nb[2] = 1
        elif nb[2] >= self.nz:
            if ti.static(self.bc[5] == BC_FLOW.periodic):
                nb[2] = 0
            else:
                nb[2] = self.nz - 2
        return nb

    @ti.func
    def _aa_write_ip(self, idx, e):
        """Boundary-aware AA even-step write target: wrap at periodic faces, DROP out-of-domain writes otherwise."""
        ip = idx + e
        write_ok = 1
        if ip[0] < 0:
            if ti.static(self.bc[0] == BC_FLOW.periodic):
                ip[0] = self.nx - 1
            else:
                write_ok = 0
        elif ip[0] >= self.nx:
            if ti.static(self.bc[1] == BC_FLOW.periodic):
                ip[0] = 0
            else:
                write_ok = 0
        if ip[1] < 0:
            if ti.static(self.bc[2] == BC_FLOW.periodic):
                ip[1] = self.ny - 1
            else:
                write_ok = 0
        elif ip[1] >= self.ny:
            if ti.static(self.bc[3] == BC_FLOW.periodic):
                ip[1] = 0
            else:
                write_ok = 0
        if ip[2] < 0:
            if ti.static(self.bc[4] == BC_FLOW.periodic):
                ip[2] = self.nz - 1
            else:
                write_ok = 0
        elif ip[2] >= self.nz:
            if ti.static(self.bc[5] == BC_FLOW.periodic):
                ip[2] = 0
            else:
                write_ok = 0
        return ip, write_ok

    @ti.func
    def _aa_wall_velocity_override(self, idx):
        """Wall BC velocity override — sets collision target to v_BC."""
        if ti.static(self.bc[0] == BC_FLOW.wall) and idx[0] == 0:
            self.v[idx] = self.v_BC[0]
        elif ti.static(self.bc[1] == BC_FLOW.wall) and idx[0] == self.nx - 1:
            self.v[idx] = self.v_BC[1]
        if ti.static(self.bc[2] == BC_FLOW.wall) and idx[1] == 0:
            self.v[idx] = self.v_BC[2]
        elif ti.static(self.bc[3] == BC_FLOW.wall) and idx[1] == self.ny - 1:
            self.v[idx] = self.v_BC[3]
        if ti.static(self.bc[4] == BC_FLOW.wall) and idx[2] == 0:
            self.v[idx] = self.v_BC[4]
        elif ti.static(self.bc[5] == BC_FLOW.wall) and idx[2] == self.nz - 1:
            self.v[idx] = self.v_BC[5]

    @ti.func
    def _aa_inlet_velocity_override(self, idx):
        """Inlet BC velocity override — the AA macro-recovered velocity at the inlet does not reflect v_BC
        (even-step reads clamp to interior), so without this the collision targets v≈0 → drift → divergence."""
        if ti.static(self.bc[0] == BC_FLOW.inlet or self.bc[0] == BC_FLOW.inlet_flow) and idx[0] == 0:
            self.v[idx] = self.v_BC[0]
        elif ti.static(self.bc[1] == BC_FLOW.inlet or self.bc[1] == BC_FLOW.inlet_flow) and idx[0] == self.nx - 1:
            self.v[idx] = self.v_BC[1]
        if ti.static(self.bc[2] == BC_FLOW.inlet or self.bc[2] == BC_FLOW.inlet_flow) and idx[1] == 0:
            self.v[idx] = self.v_BC[2]
        elif ti.static(self.bc[3] == BC_FLOW.inlet or self.bc[3] == BC_FLOW.inlet_flow) and idx[1] == self.ny - 1:
            self.v[idx] = self.v_BC[3]
        if ti.static(self.bc[4] == BC_FLOW.inlet or self.bc[4] == BC_FLOW.inlet_flow) and idx[2] == 0:
            self.v[idx] = self.v_BC[4]
        elif ti.static(self.bc[5] == BC_FLOW.inlet or self.bc[5] == BC_FLOW.inlet_flow) and idx[2] == self.nz - 1:
            self.v[idx] = self.v_BC[5]


    @ti.kernel
    def aa_step_flow(self):
        """AA flow D3Q19 collision+streaming (single phase).

        Split out of the fused ``_step_aa``: its LLVM codegen hung on Taichi 1.7.4 once chemistry was
        inlined. The flow and scalar kernels touch disjoint arrays, so even-odd semantics are unchanged."""
        even_step = self.even_step[None]
        if ti.static(GPU_BLOCK_DIM > 0):
            ti.loop_config(block_dim=GPU_BLOCK_DIM)
        for idx in ti.grouped(self.solid):
            solid_local = self.solid[idx]
            if self.wall_mask[idx] < 1.0 and solid_local < 1.0:
                f_local = ti.Vector([0.0] * 19)
                if even_step:
                    for q in ti.static(range(19)):
                        e = self.e19[q]
                        nb = self._aa_read_nb(idx, e)
                        f_local[q] = ti.static(self.f_comp[q])[nb[0], nb[1], nb[2]]
                else:
                    for q in ti.static(range(19)):
                        f_local[q] = ti.static(self.f_comp[self.LR[q]])[
                            idx[0], idx[1], idx[2]
                        ]
                rho = 0.0
                v = ti.Vector([0.0, 0.0, 0.0])
                for q in ti.static(range(19)):
                    fi = f_local[q]
                    rho += fi
                    v += self.e19[q] * fi
                v_collide = v  # collision uses the UNCORRECTED recovered velocity
                # AA/ET 恢复态同样**无**多孔修正（与 AB `_ab_macro_flow_sparse` 同一条
                # 理由，R13）：阻力只在碰撞通道的 Guo 力里施加一次，此处再除
                # (1+rate/2) 或非线性解析因子就是双计数。2026-11-26 前
                # SPHERICAL / DARCYFORCHHEIMER 在这里有第二份阻力。
                if ti.static(self.eos != FLUID_STATE_EQUATION.INCOMPRESSIBLE):
                    self.v[idx] = v / (rho + EPS)
                else:
                    self.v[idx] = v
                # 速度限幅 (BGK 稳定边界): 射流越过 cs 后 ω>1 过松弛指数放大 → NaN（厚颗粒 3D 崩溃根因）
                self.v[idx] = collision.limit_velocity(self.v[idx], VELOCITY_LIMIT)
                self._aa_wall_velocity_override(idx)
                self._aa_inlet_velocity_override(idx)
                self.rho[idx] = ti.max(rho, self.tol)
                rho = ti.max(rho, self.tol)
                tau = self.tau(idx)
                F_body = self.force(idx)
                # AA mode: force and collision both run twice per step, keeping the force/viscosity balance of AB.
                drho = self.drho[idx]
                self.drho[idx] = 0.0
                f_collided = ti.Vector([0.0] * 19)
                aa_eps = 1.0 - solid_local
                aa_scale = 1.0 / (aa_eps + EPS)
                aa_scale = ti.min(aa_scale, INV_POROSITY_MAX)
                if ti.static(self.collision_model == COLLISION_MODEL.MRT):
                    f_collided = collision.mrt_collide_D3Q19(
                        f_local,
                        rho,
                        v_collide,
                        tau,
                        self.s_mrt_D3Q19,
                        self.M19,
                        self.invM19,
                        F_body,
                        drho,
                        self.e19,
                        self.w19,
                        aa_scale,
                        self.eos,
                    )
                else:
                    f_collided = collision.bgk_collide_D3Q19(
                        f_local, rho, v_collide, tau, F_body, drho, self.e19, self.w19,
                        aa_scale, self.eos,
                    )
                if even_step:
                    for q in ti.static(range(19)):
                        e = self.e19[q]
                        ip, write_ok = self._aa_write_ip(idx, e)
                        if write_ok:
                            ti.static(self.f_comp[self.LR[q]])[ip[0], ip[1], ip[2]] = f_collided[q]
                else:
                    for q in ti.static(range(19)):
                        ti.static(self.f_comp[q])[idx[0], idx[1], idx[2]] = f_collided[q]
                self.rho[idx] += drho

    @ti.kernel
    def aa_step_scalar(self):
        """AA scalar D3Q7 collision+streaming + sources (TF/TS/species/chemistry); split from the
        fused ``_step_aa`` (see aa_step_flow). Reads the flow kernel's just-updated v/rho."""
        even_step = self.even_step[None]
        t_local = self.t[None]
        tf_delay = 0.0
        ts_delay = 0.0
        chem_delay = 0.0
        if ti.static(self.temperature):
            tf_delay = self._TF_delay_host
            ts_delay = self._TS_delay_host
        if ti.static(self.chemistry):
            chem_delay = self._chem_delay_host
        if ti.static(GPU_BLOCK_DIM > 0):
            ti.loop_config(block_dim=GPU_BLOCK_DIM)
        for idx in ti.grouped(self.solid):
            solid_local = self.solid[idx]
            u_local_vec = self.v[idx]
            # AB/SLBM 的分区是 ``wall_mask<1 ∧ solid<1``：wall 角色格含 PLIC 部分格，送纯固体支路。
            # AA 标量内核此前缺门；此处镜像 AB：wall 格强制纯固体语义（TS 传导 + 固相源，零流速）。
            if self.wall_mask[idx] >= 1.0 and solid_local < 1.0:
                solid_local = 1.0
                u_local_vec = ti.Vector([0.0, 0.0, 0.0])
            rho_local = self.rho[idx]
            self._aa_tf_point(idx, even_step, u_local_vec, t_local, tf_delay, solid_local)
            self._aa_ts_point(idx, even_step, u_local_vec, t_local, ts_delay, solid_local)
            self._aa_chemistry_point(
                idx, even_step, u_local_vec, rho_local, t_local, chem_delay, solid_local
            )
            # AA 的全部订源都在同一 step 稍后的宏量遍里，此处不得再订（会重复 update_dS）。

    @ti.kernel
    def boundary_condition_aa(self):
        """AA boundary dispatch (the BC helpers are @ti.func — they need a kernel host after the split)."""
        if ti.static(self.boundary_condition_model == BC_MODEL.NEE):
            self.boundary_condition_nee_aa()
        elif ti.static(self.boundary_condition_model == BC_MODEL.NEBB):
            self.boundary_condition_nebb_aa()
        elif ti.static(self.boundary_condition_model == BC_MODEL.ES):
            self.boundary_condition_es()
        elif ti.static(self.boundary_condition_model == BC_MODEL.REGULARIZED):
            self.boundary_condition_nee_aa()
        elif ti.static(self.boundary_condition_model == BC_MODEL.BOUZIDI):
            self.boundary_condition_nee_aa()

    def _step_aa(self):
        """AA single-buffer step orchestrator (Python): flow → scalar(+sources) → boundary → even/odd toggle.
        The three kernels came out of one fused kernel whose LLVM codegen hung on Taichi 1.7.4."""
        self.aa_step_flow()
        if self.temperature or self.chemistry:
            # 标量 collide+stream 的逐格工作全在温度/化学 static 门内，纯流算例跳过空 kernel 启动。
            self.aa_step_scalar()
        if self.boundary_condition_model in (BC_MODEL.REGULARIZED, BC_MODEL.BOUZIDI):
            warnings.warn(
                "3D AA+"
                + ("REGULARIZED" if self.boundary_condition_model == BC_MODEL.REGULARIZED
                   else "BOUZIDI")
                + ": not yet AA-compatible; falling back to NEE_AA.",
                RuntimeWarning,
            )
        self.boundary_condition_aa()
        self._advance_even_step()

    @ti.kernel
    def aa_macro_g_copy(self):
        """AA: copy g_comp → G_comp for TF/TS/non-FIX species (all cells)."""
        for i in ti.grouped(self.rho):
            if i[0] >= self.nx or i[1] >= self.ny or i[2] >= self.nz:
                continue
            if ti.static(self.temperature):
                for s in ti.static(range(7)):
                    ti.static(self.TF.G_comp[s])[i[0], i[1], i[2]] = ti.static(self.TF.g_comp[s])[
                        i[0], i[1], i[2]
                    ]
                    ti.static(self.TS.G_comp[s])[i[0], i[1], i[2]] = ti.static(self.TS.g_comp[s])[
                        i[0], i[1], i[2]
                    ]
            if ti.static(self.chemistry):
                for sp in ti.static(list(self.species)):
                    if ti.static(not sp.fix):
                        for s in ti.static(range(7)):
                            ti.static(sp.G_comp[s])[i[0], i[1], i[2]] = ti.static(sp.g_comp[s])[
                                i[0], i[1], i[2]
                            ]

    @ti.kernel
    def aa_macro_fluid(self):
        """AA: fluid/porous cell macro recovery (solid < 1).
        分区谓词与 AB/SLBM/AA 标量内核一致：wall 角色格（含 PLIC 部分格）走纯固体宏量。"""
        for i in ti.grouped(self.rho):
            if i[2] >= self.nz:
                continue
            if self.wall_mask[i] < 1 and self.solid[i] < 1:
                self._aa_macro_point(i)

    @ti.kernel
    def aa_macro_solid(self):
        """AA: pure-solid cell macro (TS recovery + 辐射/化学体积源重订, H6).
        独立 kernel：与流体宏量格互斥无竞态，且避免单 kernel 过大触发 Win64 LLVM 段布局编译崩溃。"""
        for i in ti.grouped(self.rho):
            if i[2] >= self.nz:
                continue
            # wall 角色格（含 PLIC 部分格）与纯固体格同属本遍：谓词与 aa_macro_fluid 恰互补。
            if self.wall_mask[i] < 1 and self.solid[i] < 1:
                continue
            if ti.static(self.temperature):
                # AA must recover TS on pure-solid cells too: TS is dense and keeps conducting inside solid.
                self.TS.dS[i] = 0.0
                ts_local = 0.0
                for s in ti.static(range(7)):
                    ts_local += ti.static(self.TS.G_comp[s])[i[0], i[1], i[2]]
                # Trange 是仿射映射，不是地板/天花板：状态场存零阶矩本身，越带按 T = v_ref + S·v_scale 外推。
                self.TS.S[i] = ts_local
                # 纯固体格体积源清零后必须重订（否则辐射永不被消费）；判据 rhos > tol，本遍也走壁面角格。
                if ti.static(self.radiation) and self.rhos[i] > self.tol:
                    self.TS.dS[i] += (
                        self.TS.radiation(i)
                        * self.dt
                        / self.TS.volumetric_heat_capacity(i)
                        / self.TS.v_scale
                    )
            if ti.static(self.chemistry):
                # 与 AB/AA fluid 同相位：纯固体格也用上一宏量步的 dS（本步碰撞相不覆盖纯固体格，
                # 但相序必须一致，否则气→固的分支在纯固体格上会先于气相记账）。
                for sp in ti.static(list(self.species)):
                    if ti.static(sp.fix):
                        dS_fix = sp.dS[i]
                        if dS_fix < 0.0 and -dS_fix > sp.S[i]:
                            dS_fix = -sp.S[i]
                        sp.S[i] = ti.max(sp.S[i] + dS_fix, 0.0)
                self.reactions.update_dS(i)

    def aa_macro_recovery(self):
        """AA 标量宏量编排入口（LBM3D.step 调用点不变）。
        原三合一 kernel 在 H6 增补后超出 Win64 LLVM 段布局上限，按格子互斥拆为三段。"""
        self.aa_macro_g_copy()
        self.aa_macro_fluid()
        self.aa_macro_solid()

    @ti.func
    def _aa_macro_point(self, i):
        """Scalar macro recovery + chemistry for a single fluid cell i."""
        if self.solid[i] < 1:
            if ti.static(self.temperature):
                self.TS.dS[i] = 0.0
                self.TF.dS[i] = 0.0
                Tf = 0.0
                Ts = 0.0
                for s in ti.static(range(7)):
                    TF_G = ti.static(self.TF.G_comp[s])[i[0], i[1], i[2]]
                    TS_G = ti.static(self.TS.G_comp[s])[i[0], i[1], i[2]]
                    ti.static(self.TF.g_comp[s])[i[0], i[1], i[2]] = TF_G
                    ti.static(self.TS.g_comp[s])[i[0], i[1], i[2]] = TS_G
                    Tf += TF_G
                    Ts += TS_G
                # Trange 是仿射映射（镜像 LBM2D _step_sources:757 / ax:1780）：存零阶矩本身，越带双向线性外推。
                self.TF.S[i] = Tf
                self.TS.S[i] = Ts
                # delay 门收敛到订源层（本遍即 AA 唯一的订源处）；dS 已在函数头清零 → 未到延迟即零源。
                _t_local = self.t[None]
                if _t_local >= self.TF_delay[None] and _t_local >= self.TS_delay[None]:
                    # 气固体积换热仅存在于多孔混合格 (0<solid<1)：对 solid==1 订换热会让 TS 与冻结 TF 交换热量。
                    # rhos>tol = 固相真存在判据：几何平滑留 1e-29 残值，而体积换热要除以 cp·rhos。
                    if self.solid[i] > 0 and self.solid[i] < 1 and self.rhos[i] > self.tol:
                        # 保能解析交换（温差 exp(−a) 衰减，q 两侧同值入账）；a≪1 时与旧显式一阶同值。
                        _c_f = self.TF.volumetric_heat_capacity(i)
                        _c_s = self.TS.volumetric_heat_capacity(i)
                        q_ex = analytic_exchange_heat(
                            self.TF.physical_value(Tf) - self.TS.physical_value(Ts),
                            self.TS.exchangeCoef[i] * self.TS.exchangeSurface[i],
                            self.dt,
                            _c_f,
                            _c_s,
                        )
                        self.TS.dS[i] += (
                            q_ex
                            / self.TS.volumetric_heat_capacity(i)
                            / self.TS.v_scale
                        )
                        self.TF.dS[i] += (
                            -q_ex
                            / self.TF.volumetric_heat_capacity(i)
                            / self.TF.v_scale
                        )
                    if ti.static(self.radiation) and self.rhos[i] > self.tol:
                        self.TS.dS[i] += (
                            self.TS.radiation(i)
                            * self.dt
                            / self.TS.volumetric_heat_capacity(i)
                            / self.TS.v_scale
                        )
                    # 流体相表面辐射（AA 消费点，语义/口径见 _ab_macro_scalar_dense 同款注释）。
                    if ti.static(
                        self.radiation
                        and self._fluid_radiation_active
                        and self.TS.radiation_model
                        == RADIATION_MODEL.SURFACE_UNIFORM
                    ):
                        if self.rho[i] > self.tol:
                            q_rad = (
                                self.TS.emissivity[i]
                                * SIGMA
                                * self.TS.fluid_radiation_surface[i]
                                / self.dx
                                * quartic_exchange(
                                    self.TF.physical_value(self.TF.S[i]),
                                    self.TS.Tambient[None],
                                )
                            )
                            self.TF.dS[i] += (
                                q_rad
                                * self.dt
                                / self.TF.capacity_m(i)
                                / ti.max(self.rho[i], self.tol)
                                / self.TF.v_scale
                            )
            if ti.static(self.chemistry):
                Yall = 0.0
                for sp in ti.static(list(self.species)):
                    if ti.static(not sp.fix):
                        sp.S[i] = 0.0
                        for s in ti.static(range(7)):
                            G_is = ti.static(sp.G_comp[s])[i[0], i[1], i[2]]
                            ti.static(sp.g_comp[s])[i[0], i[1], i[2]] = G_is
                            sp.S[i] += G_is
                        if sp.S[i] < -self.tol:
                            sp.S[i] = -self.tol
                        Yall += sp.S[i]
                for sp in ti.static(list(self.species)):
                    if ti.static(not sp.fix):
                        if Yall > 1e-20:
                            sp.raw_S[i] = sp.S[i]
                            sp.S[i] /= Yall
                        else:
                            sp.raw_S[i] = 0.0
                            sp.S[i] = 0.0
                # FIX 消耗与 update_dS 的先后必须与 AB/SLBM 同相位语义：AA 的物种碰撞相在同一
                # step 的 aa_step_scalar 里消费上一宏量步的 dS，因此这里也要用「旧的」dS。
                for sp in ti.static(list(self.species)):
                    if ti.static(sp.fix):
                        dS_local = sp.dS[i]
                        if dS_local < 0.0 and -dS_local > sp.S[i]:
                            dS_local = -sp.S[i]
                        sp.S[i] = ti.max(sp.S[i] + dS_local, 0.0)
                self.reactions.update_dS(i)

    @ti.kernel
    def init_scalar_g_comp(self):
        """Initialize scalar g_comp/G_comp from current S for SLBM/AA first step."""
        for i in ti.grouped(self.rho):
            if i[0] >= self.nx or i[1] >= self.ny or i[2] >= self.nz:
                continue
            if ti.static(self.temperature):
                S_tf = self.TF.S[i]
                S_ts = self.TS.S[i]
                for q in ti.static(range(7)):
                    geq_tf = equilibrium_cs4(q, S_tf, ti.Vector([0.0, 0.0, 0.0]), self.w7, self.e7)
                    geq_ts = equilibrium_cs4(q, S_ts, ti.Vector([0.0, 0.0, 0.0]), self.w7, self.e7)
                    ti.static(self.TF.g_comp[q])[i[0], i[1], i[2]] = geq_tf
                    ti.static(self.TS.g_comp[q])[i[0], i[1], i[2]] = geq_ts
                    ti.static(self.TF.G_comp[q])[i[0], i[1], i[2]] = geq_tf
                    ti.static(self.TS.G_comp[q])[i[0], i[1], i[2]] = geq_ts
            if ti.static(self.chemistry):
                for sp in ti.static(list(self.species)):
                    if ti.static(not sp.fix and not sp.isInert):
                        S_sp = sp.S[i]
                        for q in ti.static(range(7)):
                            geq = equilibrium_cs4(
                                q, S_sp, ti.Vector([0.0, 0.0, 0.0]), self.w7, self.e7
                            )
                            ti.static(sp.g_comp[q])[i[0], i[1], i[2]] = geq
                            ti.static(sp.G_comp[q])[i[0], i[1], i[2]] = geq
                        # raw_S = Σg_comp = S；首步碰撞需要（与 init_kernel 一致）
                        sp.raw_S[i] = ti.max(S_sp, 0.0)

    @ti.func
    def _slbm_scalar_collide_stream(self, field: ti.template(), i, u_local,
                                    vel_zero: ti.template(), use_dS: ti.template()):
        """SLBM D3Q7 collision + streaming for one scalar field (TF/TS/species).

        vel_zero → stationary field (TS); use_dS → collision includes dS (species pass dS=0 in SLBM)."""
        g_local = ti.Vector([0.0] * 7)
        S_local = 0.0
        for q in ti.static(range(7)):
            g_local[q] = ti.static(field.g_comp[q])[i[0], i[1], i[2]]
            S_local += g_local[q]
        u_coll = u_local
        if ti.static(vel_zero):
            u_coll = ti.Vector([0.0, 0.0, 0.0])
        tau_local = field.tau(i)
        dS_val = field.dS[i]
        if ti.static(not use_dS):
            dS_val = 0.0
        # Pre-declare before the static-if branches (vars created inside a static branch are not visible outside).
        g_collided = ti.Vector([0.0] * 7)
        if ti.static(self.collision_model == COLLISION_MODEL.MRT):
            g_collided = collision.mrt_collide_D3Q7(
                g_local, S_local, u_coll, tau_local, dS_val,
                self.e7, self.w7, self.M7, self.invM7, field.s_mrt_q7,
            )
        else:
            g_collided = g_local
            for q in ti.static(range(7)):
                geq = equilibrium_cs4(q, S_local, u_coll, self.w7, self.e7)
                g_collided[q] -= 1.0 / tau_local * (g_collided[q] - geq)
                if ti.static(use_dS):
                    g_collided[q] += equilibrium_cs4(q, dS_val, u_coll, self.w7, self.e7)
        for q in ti.static(range(7)):
            # 面感知写目标：periodic 面回绕，非周期面保留本格（原无条件回绕污染对面）。
            ip, ok = self._scalar_aa_write_ip(field, i, self.e7[q], False)
            if ti.static(vel_zero):
                # TS 固相约束: 目标格非固相 → 反弹回本格 LR 槽 (镜像 AB `_ab_stream_ts`)，否则表面被抽空。
                if ok == 1 and self.solid[ip[0], ip[1], ip[2]] > 0:
                    ti.static(field.G_comp[q])[ip[0], ip[1], ip[2]] = g_collided[q]
                else:
                    ti.static(field.G_comp[self.LR[q]])[i[0], i[1], i[2]] = g_collided[q]
            else:
                if ok == 1:
                    ti.static(field.G_comp[q])[ip[0], ip[1], ip[2]] = g_collided[q]
                else:
                    ti.static(field.G_comp[self.LR[q]])[i[0], i[1], i[2]] = g_collided[q]

    @ti.func
    def _slbm_macro_temperature(self, i):
        """SLBM fluid-cell macro: TF/TS recovery + exchange + radiation sources."""
        self.TS.dS[i] = 0.0
        self.TF.dS[i] = 0.0
        Tf = 0.0
        Ts = 0.0
        for s in ti.static(range(7)):
            TF_G = ti.static(self.TF.G_comp[s])[i[0], i[1], i[2]]
            TS_G = ti.static(self.TS.G_comp[s])[i[0], i[1], i[2]]
            ti.static(self.TF.g_comp[s])[i[0], i[1], i[2]] = TF_G
            ti.static(self.TS.g_comp[s])[i[0], i[1], i[2]] = TS_G
            Tf += TF_G
            Ts += TS_G
        # Trange 是仿射映射（同 _aa_macro_point）：存零阶矩本身，越带线性外推。
        self.TF.S[i] = Tf
        self.TS.S[i] = Ts
        # delay 门收敛到订源层（dS 已在函数头清零；delay=0 逐位等价）
        _t_local = self.t[None]
        if _t_local >= self.TF_delay[None] and _t_local >= self.TS_delay[None]:
            if self.solid[i] > 0 and self.rhos[i] > self.tol:
                # 保能解析交换（同 _ab_macro_scalar_dense 注）
                _c_f = self.TF.volumetric_heat_capacity(i)
                _c_s = self.TS.volumetric_heat_capacity(i)
                q_ex = analytic_exchange_heat(
                    self.TF.physical_value(Tf) - self.TS.physical_value(Ts),
                    self.TS.exchangeCoef[i] * self.TS.exchangeSurface[i],
                    self.dt,
                    _c_f,
                    _c_s,
                )
                self.TS.dS[i] += (
                    q_ex
                    / self.TS.volumetric_heat_capacity(i)
                    / self.TS.v_scale
                )
                self.TF.dS[i] += (
                    -q_ex
                    / self.TF.volumetric_heat_capacity(i)
                    / self.TF.v_scale
                )
            if ti.static(self.radiation) and self.rhos[i] > self.tol:
                self.TS.dS[i] += (
                    self.TS.radiation(i)
                    * self.dt
                    / self.TS.volumetric_heat_capacity(i)
                    / self.TS.v_scale
                )
            # 流体相表面辐射（SLBM 消费点，语义见 _ab_macro_scalar_dense）；本函数仅被流体遍调用。
            if ti.static(
                self.radiation
                and self._fluid_radiation_active
                and self.TS.radiation_model == RADIATION_MODEL.SURFACE_UNIFORM
            ):
                if self.rho[i] > self.tol:
                    q_rad = (
                        self.TS.emissivity[i]
                        * SIGMA
                        * self.TS.fluid_radiation_surface[i]
                        / self.dx
                        * quartic_exchange(
                            self.TF.physical_value(self.TF.S[i]),
                            self.TS.Tambient[None],
                        )
                    )
                    self.TF.dS[i] += (
                        q_rad
                        * self.dt
                        / self.TF.volumetric_heat_capacity(i)
                        / self.TF.v_scale
                    )

    @ti.func
    def _slbm_macro_chemistry(self, i):
        """SLBM fluid-cell macro: species S recovery + mass-fraction normalization + reactions."""
        Yall = 0.0
        for sp in ti.static(list(self.species)):
            if ti.static(not sp.fix):
                sp.S[i] = 0.0
                for s in ti.static(range(7)):
                    G_is = ti.static(sp.G_comp[s])[i[0], i[1], i[2]]
                    ti.static(sp.g_comp[s])[i[0], i[1], i[2]] = G_is
                    sp.S[i] += G_is
                if sp.S[i] < -self.tol:
                    sp.S[i] = -self.tol
                Yall += sp.S[i]
        for sp in ti.static(list(self.species)):
            if ti.static(not sp.fix):
                if Yall > 1e-20:
                    sp.raw_S[i] = sp.S[i]
                    sp.S[i] /= Yall
                else:
                    sp.raw_S[i] = 0.0
                    sp.S[i] = 0.0
        # R89 同相位（审计 B7，2026-11-18）：固相库存必须用**上一宏量步**的 dS。AA
        # （:681-689）与 AB 都在 update_dS **之前**应用 FIX 库存，因为气相是在下一步
        # 碰撞相才消费那份 dS；SLBM 原来先 update_dS 再应用 FIX ⇒ 固相比气相早一步，
        # 气→固反应（tar => char）会凭空造质量。顺序与 AA/AB 对齐。
        for sp in ti.static(list(self.species)):
            if ti.static(sp.fix):
                # FIX 消耗上限 (镜像 AB): 多个反应从同一固相反应物消费，失控段 Σconsumed 可超存量 → 变负。
                dS_local = sp.dS[i]
                if dS_local < 0.0 and -dS_local > sp.S[i]:
                    dS_local = -sp.S[i]
                sp.S[i] += dS_local
                sp.S[i] = ti.max(sp.S[i], 0.0)
        self.reactions.update_dS(i)
        for sp in ti.static(list(self.species)):
            if ti.static(not sp.fix):
                if ti.static(not sp.isInert):
                    # 非 FIX 物种: 把反应源 dS (kg/m³) 注入物种分布（镜像 AB 的 g += geq7(dS)）。
                    dS_local = sp.dS[i]
                    if dS_local != 0.0:
                        u_local = self.v[i]
                        for q in ti.static(range(7)):
                            geq = equilibrium_cs4(q, dS_local, u_local, self.w7, self.e7)
                            ti.static(sp.G_comp[q])[i[0], i[1], i[2]] += geq
                            ti.static(sp.g_comp[q])[i[0], i[1], i[2]] += geq
        # rhos = ΣFIX 随燃烧进程更新（镜像 AB）：否则 SLBM 不写 rhos，wood 烧损后换热 dT 分母停留初值。
        if ti.static(self.poro):
            self.rhos[i] = 0.0
            for sp in ti.static(list(self.species)):
                if ti.static(sp.fix):
                    self.rhos[i] += sp.S[i]

    @ti.func
    def _slbm_macro_ts_solid(self, i):
        """SLBM pure-solid macro: TS recovery + 纯固体体积源（辐射/固相反应热，清零后重订）。"""
        self.TS.dS[i] = 0.0
        Ts = 0.0
        for s in ti.static(range(7)):
            TS_G = ti.static(self.TS.G_comp[s])[i[0], i[1], i[2]]
            ti.static(self.TS.g_comp[s])[i[0], i[1], i[2]] = TS_G
            Ts += TS_G
        # Trange 是仿射映射（镜像 AA _aa_macro_point）：存零阶矩本身。
        self.TS.S[i] = Ts
        # 辐射订源 delay 门（update_dS 的 chem_delay 在 Reaction 层门控）
        _t_local = self.t[None]
        if (
            ti.static(self.temperature)
            and ti.static(self.radiation)
            and _t_local >= self.TF_delay[None]
            and _t_local >= self.TS_delay[None]
            and self.rhos[i] > self.tol
        ):
            self.TS.dS[i] += (
                self.TS.radiation(i)
                * self.dt
                / self.TS.capacity_m(i)
                / ti.max(self.rhos[i], self.tol)
                / self.TS.v_scale
            )
        if ti.static(self.chemistry):
            self.reactions.update_dS(i)
            for sp in ti.static(list(self.species)):
                if ti.static(sp.fix):
                    dS_fix = sp.dS[i]
                    if dS_fix < 0.0 and -dS_fix > sp.S[i]:
                        dS_fix = -sp.S[i]
                    sp.S[i] = ti.max(sp.S[i] + dS_fix, 0.0)
            # 纯固体格 rhos 同步（镜像 AB）
            if ti.static(self.poro):
                self.rhos[i] = 0.0
                for sp in ti.static(list(self.species)):
                    if ti.static(sp.fix):
                        self.rhos[i] += sp.S[i]

    @ti.kernel
    def slbm_scalar_collide_stream(self):
        """SLBM 标量第一遍（写 G_comp）：D3Q7 collision+streaming。

        必须与 slbm_scalar_macro 分为两个 kernel：同 kernel 内跨格读写竞态（三负方向等效不流送，
        D_eff/D≈0.74 欠扩散）。"""
        if ti.static(GPU_BLOCK_DIM > 0):
            ti.loop_config(block_dim=GPU_BLOCK_DIM)
        for i in ti.grouped(self.rho):
            if i[0] >= self.nx or i[1] >= self.ny or i[2] >= self.nz:
                continue
            if self.wall_mask[i] < 1 and self.solid[i] < 1:
                u_local = self.v[i]
                if ti.static(self.temperature):
                    self._slbm_scalar_collide_stream(self.TF, i, u_local, False, True)
                    if self.solid[i] > 0:
                        self._slbm_scalar_collide_stream(self.TS, i, u_local, True, True)
                if ti.static(self.chemistry):
                    for sp in ti.static(list(self.species)):
                        if ti.static(not sp.fix and not sp.isInert):
                            self._slbm_scalar_collide_stream(sp, i, u_local, False, False)
            else:
                # Pure solid (solid[i] >= 1): TS collision + streaming so conduction through the solid works.
                if ti.static(self.temperature):
                    self._slbm_scalar_collide_stream(
                        self.TS, i, ti.Vector([0.0, 0.0, 0.0]), True, True
                    )

    @ti.kernel
    def slbm_scalar_macro(self):
        """SLBM 标量第二遍（读 G_comp → g_comp/S + 源/化学），与流送 kernel 分离。"""
        for i in ti.grouped(self.rho):
            if i[2] >= self.nz:
                continue
            if self.wall_mask[i] < 1 and self.solid[i] < 1:
                if ti.static(self.temperature):
                    self._slbm_macro_temperature(i)
                if ti.static(self.chemistry):
                    self._slbm_macro_chemistry(i)
            else:
                if ti.static(self.temperature):
                    self._slbm_macro_ts_solid(i)

    def slbm_macro_recovery(self):
        """Scalar collide+stream → macro（两遍 kernel，见竞态注释）；保留原名作 SLBM 标量相编排入口。"""
        self.slbm_scalar_collide_stream()
        self.slbm_scalar_macro()

    @ti.kernel
    def ab_step_fluid(self, f_in: ti.template(), f_out: ti.template(),
                      do_copy: ti.template()):
        """AB-mode step part 1: fluid collide+stream, flow BC, flow macro.

        ``f_in``/``f_out``/``do_copy`` are the buffer handles from ``_ab_buffers()``:
        copy mode passes ``(f_comp, F_comp, True)``; ping-pong alternates the
        buffers and passes ``do_copy=False`` (no F->f copy).

        _ab_fluid_collide_stream（g→G）→ 流 BC → _ab_macro_flow_sparse → [step() 续：固体流送 → 标量宏量 →
        BC 尾核（标量面盖章必须在 G→g 拷贝之后，否则 fixedValue 炉温被覆盖，thick_particle_3d TS_c 冻结 300K）。"""
        self._ab_fluid_collide_stream(f_in, f_out)
        if ti.static(self._pyro_proj_armed):
            # pyroVolumeProjection：解+位移在 collide+stream 之后、流 BC 盖章之前；标准 Guo 压力修正形式。
            self._pyro_projection_solve_apply()
        if ti.static(self.boundary_condition_model == BC_MODEL.BOUZIDI):
            self.boundary_condition_bouzidi()
        if ti.static(self.boundary_condition_model == BC_MODEL.NEBB):
            self.boundary_condition_nebb()
        # Ping-pong: the streamed buffer is the next step's input, so no copy.
        self._ab_macro_flow_sparse(f_out, f_in, do_copy)
        if ti.static(self.boundary_condition_model == BC_MODEL.NEBB):
            self._restore_pressure_inlet_macros()

    @ti.kernel
    def step_ab_bc_tail(self, f_buf: ti.template()):
        """AB 步尾 BC：NEE/ES/REG（流面 NEE 修正 + 标量面盖章 + sync）。
        必须在标量宏量（G→g 拷贝）之后：fixedValue 盖章写在 g_comp 上，先盖章会被覆盖。
        ``f_buf`` 是本步的规范分布缓冲（拷贝模式 = f_comp，乒乓模式 = 刚流送的那一个）。"""
        if ti.static(self.boundary_condition_model == BC_MODEL.NEE):
            self.boundary_condition_nee(f_buf)
            self.sync_macro_from_f(f_buf)
        if ti.static(self.boundary_condition_model == BC_MODEL.ES):
            self.boundary_condition_es()
        if ti.static(self.boundary_condition_model == BC_MODEL.REGULARIZED):
            self.boundary_condition_regularized()
            self.sync_macro_from_f(f_buf)

    @ti.kernel
    def step_ab_macro_scalar(self):
        """AB 标量宏量（独立 kernel，读 G_comp → g_comp/S + 源/化学）。"""
        self._ab_macro_scalar_dense()

    @ti.func
    def _restore_pressure_inlet_macros(self):
        """Restore prescribed density after NEBB macro recovery on pressure faces."""
        if ti.static(self.bc[0] == BC_FLOW.pressure_inlet):
            for j, k in ti.ndrange((1, self.ny - 1), (1, self.nz - 1)):
                self.rho[0, j, k] = self.rho_BC[0]
        if ti.static(self.bc[2] == BC_FLOW.pressure_inlet):
            for i, k in ti.ndrange((1, self.nx - 1), (1, self.nz - 1)):
                self.rho[i, 0, k] = self.rho_BC[2]
        if ti.static(self.bc[4] == BC_FLOW.pressure_inlet):
            for i, j in ti.ndrange((1, self.nx - 1), (1, self.ny - 1)):
                self.rho[i, j, 0] = self.rho_BC[4]

    @ti.func
    def _ab_fluid_collide_stream(self, f_in: ti.template(), f_out: ti.template()):
        """AB 流体/多孔格的 collide+stream（纯固体格由 step_ab_solid_stream 独立处理，以避开 LLVM 段布局上限）。

        ``f_in``/``f_out`` 是分布缓冲句柄（`util/field_buffers.py`）：默认路径是
        ``(f_comp, F_comp)``，为乒乓交替预留参数化。
        """
        if ti.static(GPU_BLOCK_DIM > 0):
            ti.loop_config(block_dim=GPU_BLOCK_DIM)
        elif ti.static(
            _AB_FLOW_AUTO_BLOCK_DIM > 0 and not (self.temperature or self.chemistry)
        ):
            ti.loop_config(block_dim=_AB_FLOW_AUTO_BLOCK_DIM)
        for i in ti.grouped(self._sparse_iter):
            if i[0] >= self.nx or i[1] >= self.ny or i[2] >= self.nz:
                continue
            solid_local = self.solid[i]
            if self.wall_mask[i] < 1 and solid_local < 1:
                u_local = self.v[i]
                rho_local = self.rho[i]
                self._ab_fluid_point(i, solid_local, u_local, rho_local, f_in, f_out)

    @ti.kernel
    def step_ab_solid_stream(self):
        """AB 纯固体格（solid>=1 或 wall）的 TS collide+stream 独立 kernel。

        与流体部分字段写入互斥（流体写 TS.G 仅 porous 目标）；独立成 kernel 避免超出 Win64 LLVM 段布局上限。"""
        if ti.static(GPU_BLOCK_DIM > 0):
            ti.loop_config(block_dim=GPU_BLOCK_DIM)
        for i in ti.grouped(self._sparse_iter):
            if i[2] >= self.nz:
                continue
            if self.is_fixed_wall[i] == 1:
                # Fixed-temperature wall (README 8.78): a Dirichlet temperature boundary for the gas.
                # It carries no solid energy equation, so nothing is collided or streamed here; the
                # value is re-stamped after the macro step.
                continue
            solid_local = self.solid[i]
            if not (self.wall_mask[i] < 1 and solid_local < 1):
                self._ab_solid_point(i)

    @ti.kernel
    def _stamp_fixed_wall_temperature(self):
        """Hold the flagged wall cells at a fixed temperature (README 8.78 / 8.79 / 8.80).

        Two things must hold every step.

        (1) The flagged cells themselves: they carry no solid energy equation
        (``step_ab_solid_stream`` skips them), so rebuilding their D3Q7 solid populations from
        equilibrium at ``S_wall`` is what keeps ``TS.S`` and ``TS.g`` at the wall value. This
        must run after ``step_ab_bc_tail``: the scalar face BC extrapolates TS across the domain
        faces (zeroGradient) and overwrote the pin on 2,400 of 9,600 cells while the stamp ran
        before it (README 8.79).

        (2) The gas side: a ``solid>=1`` neighbour makes the ``TF`` populations bounce back
        unchanged (``_ab_stream_fluid_pop`` with ``bounce=True``, i.e. adiabatic -- it never
        reads ``TS.S``), so pinning ``TS.S`` alone leaves the adjacent gas at its initial
        temperature (measured: 305.000 K over 10 steps). This solver has no ``solid>=1``
        gas/solid interface heat channel at all (the volumetric exchange only runs for
        ``0<solid<1``, ``_aa_macro_point``), so the wall is coupled to the gas here with the
        same interface-flux model the ax solver uses for ``wallBC``
        (``LBM_ax/_step_sources.py`` ``apply_solid_interface_flux``): each gas cell next to a
        flagged face receives ``hA = 2*k_g/dx * dx^2`` over that face from a reservoir at the
        wall temperature, booked into ``TF.dS`` (consumed by the next step's scalar collision,
        same pipeline as the volumetric exchange).

        An anti-bounce-back Dirichlet on the single incoming slot was tried first and rejected:
        ``S_wall``-derived slot values are ~30x the gas cell's own S, and BGK (omega~1.6)
        overshoots that in one step into a negative sum (measured -62.9 K after 10 steps).
        The analytic flux form is unconditionally monotone: with ``h = 2*k_g/dx`` on a dx-cube
        the exponential argument collapses to ``a = 2*D_lu`` per face, i.e. unit independent.

        Without a configured ``fixedWall`` the kernel is never launched
        (``_fixed_wall_count == 0``), so those cases are bit-identical (README 8.78
        acceptance 3).
        """
        if ti.static(self.temperature):
            s_wall = self.fixed_wall_temperature[None]
            wall_phys = self.TS.physical_value(s_wall)
            for i in ti.grouped(self._sparse_iter):
                if i[2] >= self.nz:
                    continue
                if self.is_fixed_wall[i] == 1:
                    self.TS.S[i] = s_wall
                    for q in ti.static(range(7)):
                        ti.static(self.TS.g_comp[q])[i[0], i[1], i[2]] = self.TS.geq7(
                            q, s_wall, i[0], i[1], i[2]
                        )
                if self.is_fixed_wall[i] == 0 and self.solid[i] < 1:
                    n_wall = 0
                    for q in ti.static(range(1, 7)):
                        ip = i + self.e7[q]
                        if (
                            ip[0] >= 0
                            and ip[0] < self.nx
                            and ip[1] >= 0
                            and ip[1] < self.ny
                            and ip[2] >= 0
                            and ip[2] < self.nz
                            and self.is_fixed_wall[ip] == 1
                        ):
                            n_wall += 1
                    if n_wall > 0:
                        # Same capacity basis as the volumetric exchange above
                        # (`TF.volumetric_heat_capacity`): k_g = alpha * C_v keeps the
                        # conductance and the denominator on one density convention.
                        _cv = self.TF.volumetric_heat_capacity(i)
                        _alpha = self.TF.diff_coefficient(i) * self.dx * self.dx / self.dt
                        _c_g = _cv * self.dx * self.dx * self.dx
                        _h_a = 2.0 * _alpha * _cv * self.dx * n_wall
                        _q = analytic_wall_heat(
                            self.TF.physical_value(self.TF.S[i]) - wall_phys,
                            _h_a,
                            self.dt,
                            _c_g,
                        )
                        self.TF.dS[i] -= _q / (ti.max(_c_g, self.tol) * self.TF.v_scale)

    def _ensure_solid_face_exchange(self):
        """One-shot host census: is any gas cell next to a non-reservoir solid>=1 cell?

        The interface kernel is launched only when this is true, so a case whose solid is either
        absent or fully covered by geometry.<zone>.fixedWall (reservoir walls, already coupled by
        _stamp_fixed_wall_temperature) stays bit-identical and pays no extra launch.
        solid is written by the geometry loader / checkpoint restore before the first step and
        never by the step itself, so one census per run is exact (no stale-cache path).
        """
        if self._solid_face_exchange is not None:
            return self._solid_face_exchange
        solid = np.asarray(self.solid.to_numpy())
        fixed = np.asarray(self.is_fixed_wall.to_numpy())
        walls = (solid >= 1.0) & (fixed == 0)
        gas = solid < 1.0
        hit = np.zeros_like(gas)
        for axis in range(3):
            for shift in (-1, 1):
                hit |= np.roll(walls, shift, axis=axis)
        self._solid_face_exchange = bool(np.any(hit & gas))
        return self._solid_face_exchange

    @ti.func
    def _solid_face_heat(self, ig, is_):
        """Energy moved across one gas/solid face (J) plus both control-volume capacities (J/K).

        hA = 2*k_g/dx * dx^2 = 2*alpha*C_v*dx: the same gas-side half-cell conductance the ax
        solver uses (LBM_ax/_step_sources.py::_interface_exchange_energy, whose default is
        2*k_g/dx), so the two formats book the same physics. Both roles evaluate this with the
        same argument order, hence the same q bit for bit, and book it with opposite signs.
        """
        _cv_g = self.TF.volumetric_heat_capacity(ig)
        # `diff_coefficient` is the LATTICE diffusivity (alpha*dt/dx^2); the capacities below are
        # physical (J/K), so the conductance must be physical too -- same conversion as
        # `_stamp_fixed_wall_temperature`, otherwise hA is short by dt/dx^2.
        _alpha_g = self.TF.diff_coefficient(ig) * self.dx * self.dx / self.dt
        _c_g = _cv_g * self.dx * self.dx * self.dx
        _c_s = self.TS.volumetric_heat_capacity(is_) * self.dx * self.dx * self.dx
        _h_a = 2.0 * _alpha_g * _cv_g * self.dx
        if ti.static(self._solid_interface_series):
            # OI-15 `series` mode: add the solid half-cell resistance to the gas-side one,
            # h = 2*k_g*k_s/(dx*(k_g+k_s)); the default `gas` is the k_s -> inf limit and
            # stays bit-identical (the switch is compile-time, no runtime branch).
            _h_a *= series_interface_factor(_alpha_g * _cv_g, self.TS.conductivity(is_))
        _q = analytic_exchange_heat(
            self.TF.physical_value(self.TF.S[ig]) - self.TS.physical_value(self.TS.S[is_]),
            _h_a,
            self.dt,
            _c_g,
            _c_s,
        )
        return ti.Vector([_q, _c_g, _c_s])

    @ti.kernel
    def _apply_solid_interface_flux(self):
        """Gas/solid heat channel on solid>=1 faces (audit B1, ax parity).

        Why this exists: the volumetric exchange only runs for 0<solid<1, and a solid>=1
        neighbour makes the TF populations bounce back unchanged (_ab_stream_fluid_pop with
        bounce=True), which is adiabatic -- it never reads TS.S. So a hot solid wall used to
        leave the gas next to it at its initial temperature (measured: 300.000 K after 40 steps
        against a 1200 K wall, scripts/experiments/ax_vs_3d_interface_flux_probe.py), while ax
        couples every gas/solid>=1 face through apply_solid_interface_flux.

        Two roles, two passes, same expression: gas cells book the loss into their own TF.dS,
        solid cells book the gain into their own TS.dS -- no cross-cell writes, so the kernel is
        race-free and the two ledgers cancel exactly (R32: the invariant closed here is internal
        energy between the two phases, no boundary flux). Reservoir walls (is_fixed_wall) are
        excluded on both sides: _stamp_fixed_wall_temperature already couples them with the
        infinite-capacity limit, and booking both would double count.

        Phase: launched after the scalar macro recovery (which zeroes and accumulates dS), so
        the booking is consumed by the next step's scalar collision -- the same pipeline as the
        volumetric exchange and the wall stamp.
        """
        if ti.static(self.temperature):
            for i in ti.grouped(self._sparse_iter):
                if i[2] >= self.nz:
                    continue
                if self.solid[i] < 1.0:
                    for q in ti.static(range(1, 7)):
                        ip = i + self.e7[q]
                        if (
                            ip[0] >= 0
                            and ip[0] < self.nx
                            and ip[1] >= 0
                            and ip[1] < self.ny
                            and ip[2] >= 0
                            and ip[2] < self.nz
                            and self.solid[ip] >= 1.0
                            and self.is_fixed_wall[ip] == 0
                        ):
                            ex = self._solid_face_heat(i, ip)
                            self.TF.dS[i] -= ex[0] / (
                                ti.max(ex[1], self.tol) * self.TF.v_scale
                            )
                else:
                    if self.is_fixed_wall[i] == 0:
                        for q in ti.static(range(1, 7)):
                            ip = i + self.e7[q]
                            if (
                                ip[0] >= 0
                                and ip[0] < self.nx
                                and ip[1] >= 0
                                and ip[1] < self.ny
                                and ip[2] >= 0
                                and ip[2] < self.nz
                                and self.solid[ip] < 1.0
                            ):
                                ex = self._solid_face_heat(ip, i)
                                self.TS.dS[i] += ex[0] / (
                                    ti.max(ex[2], self.tol) * self.TS.v_scale
                                )

    @ti.func
    def _ab_fluid_point(self, i, solid_local, u_local, rho_local,
                        f_in: ti.template(), f_out: ti.template()):
        """Fluid/porous region: flow collision + scalar collision source term + streaming.

        ``f_in`` is the population buffer this collision reads; ``f_out`` is the
        buffer the streaming half writes (see ``_ab_fluid_collide_stream``).
        """
        eps = 1.0 - solid_local
        uv = u_local.dot(u_local)

        # Porous scale（仅 MRT feq 用）；预声明以避开 Taichi 1.7.4 静态分支内赋值的 Name not defined。
        scale_mrt = 0.0
        if ti.static(self.collision_model == COLLISION_MODEL.MRT):
            scale_mrt = ti.min(1.0 / (eps + EPS), INV_POROSITY_MAX)

        if ti.static(self.collision_model == COLLISION_MODEL.MRT):
            f_all = ti.Vector([0.0] * 19)
            for k in ti.static(range(19)):
                f_all[k] = ti.static(f_in[k])[i[0], i[1], i[2]]
            F_body = self.force(i)
            drho = self.drho[i]
            self.drho[i] = 0.0
            f_collided = collision.mrt_collide_D3Q19(
                f_all,
                rho_local,
                u_local,
                self.tau(i),
                self.s_mrt_D3Q19,
                self.M19,
                self.invM19,
                F_body,
                drho,
                self.e19,
                self.w19,
                scale_mrt,
                self.eos,
            )
            psc_b = 0.0
            psc_bid = -1
            psc_us = ti.Vector([0.0, 0.0, 0.0])
            psc_uu_s = 0.0
            psc_rel = ti.Vector([0.0, 0.0, 0.0])
            d_f = ti.Vector([0.0, 0.0, 0.0])
            d_t = ti.Vector([0.0, 0.0, 0.0])
            if ti.static(self._has_psc):
                psc_b = self.psc.b[i[0], i[1], i[2]]
                if psc_b > 0.0:
                    psc_us = self.psc.u_s[i[0], i[1], i[2]]
                    psc_bid = self.psc.body_id[i[0], i[1], i[2]]
                    psc_uu_s = psc_us.dot(psc_us)
                    psc_rel = ti.Vector([
                        ti.cast(i[0], ti.f32) - self.psc.pos[psc_bid][0],
                        ti.cast(i[1], ti.f32) - self.psc.pos[psc_bid][1],
                        ti.cast(i[2], ti.f32) - self.psc.pos[psc_bid][2],
                    ])
            for k in ti.static(range(19)):
                if ti.static(self._has_psc):
                    # The MRT routine bundles the Guo source into f_collided, so
                    # the blend also scales that source by (1 - B): the solid
                    # fraction does not receive fluid body force. The exchange
                    # book stays the solid term only (no source transfer).
                    if psc_b > 0.0:
                        eu_s = self.e19[k].dot(psc_us)
                        feq_s = 0.0
                        if ti.static(self.eos == FLUID_STATE_EQUATION.INCOMPRESSIBLE):
                            feq_s = self.w19[k] * (
                                rho_local + 3.0 * eu_s + 4.5 * eu_s * eu_s * scale_mrt
                                - 1.5 * psc_uu_s * scale_mrt
                            )
                        else:
                            feq_s = (
                                self.w19[k]
                                * rho_local
                                * (1.0 + 3.0 * eu_s + 4.5 * eu_s * eu_s * scale_mrt
                                   - 1.5 * psc_uu_s * scale_mrt)
                            )
                        om_s = self.psc.omega_s(f_all[k], feq_s, self.tau(i))
                        f_collided[k] += psc_b * (om_s - (f_collided[k] - f_all[k]))
                        d_f += -psc_b * om_s * self.e19[k]
                        d_t += -psc_b * om_s * psc_rel.cross(self.e19[k])
                if ti.static(k < 7):
                    self._ab_scalar_collide_source(i, solid_local, k)
                self._ab_fluid_streaming(i, solid_local, k, f_collided[k], f_out)
            if ti.static(self._has_psc):
                if psc_bid >= 0:
                    for c in ti.static(range(3)):
                        ti.atomic_add(self.psc.force[psc_bid][c], d_f[c])
                        ti.atomic_add(self.psc.torque[psc_bid][c], d_t[c])
        else:
            scale = 1.0 / (eps + EPS)
            scale = ti.min(scale, INV_POROSITY_MAX)
            omega = ti.min(
                1.0 / self.tau(i), OMEGA_BGK_MAX
            )
            guo_margin = 1.0 - 0.5 * omega
            F_body = self.force(i)
            u_local = u_local + F_body * 0.5
            uv = u_local.dot(u_local)
            uF = F_body.dot(u_local)
            drho = self.drho[i]
            self.drho[i] = 0.0
            # Same order as before the fusion: the scalar collision below reads
            # rho[i] (species capacity), so the density increment must be applied
            # before the streaming loop, not after it.
            self.rho[i] += drho
            psc_b = 0.0
            psc_bid = -1
            psc_us = ti.Vector([0.0, 0.0, 0.0])
            psc_uu_s = 0.0
            psc_rel = ti.Vector([0.0, 0.0, 0.0])
            d_f = ti.Vector([0.0, 0.0, 0.0])
            d_t = ti.Vector([0.0, 0.0, 0.0])
            if ti.static(self._has_psc):
                psc_b = self.psc.b[i[0], i[1], i[2]]
                if psc_b > 0.0:
                    psc_us = self.psc.u_s[i[0], i[1], i[2]]
                    psc_bid = self.psc.body_id[i[0], i[1], i[2]]
                    psc_uu_s = psc_us.dot(psc_us)
                    psc_rel = ti.Vector([
                        ti.cast(i[0], ti.f32) - self.psc.pos[psc_bid][0],
                        ti.cast(i[1], ti.f32) - self.psc.pos[psc_bid][1],
                        ti.cast(i[2], ti.f32) - self.psc.pos[psc_bid][2],
                    ])
            for k in ti.static(range(19)):
                f_ik = ti.static(f_in[k])[i[0], i[1], i[2]]
                eu = self.e19[k].dot(u_local)
                eF = self.e19[k].dot(F_body)
                feq = 0.0
                if ti.static(self.eos == FLUID_STATE_EQUATION.INCOMPRESSIBLE):
                    feq = self.w19[k] * (
                        rho_local + 3.0 * eu + 4.5 * eu * eu * scale - 1.5 * uv * scale
                    )
                else:
                    feq = (
                        self.w19[k]
                        * rho_local
                        * (1.0 + 3.0 * eu + 4.5 * eu * eu * scale - 1.5 * uv * scale)
                    )
                f_coll = f_ik - omega * (f_ik - feq)
                if ti.static(self.eos == FLUID_STATE_EQUATION.INCOMPRESSIBLE):
                    f_coll += (
                        guo_margin
                        * self.w19[k]
                        * (3.0 * eF + 9.0 * eu * eF * scale - 3.0 * uF * scale)
                    )
                else:
                    f_coll += (
                        guo_margin
                        * rho_local
                        * self.w19[k]
                        * (3.0 * eF + 9.0 * eu * eF * scale - 3.0 * uF * scale)
                    )
                if ti.static(self._has_psc):
                    if psc_b > 0.0:
                        eu_s = self.e19[k].dot(psc_us)
                        feq_s = 0.0
                        if ti.static(self.eos == FLUID_STATE_EQUATION.INCOMPRESSIBLE):
                            feq_s = self.w19[k] * (
                                rho_local + 3.0 * eu_s + 4.5 * eu_s * eu_s * scale
                                - 1.5 * psc_uu_s * scale
                            )
                        else:
                            feq_s = (
                                self.w19[k]
                                * rho_local
                                * (1.0 + 3.0 * eu_s + 4.5 * eu_s * eu_s * scale
                                   - 1.5 * psc_uu_s * scale)
                            )
                        om_s = self.psc.omega_s(f_ik, feq_s, self.tau(i))
                        f_coll += psc_b * (om_s - (f_coll - f_ik))
                        d_f += -psc_b * om_s * self.e19[k]
                        d_t += -psc_b * om_s * psc_rel.cross(self.e19[k])
                f_coll += self.w19[k] * drho * (1.0 + 3.0 * eu + 4.5 * eu * eu - 1.5 * uv)
                # Round to the population dtype before streaming: the old code stored
                # f_coll into f_comp and streamed the stored f32 value, so this cast
                # reproduces that rounding point (otherwise LLVM keeps a wider
                # intermediate in a register and the field differs by ~1 ulp).
                f_coll = ti.cast(f_coll, self.f_comp[k].dtype)
                if ti.static(k < 7):
                    self._ab_scalar_collide_source(i, solid_local, k)
                self._ab_fluid_streaming(i, solid_local, k, f_coll, f_out)
            if ti.static(self._has_psc):
                if psc_bid >= 0:
                    for c in ti.static(range(3)):
                        ti.atomic_add(self.psc.force[psc_bid][c], d_f[c])
                        ti.atomic_add(self.psc.torque[psc_bid][c], d_t[c])

    @ti.func
    def _ab_scalar_collide_source(self, i, solid_local, k: ti.template()):
        """D3Q7 scalar collision + source for one direction. k ∈ [0,6].

        BGK: per-direction (independent). MRT: collects all 7 on k=0, transforms in moment space, writes back."""
        if ti.static(self.collision_model == COLLISION_MODEL.MRT):
            if ti.static(k == 0):
                if ti.static(self.temperature):
                    self._mrt_scalar_field(i, solid_local, self.TF, self.TF.s_mrt_q7, False)
                    if solid_local > 0.0:
                        self._mrt_scalar_field(i, solid_local, self.TS, self.TS.s_mrt_q7, True)
                if ti.static(self.chemistry):
                    for specie in ti.static(list(self.species)):
                        if ti.static(not specie.fix):
                            self._mrt_scalar_field(i, solid_local, specie, specie.s_mrt_q7, False)
                    # FIX 物种消耗已移至 _ab_macro_scalar_dense（订量即应用，消除一步滞后）；碰撞相不再改动 FIX 的 S。
        else:
            # Omega cap: 1.8 for BGK stability (bgk_collide_D3Q7 本体无钳，cap 由物种调用点负责，AA 侧同值)
            if ti.static(self.temperature):
                tf_omega = 1.0 / self.TF.tau(i)
                g_tf = ti.static(self.TF.g_comp[k])[i[0], i[1], i[2]]
                g_tf_coll = g_tf - tf_omega * (
                    g_tf - self.TF.geq7(k, self.TF.S[i], i[0], i[1], i[2])
                )
                ti.static(self.TF.g_comp[k])[i[0], i[1], i[2]] = g_tf_coll
                if solid_local > 0.0:
                    ts_omega = 1.0 / self.TS.tau(i)
                    g_ts = ti.static(self.TS.g_comp[k])[i[0], i[1], i[2]]
                    g_ts_coll = g_ts - ts_omega * (
                        g_ts - self.TS.geq7(k, self.TS.S[i], i[0], i[1], i[2])
                    )
                    ti.static(self.TS.g_comp[k])[i[0], i[1], i[2]] = g_ts_coll
            if ti.static(self.chemistry):
                if ti.static(getattr(self, "_mass_fraction_species_active", False)):
                    # Mass-fraction forms: g stores C=R*Y (porous) or C=rho*Y (plain); the zeroth-moment-neutral
                    # gradR/grad-rho correction carries the capacity flux, so Y*grad(R) cancels at CE order.
                    for specie in ti.static(list(self.species)):
                        if ti.static(not specie.fix):
                            g_sp = ti.static(specie.g_comp[k])[i[0], i[1], i[2]]
                            # 平衡幅值一律用未钳 raw_S：负零阶矩就地抬零 = 每步注入 ω·|raw_S|（物种 blob AB 腿 +7.9988%）。
                            S_raw_eq = specie.raw_S[i]
                            # Pre-declared: normal-RHS re-assignment propagates out of a ti.static branch.
                            sp_omega = 0.0
                            y_local = 0.0
                            # Capacity gradient from the per-step pre-pass kernel: one evaluation per cell.
                            grad = self._species_capacity_grad[i]
                            if ti.static(self.species_diffusion_form == "mass_fraction_porous"):
                                # Porous species BGK: equilibrium advects with porous_u; relaxes on pore/bulk D.
                                d_lu = specie.diff_coefficient(i)
                                if ti.static(self._porous_diffusion_basis == "bulk"):
                                    d_lu = d_lu / ti.max(self.porous_eps[i], self.tol)
                                sp_omega = ti.min(1.0 / (4.0 * d_lu + 0.5), OMEGA_BGK_MAX)
                                y_local = S_raw_eq / ti.max(self.porous_R[i], self.tol)
                            else:
                                # Plain form advects with the flow velocity, relaxes on the species' own tau.
                                sp_omega = ti.min(1.0 / specie.tau(i), OMEGA_BGK_MAX)
                                y_local = S_raw_eq / ti.max(self.rho[i], self.tol)
                            g_sp_coll = g_sp - sp_omega * (
                                g_sp - specie.geq7(k, S_raw_eq, i[0], i[1], i[2])
                            )
                            g_sp_coll += ((1.0 - 0.5 * sp_omega) * self.w7[k]
                                          * y_local * self.e7[k].dot(grad))
                            ti.static(specie.g_comp[k])[i[0], i[1], i[2]] = g_sp_coll
                else:
                    for specie in ti.static(list(self.species)):
                        if ti.static(not specie.fix):
                            sp_omega = ti.min(1.0 / specie.tau(i), OMEGA_BGK_MAX)
                            g_sp = ti.static(specie.g_comp[k])[i[0], i[1], i[2]]
                            # Use raw_S (not normalized S) for the BGK collision equilibrium — 未钳幅值（质量中性）。
                            S_raw_eq = specie.raw_S[i]
                            g_sp_coll = g_sp - sp_omega * (
                                g_sp - specie.geq7(k, S_raw_eq, i[0], i[1], i[2])
                            )
                            ti.static(specie.g_comp[k])[i[0], i[1], i[2]] = g_sp_coll
        # Source injection (BGK only; MRT applies it inside _mrt_scalar_field).
        # The old double guard (`not MRT or (k != 0 and not MRT)` followed by an
        # inner `not MRT`) was the same compile-time predicate twice; both arms
        # reduced to `collision_model != MRT`.  Collapsed with R13: 2D has no
        # second guard to mirror (verified by grep).
        if ti.static(self.collision_model != COLLISION_MODEL.MRT):
            if ti.static(self.temperature):
                g_tf_src = ti.static(self.TF.g_comp[k])[i[0], i[1], i[2]]
                g_tf_src += self.TF.geq7(k, self.TF.dS[i], i[0], i[1], i[2])
                ti.static(self.TF.g_comp[k])[i[0], i[1], i[2]] = g_tf_src
                if solid_local > 0.0:
                    g_ts_src = ti.static(self.TS.g_comp[k])[i[0], i[1], i[2]]
                    g_ts_src += self.TS.geq7(k, self.TS.dS[i], i[0], i[1], i[2])
                    ti.static(self.TS.g_comp[k])[i[0], i[1], i[2]] = g_ts_src
            if ti.static(self.chemistry):
                for specie in ti.static(list(self.species)):
                    if ti.static(not specie.fix):
                        g_sp_src = ti.static(specie.g_comp[k])[i[0], i[1], i[2]]
                        # dS is in absolute concentration units (raw_S basis since use_raw_S=True; not normalized units)
                        g_sp_src += specie.geq7(k, specie.dS[i], i[0], i[1], i[2])
                        ti.static(specie.g_comp[k])[i[0], i[1], i[2]] = g_sp_src
                    # FIX 物种消耗已移至 _ab_macro_scalar_dense（订量即应用，消除一步滞后）；碰撞相不再改动 FIX 的 S。

    @ti.func
    def _mrt_scalar_field(
        self, i, solid_local, field: ti.template(), s_mrt: ti.template(), vel_is_zero: ti.template()
    ):
        """Collect D3Q7, MRT collide, apply source, write back."""
        g_local = ti.Vector([0.0] * 7)
        S_local = 0.0
        for q in ti.static(range(7)):
            g_local[q] = ti.static(field.g_comp[q])[i[0], i[1], i[2]]
            S_local += g_local[q]
        u_local = self.v[i]
        if ti.static(vel_is_zero):
            u_local = ti.Vector([0.0, 0.0, 0.0])
        tau_local = field.tau(i)
        dS_local = field.dS[i]
        g_collided = collision.mrt_collide_D3Q7(
            g_local,
            S_local,
            u_local,
            tau_local,
            dS_local,
            self.e7,
            self.w7,
            self.M7,
            self.invM7,
            s_mrt,
        )
        for q in ti.static(range(7)):
            ti.static(field.g_comp[q])[i[0], i[1], i[2]] = g_collided[q]

    @ti.func
    def _ab_stream_fluid_pop(self, i, k: ti.template(), ip, bounce: ti.template(), f_pop,
                             f_out: ti.template(), outlet_drop: ti.i32 = 0):
        """Stream flow + fluid scalar populations (f, TF, species) for direction k.

        ``f_pop`` is the post-collision flow population handed over in a register by
        the caller: the collision no longer writes it back to ``f_comp`` just to have
        this function re-read it (one 19-component store + load per cell per step
        removed; the value is identical, so the arithmetic is unchanged).
        bounce=True → write into own LR slot (bounce-back at solid/wall); otherwise stream to ip.
        flow outlet 面的越界 population 删除：非 FIX 物种与 TF 既不流送也不反弹，质量/热量真离开域。"""

        if ti.static(bounce):
            ti.static(f_out[self.LR[k]])[i[0], i[1], i[2]] = f_pop
        else:
            ti.static(f_out[k])[ip[0], ip[1], ip[2]] = f_pop
        if ti.static(k < 7):
            if ti.static(self.temperature):
                if outlet_drop == 1:
                    # 开放出口越界：TF population 删除（真出流焓外排），不写任何槽；域外来向槽由步尾 NEE 盖章重建。
                    pass
                elif ti.static(bounce):
                    ti.static(self.TF.G_comp[self.LR[k]])[i[0], i[1], i[2]] = ti.static(
                        self.TF.g_comp[k]
                    )[i[0], i[1], i[2]]
                else:
                    ti.static(self.TF.G_comp[k])[ip[0], ip[1], ip[2]] = ti.static(
                        self.TF.g_comp[k]
                    )[i[0], i[1], i[2]]
            if ti.static(self.chemistry):
                for specie in ti.static(list(self.species)):
                    if ti.static(not specie.fix):
                        if outlet_drop == 1:
                            pass
                        elif ti.static(bounce):
                            ti.static(specie.G_comp[self.LR[k]])[i[0], i[1], i[2]] = ti.static(
                                specie.g_comp[k]
                            )[i[0], i[1], i[2]]
                        else:
                            ti.static(specie.G_comp[k])[ip[0], ip[1], ip[2]] = ti.static(
                                specie.g_comp[k]
                            )[i[0], i[1], i[2]]

    @ti.func
    def _ab_stream_ts(self, i, k: ti.template(), ip, bounce: ti.template()):
        """Stream solid temperature TS for direction k (solid→solid, else bounce-back)."""
        if ti.static(k < 7):
            if ti.static(self.temperature):
                if ti.static(bounce):
                    ti.static(self.TS.G_comp[self.LR[k]])[i[0], i[1], i[2]] = ti.static(
                        self.TS.g_comp[k]
                    )[i[0], i[1], i[2]]
                else:
                    ti.static(self.TS.G_comp[k])[ip[0], ip[1], ip[2]] = ti.static(
                        self.TS.g_comp[k]
                    )[i[0], i[1], i[2]]

    @ti.func
    def _ab_fluid_streaming(self, i, solid_local, k: ti.template(), f_pop, f_out: ti.template()):
        """AB streaming for direction k: f→F, g→G (SOA). k ∈ [0,18].

        ``f_pop`` is the post-collision population for direction k (see
        ``_ab_stream_fluid_pop``).
        Out-of-bounds: periodic wrap-around for BC_FLOW.periodic faces."""
        ip = i + self.e19[k]
        if (
            ip[0] >= 0
            and ip[0] < self.nx
            and ip[1] >= 0
            and ip[1] < self.ny
            and ip[2] >= 0
            and ip[2] < self.nz
        ):
            if self.solid[ip] < 1:
                self._ab_stream_fluid_pop(i, k, ip, False, f_pop, f_out)
            else:
                self._ab_stream_fluid_pop(i, k, ip, True, f_pop, f_out)
            if solid_local > 0.0:
                if self.solid[ip] > 0:
                    self._ab_stream_ts(i, k, ip, False)
                else:
                    self._ab_stream_ts(i, k, ip, True)
        else:
            # Out-of-bounds: periodic faces wrap; non-periodic faces bounce back to self (sparse fields segfault on OOB writes).
            ip_out = i + self.e19[k]
            wrapped = 0
            bounced = 0
            # 记录首个越界轴对应的 flow 面（outlet 判定用）
            oob_face = -1
            if ip_out[0] < 0:
                if ti.static(self.bc[0] == BC_FLOW.periodic):
                    ip_out = ti.Vector([ip_out[0] + self.nx, ip_out[1], ip_out[2]])
                    wrapped = 1
                else:
                    bounced = 1
                    oob_face = 0
            elif ip_out[0] >= self.nx:
                if ti.static(self.bc[1] == BC_FLOW.periodic):
                    ip_out = ti.Vector([ip_out[0] - self.nx, ip_out[1], ip_out[2]])
                    wrapped = 1
                else:
                    bounced = 1
                    oob_face = 1
            if ip_out[1] < 0:
                if ti.static(self.bc[2] == BC_FLOW.periodic):
                    ip_out = ti.Vector([ip_out[0], ip_out[1] + self.ny, ip_out[2]])
                    wrapped = 1
                else:
                    bounced = 1
                    oob_face = 2
            elif ip_out[1] >= self.ny:
                if ti.static(self.bc[3] == BC_FLOW.periodic):
                    ip_out = ti.Vector([ip_out[0], ip_out[1] - self.ny, ip_out[2]])
                    wrapped = 1
                else:
                    bounced = 1
                    oob_face = 3
            if ip_out[2] < 0:
                if ti.static(self.bc[4] == BC_FLOW.periodic):
                    ip_out = ti.Vector([ip_out[0], ip_out[1], ip_out[2] + self.nz])
                    wrapped = 1
                else:
                    bounced = 1
                    oob_face = 4
            elif ip_out[2] >= self.nz:
                if ti.static(self.bc[5] == BC_FLOW.periodic):
                    ip_out = ti.Vector([ip_out[0], ip_out[1], ip_out[2] - self.nz])
                    wrapped = 1
                else:
                    bounced = 1
                    oob_face = 5
            if bounced:
                # flow outlet 面的越界 population 删除（物种 + TF）：质量/热量真离开域，而非反弹回存。
                species_drop = 0
                if oob_face >= 0:
                    species_drop = self._species_outlet_drop[oob_face]
                self._ab_stream_fluid_pop(i, k, ip_out, True, f_pop, f_out, species_drop)
                if solid_local > 0.0:
                    self._ab_stream_ts(i, k, ip_out, True)
            elif wrapped:
                if self.solid[ip_out] < 1:
                    self._ab_stream_fluid_pop(i, k, ip_out, False, f_pop, f_out)
                else:
                    self._ab_stream_fluid_pop(i, k, ip_out, True, f_pop, f_out)
                if solid_local > 0.0:
                    if self.solid[ip_out] > 0:
                        self._ab_stream_ts(i, k, ip_out, False)
                    else:
                        self._ab_stream_ts(i, k, ip_out, True)

    @ti.func
    def _ab_solid_point(self, i):
        """Purely solid region: TS collision + streaming (D3Q7 within 19 direction loop)."""
        for k in ti.static(range(19)):
            if ti.static(k < 7):
                if ti.static(self.temperature):
                    ts_omega = 1.0 / self.TS.tau(i)
                    g_ts = ti.static(self.TS.g_comp[k])[i[0], i[1], i[2]]
                    g_ts_coll = g_ts - ts_omega * (
                        g_ts - self.TS.geq7(k, self.TS.S[i], i[0], i[1], i[2])
                    )
                    # 源项注入（镜像多孔 TS 碰撞）：缺此注入则纯固体格的辐射/固相反应热永不被消费。
                    g_ts_coll += self.TS.geq7(k, self.TS.dS[i], i[0], i[1], i[2])
                    ti.static(self.TS.g_comp[k])[i[0], i[1], i[2]] = g_ts_coll
            ip = i + self.e19[k]
            if (
                ip[0] >= 0
                and ip[0] < self.nx
                and ip[1] >= 0
                and ip[1] < self.ny
                and ip[2] >= 0
                and ip[2] < self.nz
            ):
                if self.solid[ip] > 0:
                    if ti.static(k < 7):
                        if ti.static(self.temperature):
                            ti.static(self.TS.G_comp[k])[ip[0], ip[1], ip[2]] = ti.static(
                                self.TS.g_comp[k]
                            )[i[0], i[1], i[2]]
                else:
                    if ti.static(k < 7):
                        if ti.static(self.temperature):
                            ti.static(self.TS.G_comp[self.LR[k]])[i[0], i[1], i[2]] = ti.static(
                                self.TS.g_comp[k]
                            )[i[0], i[1], i[2]]
            else:
                # Out-of-bounds: periodic faces wrap, non-periodic faces bounce back to self (OOB 跳过会让周期面 +方向 TS 丢失，闭环缺口 78%).
                ip_out = i + self.e19[k]
                wrapped = 0
                bounced = 0
                if ip_out[0] < 0:
                    if ti.static(self.bc[0] == BC_FLOW.periodic):
                        ip_out[0] += self.nx
                        wrapped = 1
                    else:
                        bounced = 1
                elif ip_out[0] >= self.nx:
                    if ti.static(self.bc[1] == BC_FLOW.periodic):
                        ip_out[0] -= self.nx
                        wrapped = 1
                    else:
                        bounced = 1
                if ip_out[1] < 0:
                    if ti.static(self.bc[2] == BC_FLOW.periodic):
                        ip_out[1] += self.ny
                        wrapped = 1
                    else:
                        bounced = 1
                elif ip_out[1] >= self.ny:
                    if ti.static(self.bc[3] == BC_FLOW.periodic):
                        ip_out[1] -= self.ny
                        wrapped = 1
                    else:
                        bounced = 1
                if ip_out[2] < 0:
                    if ti.static(self.bc[4] == BC_FLOW.periodic):
                        ip_out[2] += self.nz
                        wrapped = 1
                    else:
                        bounced = 1
                elif ip_out[2] >= self.nz:
                    if ti.static(self.bc[5] == BC_FLOW.periodic):
                        ip_out[2] -= self.nz
                        wrapped = 1
                    else:
                        bounced = 1
                if ti.static(k < 7):
                    if ti.static(self.temperature):
                        if wrapped:
                            if self.solid[ip_out] > 0:
                                self._ab_stream_ts(i, k, ip_out, False)
                            else:
                                self._ab_stream_ts(i, k, ip_out, True)
                        elif bounced:
                            self._ab_stream_ts(i, k, ip_out, True)

    @ti.func
    def _ab_macro_flow_sparse(self, f_stream: ti.template(), f_next: ti.template(),
                              do_copy: ti.template() = True):
        """Recover macroscopic density/velocity from the streamed populations (fluid only).

        ``f_stream`` is the buffer the streaming half just wrote; ``f_next`` receives
        the copy the next collision reads.  ``do_copy=False`` is the ping-pong mode:
        ``f_stream`` already is the next collision's input (see ``ab_step_fluid``).
        """
        if ti.static(GPU_BLOCK_DIM > 0):
            ti.loop_config(block_dim=GPU_BLOCK_DIM)
        elif ti.static(
            _AB_FLOW_AUTO_BLOCK_DIM > 0 and not (self.temperature or self.chemistry)
        ):
            ti.loop_config(block_dim=_AB_FLOW_AUTO_BLOCK_DIM)
        for i in ti.grouped(self._sparse_iter):
            if i[0] >= self.nx or i[1] >= self.ny or i[2] >= self.nz:
                continue
            if self.solid[i] < 1:
                # Accumulate in registers, not in the global fields: the 19
                # iterations are unrolled, but each `self.v[i] +=` / `self.rho[i]
                # +=` is a global load+store that LLVM cannot forward across the
                # interleaved f_next stores (no noalias proof).  Same summation
                # order and f32 rounding, so the result is bitwise identical.
                v = ti.Vector([0.0, 0.0, 0.0])
                rho = 0.0
                for s in ti.static(range(19)):
                    F_is = ti.static(f_stream[s])[i[0], i[1], i[2]]
                    if ti.static(do_copy):
                        ti.static(f_next[s])[i[0], i[1], i[2]] = F_is
                    v += self.e19[s] * F_is
                    rho += F_is
                rho = ti.max(rho, self.tol)
                if ti.static(self.eos != FLUID_STATE_EQUATION.INCOMPRESSIBLE):
                    v /= rho
                # 恢复态**无**多孔修正，四档一律（DARCY / DARCY_HIGH 一直如此，
                # SPHERICAL / DARCYFORCHHEIMER 自 2026-11-26 起也如此）：
                # 阻力由碰撞通道的 Guo 力承担，恢复态再除 (1 + rate/2)（或非线性
                # 解析因子）就是同一份阻力施加两次。
                #
                # 这条缺陷原先只在 NEE 下隐形：`step_ab_bc_tail` 的
                # `sync_macro_from_f()` 用 f_comp 原样重算 v，把解析因子的结果整个
                # 覆盖掉，于是 AB+NEE 一直贴着解析式；换成 NONE/NEBB/ES/REG 就露出
                # 二次阻力。实测（12x8x8 全周期、ε=0.5、ν=0.0375、F=1e-4、6000 步，
                # 力律闭式 u=2.6146e-3）：AB+NEE 2.6139e-3（−0.03 %）、
                # AB+NONE 1.4572e-3（−44.3 %）。工具
                # `scripts/experiments/poro_drag_recovery_double_count_probe.py`。
                #
                # 可压缩路径的 1/ρ 在 EOS 分支里；此处不再有别的通道。
                self.v[i] = collision.limit_velocity(v, VELOCITY_LIMIT)
                self.rho[i] = rho

    # Mass-fraction derived inputs + corruption net — ONE kernel launch per step for both jobs.

    @ti.func
    def _capacity_gradient_point(self, i):
        """Write this cell's capacity gradient for the collision correction.

        The correction needs ``grad(capacity)`` (rho plain, R=eps*rho_g porous). Evaluating it inside
        `_ab_fluid_collide_stream` is wrong twice over: determinism (that kernel writes ``self.rho[i] += drho``
        while a neighbour's stencil reads it) and cost (per species per direction for a shared value)."""
        if ti.static(getattr(self, "species_diffusion_form", "concentration")
                     == "mass_fraction_porous"):
            self._species_capacity_grad[i] = self._capacity_gradient(i, self.porous_R)
        else:
            self._species_capacity_grad[i] = self._capacity_gradient(i, self.rho)

    # Corruption net flags (2D parity): separate kernels ONLY — the fused step kernels must stay byte-identical.

    @ti.func
    def _validate_chem_ledger_point(self, i):
        """dS ↔ drho ledger check (2D flag-4): the flow consumes drho = sum(dS_active) as capacity growth."""
        source = 0.0
        source_scale = 0.0
        for sp in ti.static(list(self.species)):
            if ti.static(not sp.fix and not sp.isInert):
                source += sp.dS[i]
                source_scale += ti.abs(sp.dS[i])
        external = (source == 0.0 and self.drho[i] != 0.0
                    and self.inertSpecie.dS[i] == 0.0)
        if (not external
                and (ti.abs(source - self.drho[i]) > 1e-6 * ti.max(1e-12, ti.max(source_scale, ti.abs(self.drho[i])))
                     or ti.math.isnan(source) or ti.math.isinf(source)
                     or ti.math.isnan(self.drho[i]) or ti.math.isinf(self.drho[i])
                     or self.inertSpecie.dS[i] != 0.0)):
            ti.atomic_or(self._species_transport_error[None], 4)

    @ti.func
    def _validate_species_fluid_point(self, i):
        """Fluid-cell branch: capacity, populations, and the pending ledger.

        Capacity is form-dependent: plain books C=rho*Y on the flow inventory, porous books C=R*Y on the
        injected R=eps*rho_g — flow rho is NOT the capacity there, so `total > rho` would flag a legal inventory."""
        for axis in ti.static(range(3)):
            if ti.math.isnan(self.v[i][axis]) or ti.math.isinf(self.v[i][axis]):
                ti.atomic_or(self._species_transport_error[None], 8)
        capacity = self.rho[i]
        if ti.static(getattr(self, "species_diffusion_form", "concentration")
                     == "mass_fraction_porous"):
            capacity = self.porous_R[i]
        if capacity <= 0.0 or ti.math.isnan(capacity) or ti.math.isinf(capacity):
            ti.atomic_or(self._species_transport_error[None], 1)
        total = 0.0
        for sp in ti.static(list(self.species)):
            if ti.static(not sp.fix and not sp.isInert):
                phi = 0.0
                for q in ti.static(range(7)):
                    population = ti.static(sp.g_comp[q])[i[0], i[1], i[2]]
                    phi += population
                    if population < 0.0 or ti.math.isnan(population) or ti.math.isinf(population):
                        ti.atomic_or(self._species_transport_error[None], 32)
                total += phi
                if phi < 0.0 or ti.math.isnan(phi) or ti.math.isinf(phi):
                    ti.atomic_or(self._species_transport_error[None], 2)
        if total > capacity or ti.math.isnan(total):
            ti.atomic_or(self._species_transport_error[None], 2)
        self._validate_chem_ledger_point(i)

    @ti.kernel
    def _prepare_species_transport_step(self):
        """Start-of-step transport inputs + corruption net, in ONE launch.

        Two jobs share the kernel: same start-of-step state, same cell set, DISJOINT targets, hence race-free;
        merging saves one launch per step (~30 % of a chemistry step). Validation checks pending sources
        BEFORE the flow consumes and clears `drho`. Both run on transport cells only (wall_mask<1, solid<1).
        This is the ONLY entry point for the per-step transport prep — calling the pieces separately is how
        the porous fixtures ended up skipping `_ab_macro_scalar_dense` and validating nothing."""
        for i in ti.grouped(self.rho):
            if i[0] >= self.nx or i[1] >= self.ny or i[2] >= self.nz:
                continue
            if self.wall_mask[i] < 1 and self.solid[i] < 1:
                self._capacity_gradient_point(i)
                self._validate_species_fluid_point(i)

    @ti.func
    def _ab_macro_scalar_dense(self):  # AB dense: scalar macro on ALL cells (TS needs every solid cell)
        """Recover scalar fields (T, species S) on all cells including solids."""
        for i in ti.grouped(self.rho):
            if i[0] >= self.nx or i[1] >= self.ny or i[2] >= self.nz:
                continue
            if ti.static(self.temperature):
                self.TS.dS[i] = 0.0
                self.TF.dS[i] = 0.0
                # 温度恢复前移（镜像 AA 时序）：化学订量必须读当前步恢复的 T，否则 Arrhenius 滞后一步（wood +5.09%）。
                _tf_early = 0.0
                _ts_early = 0.0
                for s in ti.static(range(7)):
                    _tf_early += ti.static(self.TF.G_comp[s])[i[0], i[1], i[2]]
                    _ts_early += ti.static(self.TS.G_comp[s])[i[0], i[1], i[2]]
                self.TF.S[i] = _tf_early
                self.TS.S[i] = _ts_early
            if ti.static(self.chemistry):
                if ti.static(self.poro):
                    self.rhos[i] = 0.0
                if ti.static(getattr(self, "_mass_fraction_species_active", False)):
                    # 3D mass_fraction macro recovery: Route-A dynamic density FIRST (before S=phi/R) — keeps the
                    # ledger closed and sum(Y)=1 exact. Plain form's capacity is the flow rho (no in-kernel update).
                    # Pre-declared: normal-RHS re-assignment propagates out of a ti.static branch.
                    r_cap = self.tol
                    if ti.static(self.species_diffusion_form == "mass_fraction_porous"):
                        if ti.static(getattr(self, "_porous_dynamic_density", False)):
                            dR = 0.0
                            for specie in ti.static(list(self.species)):
                                if ti.static(not specie.fix and not specie.isInert):
                                    dR += specie.dS[i]
                            self.porous_R[i] += dR
                            self.porous_rho_g[i] = self.porous_R[i] / ti.max(self.porous_eps[i], self.tol)
                        r_cap = ti.max(self.porous_R[i], self.tol)
                    else:
                        r_cap = ti.max(self.rho[i], self.tol)
                    total_C = 0.0
                    for specie in ti.static(list(self.species)):
                        if ti.static(not specie.fix and not specie.isInert):
                            phi = 0.0
                            for s in ti.static(range(7)):
                                G_is = ti.static(specie.G_comp[s])[i[0], i[1], i[2]]
                                ti.static(specie.g_comp[s])[i[0], i[1], i[2]] = G_is
                                phi += G_is
                            specie.raw_S[i] = phi
                            specie.S[i] = phi / r_cap
                            total_C += phi
                    for specie in ti.static(list(self.species)):
                        if ti.static(not specie.fix and specie.isInert):
                            # inert rebuilt from mixture normalization AFTER all active inventories are summed.
                            phi = 0.0
                            for s in ti.static(range(7)):
                                G_is = ti.static(specie.G_comp[s])[i[0], i[1], i[2]]
                                ti.static(specie.g_comp[s])[i[0], i[1], i[2]] = G_is
                                phi += G_is
                            specie.raw_S[i] = phi
                            specie.S[i] = (r_cap - total_C) / r_cap
                        elif ti.static(specie.fix):
                            if ti.static(self.poro):
                                self.rhos[i] += specie.S[i]
                else:
                    Yall = 0.0
                    for specie in ti.static(list(self.species)):
                        if ti.static(not specie.fix):
                            specie.S[i] = 0.0
                            for s in ti.static(range(7)):
                                G_is = ti.static(specie.G_comp[s])[i[0], i[1], i[2]]
                                ti.static(specie.g_comp[s])[i[0], i[1], i[2]] = G_is
                                specie.S[i] += G_is
                            # −tol 地板已删：被截掉的负零阶矩会按 ω 差额重新注入；raw_S 必须恒等于 Σg。
                            Yall += specie.S[i]
                        else:
                            if ti.static(self.poro):
                                self.rhos[i] += specie.S[i]
                    for specie in ti.static(list(self.species)):
                        if ti.static(not specie.fix):
                            if Yall > 1e-20:
                                specie.raw_S[i] = specie.S[i]
                                specie.S[i] /= Yall
                            else:
                                specie.raw_S[i] = 0.0
                                specie.S[i] = 0.0
                # FIX 物种消耗必须在 update_dS 之前应用：此刻 sp.dS 还是上一步的量，与本步碰撞相
                # 注入气相物种的 dS 是同一份（AB：碰撞相消费 macro(n-1) 的 dS）。先算新 dS 再应用 =
                # 固相领先气相一步 ⇒ 气→固反应凭空造质量（tar=>char：首步 char 已增而 tar 未减）。
                for sp in ti.static(list(self.species)):
                    if ti.static(sp.fix):
                        dS_fix = sp.dS[i]
                        # 多反应共用同一固相反应物时消耗和可超存量 → 钳零（镜像碰撞相的 cap）
                        if dS_fix < 0.0 and -dS_fix > sp.S[i]:
                            dS_fix = -sp.S[i]
                        sp.S[i] = ti.max(sp.S[i] + dS_fix, 0.0)
                self.reactions.update_dS(i)

            if ti.static(self.temperature):
                Tf = 0.0
                Ts = 0.0
                for s in ti.static(range(7)):
                    TF_G = ti.static(self.TF.G_comp[s])[i[0], i[1], i[2]]
                    TS_G = ti.static(self.TS.G_comp[s])[i[0], i[1], i[2]]
                    ti.static(self.TF.g_comp[s])[i[0], i[1], i[2]] = TF_G
                    ti.static(self.TS.g_comp[s])[i[0], i[1], i[2]] = TS_G
                    Tf += TF_G
                    Ts += TS_G
                # Trange 是仿射映射（镜像 LBM2D:757 / ax:1780）：存零阶矩本身，越带线性外推而非钉在带界。
                self.TF.S[i] = Tf
                self.TS.S[i] = Ts
                # delay 门收敛到订源层（_aa_macro_point 与本节双路径同门；dS 已在函数头清零）。
                _t_local = self.t[None]
                if _t_local >= self.TF_delay[None] and _t_local >= self.TS_delay[None]:
                    # 气固体积换热仅存在于多孔混合格 (0<solid<1)：对 solid==1 订换热会让 TS 与冻结 TF 交换热量。
                    # rhos>tol = 固相真存在判据：几何平滑留 1e-29 残值，而体积换热要除以 cp·rhos。
                    if self.solid[i] > 0 and self.solid[i] < 1 and self.rhos[i] > self.tol:
                        # 保能解析交换（温差 exp(−a) 衰减，q 两侧同值入账）；a≪1 时与旧显式一阶同值。
                        _c_f = self.TF.volumetric_heat_capacity(i)
                        _c_s = self.TS.volumetric_heat_capacity(i)
                        q_ex = analytic_exchange_heat(
                            self.TF.physical_value(Tf) - self.TS.physical_value(Ts),
                            self.TS.exchangeCoef[i] * self.TS.exchangeSurface[i],
                            self.dt,
                            _c_f,
                            _c_s,
                        )
                        self.TS.dS[i] += (
                            q_ex
                            / self.TS.volumetric_heat_capacity(i)
                            / self.TS.v_scale
                        )
                        self.TF.dS[i] += (
                            -q_ex
                            / self.TF.volumetric_heat_capacity(i)
                            / self.TF.v_scale
                        )
                    if ti.static(self.radiation) and self.rhos[i] > self.tol:
                        self.TS.dS[i] += (
                            self.TS.radiation(i)
                            * self.dt
                            / self.TS.volumetric_heat_capacity(i)
                            / self.TS.v_scale
                        )
                    # 流体相表面辐射：热炉面也对气相辐射。必须用 TF：纯流体格 TS 恒 v_ref，用 TS = 恒最大
                    # 功率 → 跑飞。_fluid_radiation_active 默认 False → 本块编译期消除，存量配置逐位不变（多孔格
                    # radiation_surface 含固体值，仅凭 ≠0 判断会让 park 族意外激活）。fluid 分支吃满 = F07 双计。
                    # 混合 BoolOp：静态链整体包进一个 ti.static，运行时条件嵌套在内层 if。
                    if ti.static(
                        self.radiation
                        and self._fluid_radiation_active
                        and self.TS.radiation_model
                        == RADIATION_MODEL.SURFACE_UNIFORM
                    ):
                        if self.solid[i] < 1 and self.rho[i] > self.tol:
                            q_rad = (
                                self.TS.emissivity[i]
                                * SIGMA
                                * self.TS.fluid_radiation_surface[i]
                                / self.dx
                                * quartic_exchange(
                                    self.TF.physical_value(self.TF.S[i]),
                                    self.TS.Tambient[None],
                                )
                            )
                            self.TF.dS[i] += (
                                q_rad
                                * self.dt
                                / self.TF.capacity_m(i)
                                / ti.max(self.rho[i], self.tol)
                                / self.TF.v_scale
                            )

    @ti.func
    def _sync_macro_cell_3d(self, i, f_buf: ti.template()):
        """Recover rho/v at ONE cell from ``f_buf`` (same arithmetic/order as the old full sweep)."""
        if self.solid[i] < 1:
            rho = 0.0
            v = ti.Vector([0.0, 0.0, 0.0])
            for s in ti.static(range(19)):
                f_s = ti.static(f_buf[s])[i[0], i[1], i[2]]
                rho += f_s
                v += self.e19[s] * f_s
            if ti.static(self.eos != FLUID_STATE_EQUATION.INCOMPRESSIBLE):
                v /= ti.max(rho, EPS)
            self.v[i] = collision.limit_velocity(v, VELOCITY_LIMIT)
            self.rho[i] = rho

    @ti.func
    def sync_macro_from_f(self, f_buf: ti.template()):
        """Recompute rho/v from ``f_buf`` (post-NEE-correction) — **boundary planes only**.

        Same contract as the 2D kernel (`LBM2D/_flow.py::sync_macro_from_f`): the flow BC
        kernels below only rewrite populations at the six face planes (NEE also stamps the
        eight corners, which lie on those planes; periodic faces are skipped by the BC
        kernels, so they are skipped here too). Everywhere else rho/v already equal the
        values `_ab_macro_flow_sparse` computed from the same f_comp, so sweeping the whole
        `_sparse_iter` only burned GPU time.

        Not bit-identical to the old full sweep: the old sweep re-summed rho/v at interior
        cells, and LLVM fast-math reassociation makes that re-sum differ from the macro pass
        by <= 1 ulp (the face cells themselves are refreshed exactly as before).
        """
        if ti.static(self.bc[0] != BC_FLOW.periodic):
            for j, k in ti.ndrange(self.ny, self.nz):
                self._sync_macro_cell_3d(ti.Vector([0, j, k]), f_buf)
        if ti.static(self.bc[1] != BC_FLOW.periodic):
            for j, k in ti.ndrange(self.ny, self.nz):
                self._sync_macro_cell_3d(ti.Vector([self.nx - 1, j, k]), f_buf)
        if ti.static(self.bc[2] != BC_FLOW.periodic):
            for i, k in ti.ndrange(self.nx, self.nz):
                self._sync_macro_cell_3d(ti.Vector([i, 0, k]), f_buf)
        if ti.static(self.bc[3] != BC_FLOW.periodic):
            for i, k in ti.ndrange(self.nx, self.nz):
                self._sync_macro_cell_3d(ti.Vector([i, self.ny - 1, k]), f_buf)
        if ti.static(self.bc[4] != BC_FLOW.periodic):
            for i, j in ti.ndrange(self.nx, self.ny):
                self._sync_macro_cell_3d(ti.Vector([i, j, 0]), f_buf)
        if ti.static(self.bc[5] != BC_FLOW.periodic):
            for i, j in ti.ndrange(self.nx, self.ny):
                self._sync_macro_cell_3d(ti.Vector([i, j, self.nz - 1]), f_buf)

    @ti.func
    def periodic_index(
        self, i
    ):  # get index via periodic boundary condition, avoid extra boundary handling
        """Wrap out-of-range index to the periodic neighbor (per-axis)."""
        iout = i
        if i[0] < 0:
            iout[0] = self.nx - 1
        if i[0] > self.nx - 1:
            iout[0] = 0
        if i[1] < 0:
            iout[1] = self.ny - 1
        if i[1] > self.ny - 1:
            iout[1] = 0
        if i[2] < 0:
            iout[2] = self.nz - 1
        if i[2] > self.nz - 1:
            iout[2] = 0

        return iout

    @ti.func
    def feq19_no_poro(self, s, rho, i, j, k):
        """D3Q19 equilibrium — delegates to shared _eq."""
        u = self.v[i, j, k]
        return equilibrium_cs3_eos(s, rho, u, self.w19, self.e19, self.eos)

    @ti.func
    def viscosity(self, i):  # in LU
        """**Kinematic** viscosity ν in LU — the value `tau` is built from.

        All arms are kinematic: ``set_viscosity`` stores ``niu*dt/dx²`` from an
        m²/s input, Sutherland is read as ``As T^1.5/(T+Ts)*dt/dx²`` (unless
        ``basis: dynamic``, see `kinetic_viscosity`), and the MIXTURE arm sums
        ``specie_viscosity`` (same kinematic conversion). 3D used to document this
        as "LU 动力粘度 μ" and `kinetic_viscosity` acted on that reading by
        dividing by ρ again — a second division that no format does on ax."""
        visco = 0.1
        if ti.static(self.viscosity_model == VISCOSITY_MODEL.NONE):
            visco = self.visco[None] * self.dt / self.dx**2  # phys → LU
        elif ti.static(self.viscosity_model == VISCOSITY_MODEL.CONSTANT):
            visco = self.visco[None]  # pre-converted at set_viscosity()
        elif ti.static(self.viscosity_model == VISCOSITY_MODEL.SUTHERLAND):
            T = self.get_TF(i)
            visco = (
                self.sutherland_coef[0]
                * T**1.5
                / (T + self.sutherland_coef[1])
                * self.dt
                / self.dx**2
            )
        elif ti.static(self.viscosity_model == VISCOSITY_MODEL.MIXTURE):
            if ti.static(self.chemistry):
                for specie in ti.static(self.species):
                    if ti.static(not specie.fix):
                        visco += specie.S[i] * specie.viscosity(i)
        return visco

    @ti.func
    def kinetic_viscosity(self, i):
        """Kinematic viscosity ν in LU — the **single** source of ``tau``.

        No EOS branch divides by ρ: `viscosity()` already returns ν_LU, so
        ``nu /= rho`` divides a kinematic quantity by the lattice density. It was
        invisible while ρ≈1 and cost ``1/ρ`` (up to −23 % at the ρ=1.3 peak of a
        pyrolysis leg) as soon as the gas compresses, and it made 2D/3D disagree
        with ax, whose `_flow.py::_mu_lu` forbids the pattern explicitly.
        The old line also divided by a bare ``rho`` with no floor.

        The ONE division that stays is ``basis: dynamic``: there `viscosity()`
        returns ``μ_phys*dt/dx²`` and only ρ_g turns it into ν.
        """
        nu = self.viscosity(i)
        if ti.static(self._p_visc_basis_dynamic):
            # `basis: dynamic` (OpenFOAM sutherlandTransport): `viscosity()` returned the
            # DYNAMIC mu in LU, so nu = mu/rho_g with the gas-state density — the same
            # arithmetic as `LBM_ax/_flow.py:210-214` (nu = mu*R*T/P0).
            nu = nu / ti.max(self._rho_phys(i), EPS)
        return nu

    @ti.func
    def tau(self, i):
        return 3 * self.kinetic_viscosity(i) + 0.5

    @ti.func
    def perm(self, eps):  # porous media permeability
        p = eps**3 / (1.000001 - eps) ** 2 * 1**2
        return p

    @ti.func
    def force(self, i):
        # 阻力最后加：DARCY_HIGH 的隐式解要在梯形中点速度 u* = v + F_out/2 处取值，
        # 而 F_out 必须是**全部非阻力通道**（体力 + 热压 + DPM + IBM）。只传 volume_force
        # 会在与第二力通道耦合的腿上留 O(F_other) 的稳态偏移（u = F_out/rate +
        # (F_out − F_ext)/2 而不是 F_out/rate）。只开体力时 F_out == F_ext，逐位不变。
        F = self.volume_force()
        F += self.thermal_pressure_force(i)
        F += self.dpm_force(i)
        F += self.dem_force(i)
        if ti.static(self._has_ibm):
            F += self.ibm.f_ibm[i]
        F += self.darcy_force(i, F)
        return F

    @ti.func
    def thermal_pressure_force(self, i):
        """Thermal ideal-gas pressure force: p = rho*cs^2*theta(T), LU.

        温度→压强→流动耦合（LBM2D 同构；3D 无 eos_force）：
            cs²∇ρ − ∇(cs²ρθ) = cs²∇(ρ(1−θ)) = Σ_α w_α e_α ρ_nb(1−θ_nb)，θ = T_fluid/TRef。
        T ≡ TRef ⇒ 逐位零；均匀 T ≠ TRef ⇒ Σw e = 0 精确零。开关 = thermalPressure.TRef（<=0 即 OFF，默认）。
        SLBM/LBM_ax 力路径未含本项（已登记）。"""
        F = ti.Vector([0.0, 0.0, 0.0])
        if ti.static(self.temperature):
            T_ref = self._thermal_T_ref[None]
            if T_ref > 0.0:
                rho0 = self.rho[i]
                theta0 = self.TF.physical_value(self.TF.S[i]) / T_ref
                for q in ti.static(range(1, 19)):
                    e = self.e19[q]
                    nb = i + e
                    if nb[0] < 0:
                        nb[0] = self.nx - 1
                    elif nb[0] >= self.nx:
                        nb[0] = 0
                    if nb[1] < 0:
                        nb[1] = self.ny - 1
                    elif nb[1] >= self.ny:
                        nb[1] = 0
                    if nb[2] < 0:
                        nb[2] = self.nz - 1
                    elif nb[2] >= self.nz:
                        nb[2] = 0
                    if self.solid[nb] >= 1:
                        F += self.w19[q] * e * (rho0 * (1.0 - theta0))
                    else:
                        theta_nb = self.TF.physical_value(self.TF.S[nb]) / T_ref
                        F += self.w19[q] * e * (self.rho[nb] * (1.0 - theta_nb))
        return F

    def _ibm_pre_collision(self):
        """IBM pre-collision pass: spread marker forces so the Guo term picks them up (no-op unless IBM is active)."""
        if self._has_ibm:
            self.ibm._update_force_weight()
            self.ibm._ibm_clear_f()
            self.ibm._ibm_compute_marker_force()
            self.ibm._ibm_spread_force()

    def _ibm_post_collision(self):
        """IBM post-correction pass (2D parity): particle integration only; 3D stationary bodies leave it a no-op."""
        if self._has_ibm:
            self.ibm._ibm_particle_integrate()

    @ti.func
    def dpm_force(self, i):
        """DPM two-way coupling — momentum source from particles."""
        F = ti.Vector([0.0, 0.0, 0.0])
        if ti.static(self._has_dpm):
            ds = ti.static(self.dpm.momentum_src)
            F += ds[i]
        return F

    @ti.func
    def dem_force(self, i):
        """DEM two-way coupling — granular momentum source in the DPM slot.

        ``momentum_src`` carries lattice acceleration, so ``LbmCoupler`` applies
        the N/m^3 -> LU conversion before scattering the impulse.
        """
        F = ti.Vector([0.0, 0.0, 0.0])
        if ti.static(self._has_dem):
            ds = ti.static(self.dem.momentum_src)
            F += ds[i]
        return F

    @ti.func
    def volume_force(self):
        return self.ext_f[None]

    @ti.func
    def darcy_force(self, i, F_ext):  # Darcy's law
        F = ti.Vector([0.0, 0.0, 0.0])
        if ti.static(self.poro):
            if self.solid[i] > 0.0 and self.solid[i] < 1.0:
                if ti.static(self.poro_model == PORO_MODEL.SPHERICAL
                             or self.poro_model == PORO_MODEL.ERGUN):
                    # ERGUN 与 SPHERICAL 同一条支路（本支路实现的就是 Ergun 填充床式，
                    # 见 config `_config_loader` 的 model_map 注释）。2D 一直这么写；
                    # 3D 早先只判 SPHERICAL，于是 `porousMedia.model: ergun` 把
                    # poro_model 设成 ERGUN(4) 后穿过所有 ti.static 分支 = **静默零阻力**。
                    eps = 1.0 - self.solid[i]
                    perm = self.perm(eps)
                    beta = 1.75 / ti.sqrt(150 * eps * perm)
                    # 阻力律是「每单位质量」的：Ergun 的黏性项 μ/K·u 除以 ρ 就是 ν/K·u，
                    # 所以系数必须是**运动**黏度。旧写法取 viscosity()（动力 μ），在
                    # ρ_lat ≡ 1 的不可压腿上逐位相同，在可压腿上偏一个 ρ（2D 一直用 ν，
                    # R13 也对不上）。
                    F += (
                        -self.kinetic_viscosity(i) / perm * eps - beta * ti.math.length(self.v[i])
                    ) * self.v[i]
                elif ti.static(self.poro_model == PORO_MODEL.DARCY):
                    eps = 1.0 - self.solid[i]
                    F += -eps * self.kinetic_viscosity(i) * self.coefDarcy[i] * self.v[i]
                elif ti.static(self.poro_model == PORO_MODEL.DARCY_HIGH):
                    # 隐式大 Darcy（3D AB 专属，无条件稳定）：uⁿ⁺¹ = v + F_ext + F_drag 与 F_drag = −rate·uⁿ⁺¹
                    # 联立，经 Guo 梯形力通道注入（中点速度 u* = v + F_ext·0.5）：F_drag = −rate·u*/(1 + rate/2)，
                    # rate = eps·ν·coef；放大因子 ≤ 1（任意 rate 稳定），稳态 u = F_ext/rate 精确。
                    eps = 1.0 - self.solid[i]
                    rate = eps * self.kinetic_viscosity(i) * self.coefDarcy[i]
                    F += -rate * (self.v[i] + F_ext * 0.5) / (1.0 + rate * 0.5)
                elif ti.static(self.poro_model == PORO_MODEL.DARCYFORCHHEIMER):
                    eps = 1.0 - self.solid[i]
                    # 同 SPHERICAL：每单位质量的阻力系数必须是运动黏度 ν，不是 μ。
                    F += (
                        -eps * self.kinetic_viscosity(i) * self.coefDarcy[i]
                        - eps * self.coefForchheimer[i] * ti.math.length(self.v[i])
                    ) * self.v[i]
        return F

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
