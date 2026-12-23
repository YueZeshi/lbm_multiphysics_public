"""LBM3D output / export module (split from _io.py).

Role:
    LBM3DOutput: VTK/PVD and checkpoint writers plus runtime statistics queries.
    The input-side setters stay in _io.py; shared behaviour comes from SharedIOMixin.
Callers:
    __init__.py (base of the solver class); _io.py re-exports the name so
    `from ._io import LBM3DOutput` keeps working.
"""

import os

import numpy as np
import pyvista as pv
import taichi as ti
from pyevtk.hl import gridToVTK

from ..util.checkpoint import atomic_savez, find_latest_checkpoint, validate_ckpt_shapes
from ..util.flag import (
    PORO_MODEL,
    STREAMING_MODEL,
)
from ._core import LBM3DBase


# Intentionally NOT @ti.data_oriented -- only LBM3DSolver + LBM3DBase carry the binding hook
# (each data-oriented MRO class adds a __getattribute__ hop); see __init__.py.
class LBM3DOutput(LBM3DBase):
    # (shared via SharedIOMixin) get_max_v / get_max_T
    def get_min_T(self):
        """Return the minimum fluid temperature in physical units (K)."""
        if self.temperature:
            self.min_T[None] = 1e10
            self.cal_min_T()
            return self.TF.get_physical_value(self.min_T[None])
        return -1

    # (shared via SharedIOMixin) cal_max_v / cal_max_T / cal_min_T
    def log_info(self):
        """Generate a brief log string for the current step."""
        p = f"    t(LU)={self.tLattice} : Max velocity magnitude (LU) : {self.get_max_v():.7f}, "
        if self.temperature:
            p += f"Min temperature: {self.get_min_T():.7f} K, Max temperature : {self.get_max_T():.7f}"
        return p

    def export_snapshot(self, config):
        """Export a resumable state snapshot (``outputControl.snapshot``, the legacy resume mechanism
        superseded by ``outputControl.checkpoint``).

        When ``snapshot.enabled: true`` this delegates to :meth:`export_checkpoint` and writes the full
        state under ``self.snapshotPath``. Disabled by default so legacy configs do not dump full state
        every step.
        """
        if not getattr(self, "snapshot_enabled", False):
            return
        self.export_checkpoint(self.snapshotPath)

    def export_checkpoint(self, checkpoint_dir):
        """Export complete solver state for checkpoint/restart.

        Writes all ti.fields to ``{checkpoint_dir}/step_{tLattice:07d}.npz``: core flow (rho, drho, v,
        solid, rhos, rhos0); f_comp (D3Q19, 19 SOA components) and F_comp (AB); BC state (flow_error_int,
        v_BC, rho_BC, flow_BC, flow_kp/ki, flow_measure_plane, conv_speed, conv_alpha); temperature
        (TF/TS.S, raw_S, dS + their D3Q7 distributions, BC temperature profiles, solid thermal props);
        species (each species.S, raw_S, dS + D3Q7 distributions); porous (coefDarcy, coefForchheimer).

        **Does NOT save** runtime configuration such as the VTK output path.
        """
        os.makedirs(checkpoint_dir, exist_ok=True)
        path = os.path.join(checkpoint_dir, f"step_{self.tLattice:07d}.npz")
        data = {}

        data["tLattice"] = np.array([self.tLattice], dtype=np.int32)
        # Compatibility markers: import_checkpoint rejects (with a readable error) a checkpoint written
        # by another format or streaming mode; legacy archives without these keys are accepted.
        data["ckpt_format"] = "LBM3D"
        data["streaming"] = np.array([int(self.streaming_model)], dtype=np.int8)
        # Species constitutive law tag: `concentration` stores g=S while `mass_fraction` stores g=rho*Y
        # in the SAME array names, so a cross-form restart would silently re-read every population at
        # the wrong capacity.
        data["species_form"] = np.array([str(getattr(self, "species_diffusion_form",
                                                               "concentration"))])
        data["even_step"] = self.even_step.to_numpy()
        self.sync_time_to_device()
        data["t"] = self.t.to_numpy()

        # core flow fields; 稀疏安全：挂 _cell_root 的场经 _logical_arr 裁剪到逻辑形状，checkpoint 与
        # 稠密存档互 operable，且不被 padding 污染。
        data["rho"] = self._logical_arr(self.rho)
        data["drho"] = self._logical_arr(self.drho)
        data["solid"] = self.solid.to_numpy()
        # 几何角色场是 restart 后阻力/壁面处理的唯一来源（restart 不重放 solid IC），必须随 checkpoint
        # 走，否则全零静默失效。
        data["wall_mask"] = self.wall_mask.to_numpy()
        data["porous_fraction"] = self.porous_fraction.to_numpy()
        data["rhos"] = self._logical_arr(self.rhos)
        data["rhos0"] = self._logical_arr(self.rhos0)
        # rhos_ref = the apparent density the tabulated conductivity was paired with, frozen at t=0.
        # thermalDiff: derived divides by it (common/_thermal_base.py::solid_diff_coefficient), so a
        # restart without it reads max(0, tol) and freezes solid conduction in every shell cell.
        if getattr(self, "rhos_ref", None) is not None:
            data["rhos_ref"] = self._logical_arr(self.rhos_ref)
        # velocity: Vector.field(3) -> (nx, ny, nz, 3)
        data["v"] = self._logical_arr(self.v)

        # D3Q19 distribution: save SOA components. f/F are public views over
        # f_comp/F_comp (no dense mirror, no sync kernel); normalize first so a
        # ping-pong export reads the canonical buffer. SLBM has no f.
        if hasattr(self, "f"):
            self.ab_normalize()  # ping-pong: f_comp may not be canonical between steps
            f_np = self.f.to_numpy()  # (nx, ny, nz, 19) SOA view, no padding
            for k in range(19):
                data[f"f_{k}"] = f_np[:, :, :, k]

        if self.streaming_model == STREAMING_MODEL.AB and hasattr(self, "F"):
            F_np = self.F.to_numpy()
            for k in range(19):
                data[f"F_{k}"] = F_np[:, :, :, k]

        # SLBM macroscopic velocity carried between steps (2D/ax SLBM)
        if hasattr(self, "u_slbm"):
            data["u_slbm"] = self._logical_arr(self.u_slbm)

        # BC state
        data["flow_error_int"] = self.flow_error_int.to_numpy()
        data["v_BC"] = self.v_BC.to_numpy()
        data["rho_BC"] = self.rho_BC.to_numpy()
        data["flow_BC"] = self.flow_BC.to_numpy()
        data["flow_kp"] = self.flow_kp.to_numpy()
        data["flow_ki"] = self.flow_ki.to_numpy()
        data["flow_measure_plane"] = self.flow_measure_plane.to_numpy()
        data["conv_speed"] = self.conv_speed.to_numpy()
        data["conv_alpha"] = self.conv_alpha.to_numpy()

        # temperature (if enabled)
        if self.temperature:
            for tag, scalar in [("TF", self.TF), ("TS", self.TS)]:
                data[f"{tag}_S"] = self._logical_arr(scalar.S)
                data[f"{tag}_raw_S"] = self._logical_arr(scalar.raw_S)
                data[f"{tag}_dS"] = self._logical_arr(scalar.dS)
                if not scalar.fix:
                    # 3D AB 的**工作副本**是 SOA 的 `g_comp`/`G_comp`（`_cell_root` 上的逐方向场），
                    # `scalar.g`/`scalar.G` 只是稠密镜像、运行期从不更新。早先这里存的是镜像 ⇒
                    # checkpoint 里 TF/TS 的分布全是 0，重启后分布被重新播种，第一步就把库存改动
                    # 25%（门 `tests/core/test_restart_continuity_3d.py`）。现在按方向存工作副本。
                    for k in range(7):
                        data[f"{tag}_g_{k}"] = self._logical_arr(scalar.g_comp[k])
                    if self.streaming_model == STREAMING_MODEL.AB and hasattr(scalar, "G_comp"):
                        for k in range(7):
                            data[f"{tag}_G_{k}"] = self._logical_arr(scalar.G_comp[k])
            data["min_T"] = self.min_T.to_numpy()
            data["max_T"] = self.max_T.to_numpy()
            data["TF_delay"] = self.TF_delay.to_numpy()
            data["TS_delay"] = self.TS_delay.to_numpy()
            # BC temps for temperature profiles
            data["TF_bc_start"] = self.TF_bc_start.to_numpy()
            data["TF_bc_end"] = self.TF_bc_end.to_numpy()
            data["TF_bc_rate"] = self.TF_bc_rate.to_numpy()
            data["TF_bc_tstep"] = self.TF_bc_tstep.to_numpy()
            data["TS_bc_start"] = self.TS_bc_start.to_numpy()
            data["TS_bc_end"] = self.TS_bc_end.to_numpy()
            data["TS_bc_rate"] = self.TS_bc_rate.to_numpy()
            data["TS_bc_tstep"] = self.TS_bc_tstep.to_numpy()
            if hasattr(self, "TF_bc_seg_count"):
                data["TF_bc_seg_times"] = self.TF_bc_seg_times.to_numpy()
                data["TF_bc_seg_temps"] = self.TF_bc_seg_temps.to_numpy()
                data["TF_bc_seg_count"] = self.TF_bc_seg_count.to_numpy()
                data["TS_bc_seg_times"] = self.TS_bc_seg_times.to_numpy()
                data["TS_bc_seg_temps"] = self.TS_bc_seg_temps.to_numpy()
                data["TS_bc_seg_count"] = self.TS_bc_seg_count.to_numpy()
            # solid thermal properties
            data["TS_exchangeCoef"] = self.TS.exchangeCoef.to_numpy()
            data["TS_exchangeSurface"] = self.TS.exchangeSurface.to_numpy()
            data["TS_emissivity"] = self.TS.emissivity.to_numpy()
            if self.radiation:
                data["TS_Tambient"] = self.TS.Tambient.to_numpy()
                data["TS_radiation_surface"] = self.TS.radiation_surface.to_numpy()
                data["TS_fluid_radiation_surface"] = (
                    self.TS.fluid_radiation_surface.to_numpy()
                )

        # chemistry (if enabled)
        if self.chemistry:
            data["chemistry_field_delay"] = self.chemistry_field_delay.to_numpy()
            data["chem_subcycle_interval"] = self.chem_subcycle_interval.to_numpy()
            for sp in self.species:
                data[f"specie_{sp.name}_S"] = sp.S.to_numpy()
                data[f"specie_{sp.name}_raw_S"] = sp.raw_S.to_numpy()
                data[f"specie_{sp.name}_dS"] = sp.dS.to_numpy()
                if not sp.fix:
                    # 同 TF/TS：存 SOA 工作副本，不存从不更新的稠密镜像。
                    for k in range(7):
                        data[f"specie_{sp.name}_g_{k}"] = self._logical_arr(sp.g_comp[k])
                    if self.streaming_model == STREAMING_MODEL.AB and hasattr(sp, "G_comp"):
                        for k in range(7):
                            data[f"specie_{sp.name}_G_{k}"] = self._logical_arr(sp.G_comp[k])

        # porous (if enabled)
        if self.poro:
            data["coefDarcy"] = self.coefDarcy.to_numpy()
            data["coefForchheimer"] = self.coefForchheimer.to_numpy()
            # poro_model 是 ti.static 编译期分支的 Python 属性，不随 coef 场恢复：restart 会话（配置无
            # 顶层 porousMedia 节时 load_porous_config 早退）停留 SPHERICAL 默认 → 静默换阻力模型。
            data["poro_model"] = np.array([int(self.poro_model)], dtype=np.int8)

        # porous species capacity (mass_fraction_porous). R=eps*rho_g is EVOLVED state (R += sum(dS) each
        # macro-recovery step) and the restart session re-injects the porous fields anyway (init_python's
        # readiness gate); the injected R is then corrected in place by the archived values. Only R is
        # authoritative; key absent = legacy archive.
        if getattr(self, "_porous_field_ready", False):
            data["porous_R"] = self.porous_R.to_numpy()

        # pyro volume projection (if armed): _pyro_phi/_pyro_phi_new persist across steps (Jacobi state);
        # _pyro_demand is recomputed each step but exported for restart continuity.
        if hasattr(self, "_pyro_proj_armed") and self._pyro_proj_armed:
            data["_pyro_demand"] = self._pyro_demand.to_numpy()
            data["_pyro_phi"] = self._pyro_phi.to_numpy()
            data["_pyro_phi_new"] = self._pyro_phi_new.to_numpy()
            data["_pyro_open"] = self._pyro_open.to_numpy()
            if hasattr(self, "_pyro_T_prev") and self._pyro_expansion:
                data["_pyro_T_prev"] = self._pyro_T_prev.to_numpy()

        # write (atomic: a crash mid-write must not corrupt the checkpoint a restart would pick)
        atomic_savez(path, **data)
        return path

    def import_checkpoint(self, path, config, logger):
        """Restore solver state from a ``.npz`` checkpoint file.

        Symmetric with :meth:`export_checkpoint`: reads the archive, writes back each ti.field via
        ``from_numpy``, and sets ``tLattice``. Compatibility is verified *before* any field write, so a
        mismatch raises a readable ``ValueError`` instead of a deep Taichi assertion. ``config`` is the
        full CommentedMap (needed to reconstruct streaming_model); ``logger`` is a logging.Logger.
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"Checkpoint not found: {path}")

        ckpt = np.load(path)
        logger.info(f"Restoring from checkpoint: {os.path.basename(path)}")

        validate_ckpt_shapes(
            ckpt,
            {
                # checkpoint 存**逻辑形状**（_logical_arr，稠密/稀疏互 operable）；稀疏场的 .shape 含块
                # padding，故这里按逻辑域校验，导入时经 _from_np_padded 补零。
                "rho": (self.nx, self.ny, self.nz),
                "solid": (self.nx, self.ny, self.nz),
                # Vector.field(3): .shape 不含分量维度，数组末尾多一轴
                "v": (self.nx, self.ny, self.nz, 3),
            },
            path,
        )

        # 恢复编译期阻力模型与几何角色场。restart 不重放 solid IC（避免重置已恢复的状态场），这几项只能
        # 随 checkpoint 走；缺失 = 旧版本存档，几何相关物理无法忠实恢复，故显式警告（不静默）。本段必须在
        # 首次 step() 前生效：import_checkpoint 先于任何 step（kernel 惰性 JIT），此处赋值即决定
        # ti.static(poro_model) 分支。
        if self.poro:
            if "poro_model" in ckpt:
                stored = int(np.asarray(ckpt["poro_model"]).reshape(-1)[0])
                if stored != int(self.poro_model):
                    if int(self.poro_model) == int(PORO_MODEL.SPHERICAL):
                        # restart 会话未从 config 派生模型（无 porousMedia 节）：采信 checkpoint。
                        self.poro_model = PORO_MODEL(stored)
                        logger.info(
                            f"  poro_model restored from checkpoint: "
                            f"{PORO_MODEL(stored).name}"
                        )
                    else:
                        raise ValueError(
                            f"Checkpoint porous model {PORO_MODEL(stored).name} "
                            f"conflicts with configured {self.poro_model.name}: "
                            "the drag kernel is compiled from this value and "
                            "cannot be silently switched — restart with the "
                            "original porousModel configuration"
                        )
            else:
                logger.warning(
                    "  checkpoint has no poro_model marker (pre- "
                    "archive): drag model stays at the config-derived value "
                    f"({self.poro_model.name}) — verify it matches the archive "
                    "(audit S1)"
                )
        for _name, _field in (("wall_mask", self.wall_mask),
                              ("porous_fraction", self.porous_fraction)):
            if _name in ckpt:
                _arr = ckpt[_name]
                if _arr.shape != (self.nx, self.ny, self.nz):
                    raise ValueError(
                        f"Checkpoint '{_name}' shape {_arr.shape} does not match "
                        f"grid {(self.nx, self.ny, self.nz)}"
                    )
                _field.from_numpy(_arr)
            else:
                logger.warning(
                    f"  checkpoint lacks '{_name}' (pre- archive): "
                    "geometry-role physics (porous drag gate / wall handling) "
                    "cannot be restored — re-export with the current version "
                    "(audit S2)"
                )

        # Section loaders keep the original key order exactly .
        self._ckpt_load_metadata(ckpt)
        self._ckpt_load_flow(ckpt)
        self._ckpt_load_bc_state(ckpt)
        if self.temperature:
            self._ckpt_load_temperature(ckpt)
        if self.chemistry:
            self._ckpt_load_chemistry(ckpt)
            self._ckpt_load_porous_species_capacity(ckpt, logger)
        if self.poro:
            self._ckpt_load_poro(ckpt, logger)
        # rhos_ref (frozen t=0 apparent density) is the denominator of the derived solid
        # diffusivity (common/_thermal_base.py::solid_diff_coefficient). It is seeded only by
        # the config path (set_porous_solid / set_solid_density) and runner._load_initial SKIPS
        # the config on a restart (src/LBM/run/runner.py:344-366), so without the archive the
        # field comes back 0, max(0, tol) collapses the denominator and solid conduction
        # freezes (D ~2.8e7, omega ~9e-9). Restored AFTER _ckpt_load_poro so that a legacy
        # archive without the key can fall back to the density that block just restored.
        if getattr(self, "rhos_ref", None) is not None:
            if "rhos_ref" in ckpt:
                self._from_np_padded(self.rhos_ref, ckpt["rhos_ref"])
            else:
                self.rhos_ref.from_numpy(
                    np.ascontiguousarray(self._logical_arr(self.rhos), dtype=np.float32)
                )
                logger.warning(
                    "  checkpoint has no 'rhos_ref' (pre- 2026-11-21 archive): freezing the "
                    "apparent solid density at the value this checkpoint restored. thermalDiff: "
                    "derived will under-conduct slightly; re-run from t=0 for an exact book."
                )

        # pyro volume projection (if armed)
        if hasattr(self, "_pyro_proj_armed") and self._pyro_proj_armed:
            for _tag in ("_pyro_demand", "_pyro_phi", "_pyro_phi_new", "_pyro_open"):
                if _tag in ckpt:
                    self._from_np_padded(getattr(self, _tag), ckpt[_tag])
            if self._pyro_expansion and "_pyro_T_prev" in ckpt:
                self._from_np_padded(self._pyro_T_prev, ckpt["_pyro_T_prev"])

        ckpt.close()
        logger.info(f"Checkpoint restored at t(LU)={self.tLattice}")

    def _ckpt_load_metadata(self, ckpt):
        """Restore tLattice / even_step / t from the checkpoint archive."""
        self.tLattice = int(ckpt["tLattice"][0])
        if "ckpt_format" in ckpt and str(ckpt["ckpt_format"]) != "LBM3D":
            raise ValueError(
                f"Checkpoint was written by {str(ckpt['ckpt_format'])}, "
                f"but this solver is LBM3D: {getattr(self, 'name', '')}"
            )
        if "streaming" in ckpt:
            stored = int(ckpt["streaming"][0])
            if stored != int(self.streaming_model):
                raise ValueError(
                    f"Checkpoint streaming mode {STREAMING_MODEL(stored).name} "
                    f"does not match solver mode {self.streaming_model.name}; "
                    "the distribution layout differs and a faithful restart "
                    "is impossible."
                )
        if "species_form" in ckpt:
            stored_form = str(ckpt["species_form"][0])
            current_form = str(getattr(self, "species_diffusion_form", "concentration"))
            if stored_form != current_form:
                raise ValueError(
                    f"Checkpoint species diffusionForm={stored_form!r} does not match "
                    f"the solver's {current_form!r}: concentration stores g=S while "
                    "mass_fraction stores g=rho*Y in the same arrays, so the restart "
                    "would re-read every population at the wrong capacity."
                )
        self.even_step.from_numpy(ckpt["even_step"])
        self.t.from_numpy(ckpt["t"])
        self._t_host = float(self.t[None])

    def _ckpt_load_flow(self, ckpt):
        """Restore core flow fields and the D3Q19 distribution.

        稀疏安全：先恢复 solid（稠密激活模板），再调用 ``_activate_fluid_blocks()`` 物化流体/边界/ghost
        块（二次调用会按恢复的宏量重播种分布，随后被 ckpt 分布覆盖），其余场经 ``_from_np_padded`` 补零
        写入；f_comp/F_comp 同步回填。"""
        self.solid.from_numpy(ckpt["solid"])
        if getattr(self, "sparse_grid", False):
            # 稀疏恢复：from_numpy 的写入会物化所在块，全量恢复会把稀疏场稠密化。改走 staging 稠密
            # 数组 → restore_sparse_flow 内核（只遍历已物化块）。
            self._activate_fluid_blocks()
            logical = (self.nx, self.ny, self.nz)
            f_log = np.stack([ckpt[f"f_{k}"] for k in range(19)], axis=-1)
            F_log = (np.stack([ckpt[f"F_{k}"] for k in range(19)], axis=-1)
                     if self.streaming_model == STREAMING_MODEL.AB and "F_0" in ckpt
                     else np.zeros(logical + (19,), dtype=np.float32))
            rho_s = ti.field(float, shape=logical)
            drho_s = ti.field(float, shape=logical)
            v_s = ti.Vector.field(3, float, shape=logical)
            rhos_s = ti.field(float, shape=logical)
            rhos0_s = ti.field(float, shape=logical)
            f_s = ti.Vector.field(19, float, shape=logical)
            F_s = ti.Vector.field(19, float, shape=logical)
            rho_s.from_numpy(np.ascontiguousarray(ckpt["rho"], dtype=np.float32))
            drho_s.from_numpy(np.ascontiguousarray(ckpt["drho"], dtype=np.float32))
            v_s.from_numpy(np.ascontiguousarray(ckpt["v"], dtype=np.float32))
            rhos_s.from_numpy(np.ascontiguousarray(ckpt["rhos"], dtype=np.float32))
            rhos0_s.from_numpy(np.ascontiguousarray(ckpt["rhos0"], dtype=np.float32))
            f_s.from_numpy(np.ascontiguousarray(f_log, dtype=np.float32))
            F_s.from_numpy(np.ascontiguousarray(F_log, dtype=np.float32))
            self.restore_sparse_flow(rho_s, drho_s, v_s, rhos_s, rhos0_s, f_s, F_s)
            if hasattr(self, "f"):
                self.f.from_numpy(f_log)  # view writeback into f_comp
            if self.streaming_model == STREAMING_MODEL.AB and hasattr(self, "F"):
                self.F.from_numpy(F_log)  # view writeback into F_comp
        else:
            self._from_np_padded(self.rho, ckpt["rho"])
            self._from_np_padded(self.drho, ckpt["drho"])
            self._from_np_padded(self.rhos, ckpt["rhos"])
            self._from_np_padded(self.rhos0, ckpt["rhos0"])
            self._from_np_padded(self.v, ckpt["v"])
            if hasattr(self, "f"):
                f_np = np.stack([ckpt[f"f_{k}"] for k in range(19)], axis=-1)
                self.f.from_numpy(f_np)  # view writeback; explicit loop below is idempotent
                f_pad = self._pad_logical_arr(f_np, tuple(self.f_comp[0].shape) + (19,))
                for k in range(19):
                    self.f_comp[k].from_numpy(np.ascontiguousarray(f_pad[:, :, :, k]))
            if self.streaming_model == STREAMING_MODEL.AB and hasattr(self, "F"):
                # _ckpt_restore_stacked only calls from_numpy, so the F view works
                # unchanged; the component loop below is an idempotent safety net.
                self._ckpt_restore_stacked(ckpt, "F_", self.F, 19)
                if hasattr(self, "F_comp"):
                    F_pad = self._pad_logical_arr(
                        np.stack([ckpt[f"F_{k}"] for k in range(19)], axis=-1),
                        tuple(self.F_comp[0].shape) + (19,),
                    )
                    for k in range(19):
                        self.F_comp[k].from_numpy(np.ascontiguousarray(F_pad[:, :, :, k]))
        if hasattr(self, "u_slbm") and "u_slbm" in ckpt:
            self._from_np_padded(self.u_slbm, ckpt["u_slbm"])

    def _ckpt_load_bc_state(self, ckpt):
        """Restore flow boundary-condition controller state."""
        self.flow_error_int.from_numpy(ckpt["flow_error_int"])
        self.v_BC.from_numpy(ckpt["v_BC"])
        self.rho_BC.from_numpy(ckpt["rho_BC"])
        self.flow_BC.from_numpy(ckpt["flow_BC"])
        self.flow_kp.from_numpy(ckpt["flow_kp"])
        self.flow_ki.from_numpy(ckpt["flow_ki"])
        self.flow_measure_plane.from_numpy(ckpt["flow_measure_plane"])
        self.conv_speed.from_numpy(ckpt["conv_speed"])
        self.conv_alpha.from_numpy(ckpt["conv_alpha"])

    def _ckpt_load_temperature(self, ckpt):
        """Restore TF/TS scalar fields, ramp schedules and exchange fields."""
        for tag, scalar in [("TF", self.TF), ("TS", self.TS)]:
            self._from_np_padded(scalar.S, ckpt[f"{tag}_S"])
            if f"{tag}_raw_S" in ckpt:
                self._from_np_padded(scalar.raw_S, ckpt[f"{tag}_raw_S"])
            self._from_np_padded(scalar.dS, ckpt[f"{tag}_dS"])
            self._ckpt_restore_scalar_gG(ckpt, f"{tag}_", scalar, 7)
        self.min_T.from_numpy(ckpt["min_T"])
        self.max_T.from_numpy(ckpt["max_T"])
        self.TF_delay.from_numpy(ckpt["TF_delay"])
        self.TS_delay.from_numpy(ckpt["TS_delay"])
        # The step gate reads the host mirrors; a restore bypasses set_TF_delay /
        # set_TS_delay, so re-sync them (same reason as 2D).
        self._TF_delay_host = float(self.TF_delay[None])
        self._TS_delay_host = float(self.TS_delay[None])
        self.TF_bc_start.from_numpy(ckpt["TF_bc_start"])
        self.TF_bc_end.from_numpy(ckpt["TF_bc_end"])
        self.TF_bc_rate.from_numpy(ckpt["TF_bc_rate"])
        self.TF_bc_tstep.from_numpy(ckpt["TF_bc_tstep"])
        self.TS_bc_start.from_numpy(ckpt["TS_bc_start"])
        self.TS_bc_end.from_numpy(ckpt["TS_bc_end"])
        self.TS_bc_rate.from_numpy(ckpt["TS_bc_rate"])
        self.TS_bc_tstep.from_numpy(ckpt["TS_bc_tstep"])
        if "TF_bc_seg_count" in ckpt:
            self.TF_bc_seg_times.from_numpy(ckpt["TF_bc_seg_times"])
            self.TF_bc_seg_temps.from_numpy(ckpt["TF_bc_seg_temps"])
            self.TF_bc_seg_count.from_numpy(ckpt["TF_bc_seg_count"])
            self.TS_bc_seg_times.from_numpy(ckpt["TS_bc_seg_times"])
            self.TS_bc_seg_temps.from_numpy(ckpt["TS_bc_seg_temps"])
            self.TS_bc_seg_count.from_numpy(ckpt["TS_bc_seg_count"])
        self.TS.exchangeCoef.from_numpy(ckpt["TS_exchangeCoef"])
        self.TS.exchangeSurface.from_numpy(ckpt["TS_exchangeSurface"])
        self.TS.emissivity.from_numpy(ckpt["TS_emissivity"])
        if self.radiation:
            self.TS.Tambient.from_numpy(ckpt["TS_Tambient"])
            self.TS.radiation_surface.from_numpy(ckpt["TS_radiation_surface"])
            if "TS_fluid_radiation_surface" in ckpt:
                self.TS.fluid_radiation_surface.from_numpy(
                    ckpt["TS_fluid_radiation_surface"]
                )

    def _ckpt_load_chemistry(self, ckpt):
        """Restore species scalar fields and distributions."""
        self.chemistry_field_delay.from_numpy(ckpt["chemistry_field_delay"])
        self._chem_delay_host = float(self.chemistry_field_delay[None])
        if "chem_subcycle_interval" in ckpt:
            self.chem_subcycle_interval.from_numpy(ckpt["chem_subcycle_interval"])
        for sp in self.species:
            self._from_np_padded(sp.S, ckpt[f"specie_{sp.name}_S"])
            if f"specie_{sp.name}_raw_S" in ckpt:
                self._from_np_padded(sp.raw_S, ckpt[f"specie_{sp.name}_raw_S"])
            self._from_np_padded(sp.dS, ckpt[f"specie_{sp.name}_dS"])
            self._ckpt_restore_scalar_gG(ckpt, f"specie_{sp.name}_", sp, 7)

    def _ckpt_load_poro(self, ckpt, logger=None):
        """Restore porous-media coefficient fields (Darcy module solvers)."""
        self.coefDarcy.from_numpy(ckpt["coefDarcy"])
        self.coefForchheimer.from_numpy(ckpt["coefForchheimer"])

    def _ckpt_load_porous_species_capacity(self, ckpt, logger=None):
        """Stage the archived mass_fraction_porous capacity R (import order).

        NOT gated on ``self.poro``: the porous species mode needs no Darcy module. Runs on every chemistry
        import (staging only -- numpy, no field writes); consumption happens in the init_python readiness
        gate after the prescribed fields are re-injected.
        """
        if "porous_R" in ckpt:
            self._porous_R_checkpoint = np.array(
                ckpt["porous_R"], dtype=np.float64)
        elif (getattr(self, "species_diffusion_form", "concentration")
                == "mass_fraction_porous" and logger is not None):
            # Legacy archive: the grown capacity cannot be restored, so the restart re-injects R from the
            # config default -- a state reset, not a faithful continuation; announce it.
            logger.warning(
                "  checkpoint lacks 'porous_R' (pre- archive): the "
                "mass_fraction_porous capacity R=eps*rho_g will be re-injected "
                "from the config default — any Route-A growth history is NOT "
                "restored and no longer matches the restored species inventory. "
                "Re-export with the current version for a faithful restart."
            )

    @staticmethod
    def find_latest_checkpoint(checkpoint_dir):
        """Find the latest readable checkpoint file in the directory.

        Delegates to :func:`LBM.util.checkpoint.find_latest_checkpoint` (step-number ordering, skips
        files truncated by a mid-write crash).
        """
        return find_latest_checkpoint(checkpoint_dir)

    def export_VTK_pyevtk(self):  # export to vtk in specified folder
        """Export `.vtr` using pyevtk and update `.pvd` list.

        Writes ``exportPath/name_t.vtr`` plus the cumulative ``exportPath/name.pvd``; call
        `set_vtk_path()` first to set ``exportPath``.
        """
        # 2D does this in both exporters; 3D used to rely on the app-level
        # `os.makedirs(exportPath)` alone, which a later `sampling.output_dir`
        # clear can undo when both sinks share one parent directory.
        os.makedirs(self.exportPath, exist_ok=True)
        filename = os.path.join(self.exportPath, self.name + "_" + str(self.tLattice))
        gridToVTK(
            filename,
            self.x,
            self.y,
            self.z,
            pointData=self.get_data_pyevtk(),
        )
        self.PVD.addVTK(self.tLattice * self.dt, os.path.basename(filename) + ".vtr")
        self.PVD.writePVD()

    def export_VTK_pyvista(self):  # export to vtk in specified folder
        """Export `.vts` using pyvista and update `.pvd` list.

        Writes ``exportPath/name_t.vts`` plus the cumulative ``exportPath/name.pvd``; call
        `set_vtk_path()` first to set ``exportPath``.
        """
        os.makedirs(self.exportPath, exist_ok=True)
        filename = os.path.join(self.exportPath, self.name + "_" + str(self.tLattice) + ".vts")
        grid = pv.StructuredGrid(self.meshX, self.meshY, self.meshZ)
        grid.point_data.update(self.get_data_pyvista())
        grid.save(filename)
        self.PVD.addVTK(self.tLattice * self.dt, os.path.basename(filename))
        self.PVD.writePVD()

    # (shared via SharedIOMixin) get_data_pyvista / get_data_pyevtk / export_variable
    def get_variable(self, t):
        """Collect user-registered variable callbacks; returns a dict including ``time``.

        Each callback is ``lambda self: (name, value)``.
        """
        res = {}
        res["time"] = t
        for func in self.GetVariableFunc:
            name, value = func(self)
            res[name] = value
        return res

    def check_python(self):
        """Scan all fields for NaN/Inf/abnormal values, report first failure."""

        t = self.time_lattice * self.dt
        step = self.tLattice

        # 1. density
        rho_np = self.rho.to_numpy()
        bad = np.isnan(rho_np) | np.isinf(rho_np)
        if np.any(bad):
            idx = np.argwhere(bad)[0]
            print(
                f"[NANCHECK t={t:.4f} step={step}] RHO: NaN/Inf at ({idx[0]},{idx[1]},{idx[2]}) v={rho_np[tuple(idx)]:.4e}"
            )
            return
        if np.max(rho_np) > 100 or np.min(rho_np) < 0:
            print(
                f"[NANCHECK t={t:.4f} step={step}] RHO: range [{np.min(rho_np):.3f}, {np.max(rho_np):.3f}]"
            )
            return

        # 2. velocity
        v_np = self.v.to_numpy()
        bad = np.isnan(v_np) | np.isinf(v_np)
        if np.any(bad):
            idx = np.argwhere(bad)[0]
            print(
                f"[NANCHECK t={t:.4f} step={step}] V: NaN/Inf at ({idx[0]},{idx[1]},{idx[2]}) comp={idx[3]} v={v_np[tuple(idx)]:.4e}"
            )
            return
        v_mag = np.sqrt(np.sum(v_np**2, axis=3))
        if np.max(v_mag) > 10:
            print(f"[NANCHECK t={t:.4f} step={step}] V: max speed {np.max(v_mag):.4f} LU")
            return

        # 3. TF
        if ti.static(self.temperature):
            TF_np = self.TF.get_physical_value(self.TF.S.to_numpy())
            bad = np.isnan(TF_np) | np.isinf(TF_np)
            if np.any(bad):
                idx = np.argwhere(bad)[0]
                print(
                    f"[NANCHECK t={t:.4f} step={step}] TF: NaN/Inf at ({idx[0]},{idx[1]},{idx[2]}) T={TF_np[tuple(idx)]:.4e}K"
                )
                return
            if np.max(TF_np) > 5000 or np.min(TF_np) < 0:
                print(
                    f"[NANCHECK t={t:.4f} step={step}] TF: range [{np.min(TF_np):.1f}, {np.max(TF_np):.1f}] K"
                )
                return

            # 4. TS
            TS_np = self.TS.get_physical_value(self.TS.S.to_numpy())
            bad = np.isnan(TS_np) | np.isinf(TS_np)
            if np.any(bad):
                idx = np.argwhere(bad)[0]
                print(
                    f"[NANCHECK t={t:.4f} step={step}] TS: NaN/Inf at ({idx[0]},{idx[1]},{idx[2]}) T={TS_np[tuple(idx)]:.4e}K"
                )
                return
            if np.max(TS_np) > 5000 or np.min(TS_np) < 0:
                print(
                    f"[NANCHECK t={t:.4f} step={step}] TS: range [{np.min(TS_np):.1f}, {np.max(TS_np):.1f}] K"
                )
                return

        # 5. species
        if ti.static(self.chemistry):
            for s_idx in range(len(self.species)):
                sp = self.species[s_idx]
                if sp.isInert:
                    continue
                S_np = sp.S.to_numpy()
                bad = np.isnan(S_np) | np.isinf(S_np)
                if np.any(bad):
                    idx = np.argwhere(bad)[0]
                    print(
                        f"[NANCHECK t={t:.4f} step={step}] SPECIES[{s_idx}]={sp.name}: NaN/Inf at ({idx[0]},{idx[1]},{idx[2]}) v={S_np[tuple(idx)]:.4e}"
                    )
                    return
                if np.max(S_np) > 1e6 or np.min(S_np) < -1000:
                    print(
                        f"[NANCHECK t={t:.4f} step={step}] SPECIES[{s_idx}]={sp.name}: range [{np.min(S_np):.3e}, {np.max(S_np):.3e}]"
                    )
                    return
            if self.inertSpecie is not None:
                inert_S = self.inertSpecie.S.to_numpy()
                bad = np.isnan(inert_S) | np.isinf(inert_S)
                if np.any(bad):
                    idx = np.argwhere(bad)[0]
                    print(
                        f"[NANCHECK t={t:.4f} step={step}] INERT={self.inertSpecie.name}: NaN/Inf at ({idx[0]},{idx[1]},{idx[2]}) v={inert_S[tuple(idx)]:.4e}"
                    )
                    return
                if np.min(inert_S) < -0.1:
                    print(
                        f"[NANCHECK t={t:.4f} step={step}] INERT={self.inertSpecie.name}: negative! min={np.min(inert_S):.4e}"
                    )
                    return

    @ti.func
    def check(self):
        pass
