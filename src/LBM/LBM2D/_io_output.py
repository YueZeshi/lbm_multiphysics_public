"""LBM2D output / export module (split from _io.py).

Role:
    LBM2DOutput: VTK/PVD and checkpoint writers plus runtime statistics
    queries. The input-side setters stay in _io.py; shared behaviour
    comes from SharedIOMixin.
Callers:
    __init__.py (base of the solver class); _io.py re-exports the name
    so a from ._io import of this class keeps working.
"""

import os
import sys
import warnings

import numpy as np
import pyvista as pv
import taichi as ti
from pyevtk.hl import gridToVTK

from ..util.checkpoint import atomic_savez, find_latest_checkpoint, validate_ckpt_shapes
from ..util.flag import (
    PORO_MODEL,
    STREAMING_MODEL,
)
from ._core import LBM2DBase


class LBM2DOutput(LBM2DBase):
    """User-facing 2D LBM output/query and export interface.
    """

    def get_min_T(self):
        """Return the minimum fluid temperature (physical units); -1 if the T module is off."""
        if self.temperature:
            self.min_T[None] = 1e10
            self.cal_min_T()
            return self.TF.get_physical_value(self.min_T[None])
        else:
            return -1

    def log_info(self):
        """Brief log string: `t(LU)`, `max|v|`, plus `T_min/T_max (K)` when T is enabled."""
        p = f"    t(LU)={self.tLattice} : Max velocity magnitude (LU) : {self.get_max_v():.7f}, "
        if self.temperature:
            p += f"Min temperature: {self.get_min_T():.7f} K, Max temperature : {self.get_max_T():.7f}"
        return p

    def export_snapshot(self, config):
        """Export a resumable state snapshot (legacy resume mechanism).
        """
        if not getattr(self, "snapshot_enabled", False):
            return
        self.export_checkpoint(self.snapshotPath)

    def export_checkpoint(self, checkpoint_dir):
        """Export complete solver state for checkpoint/restart.
        """
        os.makedirs(checkpoint_dir, exist_ok=True)
        path = os.path.join(checkpoint_dir, f"step_{self.tLattice:07d}.npz")
        data = {}

        data["tLattice"] = np.array([self.tLattice], dtype=np.int32)
        # Compatibility markers: import_checkpoint rejects (with a readable
        # error) a checkpoint written by another format or streaming mode;
        # legacy archives without these keys are accepted as before.
        data["ckpt_format"] = "LBM2D"
        data["streaming"] = np.array([int(self.streaming_model)], dtype=np.int8)
        data["even_step"] = self.even_step.to_numpy()
        self.sync_time_to_device()
        data["t"] = self.t.to_numpy()
        # 构型指纹（对齐 3D / ax）：`species_diffusion_form` 是 ti.static 编译期分支，
        # 且 concentration 存 g=S 而 mass_fraction 存 g=rho*Y **在同一批数组名下**
        # ⇒ 跨形式 restart 会按错误容量读回每个种群。旧存档无此键 = 沿用原行为。
        data["species_form"] = np.array([str(getattr(self, "species_diffusion_form",
                                                       "concentration"))])

        # core flow fields
        # 稀疏安全：挂 _cell_root 的场经 _logical_arr 裁剪到逻辑形状 ⇒ checkpoint
        # 与稠密存档互 oper，且不被 padding 污染。
        data["rho"] = self._logical_arr(self.rho)
        data["drho"] = self._logical_arr(self.drho)
        data["solid"] = self.solid.to_numpy()
        # velocity: Vector.field(3) -> (nx, ny, nz, 3)
        data["v"] = self._logical_arr(self.v)

        # D2Q9 distribution: save SOA components for reliable i/o. s.f / s.F are
        # SOA views over f_comp / F_comp (no dense AOS mirror), so no export-time
        # sync kernel is needed. SLBM has no f (macroscopic ρ,u only) — save its
        # velocity instead.
        if hasattr(self, "f"):
            # Ping-pong (opt-in) leaves the latest streamed state in the other
            # buffer; normalize first so the view/checkpoint is canonical.
            self.flow.ab_normalize()
            f_np = self.f.to_numpy()  # (nx, ny, nz, 9) SOA view，无 padding
            for k in range(9):
                data[f"f_{k}"] = f_np[:, :, :, k]

        if self.streaming_model == STREAMING_MODEL.AB and hasattr(self, "F"):
            F_np = self.F.to_numpy()  # SOA view over F_comp
            for k in range(9):
                data[f"F_{k}"] = F_np[:, :, :, k]

        # SLBM macroscopic velocity carried between steps
        if hasattr(self, "u_slbm"):
            data["u_slbm"] = self._logical_arr(self.u_slbm)

        # ET (Esoteric Pull): start-of-half snapshots of the first interior
        # layer — the post-restart first half-step's clamp reads need them.
        if hasattr(self, "_et_strip_x0"):
            data["et_strip_x0"] = self._et_strip_x0.to_numpy()
            data["et_strip_x1"] = self._et_strip_x1.to_numpy()
            data["et_strip_y0"] = self._et_strip_y0.to_numpy()
            data["et_strip_y1"] = self._et_strip_y1.to_numpy()

        data["flow_error_int"] = self.flow_error_int.to_numpy()
        data["v_BC"] = self.v_BC.to_numpy()
        data["rho_BC"] = self.rho_BC.to_numpy()
        data["flow_BC"] = self.flow_BC.to_numpy()
        data["flow_kp"] = self.flow_kp.to_numpy()
        data["flow_ki"] = self.flow_ki.to_numpy()
        data["conv_speed"] = self.conv_speed.to_numpy()
        data["conv_cfl"] = self.conv_cfl.to_numpy()
        data["conv_alpha"] = self.conv_alpha.to_numpy()

        if self.temperature:
            for tag, scalar in [("TF", self.TF), ("TS", self.TS)]:
                data[f"{tag}_S"] = scalar.S.to_numpy()
                data[f"{tag}_dS"] = scalar.dS.to_numpy()
                if not scalar.fix:
                    # The kernels stream `g_comp`/`G_comp` (SOA, 2-D per direction);
                    # the dense `g`/`G` vector field is only a per-step snapshot for
                    # the mass-fraction BC, so it reads all zeros between steps.
                    # Archiving it lost the whole scalar distribution on a restart
                    # (and its (nx, ny, nz) slice did not even match the 2-D field
                    # shape on import). Archive the live copy; the legacy path is
                    # kept for objects that never got the SOA fields.
                    if getattr(scalar, "g_comp", None) is not None:
                        for k in range(5):
                            data[f"{tag}_g_{k}"] = np.ascontiguousarray(
                                scalar.g_comp[k].to_numpy()
                            )
                        if (self.streaming_model == STREAMING_MODEL.AB
                                and getattr(scalar, "G_comp", None) is not None):
                            for k in range(5):
                                data[f"{tag}_G_{k}"] = np.ascontiguousarray(
                                    scalar.G_comp[k].to_numpy()
                                )
                    else:
                        g_np = scalar.g.to_numpy()  # (nx, ny, nz, 5)
                        for k in range(5):
                            data[f"{tag}_g_{k}"] = g_np[:, :, :, k]
                        if (self.streaming_model == STREAMING_MODEL.AB
                                and hasattr(scalar, "G")):
                            G_np = scalar.G.to_numpy()
                            for k in range(5):
                                data[f"{tag}_G_{k}"] = G_np[:, :, :, k]
            data["rhos"] = self.rhos.to_numpy()
            # rhos_ref = the t=0 apparent density the tabulated solid conductivity was
            # paired with; it is the denominator of `thermalDiff: derived`
            # (common/_thermal_base.py::solid_diff_coefficient). Seeded only by the config
            # path (set_porous_solid / set_solid_density) and runner._load_initial skips the
            # config on a restart (src/LBM/run/runner.py:344-366) -- without this key the
            # field comes back 0 and max(0, tol) freezes solid conduction (3D fix 2026-11-21).
            if getattr(self, "rhos_ref", None) is not None:
                data["rhos_ref"] = self._logical_arr(self.rhos_ref)
            data["rho1"] = self.rho1.to_numpy()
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
            data["TS_exchangeCoef"] = self.TS.exchangeCoef.to_numpy()
            data["TS_exchangeSurface"] = self.TS.exchangeSurface.to_numpy()
            data["TS_emissivity"] = self.TS.emissivity.to_numpy()
            if self.radiation:
                data["TS_Tambient"] = self.TS.Tambient.to_numpy()
                data["TS_radiation_surface"] = self.TS.radiation_surface.to_numpy()
                # 气相专属辐射表面入档（对齐 3D）。旧 checkpoint 没有这个键 →
                # 缺失即全零（= 从未设过 fluidExchangeSurface），与加载期一致。
                data["TS_fluid_radiation_surface"] = (
                    self.TS.fluid_radiation_surface.to_numpy()
                )

        if self.chemistry:
            data["chemistry_field_delay"] = self.chemistry_field_delay.to_numpy()
            for sp in self.species:
                data[f"specie_{sp.name}_S"] = sp.S.to_numpy()
                data[f"specie_{sp.name}_dS"] = sp.dS.to_numpy()
                if not sp.fix:
                    # Same defect the temperature branch had: the kernels stream
                    # `g_comp`/`G_comp`, while the dense mirror `g` reads all zeros between
                    # steps in 2D. Archiving the mirror lost every gas species distribution
                    # on restart (the resumed run then regrew tar/syngas from ~0). Archive
                    # the live SOA copy; keep the legacy path for objects without it.
                    if getattr(sp, "g_comp", None) is not None:
                        for k in range(5):
                            data[f"specie_{sp.name}_g_{k}"] = np.ascontiguousarray(
                                sp.g_comp[k].to_numpy()
                            )
                        if (self.streaming_model == STREAMING_MODEL.AB
                                and getattr(sp, "G_comp", None) is not None):
                            for k in range(5):
                                data[f"specie_{sp.name}_G_{k}"] = np.ascontiguousarray(
                                    sp.G_comp[k].to_numpy()
                                )
                    else:
                        g_np = sp.g.to_numpy()  # (nx, ny, nz, 5)
                        for k in range(5):
                            data[f"specie_{sp.name}_g_{k}"] = g_np[:, :, :, k]
                        if self.streaming_model == STREAMING_MODEL.AB and hasattr(sp, "G"):
                            G_np = sp.G.to_numpy()
                            for k in range(5):
                                data[f"specie_{sp.name}_G_{k}"] = G_np[:, :, :, k]

        if self.poro:
            data["coefDarcy"] = self.coefDarcy.to_numpy()
            data["coefForchheimer"] = self.coefForchheimer.to_numpy()
            # `poro_model` 是 ti.static 编译期分支（`_flow.py` 的 darcy_force 与
            # SLBM 阻力两处），不随 coef 场恢复：restart 会话若配置无 porousMedia
            # 节，`load_porous_config` 早退，poro_model 停在 SPHERICAL 默认 ⇒
            # **静默换阻力模型**。缺键 = 旧存档，沿用原行为但**显式警告**。
            data["poro_model"] = np.array([int(self.poro_model)], dtype=np.int8)

        # write (atomic: a crash mid-write must not corrupt the latest
        #    checkpoint — it is exactly the one a restart would pick) --
        atomic_savez(path, **data)
        return path

    def import_checkpoint(self, path, config, logger):
        """Restore solver state from a ``.npz`` checkpoint file.

        Symmetric with :meth:`export_checkpoint`: reads the archive, writes each
        ti.field via ``from_numpy`` and sets ``tLattice``. Compatibility
        (format/streaming markers, core-field shapes) is verified *before* any
        field write, producing a readable ``ValueError`` instead of a deep
        Taichi assertion.
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"Checkpoint not found: {path}")

        ckpt = np.load(path)
        logger.info(f"Restoring from checkpoint: {os.path.basename(path)}")

        validate_ckpt_shapes(
            ckpt,
            {
                # checkpoint 存**逻辑形状**（_logical_arr）；稀疏场的 .shape
                # 含块 padding，故按逻辑域校验，导入经 _from_np_padded 补零。
                "rho": (self.nx, self.ny, self.nz),
                "solid": (self.nx, self.ny, self.nz),
                "v": (self.nx, self.ny, self.nz, 3),
            },
            path,
        )

        # Section loaders keep the original key order exactly .
        self._ckpt_load_metadata(ckpt)
        self._ckpt_load_flow(ckpt)
        self._ckpt_load_bc_state(ckpt)
        if self.temperature:
            self._ckpt_load_temperature(ckpt)
        if self.chemistry:
            self._ckpt_load_chemistry(ckpt)
        if self.poro:
            self._ckpt_load_poro(ckpt)
        # Restored after the poro block so a pre- 2026-11-21 archive without the key can fall
        # back to the density that block just restored (see the export-site comment).
        if getattr(self, "rhos_ref", None) is not None:
            if "rhos_ref" in ckpt:
                self.rhos_ref.from_numpy(np.ascontiguousarray(ckpt["rhos_ref"], dtype=np.float32))
            elif getattr(self, "rhos", None) is not None:
                # rhos only exists with isPoro, so a flow-only 2D archive legitimately has
                # neither key: only the porous case has a density to freeze on.
                self.rhos_ref.from_numpy(
                    np.ascontiguousarray(self._logical_arr(self.rhos), dtype=np.float32)
                )
                logger.warning(
                    "  checkpoint has no 'rhos_ref' (pre- 2026-11-21 archive): freezing the "
                    "apparent solid density at the value this checkpoint restored. thermalDiff: "
                    "derived will under-conduct slightly; re-run from t=0 for an exact book."
                )

        ckpt.close()
        logger.info(f"Checkpoint restored at t(LU)={self.tLattice}")

    def _ckpt_load_metadata(self, ckpt):
        """Restore tLattice / even_step / t from the checkpoint archive."""
        self.tLattice = int(ckpt["tLattice"][0])
        if "ckpt_format" in ckpt and str(ckpt["ckpt_format"]) != "LBM2D":
            raise ValueError(
                f"Checkpoint was written by {str(ckpt['ckpt_format'])}, "
                f"but this solver is LBM2D: {getattr(self, 'name', '')}"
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
        """稀疏安全：solid 先恢复（激活模板）→ 预激活物化块 →
        pad 恢复宏量 → f_comp 回填（分布级 restart 真实生效）。"""
        self.solid.from_numpy(ckpt["solid"])
        if getattr(self, "sparse_grid", False):
            # 稀疏恢复：from_numpy 的写入会物化块 ⇒ 改走 staging 稠密数组 →
            # restore_sparse_flow 内核（只遍历已物化块），并同步回填 f_comp/F_comp。
            self._activate_fluid_blocks()
            logical = (self.nx, self.ny, self.nz)
            f_log = np.stack([ckpt[f"f_{k}"] for k in range(9)], axis=-1)
            F_log = (np.stack([ckpt[f"F_{k}"] for k in range(9)], axis=-1)
                     if self.streaming_model == STREAMING_MODEL.AB and "F_0" in ckpt
                     else np.zeros(logical + (9,), dtype=np.float32))
            rho_s = ti.field(float, shape=logical)
            drho_s = ti.field(float, shape=logical)
            v_s = ti.Vector.field(3, float, shape=logical)
            f_s = ti.Vector.field(9, float, shape=logical)
            F_s = ti.Vector.field(9, float, shape=logical)
            rho_s.from_numpy(np.ascontiguousarray(ckpt["rho"], dtype=np.float32))
            drho_s.from_numpy(np.ascontiguousarray(ckpt["drho"], dtype=np.float32))
            v_s.from_numpy(np.ascontiguousarray(ckpt["v"], dtype=np.float32))
            f_s.from_numpy(np.ascontiguousarray(f_log, dtype=np.float32))
            F_s.from_numpy(np.ascontiguousarray(F_log, dtype=np.float32))
            self.restore_sparse_flow(rho_s, drho_s, v_s, f_s, F_s)
            if hasattr(self, "f"):
                self.f.from_numpy(f_log)  # SOA view -> f_comp（逻辑→padding）
            if self.streaming_model == STREAMING_MODEL.AB and hasattr(self, "F"):
                self.F.from_numpy(F_log)  # SOA view -> F_comp
        else:
            self._from_np_padded(self.rho, ckpt["rho"])
            self._from_np_padded(self.drho, ckpt["drho"])
            self._from_np_padded(self.v, ckpt["v"])
            if hasattr(self, "f"):
                f_np = np.stack([ckpt[f"f_{k}"] for k in range(9)], axis=-1)
                self.f.from_numpy(f_np)  # SOA view -> f_comp
                # 2D f_comp 是 (nx, ny) 2D 场，组件数组压掉 z 轴（幂等）
                for k in range(9):
                    self.f_comp[k].from_numpy(np.ascontiguousarray(f_np[:, :, 0, k]))
            if self.streaming_model == STREAMING_MODEL.AB and hasattr(self, "F"):
                F_np = np.stack([ckpt[f"F_{k}"] for k in range(9)], axis=-1)
                self.F.from_numpy(F_np)  # SOA view -> F_comp（替代 _ckpt_restore_stacked）
                if hasattr(self, "F_comp"):
                    # 显式逐分量写回（幂等）
                    for k in range(9):
                        self.F_comp[k].from_numpy(np.ascontiguousarray(F_np[:, :, 0, k]))
        if hasattr(self, "u_slbm") and "u_slbm" in ckpt:
            self._from_np_padded(self.u_slbm, ckpt["u_slbm"])
        if hasattr(self, "_et_strip_x0") and "et_strip_x0" in ckpt:
            self._et_strip_x0.from_numpy(ckpt["et_strip_x0"])
            self._et_strip_x1.from_numpy(ckpt["et_strip_x1"])
            self._et_strip_y0.from_numpy(ckpt["et_strip_y0"])
            self._et_strip_y1.from_numpy(ckpt["et_strip_y1"])

    def _ckpt_load_bc_state(self, ckpt):
        self.flow_error_int.from_numpy(ckpt["flow_error_int"])
        self.v_BC.from_numpy(ckpt["v_BC"])
        self.rho_BC.from_numpy(ckpt["rho_BC"])
        self.flow_BC.from_numpy(ckpt["flow_BC"])
        self.flow_kp.from_numpy(ckpt["flow_kp"])
        self.flow_ki.from_numpy(ckpt["flow_ki"])
        self.conv_speed.from_numpy(ckpt["conv_speed"])
        self.conv_cfl.from_numpy(ckpt["conv_cfl"])
        self.conv_alpha.from_numpy(ckpt["conv_alpha"])

    def _ckpt_load_temperature(self, ckpt):
        """Restore TF/TS scalar fields, ramp schedules and exchange fields."""
        for tag, scalar in [("TF", self.TF), ("TS", self.TS)]:
            scalar.S.from_numpy(ckpt[f"{tag}_S"])
            scalar.dS.from_numpy(ckpt[f"{tag}_dS"])
            self._ckpt_restore_scalar_gG(ckpt, f"{tag}_", scalar, 5)
        self.rhos.from_numpy(ckpt["rhos"])
        self.rho1.from_numpy(ckpt["rho1"])
        self.min_T.from_numpy(ckpt["min_T"])
        self.max_T.from_numpy(ckpt["max_T"])
        self.TF_delay.from_numpy(ckpt["TF_delay"])
        self.TS_delay.from_numpy(ckpt["TS_delay"])
        # The step loop gates on the host mirrors (one device read per step is
        # ~120 µs); a restore bypasses set_TF_delay/set_TS_delay, so re-sync them.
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
            # 旧 checkpoint 无此键：气相份额按全零恢复，等价于从未配置。
            if "TS_fluid_radiation_surface" in ckpt:
                self.TS.fluid_radiation_surface.from_numpy(
                    ckpt["TS_fluid_radiation_surface"]
                )

    def _ckpt_load_chemistry(self, ckpt):
        """Restore species scalar fields and distributions."""
        self.chemistry_field_delay.from_numpy(ckpt["chemistry_field_delay"])
        for sp in self.species:
            sp.S.from_numpy(ckpt[f"specie_{sp.name}_S"])
            sp.dS.from_numpy(ckpt[f"specie_{sp.name}_dS"])
            self._ckpt_restore_scalar_gG(ckpt, f"specie_{sp.name}_", sp, 5)

    def _ckpt_load_poro(self, ckpt):
        """Restore porous-media coefficient fields + the compile-time model.

        ``poro_model`` cannot come back from a coefficient field: it selects the
        ``ti.static`` branch in ``_flow.py``'s ``darcy_force`` and in the SLBM
        drag, so keeping the config-derived (or defaulted) SPHERICAL value would
        silently run a different resistance law than the one that produced the
        archive. Same policy as LBM3D: a restart session that never derived a
        model adopts the archived one, and an explicit conflict raises. Must land
        before the first ``step()`` — kernels are JIT-lazy, so this assignment
        decides the branch.
        """
        if "poro_model" in ckpt:
            stored = int(np.asarray(ckpt["poro_model"]).reshape(-1)[0])
            if stored != int(self.poro_model):
                if int(self.poro_model) == int(PORO_MODEL.SPHERICAL):
                    # No porousMedia section in this session: trust the archive,
                    # it came from an explicit configuration.
                    self.poro_model = PORO_MODEL(stored)
                else:
                    raise ValueError(
                        f"Checkpoint porous model {PORO_MODEL(stored).name} "
                        f"conflicts with configured {self.poro_model.name}: "
                        "the drag kernel is compiled from this value and cannot "
                        "be silently switched — restart with the original "
                        "porousModel configuration"
                    )
        else:
            warnings.warn(
                "checkpoint has no poro_model marker (pre- archive): "
                "the drag model stays at the config-derived value "
                f"({self.poro_model.name}) — verify it matches the archive",
                RuntimeWarning,
                stacklevel=2,
            )
        self.coefDarcy.from_numpy(ckpt["coefDarcy"])
        self.coefForchheimer.from_numpy(ckpt["coefForchheimer"])

    @staticmethod
    def find_latest_checkpoint(checkpoint_dir):
        """Find the latest readable checkpoint in ``checkpoint_dir``.
        """
        return find_latest_checkpoint(checkpoint_dir)

    def export_VTK_pyevtk(self):  # Export as VTK to specified folder
        """Export `.vtr` via pyevtk and update the `.pvd` list.
        """
        os.makedirs(self.exportPath, exist_ok=True)
        filename = os.path.join(self.exportPath, self.name + "_" + str(self.tLattice))
        gridToVTK(
            filename,
            self.x,
            self.y,
            self.z,
            # cellData={"pressure": pressure},
            pointData=self.get_data_pyevtk(),
        )
        self.PVD.addVTK(self.tLattice * self.dt, os.path.basename(filename) + ".vtr")
        self.PVD.writePVD()

    def export_VTK_pyvista(self):  # Export as VTK to specified folder
        """Export `.vts` via pyvista and update the `.pvd` list.
        """
        os.makedirs(self.exportPath, exist_ok=True)
        filename = os.path.join(self.exportPath, self.name + "_" + str(self.tLattice) + ".vts")
        grid = pv.StructuredGrid(self.meshX, self.meshY, self.meshZ)
        grid.point_data.update(self.get_data_pyvista())
        grid.save(filename)
        self.PVD.addVTK(self.tLattice * self.dt, os.path.basename(filename))
        self.PVD.writePVD()

    def get_variable(self, t):
        """Collect user-registered variable callbacks into a dict.
        """
        res = {}
        res["time"] = t
        for func in self.GetVariableFunc:
            name, value = func(self)
            res[name] = value
        return res

    def _dump_fields(self, idx, tag):

        old_path = self.exportPath
        crash_path = old_path + "_crash_step"
        os.makedirs(crash_path, exist_ok=True)
        self.exportPath = crash_path
        self.PVD.exportPath = crash_path
        self.export_VTK_pyvista()
        self.exportPath = old_path
        self.PVD.exportPath = old_path
        print(f"[NANCHECK] VTK snapshot saved to: {crash_path}")
        x, y, z = int(idx[0]), int(idx[1]), int(idx[2])
        t = self.time_lattice * self.dt
        print(f"\n===== NANCHECK CRASH at t={t:.4f} step={self.tLattice} ({tag}) =====")
        print(f"Grid position: ({x}, {y}, {z})")
        print(f"  solid[{x},{y},{z}] = {self.solid[x, y, z]:.4f}")
        print(f"  rho [{x},{y},{z}] = {self.rho[x, y, z]:.6e}")
        v = self.v[x, y, z]
        print(
            f"  v   [{x},{y},{z}] = ({v[0]:.6e}, {v[1]:.6e}, {v[2]:.6e})  |v|={np.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2):.6e}"
        )
        if ti.static(self.temperature):
            tf_phys = self.TF.get_physical_value(self.TF.S[x, y, z])
            ts_phys = self.TS.get_physical_value(self.TS.S[x, y, z])
            print(f"  TF  [{x},{y},{z}] = {tf_phys:.6e} K  (S={self.TF.S[x, y, z]:.6e})")
            print(f"  TS  [{x},{y},{z}] = {ts_phys:.6e} K  (S={self.TS.S[x, y, z]:.6e})")
            print(f"  TF.dS [{x},{y},{z}] = {self.TF.dS[x, y, z]:.6e}")
            print(f"  TS.dS [{x},{y},{z}] = {self.TS.dS[x, y, z]:.6e}")
        if ti.static(self.chemistry):
            for sp in self.species:
                S_val = sp.S[x, y, z]
                dS_val = sp.dS[x, y, z] if not sp.fix else 0.0
                tag_inert = " (inert)" if sp.isInert else ""
                tag_state = " [FIX]" if sp.fix else ""
                print(f"  {sp.name}{tag_inert}{tag_state} S={S_val:.6e}  dS={dS_val:.6e}")
            if self.inertSpecie is not None:
                inv = self.inertSpecie.S[x, y, z]
                print(f"  (inert sum check: 1-sum(others) = {inv:.6e})")
        print("========================================\n")
        sys.exit(1)

    def check_python(self):
        """Scan all fields for NaN/Inf/abnormal values, report first failure."""
        # Scan every 10 steps (avoid frequent GPU→CPU copy blocking the pipeline)
        if self.tLattice % 100 != 0:
            return

        _ = self.time_lattice * self.dt
        step = self.tLattice

        rho_np = self.rho.to_numpy()
        bad = np.isnan(rho_np) | np.isinf(rho_np)

        if np.any(bad):
            idx = np.argwhere(bad)[0]
            print(
                f"[NANCHECK step={step}] RHO: NaN/Inf at ({idx[0]},{idx[1]},{idx[2]}) v={rho_np[tuple(idx)]:.4e}"
            )
            self._dump_fields(idx, "RHO_NaN")
        if np.max(rho_np) > 100 or np.min(rho_np) < 0:
            idx = np.argwhere(rho_np == np.max(rho_np))[0]
            print(f"[NANCHECK step={step}] RHO: range [{np.min(rho_np):.3f}, {np.max(rho_np):.3f}]")
            self._dump_fields(idx, "RHO_range")

        v_np = self.v.to_numpy()
        bad = np.isnan(v_np) | np.isinf(v_np)
        if np.any(bad):
            idx = np.argwhere(bad)[0]
            print(
                f"[NANCHECK step={step}] V: NaN/Inf at ({idx[0]},{idx[1]},{idx[2]}) comp={idx[3]} v={v_np[tuple(idx)]:.4e}"
            )
            self._dump_fields(idx[:3], "V_NaN")
        v_mag = np.sqrt(np.sum(v_np**2, axis=3))
        if np.max(v_mag) > 10:
            idx = np.argwhere(v_mag == np.max(v_mag))[0]
            print(
                f"[NANCHECK step={step}] V: max speed {np.max(v_mag):.4f} LU at ({idx[0]},{idx[1]},{idx[2]})"
            )
            self._dump_fields(idx, "V_range")

        if ti.static(self.temperature):
            TF_np = self.TF.get_physical_value(self.TF.S.to_numpy())
            bad = np.isnan(TF_np) | np.isinf(TF_np)
            if np.any(bad):
                idx = np.argwhere(bad)[0]
                print(
                    f"[NANCHECK step={step}] TF: NaN/Inf at ({idx[0]},{idx[1]},{idx[2]}) T={TF_np[tuple(idx)]:.4e}K"
                )
                self._dump_fields(idx, "TF_NaN")
            if np.max(TF_np) > 5000 or np.min(TF_np) < 0:
                idx = (
                    np.argwhere(TF_np == np.max(TF_np))[0]
                    if np.max(TF_np) > 5000
                    else np.argwhere(TF_np == np.min(TF_np))[0]
                )
                print(
                    f"[NANCHECK step={step}] TF: range [{np.min(TF_np):.1f}, {np.max(TF_np):.1f}] K"
                )
                self._dump_fields(idx, "TF_range")

            TS_np = self.TS.get_physical_value(self.TS.S.to_numpy())
            bad = np.isnan(TS_np) | np.isinf(TS_np)
            if np.any(bad):
                idx = np.argwhere(bad)[0]
                print(
                    f"[NANCHECK step={step}] TS: NaN/Inf at ({idx[0]},{idx[1]},{idx[2]}) T={TS_np[tuple(idx)]:.4e}K"
                )
                self._dump_fields(idx, "TS_NaN")
            if np.max(TS_np) > 5000 or np.min(TS_np) < 0:
                idx = (
                    np.argwhere(TS_np == np.max(TS_np))[0]
                    if np.max(TS_np) > 5000
                    else np.argwhere(TS_np == np.min(TS_np))[0]
                )
                print(
                    f"[NANCHECK step={step}] TS: range [{np.min(TS_np):.1f}, {np.max(TS_np):.1f}] K"
                )
                self._dump_fields(idx, "TS_range")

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
                        f"[NANCHECK step={step}] SPECIES[{s_idx}]={sp.name}: NaN/Inf at ({idx[0]},{idx[1]},{idx[2]}) v={S_np[tuple(idx)]:.4e}"
                    )
                    self._dump_fields(idx, f"SPEC_{sp.name}_NaN")
                if np.max(S_np) > 1e6 or np.min(S_np) < -1000:
                    idx = (
                        np.argwhere(S_np == np.max(S_np))[0]
                        if np.max(S_np) > 1e6
                        else np.argwhere(S_np == np.min(S_np))[0]
                    )
                    print(
                        f"[NANCHECK step={step}] SPECIES[{s_idx}]={sp.name}: range [{np.min(S_np):.3e}, {np.max(S_np):.3e}]"
                    )
                    self._dump_fields(idx, f"SPEC_{sp.name}_range")
            if self.inertSpecie is not None:
                inert_S = self.inertSpecie.S.to_numpy()
                bad = np.isnan(inert_S) | np.isinf(inert_S)
                if np.any(bad):
                    idx = np.argwhere(bad)[0]
                    print(
                        f"[NANCHECK step={step}] INERT={self.inertSpecie.name}: NaN/Inf at ({idx[0]},{idx[1]},{idx[2]}) v={inert_S[tuple(idx)]:.4e}"
                    )
                    self._dump_fields(idx, f"INERT_{self.inertSpecie.name}_NaN")
                if np.min(inert_S) < -0.1:
                    idx = np.argwhere(inert_S == np.min(inert_S))[0]
                    print(
                        f"[NANCHECK step={step}] INERT={self.inertSpecie.name}: negative! min={np.min(inert_S):.4e} at ({idx[0]},{idx[1]},{idx[2]})"
                    )
                    self._dump_fields(idx, f"INERT_{self.inertSpecie.name}_neg")

    @ti.kernel
    def check_kernel(self):
        pass

    @ti.func
    def check(self):
        pass
