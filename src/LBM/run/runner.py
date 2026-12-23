"""仿真运行器 — YAML 驱动的统一入口。

SimulationRunner(config, logger).run(mode) 封装配置加载/求解器设置/运行循环：
mode="production" 完整 FE 仿真，mode="verify" 轻量诊断（无 VTK），mode="restart" 从
checkpoint 续算（与 production 同一条循环）。app.py 保留所有 load_* 函数作为单一来源。
"""

import json
import logging
import time
from typing import Any

import numpy as np

from ..app import (
    execute_sampling,
    load_boundary_conditions,
    load_geometry,
    load_initial_conditions,
    load_time_and_output_control,
    setup_sampling,
)
from ..config._config_loader import (
    apply_aa_wall_closure,
    finalize_solid_gas_interface,
    initialize_lbm_solver,
    load_axis_closures,
    load_basic_config,
    load_chemical_properties,
    load_flow_properties,
    load_module_config,
    load_mrt_config,
    load_porous_config,
    load_radiation_properties,
    load_space_config,
    load_thermal_properties,
    load_time_config,
    normalise_numeric_strings,
)
from ..util.flag import STREAMING_MODEL
from .thermal_guard import ThermalWatchdog


def _get_physical_value(lb: Any, field: Any) -> Any:
    if hasattr(field, "get_physical_value"):
        return field.get_physical_value(field.S.to_numpy())
    return field.to_numpy()



# 温度诊断连续失败熔断：warning + 计数，超过阈值后跳过后续读取（避免日志洪水）。
_TEMP_DIAG_FAIL_STREAK = 0
_TEMP_DIAG_MAX_CONSECUTIVE_FAILS = 5


def _species_mass_totals(lb: Any) -> tuple[float, float]:
    """分相质量合计 (solid, gas)：FIX 物种 S 是固相密度 [kg/m³]；非 FIX 物种 3D 用 raw_S
    （绝对浓度，S 是 Yall 归一化分数）、2D 用 S·rho（S=phi/rho）。混合相加的 "Mass
    conservation" 是假守恒，分相后各组内才可守恒。"""
    use_raw = getattr(lb, "use_raw_S", False)
    rho_arr = lb.rho.to_numpy() if not use_raw else None
    solid_m = 0.0
    gas_m = 0.0
    for sp in lb.species:
        if getattr(sp, "fix", False):
            solid_m += float(sp.S.to_numpy().sum())
        else:
            if use_raw:
                raw = getattr(sp, "raw_S", None)
                arr = sp.S.to_numpy() if raw is None else raw.to_numpy()
                gas_m += float(arr.sum())
            else:
                gas_m += float((sp.S.to_numpy() * rho_arr).sum())
    return solid_m, gas_m


def _read_center_temperature(lb: Any, logger: logging.Logger) -> float | None:
    """读取中心点温度；失败返回 None 并累计连续失败，达阈值时熔断（一次 error 后跳过
    后续读取），成功则重置计数。"""
    global _TEMP_DIAG_FAIL_STREAK
    if _TEMP_DIAG_FAIL_STREAK >= _TEMP_DIAG_MAX_CONSECUTIVE_FAILS:
        return None
    try:
        if len(lb.TF.S.shape) == 3:
            T_c = lb.TF.get_physical_value(float(lb.TF.S[lb.nx // 2, lb.ny // 2, 0]))
        else:
            T_c = lb.TF.get_physical_value(float(lb.TF.S[lb.nx // 2, lb.ny // 2]))
    except Exception as e:
        _TEMP_DIAG_FAIL_STREAK += 1
        if _TEMP_DIAG_FAIL_STREAK >= _TEMP_DIAG_MAX_CONSECUTIVE_FAILS:
            logger.error(
                "温度诊断连续失败 %d 次, 跳过后续温度读取 (熔断)。最后错误: %s",
                _TEMP_DIAG_FAIL_STREAK, e,
            )
        else:
            logger.warning(
                "温度诊断失败 (连续 %d 次): %s", _TEMP_DIAG_FAIL_STREAK, e
            )
        return None
    _TEMP_DIAG_FAIL_STREAK = 0
    return T_c


def _print_diagnostic(lb: Any, step: int, dt: float, logger: logging.Logger) -> bool:
    if hasattr(lb, "has_nan_v") and lb.has_nan_v() > 0:
        logger.error("❌ NaN in velocity field at step %d!", step)
        return False

    if hasattr(lb, "get_max_v"):
        u_max = float(lb.get_max_v())
    else:
        v = lb.v.to_numpy()
        if np.any(~np.isfinite(v)):
            logger.error("❌ NaN in velocity field at step %d!", step)
            return False
        u_max = float(np.max(np.abs(v[..., 0])))
    parts = [f"step {step:7d}: u_max={u_max:.5f}"]

    if getattr(lb, "temperature", False):
        T_c = _read_center_temperature(lb, logger)
        if T_c is not None:
            parts.append(f"T_c={T_c:.0f}K")

    if getattr(lb, "chemistry", False):
        masses = {}
        total = 0.0
        for sp in lb.species:
            if hasattr(lb, "sum_field"):
                m = float(lb.sum_field(sp.S))
            else:
                m = float(sp.S.to_numpy().sum())
            masses[sp.name] = m
            total += m
        parts.append("  ".join(f"{k}={v:.1f}" for k, v in masses.items()))
        if hasattr(lb, "mass0_groups"):
            # 分相守恒（混合 total 的百分比是假守恒，见 _species_mass_totals）
            try:
                s_now, g_now = _species_mass_totals(lb)
                s0, g0 = lb.mass0_groups
                parts.append(
                    f"solid={s_now:.1f} [{100.0 * s_now / s0:.2f}%] "
                    f"gas={g_now:.1f} [{100.0 * g_now / g0:.2f}%]"
                )
            except Exception:
                pass

    logger.info("  ".join(parts))
    return True




class SimulationRunner:
    """YAML 驱动的仿真运行器。

    `run(mode=...)` 是唯一入口；`steady_state_check_interval` 为 0 表示不做稳态检测。"""

    def __init__(
        self,
        config: dict,
        logger: logging.Logger,
    ):
        self.config = config
        self.logger = logger
        self.lb: Any = None
        self.dpm: Any = None
        self.dem: Any = None
        self.dem_checkpoint = None
        self.dpm_start = "after-steady"   # after-steady | with-flow
        self.dpm_duration = 1.0           # s, DPM tracking phase length
        self._dpm_phase_done = False
        self.dim: Any = None
        self.streaming_model: Any = None
        self.samplers: list[dict[str, Any]] = []
        self.ramps: list[tuple[Any, ...]] = []
        self._t_start = 0.0

        self.steady_state_enabled = False
        self.steady_state_check_interval = 0  # lattice steps between checks
        self.steady_state_velocity_tol = 1e-6
        self.steady_state_T_tol = 0.01
        self._ss_step_at_last_check = 0
        self._ss_last_u_max: float | None = None
        self._ss_last_T_max: float | None = None
        self._ss_converged = False

        # 运行期温度看门狗（R92）。注入点留给门：默认真读传感器，测试可塞假 reader。
        self.thermal_watchdog = ThermalWatchdog()

    def _thermal_stop_reason(self) -> str | None:
        """`None` = 继续跑。看门狗自己按 WATCH_INTERVAL_S 节流，这里每步调用是廉价的。"""
        if self.thermal_watchdog is None:
            return None
        try:
            return self.thermal_watchdog.poll()
        except Exception:  # pragma: no cover - 传感器永远不该杀掉一条正在跑的腿
            self.logger.debug("thermal watchdog poll failed", exc_info=True)
            return None


    def run(self, mode: str = "production", restart_path: str | None = None, slbm: bool = False) -> bool | None:
        """统一入口。

        mode: "production" | "verify" | "restart"；restart_path 给出时先恢复 checkpoint
        再继续（production/verify 也接受）。slbm 强制 SLBM 模式。"""
        self._t_start = time.time()
        self.mode = mode
        self._load_all(slbm)

        if mode == "verify":
            return self._run_verify(restart_path)
        elif mode == "restart":
            # restart 与 production 共用同一条运行循环（两份拷贝会漂移：restart 侧
            # 缺 MLUPS/耗时/进度钩子）；区别仅在起点从 checkpoint 恢复场状态。
            self._run_production(restart_path)
            return True
        else:
            self._run_production(restart_path)
            return None


    def _load_all(self, slbm: bool = False) -> None:
        cfg = self.config
        log = self.logger

        # YAML 1.1 resolver 陷阱：无符号指数的科学计数（`1.0e10`）会解析成字符串，下游
        # 算术才爆（vtk.interval 即一例）；加载入口统一归一化（幂等，纯整数字符串保持）。
        cfg, n_num = normalise_numeric_strings(cfg)
        if n_num:
            log.info(f"normalised {n_num} numeric string(s) to float "
                     "(yaml 1.1 unsigned-exponent compatibility)")

        log.info("Loading basic...")
        dim, arch, name, basic, lbm_mod, streaming, collision = load_basic_config(cfg, log)
        self.dim = dim
        self.streaming_model = streaming
        solver_type = str(basic.get("solver_type", "lbm")).lower()
        if solver_type not in ("lbm", "slbm"):
            raise ValueError(
                f"basic.solver_type={solver_type!r} unrecognized (expected "
                "lbm | slbm); it used to fall back to lbm silently"
            )
        if slbm or solver_type == "slbm":
            streaming = STREAMING_MODEL.SLBM
            log.info("Solver type: SLBM")

        log.info("Loading spaceControl...")
        x, y, z, dx = load_space_config(cfg, log)
        log.info("Loading timeControl.dt...")
        dt = load_time_config(cfg, log)
        log.info("Loading module...")
        isT, isP, isC, isR = load_module_config(cfg, log)

        log.info("Creating solver...")
        lb = initialize_lbm_solver(
            lbm_mod, x, y, z, dx, dt, name,
            isT, isC, isP, isR, streaming, collision, log,
        )
        self.lb = lb

        log.info("Loading flowProperties...")
        load_flow_properties(cfg, lb, log)
        log.info("Loading MRT config...")
        load_mrt_config(cfg, lb, log)
        log.info("Loading porous media model...")
        load_porous_config(cfg, lb, log)
        if cfg.get("dpmModel") is not None:
            from LBM.config._dpm_loader import load_dpm_model
            # 2D only: _dpm_loader rejects dimension != 2.
            log.info("Attaching DPM model...")
            self.dpm = load_dpm_model(cfg, lb, log)
            dpm_cfg = cfg["dpmModel"]
            self.dpm_start = str(dpm_cfg.get("start", "after-steady")).lower()
            self.dpm_duration = float(dpm_cfg.get("duration", 1.0))
            if self.dpm_start not in ("after-steady", "with-flow"):
                raise ValueError(
                    f"dpmModel.start={self.dpm_start!r}: "
                    "use after-steady|with-flow")
        if cfg.get("demModel") is not None:
            from LBM.config._dem_loader import load_dem_model

            log.info("Attaching DEM model...")
            self.dem = load_dem_model(cfg, lb, log)
            self.dem_checkpoint = (cfg["demModel"].get("output") or {}).get(
                "checkpoint"
            )
        log.info("Loading thermalProperties...")
        load_thermal_properties(cfg, lb, isT, log)
        log.info("Loading radiationProperties...")
        self.ramps = []
        load_radiation_properties(cfg, lb, isR, log, self.ramps)
        load_axis_closures(cfg, lb, log)
        log.info("Loading chemicalProperties...")
        load_chemical_properties(cfg, lb, isC, isT, log)
        log.info("Loading boundary condition...")
        bc_ramps = load_boundary_conditions(cfg, lb, dim, isT, isC, log)
        self.ramps.extend(bc_ramps)
        # 延迟校验：solidInterfaceBC.solidTemperature=wallBC 要读 r=R 面的
        # 热边界值，只有 boundaryCondition 载完之后才谈得上检查。
        finalize_solid_gas_interface(lb, log)
        # AA wall closure is compile-time and needs the wall BCs/velocities loaded.
        apply_aa_wall_closure(lb, basic, log)

        if streaming == STREAMING_MODEL.SLBM:
            # LBM3D SLBM 自初始化于 step() (CONTRIBUTING.md); 仅 2D SLBM 需要 init_slbm()
            if hasattr(lb, "slbm") and hasattr(lb.slbm, "init_slbm"):
                lb.slbm.init_slbm()
                log.info("SLBM initialized")

        log.info("Loading geometry...")
        self.geo_dict = load_geometry(cfg, lb, log)

        self._isT = isT
        self._isC = isC
        self._isP = isP
        self._isR = isR

        log.info("Loading time and output control...")
        (
            self.end_lu,
            self.print_int,
            self.export_int,
            self.snap_int,
            self.debug_int,
            self.ckpt_enabled,
            self.ckpt_int,
            self.ckpt_path,
        ) = load_time_and_output_control(cfg, lb, log, mode=self.mode)

        log.info("Checking LBM validity...")
        lb.check_valid()

        ss_cfg = cfg.get("steadyState", {})
        self.steady_state_enabled = ss_cfg.get("enabled", False)
        if self.steady_state_enabled:
            check_interval_phys = ss_cfg.get("checkInterval", 0.1)
            self.steady_state_check_interval = max(1, int(check_interval_phys / lb.dt))
            self.steady_state_velocity_tol = ss_cfg.get("velocityTolerance", 1e-6)
            self.steady_state_T_tol = ss_cfg.get("temperatureTolerance", 0.01)
            self._ss_step_at_last_check = 0
            self._ss_last_u_max = None
            self._ss_last_T_max = None
            self._ss_converged = False
            self._ss_du = None
            self._ss_dT = None
            log.info(
                f"Steady-state: enabled, check every {check_interval_phys:.3f}s "
                f"({self.steady_state_check_interval} steps), "
                f"v_tol={self.steady_state_velocity_tol:.1e}, "
                f"T_tol={self.steady_state_T_tol:.2e}"
            )
        else:
            log.info("Steady-state: disabled")

        self._lb_ready = True

    def _load_initial(self, restart_path: str | None = None) -> None:
        if restart_path:
            self.logger.info("Restarting from checkpoint: %s", restart_path)
            # Late-placed kernel fields (3D reactions.dS) must exist BEFORE the state is restored:
            # their placement rebuilds the SNode tree, and doing that on top of imported data makes
            # the first step diverge on the z faces. See LBM3D._initialize.prepare_restart_fields.
            if hasattr(self.lb, "prepare_restart_fields"):
                self.lb.prepare_restart_fields()
            # A resume restores STATE; it must still arm the config-driven MODEL setup, which
            # only load_initial_conditions does: the porosityEvolution mask / rho_matrix / solid0
            # baseline / fixed-species list, darcyUdf, emissivityUdf, the evolution refresh
            # backend + interval, the rhos refresh envelope and geometry.<zone>.fixedWall. This
            # branch used to skip that call, so every resumed leg ran with poro_evo = False and an
            # empty _evo_mask: solid / rhos / coefDarcy stayed bitwise at the checkpoint while the
            # species kept converting (measured 2026-11-23 on the five-segment 879 K faceFlux leg:
            # at t = 150 s the solid field was identical to the initial condition over all 842,700
            # cells). Re-running the pass re-arms every switch and re-seeds the fields; the
            # import below still overwrites them, so the restored state wins -- only the solid0
            # baseline now comes from the geometry IC instead of from an already-converted
            # checkpoint (which would make the Darcy X = 1 - solid/solid0 ratio start at 1).
            self.logger.info("Re-arming config-driven model setup before restore...")
            load_initial_conditions(
                self.config, self.lb,
                self._isT, self._isC, self._isP, self._isR,
                self.geo_dict, self.logger,
            )
            self.lb.import_checkpoint(restart_path, self.config, self.logger)
            if self.dpm is not None:
                import os as _os
                side = str(restart_path) + ".dpm.npz"
                if _os.path.exists(side):
                    self.dpm.import_state(side)
        else:
            self.logger.info("Loading initialCondition...")
            load_initial_conditions(
                self.config, self.lb,
                self._isT, self._isC, self._isP, self._isR,
                self.geo_dict, self.logger,
            )


    def _run_production(self, restart_path: str | None = None) -> None:
        lb = self.lb
        self._load_initial(restart_path)
        self.samplers = setup_sampling(
            self.config, lb, self.logger,
            restart=bool(restart_path),
        )

        log = self.logger
        if restart_path:
            # restart：场状态已从 checkpoint 恢复，仅做 Python 侧初始化
            log.info("Simulation state restored from checkpoint; Python-side init...")
            # One call, not bare init_python: a restart must also rebuild the velocity/density BC
            # *profiles* (v_bc_profile / rho_bc_profile), which only init_simulation ever fills.
            # See LBM3D._initialize.resume_python_init for the failure it prevents (README 8.92).
            if hasattr(lb, "resume_python_init"):
                lb.resume_python_init()
            else:
                lb.init_python()
            # PVD 时间序列续接：新会话从空表开始，若不恢复既有集合，
            # 第一次导出会用仅含续算段的 .pvd 覆盖，丢掉崩溃前的时间步。
            if getattr(lb, "PVD", None) is not None:
                resumed = lb.PVD.load_existing()
                log.info("PVD collection resumed with %d prior entries.", resumed)
        else:
            log.info("Simulation initializing...")
            lb.init_simulation()
            log.info("Simulation initialized.")
        log.info(lb.description())

        log.info("Simulation running...")
        log.info("(The first step will take long time because of the compilation time)")
        pre_time = time.time()
        # The genuine first-hit cost: wall time of the FIRST lb.step(), where the fused
        # step kernel is compiled or loaded from the Taichi offline cache.
        first_step_t0: float | None = None
        first_step_s: float | None = None

        ckpt_steps = max(1, int(self.ckpt_int / lb.dt)) if self.ckpt_enabled else 0

        # The interval containing the first lb.step() also holds every lazily compiled
        # kernel, so it is excluded from the MLUPS average — but it is NOT mostly
        # compilation (measured: of 414 s in that window ~38 s was offline-cache load and
        # ~351 s ordinary stepping at the steady 57 steps/s). MLUPS accumulates over a
        # ~1 s sliding window, decoupled from print_int.
        stepped_once = False
        mlups_ready = False
        thermal_stop: str | None = None
        MLUPS_WIN_S = 1.0
        win_t0: float | None = None
        win_step0 = 0
        window_mlups: float | None = None
        last_emit_wall = 0.0
        self._eta_s: float | None = None  # 剩余秒数（全程累计平均速率外推）
        all_t0: float | None = None
        all_step0 = 0

        while lb.tLattice <= self.end_lu:
            self._apply_ramps(lb)
            now = time.time()
            if stepped_once and all_t0 is None:
                all_t0, all_step0 = now, lb.tLattice
            elif all_t0 is not None and now > all_t0:
                # 全程累计平均：对 VTK/日志等周期性停顿鲁棒，单调收敛到真实速率（EMA 会被停顿拉偏）
                self._eta_s = (self.end_lu - lb.tLattice) / ((lb.tLattice - all_step0) / (now - all_t0))
            if stepped_once and win_t0 is None:
                win_t0, win_step0 = now, lb.tLattice
            elif win_t0 is not None and now - win_t0 >= MLUPS_WIN_S:
                window_mlups = (lb.nx * lb.ny * lb.nz * (lb.tLattice - win_step0)) / ((now - win_t0) * 1e6)
                win_t0, win_step0 = now, lb.tLattice
            if lb.tLattice % self.print_int == 0:
                cal_t = time.time() - pre_time
                pre_time = time.time()
                total_s = time.time() - self._t_start
                if not stepped_once:
                    log.info(f"Execution time:{cal_t:.2f}s, Total:{total_s:.2f}s")
                elif not mlups_ready:
                    # `cal_t` 是首个 `print_int` 步的墙钟时间，不是编译时间；错标成
                    # "JIT compilation" 导致误读（温度不进 kernel，该腿编译了 0 条缓存）。
                    startup = (
                        f"startup = loader {total_s - cal_t:.2f}s + "
                        f"first step {first_step_s:.2f}s"
                        if first_step_s is not None else "startup = n/a"
                    )
                    log.info(
                        f"first window ({int(lb.tLattice)} steps):{cal_t:.2f}s, "
                        f"Total:{total_s:.2f}s (excluded from MLUPS); {startup}"
                    )
                    mlups_ready = True
                else:
                    mlups = window_mlups if window_mlups is not None else 0
                    log.info(f"Execution time:{cal_t:.2f}s, Total:{total_s:.2f}s, MLUPS={mlups:.2f}")
                log.info(lb.log_info())
            # 进度行按时间驱动（~1/s）：MLUPS 窗口稳定，get_max_v 不再每行读回。
            if mlups_ready and time.time() - last_emit_wall >= MLUPS_WIN_S:
                self._emit_progress(lb, window_mlups)
                last_emit_wall = time.time()
            if lb.tLattice % self.export_int == 0:
                lb.export_VTK_pyvista()
            if lb.tLattice % self.snap_int == 0:
                lb.export_snapshot(self.config)
            if self.ckpt_enabled and ckpt_steps > 0 and lb.tLattice % ckpt_steps == 0:
                lb.export_checkpoint(self.ckpt_path)
                if self.dpm is not None:
                    self.dpm.export_state(str(self.ckpt_path) + ".dpm.npz")
            if self.debug_int:
                lb.check_python()
            if self.samplers:
                execute_sampling(self.samplers, lb, lb.tLattice * lb.dt, lb.tLattice)
            if first_step_t0 is None:
                first_step_t0 = time.time()
            lb.step()
            if first_step_s is None:
                first_step_s = time.time() - first_step_t0
            if self.dpm is not None and self.dpm_start == "with-flow":
                self.dpm.step()
            if self.dem is not None:
                self.dem.step()
            stepped_once = True
            # 运行期温度看门狗（R92）：每 WATCH_INTERVAL_S 秒读一次传感器，超过 BLOCK 阈值
            # 就走正常收尾而不是让用户 kill——kill 会丢掉正在累积的采样台账。
            stop_reason = self._thermal_stop_reason()
            if stop_reason is not None:
                log.error("Thermal watchdog: %s", stop_reason)
                thermal_stop = stop_reason
                break
            if self._check_steady_state(lb):
                log.info("Steady state detected — stopping simulation.")
                break

        # 收尾行：时间驱动发射可能吞掉最后一个窗口，退出时必须补一行 step == total。
        self._emit_progress(lb, window_mlups if mlups_ready else None,
                            step=min(int(lb.tLattice), int(self.end_lu)))
        if thermal_stop is not None:
            log.error(
                "LBM stopped by the thermal watchdog at t=%s s: %s",
                f"{lb.tLattice * lb.dt:.4f}", thermal_stop,
            )
        else:
            log.info("LBM finished.")
        if self.dpm is not None and self.dpm_start == "after-steady"                 and not self._dpm_phase_done:
            self._run_dpm_phase(lb)
        self._finish_dem()
        for s in self.samplers:
            if "file" in s:
                s["file"].close()

    def _emit_progress(self, lb: Any, mlups: float | None, step: int | None = None) -> None:
        """Structured progress line, parsed by the LBM Console (frontend/server).

        Same cadence as the human-readable log; the console prefers this line over log
        regexes. Must stay best-effort (a console bug must never abort a run). `mlups` is
        omitted until steady stepping begins; `step` overrides the reported lattice step
        so percent lands exactly on 100.
        """
        try:
            payload = {
                "step": int(step if step is not None else lb.tLattice),
                "t": float(lb.tLattice) * float(lb.dt),
                "total": int(self.end_lu),
            }
            if mlups is not None:
                payload["mlups"] = round(float(mlups), 2)
            # 稳态模式：带最近一次收敛检查的增量（控制台画收敛曲线用）
            if getattr(self, "steady_state_enabled", False):
                payload["steady"] = True
                du = getattr(self, "_ss_du", None)
                if du is not None:
                    payload["du"] = float(du)
                dT = getattr(self, "_ss_dT", None)
                if dT is not None:
                    payload["dT"] = float(dT)
            # 预计剩余秒数（1s 窗口步进速率外推；编译后速率基本恒定）
            eta = getattr(self, "_eta_s", None)
            if eta is not None and eta > 0:
                payload["eta_s"] = round(float(eta), 1)
            if hasattr(lb, "get_max_v"):
                payload["vmax"] = float(lb.get_max_v())
            if hasattr(lb, "get_max_T"):
                t_max = float(lb.get_max_T())
                if t_max > 0:  # -1 when the temperature module is off
                    payload["tmax"] = t_max
            self.logger.info("__LBM_PROGRESS__ " + json.dumps(payload))
        except Exception:
            self.logger.debug("progress hook failed", exc_info=True)

    def _finish_dem(self) -> None:
        """Write the DEM checkpoint when ``demModel.output.checkpoint`` is set."""
        if self.dem is None or not self.dem_checkpoint:
            return
        self.dem.save(str(self.dem_checkpoint))
        self.logger.info(
            "DEM checkpoint written: %s (%d particles)",
            self.dem_checkpoint,
            int(self.dem.n_active[None]),
        )

    def _run_dpm_phase(self, lb: Any) -> None:
        """DPM tracking phase (dpmModel.start: after-steady, default).

        Runs AFTER the flow loop exits. One-way coupling tracks particles on the frozen
        converged field; two-way coupling keeps stepping the flow so feedback evolves it.
        """
        two_way = int(self.dpm.coupling_mode[None]) == 1
        n_steps = max(1, int(round(self.dpm_duration / lb.dt)))
        self.logger.info(
            "DPM phase: %d steps (%.3g s), coupling=%s",
            n_steps, self.dpm_duration,
            "two-way" if two_way else "one-way (frozen flow)")
        for _ in range(n_steps):
            if two_way:
                lb.step()
            self.dpm.step()
        self._dpm_phase_done = True
        self.logger.info(
            "DPM phase done: %d active particles",
            int(self.dpm.n_active[None]))

    def _check_steady_state(self, lb: Any) -> bool:
        """检查稳态收敛，返回 True 表示循环应退出；只用 GPU kernel 读回标量。"""
        if not self.steady_state_enabled or self._ss_converged:
            return False
        if lb.tLattice - self._ss_step_at_last_check < self.steady_state_check_interval:
            return False

        self._ss_step_at_last_check = lb.tLattice

        u_max = lb.get_max_v()
        if not np.isfinite(u_max):
            self.logger.warning("NaN in velocity at step %d, aborting steady-state check", lb.tLattice)
            return False

        converged = True

        if self._ss_last_u_max is not None:
            delta_u = abs(u_max - self._ss_last_u_max)
            self._ss_du = delta_u  # 供进度钩子输出收敛曲线数据
            if delta_u > self.steady_state_velocity_tol:
                converged = False
        else:
            self._ss_du = None
            converged = False
        self._ss_last_u_max = u_max

        T_max = None
        if getattr(lb, "temperature", False):
            T_max = lb.get_max_T()  # 已返回物理 K
            if self._ss_last_T_max is not None:
                delta_T = abs(T_max - self._ss_last_T_max)
                self._ss_dT = delta_T
                if delta_T > self.steady_state_T_tol:
                    converged = False
            else:
                self._ss_dT = None
                converged = False
            self._ss_last_T_max = T_max

        if converged:
            msg = (
                f"Steady state reached at step {lb.tLattice} "
                f"(t={lb.tLattice * lb.dt:.4f}s): "
                f"u_max={u_max:.6e}"
            )
            if T_max is not None:
                msg += f", T_max={T_max:.2f}K"
            self.logger.info(msg)
            self._ss_converged = True
            return True

        return False

    def _apply_ramps(self, lb: Any) -> None:
        if not self.ramps:
            return
        t_phys = lb.tLattice * lb.dt
        for target, bid, start, rate, *rest in self.ramps:
            max_val = rest[0] if rest else None
            val = start + rate * t_phys
            if max_val is not None:
                val = min(val, max_val)
            if target == "TF":
                lb.set_TF_BC_value(bid, val)
            elif target == "TS":
                lb.set_TS_BC_value(bid, val)
            elif target == "Tambient":
                lb.TS.Tambient[None] = val


    def _run_verify(self, restart_path: str | None = None) -> bool:
        """轻量验证：无 VTK、无 checkpoint，仅输出诊断。"""
        lb = self.lb
        self._load_initial(restart_path)
        if restart_path:
            # restart：场状态已从 checkpoint 恢复，仅做 Python 侧初始化（含 BC profile 重建，
            # 与 production 同一条序列；裸 init_python 会让 --verify --restart 塌掉出口面）
            if hasattr(lb, "resume_python_init"):
                lb.resume_python_init()
            else:
                lb.init_python()
        else:
            lb.init_simulation()
        self.logger.info(lb.description())

        # 从 config 或 end_lu 推算步数，上限 10000 步（验证用）
        steps_config = self.config.get("timeControl", {}).get("steps")
        if steps_config is not None:
            n_steps = int(steps_config)
        else:
            n_steps = int(self.end_lu)
        n_steps = min(n_steps, 10000)  # verify cap

        if getattr(lb, "chemistry", False):
            lb.mass0_groups = _species_mass_totals(lb)  # 分相基线

        log = self.logger
        log.info("Running %d steps...", n_steps)
        ok = True

        try:
            for step in range(n_steps):
                self._apply_ramps(lb)
                lb.step()
                if self.dpm is not None and self.dpm_start == "with-flow":
                    self.dpm.step()
                if self.dem is not None:
                    self.dem.step()
                if self._check_steady_state(lb):
                    log.info("Steady state detected — stopping simulation (step %d).", step)
                    break

                if step % 5000 == 0 or step == 0:
                    ok = _print_diagnostic(lb, step, lb.dt, log)
                    if not ok:
                        break

        except Exception as e:
            log.error("❌ Exception at step ~%d: %s", step, e)
            ok = False

        if hasattr(lb, "has_nan_v") and lb.has_nan_v() > 0:
            log.error("❌ FAILED: NaN in velocity field")
            ok = False

        log.info("")
        log.info("─── Final Diagnostics ───")
        if hasattr(lb, "get_max_v"):
            u_max = float(lb.get_max_v())
        else:
            v = lb.v.to_numpy()
            u_max = float(np.max(np.abs(v[..., 0])))
        log.info("u_max = %.5f", u_max)

        if getattr(lb, "temperature", False):
            Tc = _read_center_temperature(lb, log)
            if Tc is not None:
                log.info("T_center = %.0f K", Tc)

        if self.dpm is not None and self.dpm_start == "after-steady"                 and not self._dpm_phase_done:
            self._run_dpm_phase(lb)
        self._finish_dem()

        if getattr(lb, "chemistry", False):
            log.info("Species totals (F13 分相记账):")
            for sp in lb.species:
                if hasattr(lb, "sum_field"):
                    m = float(lb.sum_field(sp.S))
                else:
                    m = float(sp.S.to_numpy().sum())
                log.info("  %s: %.4f", sp.name, m)
            solid_m, gas_m = _species_mass_totals(lb)
            log.info("  Solid (FIX, kg/m³·cell): %.4f  Gas (non-FIX): %.4f", solid_m, gas_m)
            if hasattr(lb, "mass0_groups"):
                s0, g0 = lb.mass0_groups
                if s0 > 0:
                    log.info(
                        "  Solid conservation: %.2f%% (%+.4f Δ)",
                        100.0 * solid_m / s0, solid_m - s0,
                    )
                if g0 > 0:
                    log.info(
                        "  Gas conservation: %.2f%% (%+.4f Δ)",
                        100.0 * gas_m / g0, gas_m - g0,
                    )

        elapsed = time.time() - self._t_start
        log.info("  Time: %.2fs  (%.0f steps/s)", elapsed, n_steps / elapsed if elapsed > 0 else 0)
        log.info("  Status: %s", "✅ PASS" if ok else "❌ FAIL")
        return ok

    # 重启模式：mode="restart" 复用 _run_production(restart_path)，_load_initial 负责
    # import_checkpoint，production 分支只做 init_python + 续接 PVD，随后同一条循环。
