"""YAML -> build_case kwargs 的反映射（编辑模式的往返通道）。
"""
from __future__ import annotations

from typing import Any

from .coerce import (
    _as_dict,
    _echo_collision,
    _echo_eos,
    _echo_streaming,
    _echo_viscosity,
    _num,
)
from .fallback import _v3
from .units import _lu_factor, _velocities_to_physical


def _config_to_kwargs(config: dict[str, Any]) -> dict[str, Any]:
    """Best-effort reverse mapping of a full YAML dict -> build_case kwargs.

    Used only for validation; the Setup view always sends kwargs directly.
    """
    basic = _as_dict(config.get("basic"))
    module = _as_dict(config.get("module"))
    space = _as_dict(config.get("spaceControl"))
    time_ = _as_dict(config.get("timeControl"))
    flow = _as_dict(config.get("flowProperties"))
    geom_size = list(space.get("geometry") or [0.1, 0.1])
    # 反向重建走「宽松」口径：脏数值由 validate_config 在原始 YAML 上报错，
    # 这里只保证不因单个字段类型崩掉（GET /cases/{id}/form 也得能回显）。
    dx = _num(space.get("DX"), 1e-3)
    dt = _num(time_.get("DT"), 1e-5)
    dim = 3 if len(geom_size) > 2 else 2

    nx = max(1, int(round((_num(geom_size[0], 0.0) or 0.1) / (dx or 1e-3))))
    ny = max(1, int(round((_num(geom_size[1], 0.0) or 0.1) / (dx or 1e-3))))
    nz = max(1, int(round((_num(geom_size[2], 0.0) or 0.1) / (dx or 1e-3)))) if dim == 3 else 1
    end_time = _num(time_.get("endTime"), 0.0)
    steps = int(round(end_time / dt)) if dt else 0

    bc: dict[str, str] = {}
    bc_values: dict[str, dict[str, Any]] = {}
    k = _lu_factor(dt, dx)
    for face, entry in _as_dict(config.get("boundaryCondition")).items():
        if isinstance(entry, dict) and isinstance(entry.get("flow"), dict):
            bc[face] = str(entry["flow"].get("type", "wall"))
            vals: dict[str, Any] = {}
            if entry["flow"].get("velocity") is not None and k:
                # YAML 存 LU，kwargs 统一物理 m/s
                vals["velocity"] = [_num(x, 0.0) / k for x in _v3(entry["flow"]["velocity"])]
            if entry["flow"].get("rho") is not None:
                vals["rho"] = _num(entry["flow"]["rho"], 1.0)
            if vals:
                bc_values[face] = vals

    inlet_v = [0.0, 0.0, 0.0]
    for entry in _as_dict(config.get("boundaryCondition")).values():
        flow_node = _as_dict(entry.get("flow")) if isinstance(entry, dict) else {}
        if str(flow_node.get("type")) == "inlet":
            inlet_v = _v3(flow_node.get("velocity"))
            break

    # 装配序列从有序的 initialCondition.solid 条目反向重建（YAML 顺序即施加
    # 顺序）：invert 条目 → invert 步骤，其余按 zone 字段映射回几何体。
    assembly: list[dict[str, Any]] = []
    zone_names = set(_as_dict(config.get("geometry")))
    for entry in _as_dict(_as_dict(config.get("initialCondition")).get("solid")).values():
        if not isinstance(entry, dict):
            continue
        if str(entry.get("type")) == "invert":
            assembly.append({"kind": "invert"})
        elif entry.get("zone") in zone_names:
            assembly.append({"kind": "zone", "key": str(entry["zone"])})

    # 运行模式与稳态容差（YAML steadyState 段 → 表单字段）
    ss_cfg = _as_dict(config.get("steadyState"))
    run_mode = "steady" if ss_cfg.get("enabled") else "transient"

    # kwargs 统一物理 m/s 语义（YAML 存 LU；build_config 写回时 ×dt/dx，
    # 由此 YAML→kwargs→YAML 幂等）。此时 initial_velocity 尚未挂上。
    kw = dict(
        dim=dim,
        nx=nx,
        ny=ny,
        nz=nz,
        dx=dx,
        dt=dt,
        name=basic.get("name", "case"),
        arch=basic.get("arch", "cpu"),
        axisym=bool(basic.get("axisym", False)),
        # 原样回显：缺省交给 build_config（轴对称 = strict）。归档 YAML 里
        # 残留的 legacy 会在这里冒出来，由 validate 报「格式已删除」而不是
        # 被静默改写成某个合法值。
        flow_format=basic.get("flowFormat"),
        drag_seed_compensation=bool(basic.get("dragSeedCompensation", False)),
        wall_mass_projection=bool(basic.get("wallMassProjection", False)),
        assembly=assembly,
        run_mode=run_mode,
        ss_check_interval=_num(ss_cfg.get("checkInterval"), 0.1),
        ss_vel_tol=_num(ss_cfg.get("velocityTolerance"), 1e-6),
        ss_temp_tol=_num(ss_cfg.get("temperatureTolerance"), 0.01),
        streaming=_echo_streaming(basic, flow),
        collision=_echo_collision(basic),
        viscosity=_echo_viscosity(flow),
        eos=_echo_eos(flow),
        # 压力台账（2026-10-21，ax 专有）：子键只在总开关打开时才有意义，
        # 回显时保留「未声明」与「显式关闭」的区别（None vs False）。
        pressure_evolution=(
            bool(basic["pressureEvolution"])
            if basic.get("pressureEvolution") is not None
            else None
        ),
        pressure_source_momentum=(
            bool(basic["pressureSourceMomentum"])
            if basic.get("pressureSourceMomentum") is not None
            else None
        ),
        # 气相体积热容口径（2026-10-12），同为三态：未声明 / 开 / 关。
        fluid_capacity_volumetric=(
            bool(basic["fluidCapacityVolumetric"])
            if basic.get("fluidCapacityVolumetric") is not None
            else None
        ),
        # 气相导热记录：eucken 只服务 ax，原样回传才能幂等。
        fluid_conductivity=(
            dict(thermal_fluid["conductivity"])
            if isinstance(
                (thermal_fluid := _as_dict(config.get("thermalPropertiesFluid"))).get(
                    "conductivity"
                ),
                dict,
            )
            else None
        ),
        temperature=bool(module.get("temperature")),
        chemistry=bool(module.get("chemistry")),
        porous_media=bool(module.get("porous_media")),
        radiation=bool(module.get("radiation")),
        # 辐射模型记录（mean_temp / ramp / rosseland / none）：只给一个
        # 布尔开关、其余交给 build_case 的默认，会让 rosseland 这类算例
        # 在往返后被静默改回 mean_temp。
        radiation_properties=(
            dict(rad_props) if isinstance(
                (rad_props := config.get("radiationProperties")), dict
            )
            else None
        ),
        steps=steps,
        bc=bc,
        bc_values=bc_values,
        inlet_velocity=inlet_v,
        geometry=config.get("geometry") or {},
    )
    _velocities_to_physical(kw, keys=("inlet_velocity",))
    return kw


def config_to_kwargs(config: dict[str, Any]) -> dict[str, Any]:
    """Public reverse mapping YAML config -> ``build_case`` kwargs.

    Backs the Setup view's edit mode: the form round-trips through the same
    vocabulary the solver reads, so re-opening a case never drifts.
    """
    kw = _config_to_kwargs(config)
    # 只有 constant 记录能压成标量给 NumberInput 用。**其余记录必须整块穿过**：
    # sutherland 是 {"type","As","Ts"} —— 没有 `value` 键，走 `visc.get("value",
    # 1e-5)` 会拿到缺省 1e-5，表单于是显示 1e-5，保存时再落盘成
    # {"type":"constant","value":1e-5}。净效果：打开一个 sutherland 算例、保存
    # 一次就静默退化成 constant，全程无告警。mixture 同理。
    visc = kw.get("viscosity")
    if isinstance(visc, dict):
        if str(visc.get("type", "constant")).lower() == "constant":
            try:
                kw["viscosity"] = float(visc.get("value", 1e-5))
            except (TypeError, ValueError):
                kw["viscosity"] = 1e-5
    ic = _as_dict(config.get("initialCondition"))
    flow = _as_dict(config.get("flowProperties"))
    # build_case 写的是 initialCondition.flow.velocity（flow 子键包一层）
    ic_flow = _as_dict(ic.get("flow")) or ic
    if ic_flow.get("velocity") is not None:
        kw["initial_velocity"] = _v3(ic_flow["velocity"])
        # initial_velocity 在 _config_to_kwargs 之后才挂上，单独反换算一次
        _velocities_to_physical(kw, keys=("initial_velocity",))
    if flow.get("bodyForce") is not None:
        kw["body_force"] = _v3(flow["bodyForce"])
    return kw
