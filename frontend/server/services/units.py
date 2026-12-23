"""单位换算：物理单位（SI）↔ 格子单位（LU）。

Role: 表单用 m/s、求解器用 LU，换算只发生在这里。
Callers: services/bridge.py（build_config / _apply_bc_values / 反向回显）。

为什么单独成模块：DEVELOPMENT.md 踩坑 #13 —— 求解器把 YAML 里的入口速度
**原值当 LU 盖章**，文档却写 m/s，模板按文档填 0.5 → Ma 0.87 → 200 步 NaN。
换算口径必须只有一个落点，否则"改一处忘一处"就会复现那次事故。
"""
from __future__ import annotations

from typing import Any

from .coerce import BuildError, _num


def _lu_factor(dt: Any, dx: Any) -> float:
    """LU 速度 = 物理速度 · dt/dx；参数缺失或非数值时返回 0（不换算）。"""
    dt_, dx_ = _num(dt, 0.0) or 0.0, _num(dx, 0.0) or 0.0
    return dt_ / dx_ if dt_ > 0 and dx_ > 0 else 0.0


def _as_float(value: Any, what: str) -> float:
    """边界/物性数值：脏值响亮拒绝（422），不静默当 0 处理。"""
    out = _num(value, None)
    if out is None:
        raise BuildError(f"{what} 必须是数值，实际是 {value!r}")
    return out


def _as_vec(value: Any, what: str) -> list[float]:
    if not isinstance(value, (list, tuple)):
        raise BuildError(f"{what} 必须是长度 1–3 的数值数组，实际是 {value!r}")
    return [_as_float(x, f"{what} 的分量") for x in value]


def _velocities_to_lattice(kw: dict[str, Any], keys: tuple[str, ...] = ("inlet_velocity", "initial_velocity")) -> None:
    """表单语义（物理 m/s）→ 求解器语义（LU）。

    求解器 ``_load_flow_bc`` 把 YAML 里的 inlet/initial velocity **原值**当
    LU 直接盖章（docs/config/bc.md 写的 m/s 与代码不符）。表单按文档用
    m/s，写 YAML 前在这里统一 ×dt/dx。
    """
    k = _lu_factor(kw.get("dt"), kw.get("dx"))
    if not k:
        return
    for key in keys:
        v = kw.get(key)
        if isinstance(v, (list, tuple)) and len(v):
            kw[key] = [x * k for x in _as_vec(v, key)]


def _velocities_to_physical(
    kw: dict[str, Any], keys: tuple[str, ...] = ("inlet_velocity", "initial_velocity")
) -> None:
    """求解器语义（LU）→ 表单语义（物理 m/s），kwargs 反向换算。"""
    k = _lu_factor(kw.get("dt"), kw.get("dx"))
    if not k:
        return
    for key in keys:
        v = kw.get(key)
        if isinstance(v, (list, tuple)) and len(v):
            kw[key] = [x / k for x in _as_vec(v, key)]


def _apply_bc_values(cfg: dict[str, Any], bc_values: dict[str, Any] | None) -> None:
    """按面覆盖边界数值：inlet 速度（物理 m/s → LU）、outlet ρ（LU）。

    build_case 只写全局 inlet_velocity 和固定 rho=1.0；控制台的按面数值
    在生成的 cfg 上就地覆盖。速度换算与表单语义一致（×dt/dx）。
    """
    if not bc_values:
        return
    dx = _as_float((cfg.get("spaceControl") or {}).get("DX"), "spaceControl.DX")
    dt = _as_float((cfg.get("timeControl") or {}).get("DT"), "timeControl.DT")
    k = _lu_factor(dt, dx)
    bcs = cfg.setdefault("boundaryCondition", {})
    for face, vals in bc_values.items():
        if not isinstance(vals, dict):
            raise BuildError(f"boundaryCondition.{face} 的数值必须是对象，实际是 {vals!r}")
        flow = bcs.setdefault(face, {}).setdefault("flow", {})
        v = vals.get("velocity")
        if v is not None and isinstance(v, (list, tuple)) and len(v):
            if k:
                flow["velocity"] = [x * k for x in _as_vec(v, f"bc_values.{face}.velocity")]
        elif v is not None:
            raise BuildError(f"bc_values.{face}.velocity 必须是数组，实际是 {v!r}")
        rho = vals.get("rho")
        if rho is not None:
            flow["rho"] = _as_float(rho, f"bc_values.{face}.rho")
