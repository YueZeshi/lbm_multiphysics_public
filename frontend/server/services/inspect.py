"""配置体检与导入摘要 —— 静态检查（不 import Taichi）。
"""
from __future__ import annotations

from typing import Any

from .builder import build_config
from .coerce import (
    BuildError,
    _as_dict,
    _check_numeric_fields,
    _echo_collision,
    _echo_eos,
    _echo_streaming,
    _echo_viscosity_summary,
    _len,
    _num,
)
from .roundtrip import _config_to_kwargs


# ────────────────────────────────────────────────────────────────
# Validation (CLI --check-config: no Taichi, no GPU)
# ────────────────────────────────────────────────────────────────
def validate_config(config: dict[str, Any]) -> tuple[list[str], list[str], dict[str, Any] | None]:
    """Static checks that do not require importing Taichi.

    Returns ``(errors, warnings, normalised)``.
    """
    errors: list[str] = []
    warnings: list[str] = []
    normalised: dict[str, Any] | None = None

    _check_numeric_fields(config, errors)

    try:
        normalised = build_config(**_config_to_kwargs(config))
    except BuildError as exc:
        errors.append(str(exc))
    except Exception as exc:
        errors.append(f"build_case rejected the config: {exc}")

    cfg = _as_dict(config)
    basic = _as_dict(cfg.get("basic"))
    space = _as_dict(cfg.get("spaceControl"))
    dim_num = _num(basic.get("dimension", 2))
    if dim_num is not None and int(dim_num) not in (2, 3):
        errors.append("basic.dimension must be 2 or 3")
    if not space.get("geometry"):
        errors.append("spaceControl.geometry is required")
    if not space.get("DX"):
        errors.append("spaceControl.DX is required")
    time_ = _as_dict(cfg.get("timeControl"))
    if not time_.get("DT"):
        errors.append("timeControl.DT is required")
    if not time_.get("endTime"):
        warnings.append("timeControl.endTime missing — solver will default")

    dx = _num(space.get("DX"), 0.0) or 0.0
    dt = _num(time_.get("DT"), 0.0) or 0.0
    if dx > 0 and dt > 0:
        # Very rough CFL sanity: lattice speed 1/sqrt(3) * dt/dx should be << 1.
        cfl = dt / dx
        if cfl > 1.0:
            warnings.append(f"dt/dx = {cfl:.3g} > 1 — check the acoustic CFL before running")

    return errors, warnings, normalised


def summarise_config(config: dict[str, Any]) -> dict[str, Any]:
    """导入预览摘要：把 YAML 压成对话框能一行行列出的几个字段。

    保持宽松 —— 缺字段就置 None，绝不因格式差异抛异常（导入路径上抛异常
    等于把用户关在门外）。
    """
    cfg = _as_dict(config)
    basic = _as_dict(cfg.get("basic"))
    space = _as_dict(cfg.get("spaceControl"))
    time_ = _as_dict(cfg.get("timeControl"))
    module = _as_dict(cfg.get("module"))
    flow = _as_dict(cfg.get("flowProperties"))

    size = list(space.get("geometry") or [])
    dx = _num(space.get("DX"), 0.0) or None
    grid = [max(1, int(round(_num(s, 0.0) / dx))) for s in size if _num(s, None) is not None] if dx else []

    dt = _num(time_.get("DT"), 0.0) or None
    end = _num(time_.get("endTime"), 0.0) or None
    steps = int(round(end / dt)) if dt and end else _len(basic.get("steps"))

    solid = _as_dict((cfg.get("initialCondition") or {}).get("solid")) if isinstance(
        cfg.get("initialCondition"), dict) else {}
    zones = list(_as_dict(cfg.get("geometry")))

    return {
        "name": str(basic.get("name") or "") or None,
        "dimension": _len(basic.get("dimension")) or None,
        # 轴对称算例在列表页要显示「2D AX」徽标，摘要必须带上这个标记
        # （types.ts 的 CaseSummary 早就有 axisym 字段，此前后端从没给过）。
        "axisym": bool(basic.get("axisym", False)),
        "arch": str(basic.get("arch") or "") or None,
        "collision": _echo_collision(basic),
        "streaming": _echo_streaming(basic, flow),
        "dx": dx,
        "dt": dt,
        "grid": grid,
        "steps": steps,
        "viscosity": _echo_viscosity_summary(flow),
        "eos": _echo_eos(flow),
        "modules": sorted(k for k, v in module.items() if v),
        "zones": len(zones),
        "solid_entries": len(_as_dict(solid)),
    }
