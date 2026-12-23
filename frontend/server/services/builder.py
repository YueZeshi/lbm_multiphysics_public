"""配置生成 —— kwargs -> 求解器 ``build_case``（脱机时回落本地装配器）。

“UI 永远不能漂移”的落点在这里：任何 kwargs 都能进 build_case，工厂拒绝
就抛 BuildError（HTTP 422），**不**静默回退本地拼装器（会丢掉工厂的 BC
白名单与轴组合护栏）。
"""
from __future__ import annotations

from typing import Any

from .coerce import BuildError, _clean, _len, _normalise_flow_format, _num
from .fallback import _fallback_build
from .solver_gate import _LAST_IMPORT_ERROR, _case_factory, solver_available
from .units import _apply_bc_values, _velocities_to_lattice
from .zones import _apply_zone_roles, _heal_stl_paths


# ────────────────────────────────────────────────────────────────
# Config building
# ────────────────────────────────────────────────────────────────
def build_config(**kwargs: Any) -> dict[str, Any]:
    """Delegate to the solver's own factory so the UI can never drift.

    Falls back to a locally assembled, schema-faithful dict when the solver
    package cannot be imported, so the Setup view stays usable while the
    solver internals are being repaired.
    """
    # Enum members etc. in the kwargs must reach build_case as plain values.
    clean_kwargs = _clean(kwargs)
    # The solver's real factory is strict: 2D cases require nz == 1. Coerce it
    # here so a 2D request exercises the genuine build_case instead of the
    # offline fallback.
    if int(clean_kwargs.get("dim", 0)) == 2 and int(clean_kwargs.get("nz", 0)) != 1:
        clean_kwargs["nz"] = 1
    axisym = bool(clean_kwargs.pop("axisym", False))
    # 轴对称专有键：仅 axisym 落盘。flow_format 的词汇表以求解器为准
    # （legacy 已删除；非轴对称不写该键）。
    flow_format = _normalise_flow_format(clean_kwargs.pop("flow_format", None), axisym)
    drag_seed_compensation = bool(clean_kwargs.pop("drag_seed_compensation", False))
    wall_mass_projection = bool(clean_kwargs.pop("wall_mass_projection", False))
    invert_solid = bool(clean_kwargs.pop("invert_solid", False))
    assembly = list(clean_kwargs.pop("assembly", None) or [])
    bc_values = dict(clean_kwargs.pop("bc_values", None) or {})
    run_mode = str(clean_kwargs.pop("run_mode", "transient") or "transient")
    ss = {
        "check_interval": _num(clean_kwargs.pop("ss_check_interval", 0.1), 0.1),
        "vel_tol": _num(clean_kwargs.pop("ss_vel_tol", 1e-6), 1e-6),
        "temp_tol": _num(clean_kwargs.pop("ss_temp_tol", 0.01), 0.01),
    }
    _velocities_to_lattice(clean_kwargs)
    if isinstance(clean_kwargs.get("geometry"), dict):
        clean_kwargs["geometry"] = _heal_stl_paths(clean_kwargs["geometry"])
    if solver_available():
        # axisym/flow_format 直传 build_case：工厂在配置生成的同一趟里
        # 校验组合（axisym 要求 dim=2）并落 basic.axisym/flowFormat。
        # 工厂拒绝 ⇒ BuildError 上抛（HTTP 422）。**不得**换成本地拼装器：
        # 回退会静默丢掉工厂的 BC 类型白名单与轴组合护栏，控制台于是接受
        # 求解器根本跑不了的配置（legacy flowFormat 曾让每一次建算例都回退）。
        clean_kwargs["flow_format"] = flow_format
        clean_kwargs["axisym"] = axisym
        try:
            cfg = _clean(_case_factory().build_case(**clean_kwargs))
        except BuildError:
            raise
        except Exception as exc:
            raise BuildError(f"build_case 拒绝了这套参数：{exc}") from exc
    else:
        cfg = _fallback_build(**clean_kwargs, error=_LAST_IMPORT_ERROR)
    basic = cfg.get("basic")
    if not isinstance(basic, dict):
        basic = cfg["basic"] = {}
    if axisym and _len(basic.get("dimension", 0)) == 2:
        # the ax solver is selected via basic.axisym on a 2D config；fallback
        # 路径与 ax 专有键（非 build_case 参数）在此统一盖章
        basic["axisym"] = True
        if flow_format:
            basic["flowFormat"] = flow_format
        if drag_seed_compensation:
            basic["dragSeedCompensation"] = True
        if wall_mass_projection:
            basic["wallMassProjection"] = True
    _apply_zone_roles(cfg, clean_kwargs.get("porous_media", False), assembly)
    _apply_bc_values(cfg, bc_values)
    # 稳态运行模式 → 求解器 steadyState 配置段（transient 不写，跑满步数）
    if run_mode == "steady":
        cfg["steadyState"] = {
            "enabled": True,
            "checkInterval": ss["check_interval"],
            "velocityTolerance": ss["vel_tol"],
            "temperatureTolerance": ss["temp_tol"],
        }
    if invert_solid and not assembly:
        # 旧版全局开关（无 assembly 时兼容）：翻转条目追加在序列末尾
        cfg.setdefault("initialCondition", {}).setdefault("solid", {})[
            "invert1"
        ] = {"zone": "ALL", "type": "invert"}
    # 流场初值消反射：solid 格跳过施加（不参与推进，施加了只产生假速度）；
    # 初速已在 _velocities_to_lattice 中换算为 LU 写入 initialCondition.flow
    ic_flow = (cfg.get("initialCondition") or {}).get("flow")
    if isinstance(ic_flow, dict):
        ic_flow.setdefault("skipSolid", True)
        ic_flow.setdefault("skipPorous", False)
    return cfg
