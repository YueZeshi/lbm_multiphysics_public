"""The single seam between the frontend and the solver.

Hard rule for this project: **nothing else in ``frontend/`` may import
``LBM``**. Every solver capability the UI needs is funnelled through this
module, which means:

* the solver can be broken internally without taking the web app down —
  every call is defensive and degrades to a mock/offline answer;
* swapping the backend (in-process vs. subprocess vs. remote queue) is a
  one-file change;
* the REST layer stays trivially testable.

Solver interfaces this module binds to (all considered frozen):

============  ==========================================================
Purpose       Symbol
============  ==========================================================
Build config  ``LBM.config._case_factory.build_case(**kwargs) -> dict``
Write YAML    ``LBM.config._config_codec.dumps_yaml`` (via ``write_case``)
Validate      ``python -m cli --check-config -c <yaml>`` (CLI, no Taichi)
Run           ``python -m cli -c <yaml> [--slbm] [--verify] [--restart]``
============  ==========================================================
"""
from __future__ import annotations

import importlib
import logging
import sys
from enum import Enum
from pathlib import Path
from typing import Any

from .. import settings

log = logging.getLogger("lbm_console.bridge")


class BuildError(ValueError):
    """表单/配置被求解器工厂拒绝。

    必须冒到 HTTP 层（映射 422），不得回退到本地拼装器 —— 回退会绕开
    ``build_case`` 的全部护栏（BC 类型白名单、轴组合校验），控制台与求解器
    就此漂移而界面上一切正常（历史上流格式键曾让**每一次**建算例走回退）。
    """


def _reject_removed_flow_format(value: Any) -> None:
    """旧载荷里的 ``flow_format``：非空即响亮拒绝，指名已删除的键。

    ``basic.flowFormat`` 已从求解器移除（2026-11）：LBM_ax 只有 strict 变换
    Guo2009 一个流格式，这个键没有任何合法取值。保留「认到就 raise」而不是
    静默丢掉，是因为静默丢掉会让旧客户端以为自己仍在选格式（R16）。
    """
    if value in (None, ""):
        return
    raise BuildError(
        f"flow_format={value!r} 已删除：`basic.flowFormat` 已从求解器移除——"
        "LBM_ax 现在只有一种流格式（strict 变换 Guo2009）。"
        "请从前端载荷里删掉 flow_format（表单不再有「流格式」项）。"
    )


def _num(value: Any, default: float | None = None) -> float | None:
    """宽松读数：非数值/空 → default。摘要与回显路径的契约是「不抛异常」。"""
    if value is None or isinstance(value, bool):
        return default
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if out == out else default  # NaN → default


def _len(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _as_dict(value: Any) -> dict[str, Any]:
    """把 YAML 里可能是 null/标量/列表的节段读成 dict（缺省 = 空节段）。"""
    return value if isinstance(value, dict) else {}


# ── 回显读数：键名以 build_case 实际落盘的名字为准 ────────────────────────────
# 这一组函数修的是同一类事故：回显读了一个求解器从不写的名字（或把一个结构
# 当成标量），于是「打开算例 → 保存」静默改写了用户的配置。三个读数的错误
# 都被 2026-10-23 的控制台审计实测复现过：
#   * basic.collision   —— 曾读 basic.collisionModel（不存在）→ MRT 变 bgk
#   * basic.streaming   —— 曾读 flowProperties.streaming（不存在）→ AA 变 ab
#   * flowProperties.viscosity —— 是 {"type", ...} 结构，曾整块当数值回传
#     → 写回成 value: {type: constant, value: x} 的嵌套字典，而控制台与求解器
#       两个校验器都对它报 PASSED，要等 set_viscosity(dict) 在运行时才炸。
# 通用规则：**回显优先读 build_case 会写出的那个键**，历史拼写只作兜底。

def _echo_collision(basic: dict[str, Any]) -> str:
    """碰撞模型回显。`basic.collision` 是 build_case 落盘的名字。"""
    for key in ("collision", "collisionModel"):
        raw = basic.get(key)
        if raw not in (None, ""):
            return str(raw).lower()
    return "bgk"


def _echo_streaming(basic: dict[str, Any], flow: dict[str, Any]) -> str:
    """流送模式回显。`basic.streaming` 是 build_case 落盘的名字。"""
    raw = basic.get("streaming")
    if raw not in (None, ""):
        return str(raw).lower()
    # 兜底只服务手工编辑过的旧 YAML：basic.solver_type 是历史写法，
    # flowProperties.streaming 从未被任何落盘路径写过。
    if str(basic.get("solver_type") or "").lower() == "slbm":
        return "slbm"
    raw = flow.get("streaming")
    if raw not in (None, ""):
        return str(raw).lower()
    return "ab"


def _echo_viscosity(flow: dict[str, Any]) -> float | dict[str, Any]:
    """黏度回显：YAML 里是结构，就整块回传——压平它才是嵌套字典的成因。"""
    raw = flow.get("viscosity")
    if raw is None:
        return 1e-5
    if isinstance(raw, dict):
        return dict(raw)
    return _num(raw, 1e-5) or 1e-5


def _echo_viscosity_summary(flow: dict[str, Any]) -> float | None:
    """导入预览里的黏度：结构取它的 value / As，保证摘要列得出来。"""
    raw = flow.get("viscosity")
    if raw is None:
        return None
    if isinstance(raw, dict):
        for key in ("value", "As"):
            v = _num(raw.get(key), None)
            if v is not None:
                return v
        return None
    return _num(raw, None)


def _echo_eos(flow: dict[str, Any]) -> str:
    """EOS 回显。缺省 compressible（与 build_case 的落盘默认一致）。"""
    raw = flow.get("eos")
    return str(raw).strip().lower() if raw not in (None, "") else "compressible"


# 求解器一定会按数值读的字段：脏值必须在**原始 YAML** 上报成 error，
# 而不是被宽松换算悄悄替换成缺省值（那会让校验通过、运行期才崩）。
_NUMERIC_FIELDS: tuple[tuple[str, str], ...] = (
    ("basic", "dimension"),
    ("spaceControl", "DX"),
    ("timeControl", "DT"),
    ("timeControl", "endTime"),
    ("timeControl", "writeInterval"),
)


def _check_numeric_fields(config: Any, errors: list[str]) -> None:
    """原始 YAML 数值字段体检（validate_config 的响亮那一半）。"""
    cfg = _as_dict(config)
    for section, key in _NUMERIC_FIELDS:
        node = _as_dict(cfg.get(section))
        if key in node and _num(node[key], None) is None:
            errors.append(f"{section}.{key} 必须是数值，实际是 {node[key]!r}")
    basic = _as_dict(cfg.get("basic"))
    if "steps" in basic and _num(basic["steps"], None) is None:
        errors.append(f"basic.steps 必须是数值，实际是 {basic['steps']!r}")


# ────────────────────────────────────────────────────────────────
# Serialisation safety net
# ────────────────────────────────────────────────────────────────
def _clean(obj: Any) -> Any:
    """Recursively convert anything non-JSON/YAML-serialisable to a plain value.

    The solver's ``build_case`` returns a config dict that can contain
    ``Enum`` members (e.g. ``Streaming.ab``) and ``Path`` objects. YAML
    writers cannot serialise those, so we normalise them here exactly once,
    at the seam — every config that leaves the bridge is plain data.
    """
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    return obj

_SOLVER_AVAILABLE: bool | None = None
_LAST_IMPORT_ERROR: str | None = None


# ────────────────────────────────────────────────────────────────
# Import plumbing
# ────────────────────────────────────────────────────────────────
def _ensure_on_path() -> None:
    src = str(settings.SRC_DIR)
    if src not in sys.path:
        sys.path.insert(0, src)


def solver_available() -> bool:
    """Cheap probe: can we import the case factory (no Taichi JIT)?"""
    global _SOLVER_AVAILABLE, _LAST_IMPORT_ERROR
    if _SOLVER_AVAILABLE is None:
        _ensure_on_path()
        try:
            importlib.import_module("LBM.config._case_factory")
            _SOLVER_AVAILABLE = True
        except Exception as exc:  # pragma: no cover - depends on env
            _LAST_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"
            _SOLVER_AVAILABLE = False
            log.warning("Solver package unavailable: %s", _LAST_IMPORT_ERROR)
    return _SOLVER_AVAILABLE


def solver_health() -> dict[str, Any]:
    return {
        "available": solver_available(),
        "src_dir": str(settings.SRC_DIR),
        "package_dir": str(settings.LBM_PACKAGE_DIR),
        "error": _LAST_IMPORT_ERROR,
        "launch_mode": settings.SOLVER_LAUNCH_MODE,
        "extra_args": settings.SOLVER_EXTRA_ARGS,
    }


def _case_factory():
    _ensure_on_path()
    return importlib.import_module("LBM.config._case_factory")


def _codec():
    """The config codec module, or None when the solver is not importable.

    Console 的设计前提是**能脱机跑**（前端不必先装好求解器），所以 codec
    取不到时 `load_yaml` / `dump_yaml` 各自退回本模块的本地引擎，而不是
    抛 ImportError。取到时它们走的是与 CLI 完全同一个 codec。

    2026-10-14 新增：读、写、build 三条路此前各自持有一份 ruamel 引擎，
    于是「Console 写出的 YAML 也遵守 codec 的浮点口径」这条性质不成立。
    """
    try:
        _ensure_on_path()
        return importlib.import_module("LBM.config._config_codec")
    except Exception as exc:  # pragma: no cover - depends on env
        log.warning("config codec unavailable, using local YAML engine: %s", exc)
        return None


# ────────────────────────────────────────────────────────────────
# Velocity unit bridge
# ────────────────────────────────────────────────────────────────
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
    # 轴对称专有键：仅 axisym 落盘。`flow_format` 已随 `basic.flowFormat` 删除，
    # 旧载荷带非空值即 BuildError（不写进 YAML，写进去加载器也会 raise）。
    _reject_removed_flow_format(clean_kwargs.pop("flow_format", None))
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
        # axisym 直传 build_case：工厂在配置生成的同一趟里校验组合
        # （axisym 要求 dim=2）并落 basic.axisym。
        # 工厂拒绝 ⇒ BuildError 上抛（HTTP 422）。**不得**换成本地拼装器：
        # 回退会静默丢掉工厂的 BC 类型白名单与轴组合护栏，控制台于是接受
        # 求解器根本跑不了的配置（历史上流格式键曾让每一次建算例都回退）。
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


def _heal_stl_paths(geometry: dict[str, Any]) -> dict[str, Any]:
    """STL zone 的 ``path`` 是建算例那台机器的绝对路径；换机/换工作区后按
    文件名在当前工作区 STL_DIR 找回（STL 由控制台上传，文件名即身份）。
    找不回时保留原值——求解器报错指向真实缺失，比静默替换更可诊断。
    """
    out: dict[str, Any] = {}
    for name, zone in geometry.items():
        if (isinstance(zone, dict) and str(zone.get("type")) == "stl"
                and zone.get("path") and not Path(str(zone["path"])).exists()):
            cand = settings.STL_DIR / Path(str(zone["path"])).name
            if cand.exists():
                zone = {**zone, "path": str(cand)}
                log.info("healed STL path for zone %s -> %s", name, cand)
        out[name] = zone
    return out


def _apply_zone_roles(cfg: dict[str, Any], porous_media: bool, assembly: list[dict[str, Any]] | None = None) -> None:
    """Per-zone material roles -> ordered initialCondition.solid entries.

    Zones may carry ``role``: "concrete" (impermeable wall), "poro" (porous
    solid, with optional ``porosity``/``darcy``) or "substract" (cavity —
    e.g. a tube bore or a square hole cut out of a block). Entries keep the
    zone order, which is the order the solver applies them in, so
    outer-shell first + substract after yields tubes/holes.
    Zones without a role default to concrete (poro when the porous module is
    on and no zone declares a role at all — the previous all-zones default).

    ``assembly`` (when non-empty) is the ordered step list from the Setup
    view and overrides plain zone order: ``{"kind": "zone", "key": ...}``
    steps emit that zone's entry, ``{"kind": "invert"}`` steps emit a global
    solid<->fluid flip at that position — so "draw bore -> invert -> add
    more solids inside the bore" is expressible.
    """
    geom = cfg.get("geometry") or {}
    if not geom:
        return
    if assembly:
        entries: dict[str, dict[str, Any]] = {}
        inv = 0
        for step in assembly:
            if not isinstance(step, dict):
                continue
            if str(step.get("kind")) == "invert":
                inv += 1
                entries[f"invert{inv}"] = {"zone": "ALL", "type": "invert"}
                continue
            name = str(step.get("key") or "")
            zone = geom.get(name)
            if not isinstance(zone, dict):
                continue  # zone deleted after the assembly was built
            role = str(zone.get("role") or "concrete").lower()
            entries[f"{role}_{name}"] = _zone_entry(name, zone, role)
        if entries:
            cfg.setdefault("initialCondition", {})["solid"] = entries
            return
    if not any(isinstance(z, dict) and z.get("role") for z in geom.values()):
        default_role = "poro" if porous_media else "concrete"
        entries = {
            "solid1": {"zone": "ALL", "type": default_role,
                       **({"porosity": 0.4, "porousModel": "darcy", "darcy": 2.5e6}
                          if default_role == "poro" else {})}
        }
    else:
        entries = {}
        for name, zone in geom.items():
            role = str(zone.get("role") or "concrete").lower()
            entries[f"{role}_{name}"] = _zone_entry(name, zone, role)
    cfg.setdefault("initialCondition", {})["solid"] = entries


def _zone_entry(name: str, zone: dict[str, Any], role: str) -> dict[str, Any]:
    """One ordered solid entry for a geometry zone, per its material role."""
    if role == "poro":
        return {
            "zone": name,
            "type": "poro",
            "porosity": _as_float(zone.get("porosity", 0.4), f"geometry.{name}.porosity"),
            "porousModel": "darcy",
            "darcy": _as_float(zone.get("darcy", 2.5e6), f"geometry.{name}.darcy"),
        }
    if role == "substract":
        return {"zone": name, "type": "substract"}
    return {"zone": name, "type": "concrete"}


def write_config(config: dict[str, Any], path: str | Path) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    config = _clean(config)
    if solver_available():
        try:
            return _case_factory().write_case(config, path)
        except Exception:
            log.exception("write_case failed, using local YAML writer")
    return _fallback_write(config, path)


def load_yaml(text: str) -> dict[str, Any]:
    """解析 YAML 文本 —— 走 codec 这个唯一入口（与求解器同一解析器、同一标量口径）。

    不得改用 pyyaml：YAML 1.1 下 `1e-05` 无小数点是字符串，pyyaml 会把
    float 读成 str，回写后毒化配置（详见 DEVELOPMENT.md 踩坑 #2）。

    2026-10-14：原实现在本模块里自己 new 一个 `ruamel.yaml.YAML(typ="safe",
    pure=True)`，绕开了 codec 的浮点写出口，于是「Console 写出的 YAML 在
    pyyaml 眼里全是 float」这条性质只是碰巧成立（ruamel 读 `1e-05` 也是
    float）。三处引擎（`_case_factory.write_case` / 本函数 / `dump_yaml`）是
    同一个问题的三个入口，本轮一并并到 codec。

    `_check_shape` 留在本模块：它是 HTTP 面的护栏（400 层嵌套会让
    `/cases/parse` 直接 500），与解析器无关。
    """
    codec = _codec()
    if codec is not None:
        data = codec.loads_yaml(text, origin="<console>")
    else:  # 求解器不在 path 上时的降级（Console 的设计前提就是能脱机跑）
        import ruamel.yaml

        data = ruamel.yaml.YAML(typ="safe", pure=True).load(text)
        if data is None:
            data = {}
        if not isinstance(data, dict):
            raise ValueError("top-level YAML node must be a mapping")
    if not isinstance(data, dict):
        raise ValueError("top-level YAML node must be a mapping")
    _check_shape(data)
    return data


# 深度/规模上限：递归遍历与 YAML 序列化在第 ~600 层就爆栈（实测 400 层嵌套
# 让 /cases/parse 直接 500）。真正的算例配置深度 ≤ 6，这里给的是「不是算例」
# 的护栏，不是能力上限。
_MAX_DEPTH = 40
_MAX_NODES = 200_000


def _check_shape(data: Any) -> None:
    """迭代式深度/节点数检查（显式栈，自身不受嵌套深度影响）。"""
    stack: list[tuple[Any, int]] = [(data, 1)]
    seen = 0
    while stack:
        node, depth = stack.pop()
        seen += 1
        if seen > _MAX_NODES:
            raise ValueError(f"YAML 节点数超过 {_MAX_NODES} 上限（不是算例配置）")
        if depth > _MAX_DEPTH:
            raise ValueError(f"YAML 嵌套深度超过 {_MAX_DEPTH} 层上限（不是算例配置）")
        if isinstance(node, dict):
            stack.extend((v, depth + 1) for v in node.values())
        elif isinstance(node, (list, tuple)):
            stack.extend((v, depth + 1) for v in node)


def dump_yaml(config: dict[str, Any]) -> str:
    """Serialize a config dict to YAML text —— 走 codec 这个唯一出口。

    2026-10-14：原实现在本模块里 new 一个裸 `ruamel.yaml.YAML()`，写出的浮点
    不带小数点（`DT: 1e-05`）。codec 强制 `1.0e-05`，于是 ruamel 与 pyyaml
    读出同一类型，「JSON 与 YAML 完全一致」不再依赖读法。pyyaml 的两条兜底
    分支保留（Console 要能在求解器缺席时脱机跑），但它们只是兜底。

    `_clean` 留在本模块：它把 Enum / Path 拍成纯值，是 HTTP 面的输入净化，
    与序列化器无关。
    """
    config = _clean(config)
    codec = _codec()
    if codec is not None:
        try:
            return codec.dumps_yaml(config)
        except Exception:
            log.exception("codec dumps_yaml failed, using local YAML writer")
    try:
        import ruamel.yaml

        yaml = ruamel.yaml.YAML()
        yaml.default_flow_style = False
        from io import StringIO

        buf = StringIO()
        yaml.dump(config, buf)
        return buf.getvalue()
    except Exception:
        import yaml as pyyaml

        try:
            return pyyaml.safe_dump(config, sort_keys=False, allow_unicode=True)
        except Exception:
            # Last-resort: force-flatten anything still unserialisable.
            return pyyaml.safe_dump(_clean(config), sort_keys=False, allow_unicode=True)


# ── Fallback builder (solver-offline path) ───────────────────────
_FACES_2D = ("left", "right", "down", "up")
_FACES_3D = _FACES_2D + ("forward", "back")
_DEFAULT_BC = {
    "left": "inlet",
    "right": "outlet",
    "down": "wall",
    "up": "wall",
    "forward": "wall",
    "back": "wall",
}


def _v3(seq: list[float] | None) -> list[float]:
    s = list(seq or [])
    return (s + [0.0] * 3)[:3]


def _fallback_build(**kw: Any) -> dict[str, Any]:
    dim = int(kw.get("dim", 2))
    nx, ny, nz = int(kw.get("nx", 200)), int(kw.get("ny", 50)), int(kw.get("nz", 1))
    dx, dt = float(kw.get("dx", 1e-3)), float(kw.get("dt", 1e-5))
    steps = int(kw.get("steps", 1000))
    geom = [nx * dx, ny * dx] if dim == 2 else [nx * dx, ny * dx, nz * dx]

    faces = _FACES_2D if dim == 2 else _FACES_3D
    bc_overrides: dict[str, str] = kw.get("bc") or {}
    boundary: dict[str, Any] = {}
    for face in faces:
        btype = bc_overrides.get(face, _DEFAULT_BC[face])
        entry: dict[str, Any] = {"flow": {"type": btype}}
        if btype == "inlet":
            entry["flow"]["velocity"] = _v3(kw.get("inlet_velocity"))
        if btype == "outlet":
            entry["flow"]["rho"] = 1.0
        boundary[face] = entry

    basic: dict[str, Any] = {
        "name": kw.get("name", "case"),
        "dimension": dim,
        "arch": kw.get("arch", "cpu"),
        "collisionModel": str(kw.get("collision", "bgk")).upper(),
        "solver_type": "slbm" if str(kw.get("streaming")) == "slbm" else "lbm",
    }
    if kw.get("axisym") and dim == 2:
        basic["axisym"] = True
    cfg: dict[str, Any] = {
        "basic": basic,
        "module": {
            "flow": True,
            "temperature": bool(kw.get("temperature")),
            "chemistry": bool(kw.get("chemistry")),
            "porous_media": bool(kw.get("porous_media")),
            "radiation": bool(kw.get("radiation")),
        },
        "spaceControl": {"geometry": geom, "DX": dx},
        "timeControl": {"DT": dt, "endTime": steps * dt},
        "flowProperties": {
            "viscosity": kw.get("viscosity", 1e-5),
            "streaming": kw.get("streaming", "ab"),
        },
        "boundaryCondition": boundary,
    }
    if kw.get("body_force"):
        cfg["flowProperties"]["bodyForce"] = _v3(kw.get("body_force"))
    if kw.get("initial_velocity"):
        cfg["initialCondition"] = {"velocity": _v3(kw.get("initial_velocity"))}
    if kw.get("geometry"):
        cfg["geometry"] = kw["geometry"]
    return cfg


def _fallback_write(config: dict[str, Any], path: Path) -> str:
    path.write_text(dump_yaml(config), encoding="utf-8")
    return str(path.resolve())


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
        # `basic.flowFormat` 已删除：不回显、不转发（回显只会把它重新写进
        # YAML 再被加载器 raise；旧档里的该键由加载器自己点名拒绝）。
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


# ────────────────────────────────────────────────────────────────
# Field catalogue (what the post-processor can display)
# ────────────────────────────────────────────────────────────────
FIELD_CATALOGUE: list[dict[str, Any]] = [
    {"key": "umag", "label": "速度模量 |u|", "group": "流场 FLOW", "unit": "m/s"},
    {"key": "ux", "label": "速度 Ux", "group": "流场 FLOW", "unit": "m/s"},
    {"key": "uy", "label": "速度 Uy", "group": "流场 FLOW", "unit": "m/s"},
    {"key": "uz", "label": "速度 Uz", "group": "流场 FLOW", "unit": "m/s"},
    {"key": "rho", "label": "密度 ρ", "group": "流场 FLOW", "unit": "—"},
    # `p` 是从格点密度推的**无量纲**格点压力 (ρ−1)/3，不是 Pa。它和 p_abs 的
    # 关系是 p_abs = P0 + ρ_ref(T)·u_ref²·p，且斜率 ρ_ref(T)=P0/(R·T) 取各自格点
    # 的局地温度——**不能用单一标量在控制台侧反推**（620 K / T_ref=305 K 下实测
    # 差 2.03×）。所以两条并列保留，但单位必须各归各：这条标无量纲。
    {"key": "p", "label": "格点压力 (ρ−1)/3", "group": "流场 FLOW", "unit": "—"},
    # 压力台账（basic.pressureEvolution，ax 专有）的真实导出场。三个都不依赖
    # 任何 module 开关，只依赖 basic.pressureEvolution —— 见 fields_for 的过滤。
    {"key": "p_abs", "label": "绝对压力 p_abs", "group": "压力台账 PRESSURE", "unit": "Pa"},
    {"key": "rho_g", "label": "气相真实密度 ρ_g", "group": "压力台账 PRESSURE", "unit": "kg/m³"},
    {"key": "div_u", "label": "胀量 ∇·u", "group": "压力台账 PRESSURE", "unit": "1/s"},
    {"key": "vort", "label": "涡量 ω", "group": "流场 FLOW", "unit": "1/s"},
    {"key": "Tf", "label": "流体温度 T_f", "group": "温度场 THERMAL", "unit": "K"},
    {"key": "Ts", "label": "固体温度 T_s", "group": "温度场 THERMAL", "unit": "K"},
    {"key": "T", "label": "温度 T", "group": "温度场 THERMAL", "unit": "K"},
    {"key": "Y_N2", "label": "N₂ 质量分数", "group": "组分 SPECIES", "unit": "—"},
    {"key": "Y_wood", "label": "wood 质量分数", "group": "组分 SPECIES", "unit": "—"},
    {"key": "conversion", "label": "转化率 α", "group": "组分 SPECIES", "unit": "—"},
    {"key": "solid", "label": "固相标记 solid", "group": "几何 GEOMETRY", "unit": "—"},
    {"key": "epsilon", "label": "孔隙率 ε", "group": "几何 GEOMETRY", "unit": "—"},
]


def fields_for(config: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Filter the catalogue by the modules actually enabled in a config.

    三个过滤维度对应三种「场会不会真的出现在帧里」的原因：温度组看 temperature
    模块、组分组看 chemistry 模块，而压力台账组看的是
    ``basic.pressureEvolution`` —— 它既不是 module 开关，也只在 ax/2D 上有实现。
    """
    module = ((config or {}).get("module") or {})
    basic = ((config or {}).get("basic") or {})
    pres_on = bool(basic.get("pressureEvolution", False))
    out = []
    for f in FIELD_CATALOGUE:
        enabled = True
        if f["group"].startswith("温度") and not module.get("temperature", True):
            enabled = False
        if f["group"].startswith("组分") and not module.get("chemistry", True):
            enabled = False
        if f["group"].startswith("压力台账") and not pres_on:
            enabled = False
        out.append({**f, "enabled": enabled})
    return out


# Provenance: develop-evolved bridge implementation, moved verbatim when the 2026-10-24 remediation facade was merged.
