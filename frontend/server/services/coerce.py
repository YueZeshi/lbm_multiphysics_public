"""值强制转换与回显读数（bridge 的纯算术底座）。

Role: 把「YAML/表单里什么都可能出现的脏值」读成确定类型；以及按 build_case
      实际落盘的键名回显配置。
Callers: services/bridge.py（唯一消费者）。

为什么从 bridge.py 拆出来：这一段 170 行全是纯函数、零求解器依赖，却和
"solver 可用性探测 / 子进程参数构造"挤在同一个 1024 行的文件里。拆开后
bridge 只剩「与求解器打交道」这一件事，纯算术这里可以独立被测试。
"""
from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any


class BuildError(ValueError):
    """表单/配置被求解器工厂拒绝。

    必须冒到 HTTP 层（映射 422），不得回退到本地拼装器 —— 回退会绕开
    ``build_case`` 的全部护栏（BC 类型白名单、轴组合校验），控制台与求解器
    就此漂移而界面上一切正常（legacy flowFormat 曾让**每一次**建算例走回退）。
    """


# basic.flowFormat 的合法词汇。strict 是求解器唯一的格式（plain / Zhou2008
# 已于 2026-10-02 删除），但这个键仍然接受写入 `strict`（或空）——历史配置里
# 写着它的那批算例要能原样载入。退役的名字按名拒绝并说明原因，绝不静默忽略。
_FLOW_FORMATS = ("strict",)
_RETIRED_FLOW_FORMATS = {
    "plain": "plain（Zhou2008）已于 2026-10-02 随其全套核一起删除",
    "zhou2008": "plain（Zhou2008）已于 2026-10-02 随其全套核一起删除",
    "legacy": "legacy（体积式 G=r*f）已于 2026-09-24 删除",
    "develop": "legacy 的旧别名，已于 2026-09-24 删除",
}


def _normalise_flow_format(value: Any, axisym: bool) -> str | None:
    """ax 流格式取值：非轴对称一律 None（该键对 2D/3D 无意义，不写进 YAML）。"""
    fmt = str(value).strip().lower() if value not in (None, "") else ""
    if not axisym:
        return None
    if fmt in _RETIRED_FLOW_FORMATS:
        raise BuildError(
            f"flowFormat: {_RETIRED_FLOW_FORMATS[fmt]}——"
            "LBM_ax 现在只有一个格式（strict，Guo2009 变换式）。"
            "请删掉这个键，它已经没有任何含义。"
        )
    if fmt and fmt not in _FLOW_FORMATS:
        raise BuildError(
            f"flowFormat 只接受 strict（已删除 plain|legacy），got {fmt!r}"
        )
    return fmt or "strict"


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
