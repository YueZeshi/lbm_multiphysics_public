"""YAML 读写 —— 唯一出口是求解器 codec，本地引擎只在脱机时兜底。

YAML 1.1 下 ``1e-05`` 无小数点是字符串，pyyaml 会把 float 读成 str 并毒化
配置（DEVELOPMENT.md 踩坑 #2）。所以读、写都必须走 codec。
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from .coerce import _clean
from .solver_gate import _case_factory, _codec, solver_available

log = logging.getLogger("lbm_console.bridge")


def load_config_file(path: str | Path) -> dict[str, Any] | None:
    """按路径读算例文件 —— yaml / json 都走 codec（agent 产 JSON 的算例也要能开）。

    失败一律返回 None：调用方（case_store）只需知道「读不出来」，诊断信息在
    日志里。**必须由 codec 读**：pyyaml 会把 ``1e-05`` 读成 str，PATCH 回写后
    毒化配置。
    """
    codec = _codec()
    if codec is None:
        return None
    try:
        return codec.load_config(Path(path), plain=True)
    except Exception:
        log.warning("load_config failed for %s", path, exc_info=True)
        return None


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

def _fallback_write(config: dict[str, Any], path: Path) -> str:
    path.write_text(dump_yaml(config), encoding="utf-8")
    return str(path.resolve())
