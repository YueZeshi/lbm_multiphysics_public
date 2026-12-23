"""bridge 门面化的架构护栏（P1-B1 整改的回归网）。

三条硬规则一旦被破坏，前端就会重新长成「唯一可 import LBM 的 1000 行神模块」，
所以在这里用测试钉死，而不是写在注释里等人自觉遵守。
"""

from __future__ import annotations

import re
from pathlib import Path

from server.services import bridge

SERVICES_DIR = Path(bridge.__file__).resolve().parent
BRIDGE_PATH = SERVICES_DIR / "bridge.py"


def test_bridge_stays_a_facade():
    """bridge.py 只做门面：<= 300 行（整改前 1024 行）。"""
    n = len(BRIDGE_PATH.read_text(encoding="utf-8").splitlines())
    assert n <= 300, f"bridge.py {n} 行 —— 门面不该承载实现，请继续往子模块拆"


def test_all_public_symbols_reachable():
    """__all__ 里的每个名字都必须真的能取到（门面不能只 export 半个 API）。"""
    for name in bridge.__all__:
        assert hasattr(bridge, name), f"bridge.{name} 缺失"


def test_only_solver_gate_imports_lbm():
    """硬规则：frontend/ 里只有 bridge 这条接缝能碰 LBM。

    实现上收敛到 solver_gate —— 任何新模块直接 import LBM 都会让「求解器内部
    坏掉时 Web 应用照常起来」这条性质失效（import 失败的降级只在闸门里）。
    """
    pat = re.compile(r'^\s*(from\s+LBM\b|import\s+LBM\b|import_module\(\s*["\']LBM)')
    offenders: list[str] = []
    for path in sorted(SERVICES_DIR.glob("*.py")):
        if path.name == "solver_gate.py":
            continue
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if pat.match(line):
                offenders.append(f"{path.name}:{i}: {line.strip()}")
    assert not offenders, "绕过接缝直连求解器：\n" + "\n".join(offenders)


def test_submodules_import_cleanly():
    """子模块依赖必须无环 —— 能单独 import 即为证。"""
    import importlib

    for mod in (
        "coerce",
        "units",
        "solver_gate",
        "fallback",
        "zones",
        "yamlio",
        "builder",
        "roundtrip",
        "inspect",
        "fields",
    ):
        assert importlib.import_module(f"server.services.{mod}") is not None


def test_no_submodule_is_a_god_module():
    """拆分后每个子模块 <= 300 行；超限说明又长出了一个 god module。

    （doc_index / vtk_reader / case_store / run_manager 不在本次拆分范围，
    它们是既有大模块，另行整改。）
    """
    for name in (
        "builder.py",
        "coerce.py",
        "fallback.py",
        "fields.py",
        "inspect.py",
        "roundtrip.py",
        "solver_gate.py",
        "units.py",
        "yamlio.py",
        "zones.py",
    ):
        n = len((SERVICES_DIR / name).read_text(encoding="utf-8").splitlines())
        assert n <= 300, f"{name} {n} 行 —— 超限，继续拆"
