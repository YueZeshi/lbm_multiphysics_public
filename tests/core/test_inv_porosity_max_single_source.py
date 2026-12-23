"""test_inv_porosity_max_single_source.py — 孔隙率倒数上限在三格式里是同一个常量。

审计 ``docs/audit/numerical_guard_clamp_audit_2026-10-16.md`` §四 把
``ti.min(scale, 1e6)`` 记为「有门、仅作完整性」，实测**不成立**：2026-11-10 全树扫描
（``src/LBM`` 153 kernel + 477 ti.func）读出 **16 处裸 ``1e6``**，分布在 2D 7 / 3D 6 / ax 3，
既没有单源、也没有任何门锁值 —— 改一处另外十五处看不见。其中 3D SLBM 的一处随未被调用的
Guo 力 helper 在 7715b0a92 退役，现值 15 处（2D 7 / 3D 5 / ax 3）。

它守的是什么：``eps = 1 − solid`` 是气相体积分数，多孔平衡态的二阶层
``4.5(e·u)²·scale − 1.5u²·scale`` 与 SLBM/Guo 力项都带 ``scale = 1/eps``。``eps → 0``
（某格被数值噪声推成满固体）时 ``u²/eps`` 在 f32 里溢出，inf 经 feq 污染整场。所以
``INV_POROSITY_MAX`` 等价于「孔隙率地板 1e-6」，是**奇点守卫不是物理钳位**：工作域内
最紧的账（``tests/axisym/test_ax_porous_advective_guard.py``）离本界 1e4× 以上。

这些腿钉住：单一定义、值不许被悄悄改小/改大、全树无裸 ``min(<expr>, 1e6)``、15 个站点
一个不少且分布固定、每个站点都被 ``ti.min`` 包住、使用方都真的 import、扫描器有牙。
"""

from __future__ import annotations

import ast
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "LBM"
CONST = "INV_POROSITY_MAX"
CONSTANT_FILE = SRC / "util" / "constant.py"

# 2026-11-10 实测 16 处；7715b0a92 退役未调用的 slbm_apply_guo_force_3d
# 带走 1 处（算术只在被删的 helper 里）⇒ 现值 15。少一处 = 某个格式丢了这个
# 守卫（物理改动）；多一处 = 新格式抄本，必须在这里显式登记。
EXPECTED_SITES = {
    "LBM2D/_collision.py": 1,
    "LBM2D/_flow.py": 6,
    "LBM3D/_evolution.py": 3,
    "LBM3D/_slbm.py": 2,      # 第 3 处随未调用的 Guo helper 于 7715b0a92 退役
    "LBM_ax/_flow.py": 1,
    "LBM_ax/_slbm.py": 2,
}


def _name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Name):
        return node.id
    return None


def _module(path: pathlib.Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"))


def _tree_sources() -> list[pathlib.Path]:
    return sorted(SRC.rglob("*.py"))


def _const_caps(tree: ast.AST) -> list[ast.Call]:
    """``min(..., INV_POROSITY_MAX)``-shaped calls."""
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or _name(node.func) != "min":
            continue
        if any(isinstance(a, ast.Name) and a.id == CONST for a in node.args):
            out.append(node)
    return out


def _bare_six_million_caps(tree: ast.AST) -> list[str]:
    """``min(<expr>, 1e6)`` with the literal — the pre-2026-11-10 shape."""
    hits = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or _name(node.func) != "min":
            continue
        if len(node.args) < 2:
            continue
        tail = node.args[-1]
        if isinstance(tail, ast.Constant) and tail.value == 1e6:
            hits.append(f"line {node.lineno}: {ast.unparse(node)}")
    return hits


def test_the_constant_is_defined_once_in_constant_py_and_is_still_1e6():
    defs = []
    for path in _tree_sources():
        for node in ast.walk(_module(path)):
            if not isinstance(node, ast.Assign):
                continue
            if any(isinstance(t, ast.Name) and t.id == CONST for t in node.targets):
                defs.append((path, node))
    assert len(defs) == 1, (
        f"{CONST} must have exactly one definition in src/LBM, found "
        f"{[f'{p.relative_to(ROOT).as_posix()}:{n.lineno}' for p, n in defs]}"
    )
    path, node = defs[0]
    assert path == CONSTANT_FILE, (
        f"{CONST} lives in {path.relative_to(ROOT).as_posix()}, not util/constant.py"
    )
    assert isinstance(node.value, ast.Constant) and node.value.value == 1e6, (
        f"{CONST} must stay 1e6 (porosity floor 1e-6; the value has no derivation "
        f"but the order of magnitude is load-bearing): found {ast.unparse(node.value)}"
    )


def test_no_bare_six_million_cap_is_left_in_the_source():
    offenders = [
        f"{p.relative_to(ROOT).as_posix()} {hit}"
        for p in _tree_sources()
        for hit in _bare_six_million_caps(_module(p))
    ]
    assert not offenders, (
        f"bare `min(<expr>, 1e6)` survived at {offenders}: route them through "
        f"{CONST} so one format cannot drift away from the other two"
    )


def test_all_fifteen_sites_use_the_constant_and_match_the_census():
    got: dict[str, int] = {}
    for path in _tree_sources():
        caps = _const_caps(_module(path))
        if caps:
            got[path.relative_to(SRC).as_posix()] = len(caps)
    assert got == EXPECTED_SITES, (
        f"expected {EXPECTED_SITES}, found {got}. A disappearance means a format "
        f"lost the singularity guard (physics change); an extra site is a new copy "
        f"that must be registered here deliberately."
    )


@pytest.mark.parametrize("rel", sorted(EXPECTED_SITES))
def test_every_site_imports_the_constant(rel):
    """Used-but-unimported is an F821 that Taichi's trace never reaches."""
    tree = _module(SRC / rel)
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
    }
    assert CONST in imported, (
        f"{rel} uses {CONST} but never imports it; imports = {sorted(imported)}"
    )


def test_the_scanners_have_teeth(tmp_path):
    bare = tmp_path / "bare.py"
    bare.write_text(
        "import taichi as ti\n"
        "def f(scale):\n"
        "    return ti.min(scale, 1e6)\n",
        encoding="utf-8",
    )
    fixed = tmp_path / "fixed.py"
    fixed.write_text(
        "import taichi as ti\n"
        "from ..util.constant import INV_POROSITY_MAX\n"
        "def f(scale):\n"
        "    return ti.min(scale, INV_POROSITY_MAX)\n",
        encoding="utf-8",
    )
    assert len(_bare_six_million_caps(_module(bare))) == 1, (
        "the bare-literal scanner missed min(scale, 1e6)"
    )
    assert not _bare_six_million_caps(_module(fixed)), (
        "the bare-literal scanner fired on the constant form"
    )
    assert len(_const_caps(_module(fixed))) == 1, (
        "the constant-cap scanner missed min(scale, INV_POROSITY_MAX)"
    )
    assert not _const_caps(_module(bare)), (
        "the constant-cap scanner fired on the bare-literal form"
    )
