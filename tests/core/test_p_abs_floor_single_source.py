"""test_p_abs_floor_single_source.py — 绝对压力地板只在 util/constant.py 定义一次。

``numerical_guard_census.py`` 在 2026-11-10 的读数里只剩一条 ``X CANDIDATE``：
``_P_ABS_FLOOR = 1.0``（``common/_pressure_ledger.py``）—— 具名、有散文、**零测试提及**
⇒ 按普查器自己的判据「没有门能看见它」。它的消费者是 2D 与 ax 共用的
``ledger_p_abs``（R13 同角色同算术），一旦有人把地板改回 ``EPS``（1e-12）或直接删掉
``max``，``rho_g = p/(R T)`` 就会在负密度过冲的格子上拿到负密度，经质量源换算毒化全场，
而**没有任何腿会响**。

它守的是什么：``p_abs = P0 + k_pa*(rho_lattice − 1)`` 只能通过非物理瞬态走到非正；
1.0 Pa 远低于任何声明参考压（~1e5 Pa），是奇点守卫不是物理钳位。

这些腿钉住：单一定义 + 位置 + 值、旧私有名不得复活、消费者必须 import 并在
``ledger_p_abs`` 里用它、内核里不得再出现裸 ``ti.max(..., 1.0)``、扫描器有牙。
"""

from __future__ import annotations

import ast
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "LBM"
CONST = "P_ABS_FLOOR"
CONSTANT_FILE = SRC / "util" / "constant.py"
CONSUMER = SRC / "common" / "_pressure_ledger.py"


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


def test_the_constant_is_defined_once_in_constant_py_and_is_one_pascal():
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
    assert isinstance(node.value, ast.Constant) and node.value.value == 1.0, (
        f"{CONST} must stay 1.0 Pa (far below any declared reference pressure; "
        f"EPS = 1e-12 would let a negative-pressure cell back into rho_g): "
        f"found {ast.unparse(node.value)}"
    )


def test_the_retired_private_name_does_not_come_back():
    hits = [
        f"{p.relative_to(ROOT).as_posix()}:{n.lineno}"
        for p in _tree_sources()
        for n in ast.walk(_module(p))
        if isinstance(n, ast.Name) and n.id == "_P_ABS_FLOOR"
    ]
    assert not hits, (
        f"the retired private name `_P_ABS_FLOOR` is back at {hits}: import {CONST} "
        f"from util/constant.py instead (one source, one gate)"
    )


def test_the_consumer_imports_it_and_uses_it_inside_ledger_p_abs():
    tree = _module(CONSUMER)
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
    }
    assert CONST in imported, (
        f"_pressure_ledger.py does not import {CONST}; imports = {sorted(imported)}"
    )
    func = next(
        (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "ledger_p_abs"),
        None,
    )
    assert func is not None, "ledger_p_abs disappeared -- the consumer role changed"
    used = [
        n
        for n in ast.walk(func)
        if isinstance(n, ast.Call)
        and _name(n.func) == "max"
        and any(isinstance(a, ast.Name) and a.id == CONST for a in n.args)
    ]
    assert used, (
        "ledger_p_abs no longer floors p_abs through P_ABS_FLOOR -- a bare literal or "
        "a dropped clamp here poisons rho_g on negative-density overshoot"
    )
    bare = [
        n
        for n in ast.walk(func)
        if isinstance(n, ast.Call)
        and _name(n.func) == "max"
        and any(isinstance(a, ast.Constant) and a.value == 1.0 for a in n.args)
    ]
    assert not bare, (
        f"ledger_p_abs carries a bare 1.0 floor at line {[n.lineno for n in bare]}: "
        f"route it through {CONST}"
    )


def test_the_scanner_has_teeth(tmp_path):
    planted = tmp_path / "planted.py"
    planted.write_text(
        "import taichi as ti\n"
        "_P_ABS_FLOOR = 1.0\n"
        "\n"
        "@ti.func\n"
        "def ledger_p_abs(p0, rho, k_pa):\n"
        "    return ti.max(p0 + k_pa * (rho - 1.0), _P_ABS_FLOOR)\n",
        encoding="utf-8",
    )
    tree = _module(planted)
    retired = [n for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == "_P_ABS_FLOOR"]
    assert retired, "the retired-name scanner missed a planted `_P_ABS_FLOOR`"
    func = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef))
    bare = [
        n
        for n in ast.walk(func)
        if isinstance(n, ast.Call)
        and _name(n.func) == "max"
        and any(isinstance(a, ast.Constant) and a.value == 1.0 for a in n.args)
    ]
    # The planted file uses the OLD name as the rail, so the bare-literal arm must NOT
    # fire on it -- it fires only when the constant itself is replaced by 1.0.
    assert not bare, "the bare-literal arm fired on the constant form"
