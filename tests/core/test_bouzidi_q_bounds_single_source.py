"""Bouzidi wall-distance weight bounds: single-sourced, and live rather than decorative.

`q = ti.min(BOUZIDI_Q_CEIL, ti.max(BOUZIDI_Q_FLOOR, 1 - solid))` turns the solid
volume fraction into the Bouzidi interpolation weight used by

    f_miss = q * f_opp(self) + (1 - q) * f_opp(neighbour)

Three copies of the clamp existed as bare literals -- `LBM2D/_bchandler.py::
_bouzidi_wall` (curved wall), `LBM2D/_bchandler.py::_bouzidi_wall_2d_AA` (the
AA/NEE channel), and `LBM3D/_bchandler.py::_bouzidi_wall_3d` -- with no single
source and no gate (magic-number re-audit, section 4 "X class").

What this gate pins:

  1. two definitions, in one place, values unchanged (a rename cannot move the
     interpolation);
  2. no bare clamp literal left anywhere in ``src/LBM``;
  3. exactly the three known sites, all with both bounds named and the same
     nesting (ceiling outside, floor inside), each inside a Bouzidi handler;
  4. the bounds are **live**: `q` is an interpolation weight, so the clamp only
     does something if `1 - solid` can leave ``(BOUZIDI_Q_FLOOR, BOUZIDI_Q_CEIL)``.
     It can, at both ends: `LBM2D/_initialize.py:54` writes ``solid = 0.0`` (so
     `1 - solid = 1` overflows the ceiling) and the voxelised geometry mask is
     boolean while the evolving-solid path stores
     ``ti.max(0.01, ti.min(1.0, rhos/rho1))`` (so `solid -> 1`, `1 - solid -> 0`,
     underflows the floor).  The leg asserts the window is strictly inside
     ``(0, 1)`` -- the code facts are named in prose because the solid field is
     written from numpy masks at runtime;
  5. the two using modules really import both names;
  6. the scanners prove their teeth on synthetic input, including a near miss.

Note the shape is deliberately narrow: `solid[i] = ti.max(0.01, ti.min(1.0,
rhos/rho1))` in `LBM2D/_step_sources.py:740/856` and `LBM2D/_evolution.py:938`
reuses the same literal `0.01` for a *different* role (the solid-fraction floor
of the pyrolysis path, a physical clamp), and a tree-wide "grep 0.01" would
conflate them.  This scanner requires the ``1.0 - solid`` argument, so it only
ever sees the Bouzidi family.

Pure AST, zero JIT, default lane.
"""

from __future__ import annotations

import ast
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "LBM"

CEIL = "BOUZIDI_Q_CEIL"
FLOOR = "BOUZIDI_Q_FLOOR"
CEIL_VALUE = 0.99
FLOOR_VALUE = 0.01
DEFINITION_FILE = "util/constant.py"
EXPECTED_SITES = {
    "src/LBM/LBM2D/_bchandler.py": 2,
    "src/LBM/LBM3D/_bchandler.py": 1,
}
HANDLER_MARKER = "bouzidi"


def _tree(path: pathlib.Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"))


def _trees(root: pathlib.Path) -> list[tuple[pathlib.Path, ast.Module]]:
    return [(p, _tree(p)) for p in sorted(root.rglob("*.py"))]


def _clamp_shape(node: ast.AST) -> tuple[ast.Call, ast.Call] | None:
    """``min(<ceil>, max(<floor>, <expr mentioning solid>))`` -> (outer, inner)."""
    if not (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "min"
        and len(node.args) == 2
        and isinstance(node.args[1], ast.Call)
    ):
        return None
    inner = node.args[1]
    if not (
        isinstance(inner.func, ast.Attribute)
        and inner.func.attr == "max"
        and len(inner.args) == 2
    ):
        return None
    if "solid" not in ast.unparse(inner.args[1]):
        return None
    return node, inner


def _bare_q_clamps(tree: ast.AST) -> list[int]:
    """Lines where either bound is a float literal strictly inside (0, 1)."""
    out = []
    for node in ast.walk(tree):
        shape = _clamp_shape(node)
        if shape is None:
            continue
        outer, inner = shape
        bounds = (outer.args[0], inner.args[0])
        if all(
            isinstance(b, ast.Constant) and isinstance(b.value, float) and 0.0 < b.value < 1.0
            for b in bounds
        ):
            out.append(node.lineno)
    return sorted(out)


def _q_clamp_sites(tree: ast.AST) -> list[tuple[int, tuple[ast.expr, ast.expr]]]:
    out = []
    for node in ast.walk(tree):
        shape = _clamp_shape(node)
        if shape is None:
            continue
        outer, inner = shape
        out.append((node.lineno, (outer.args[0], inner.args[0])))
    return sorted(out)


def _as_name(node: ast.AST) -> str:
    return node.id if isinstance(node, ast.Name) else ast.unparse(node)


def _enclosing_function(tree: ast.AST, lineno: int) -> str | None:
    best = None
    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            last = max((getattr(n, "lineno", 0) for n in ast.walk(fn)), default=0)
            if fn.lineno <= lineno <= last and (best is None or fn.lineno > best.lineno):
                best = fn
    return best.name if best else None


def _definition_sites(tree: ast.AST, name: str) -> list[ast.Assign]:
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == name:
                    out.append(node)
    return out


def test_both_bounds_are_defined_once_and_keep_their_values():
    found: dict[str, list[str]] = {FLOOR: [], CEIL: []}
    values: dict[str, list[float]] = {FLOOR: [], CEIL: []}
    trees = _trees(SRC)
    assert len(trees) > 50, f"only {len(trees)} modules under {SRC} -- gate has no teeth"
    for path, tree in trees:
        rel = path.relative_to(ROOT).as_posix()
        for name in (FLOOR, CEIL):
            for node in _definition_sites(tree, name):
                found[name].append(f"{rel}:{node.lineno}")
                assert isinstance(node.value, ast.Constant), (
                    f"{rel}:{node.lineno} -- {name} must stay a literal"
                )
                values[name].append(node.value.value)
    for name, expected in ((FLOOR, FLOOR_VALUE), (CEIL, CEIL_VALUE)):
        assert len(found[name]) == 1, f"expected one definition of {name}, got {found[name]}"
        assert found[name][0].startswith(f"src/LBM/{DEFINITION_FILE}:"), (
            f"{name} must live in src/LBM/{DEFINITION_FILE}, got {found[name][0]}"
        )
        assert values[name][0] == expected, (
            f"{name} is {values[name][0]!r}, expected {expected!r} -- the interpolation "
            "weight would move"
        )


def test_no_bare_q_clamp_literal_is_left_in_the_source():
    offenders: list[str] = []
    for path, tree in _trees(SRC):
        rel = path.relative_to(ROOT).as_posix()
        offenders += [f"{rel}:{line}" for line in _bare_q_clamps(tree)]
    assert offenders == [], (
        f"bare Bouzidi q-clamp literals left -- use util.constant.{FLOOR}/{CEIL}: {offenders}"
    )


def test_the_three_known_sites_use_the_named_bounds_in_the_same_order():
    counts: dict[str, int] = {}
    problems: list[str] = []
    for path, tree in _trees(SRC):
        rel = path.relative_to(ROOT).as_posix()
        sites = _q_clamp_sites(tree)
        if not sites:
            continue
        counts[rel] = len(sites)
        for lineno, (ceil_arg, floor_arg) in sites:
            if _as_name(ceil_arg) != CEIL:
                problems.append(f"{rel}:{lineno} outer bound is {_as_name(ceil_arg)!r}, want {CEIL}")
            if _as_name(floor_arg) != FLOOR:
                problems.append(f"{rel}:{lineno} inner bound is {_as_name(floor_arg)!r}, want {FLOOR}")
            fn = _enclosing_function(tree, lineno) or "<module>"
            if HANDLER_MARKER not in fn.lower():
                problems.append(f"{rel}:{lineno} lives in {fn}, not a Bouzidi handler")
    assert problems == [], "Bouzidi q-clamp site problems: " + "; ".join(problems)
    assert counts == EXPECTED_SITES, (
        f"the q-clamp site distribution moved: {counts}, expected {EXPECTED_SITES} "
        "-- a new copy must be named here deliberately"
    )


def test_the_bounds_are_live_not_vacuous():
    window = [FLOOR_VALUE, CEIL_VALUE]
    assert 0.0 < window[0] < window[1] < 1.0, (
        f"the bounds {window} must be strictly inside (0, 1) or the clamp stops being a "
        "degeneracy guard"
    )
    # Reachability, cited rather than computed (the solid field is written from numpy
    # masks at runtime): solid = 0.0 is written by LBM2D/_initialize.py:54 and by
    # LBM3D/_initialize.py:54 -> 1 - solid = 1 > CEIL; solid -> 1 from the boolean
    # voxelised mask and from the solid-fraction stores -> 1 - solid -> 0 < FLOOR.
    writers: list[str] = []
    for path, tree in _trees(SRC / "LBM2D") + _trees(SRC / "LBM3D"):
        for node in ast.walk(tree):
            if not isinstance(node, ast.Assign):
                continue
            for tgt in node.targets:
                if isinstance(tgt, ast.Subscript) and "solid" in ast.unparse(tgt.value):
                    if isinstance(node.value, ast.Constant) and node.value.value in (0.0, 1.0):
                        writers.append(
                            f"{path.relative_to(ROOT).as_posix()}:{node.lineno}"
                            f"={node.value.value}"
                        )
    assert writers, (
        "no module stores a literal endpoint (0.0 / 1.0) into the solid field -- if the "
        "solid field is purely fractional now, re-derive the q bounds: " + str(writers)
    )


def test_the_using_modules_import_both_names():
    for rel in EXPECTED_SITES:
        tree = _tree(ROOT / rel)
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                imported |= {a.name for a in node.names}
        assert CEIL in imported, f"{rel} does not import {CEIL}"
        assert FLOOR in imported, f"{rel} does not import {FLOOR}"


def test_the_scanners_have_teeth(tmp_path: pathlib.Path) -> None:
    bare = tmp_path / "bare.py"
    bare.write_text(
        "import taichi as ti\n"
        "def _bouzidi_wall(solid):\n"
        "    q = ti.min(0.99, ti.max(0.01, 1.0 - solid))\n"
        "    return q\n",
        encoding="utf-8",
    )
    named = tmp_path / "named.py"
    named.write_text(
        "import taichi as ti\n"
        "from ..util.constant import BOUZIDI_Q_CEIL, BOUZIDI_Q_FLOOR\n"
        "def _bouzidi_wall_3d(solid):\n"
        "    q = ti.min(BOUZIDI_Q_CEIL, ti.max(BOUZIDI_Q_FLOOR, 1.0 - solid))\n"
        "    return q\n",
        encoding="utf-8",
    )
    assert _bare_q_clamps(_tree(bare)) == [3]
    assert _bare_q_clamps(_tree(named)) == []
    assert len(_q_clamp_sites(_tree(named))) == 1
    # A near miss must not count: the solid-fraction clamp reuses 0.01 for a
    # different role and is not a q clamp.
    near = tmp_path / "near.py"
    near.write_text(
        "import taichi as ti\n"
        "def step(self):\n"
        "    self.solid[i] = ti.max(0.01, ti.min(1.0, self.rhos[i] / self.rho1[i]))\n",
        encoding="utf-8",
    )
    assert _q_clamp_sites(_tree(near)) == []
    assert _bare_q_clamps(_tree(near)) == []
