"""vdW co-volume denominator floor: single-sourced, and pinned UNREACHABLE.

``LBM2D/_flow.py::eos_force`` builds the van der Waals pressure

    p(rho) = rho / (3 * (1 - b*rho)) - a * rho**2

and floors the co-volume denominator ``1 - b*rho``.  Without the floor a cell
whose density reaches the co-volume density ``rho = 1/b`` divides by zero in
f32 and the resulting inf/NaN leaves through the force term into the whole
field.  So it is a **singularity NaN guard, not a physical clamp** -- at the
floor the pressure is merely bounded (``rho / (3 * 1e-3) = 333.3 * rho``).

The *value* has no derivation (magic-number re-audit, section 2 #4:
"why 1e-3 rather than 1e-6 or 1e-9").  What this module pins is everything that
is assertable around it:

  1. the value lives in exactly one place -- ``util/constant.VDW_COVOLUME_FLOOR``
     -- and is still the same float, so a rename cannot move physics;
  2. no bare literal floor is left at any ``1.0 - <expr>`` site in ``src/LBM``;
  3. exactly one use site, the same shape, inside the ``VANDERWAALS`` branch of
     ``eos_force``;
  4. the floor stays unreachable in the in-tree corpus: the only non-zero ``b``
     under ``tests/`` is ``B_LU = 0.05`` in ``tests/flow/test_eos_vdw.py`` with
     ``rho`` at the reference density, giving an operative denominator 950x the
     floor.  Reaching the floor needs ``rho >= (1 - f)/b`` = the co-volume
     density itself, i.e. a density where the EOS has already left the branch it
     was fitted on.  **This leg is supposed to be able to fail**: if someone
     raises ``B_LU`` (or the floor) far enough to close that gap, the claim
     "unreachable, therefore no derivation needed" stops being true and the
     constant needs one;
  5. the scanners prove their teeth on synthetic input.

Pure AST, zero JIT, default lane.
"""

from __future__ import annotations

import ast
import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "LBM"
CONFIGS = ROOT / "configs"
CORPUS = ROOT / "tests" / "flow" / "test_eos_vdw.py"

FLOOR = "VDW_COVOLUME_FLOOR"
FLOOR_VALUE = 1.0e-3
DEFINITION_FILE = "util/constant.py"
SITE_FILE = "LBM2D/_flow.py"
ENCLOSING_FUNCTION = "eos_force"
B_NAME = "B_LU"
# Measured: 0.95 / 1e-3 = 950.  The leg exists to catch an order of
# magnitude of drift, not to model the field, so 100 is deliberately slack.
GAP_MIN = 100.0


def _tree(path: pathlib.Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"))


def _trees(root: pathlib.Path) -> list[tuple[pathlib.Path, ast.Module]]:
    return [(p, _tree(p)) for p in sorted(root.rglob("*.py"))]


def _is_floor_call(node: ast.AST) -> bool:
    """``max(1.0 - <product mentioning rho>, <second arg>)`` -- the co-volume shape.

    The shape is deliberately narrow.  ``max(1.0 - eps, 1e-12)`` (the emissivity
    and porosity denominators in ``_thermal.py`` / ``_step_sources.py``) is the
    same *letter* but a different term: it is not the co-volume ``1 - b*rho``,
    and a tree-wide scan that could not tell them apart would report three
    phantom offenders the day this gate was written.
    """
    if not (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "max"
        and len(node.args) == 2
    ):
        return False
    lhs = node.args[0]
    if not (
        isinstance(lhs, ast.BinOp)
        and isinstance(lhs.op, ast.Sub)
        and isinstance(lhs.left, ast.Constant)
        and lhs.left.value == 1.0
    ):
        return False
    right = lhs.right
    return (
        isinstance(right, ast.BinOp)
        and isinstance(right.op, ast.Mult)
        and "rho" in ast.unparse(right)
    )


def _bare_covolume_floors(tree: ast.AST) -> list[int]:
    """Lines where the floor is written as a small float literal."""
    out = []
    for node in ast.walk(tree):
        if not _is_floor_call(node):
            continue
        rhs = node.args[1]
        if (
            isinstance(rhs, ast.Constant)
            and isinstance(rhs.value, float)
            and 0.0 < rhs.value <= 0.1
        ):
            out.append(node.lineno)
    return sorted(out)


def _covolume_floor_sites(tree: ast.AST) -> list[ast.Call]:
    return [n for n in ast.walk(tree) if _is_floor_call(n)]


def _enclosing_function(tree: ast.AST, target: ast.AST) -> str | None:
    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for node in ast.walk(fn):
                if node is target:
                    return fn.name
    return None


def _definition_sites(tree: ast.AST, name: str) -> list[ast.Assign]:
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == name:
                    out.append(node)
    return out


def _module_literal(path: pathlib.Path, name: str):
    """Read a module-level literal, including the ``A_LU, B_LU = 0.02, 0.05`` form."""
    for node in _tree(path).body:
        if not isinstance(node, ast.Assign):
            continue
        names: list[str] = []
        for tgt in node.targets:
            if isinstance(tgt, ast.Tuple):
                names += [e.id for e in tgt.elts if isinstance(e, ast.Name)]
            elif isinstance(tgt, ast.Name):
                names.append(tgt.id)
        if name not in names:
            continue
        if isinstance(node.value, ast.Tuple):
            return ast.literal_eval(node.value.elts[names.index(name)])
        return ast.literal_eval(node.value)
    return None


def test_the_floor_is_defined_once_and_is_still_the_same_float():
    sites: list[str] = []
    values: list[float] = []
    trees = _trees(SRC)
    assert len(trees) > 50, f"only {len(trees)} modules under {SRC} -- gate has no teeth"
    for path, tree in trees:
        for node in _definition_sites(tree, FLOOR):
            rel = path.relative_to(ROOT).as_posix()
            sites.append(f"{rel}:{node.lineno}")
            assert isinstance(node.value, ast.Constant), (
                f"{rel}:{node.lineno} -- {FLOOR} must stay a literal, not an expression"
            )
            values.append(node.value.value)
    assert len(sites) == 1, f"expected exactly one definition, got {sites}"
    assert sites[0].startswith(f"src/LBM/{DEFINITION_FILE}:"), (
        f"the single source must be src/LBM/{DEFINITION_FILE}, got {sites[0]}"
    )
    assert values[0] == FLOOR_VALUE, (
        f"{FLOOR} is {values[0]!r}, expected {FLOOR_VALUE!r} -- a value change is a physics change"
    )


def test_no_bare_covolume_floor_literal_is_left_in_the_source():
    offenders: list[str] = []
    for path, tree in _trees(SRC):
        rel = path.relative_to(ROOT).as_posix()
        offenders += [f"{rel}:{line}" for line in _bare_covolume_floors(tree)]
    assert offenders == [], (
        "bare co-volume floor literals left -- use util.constant." + FLOOR + ": " + str(offenders)
    )


def test_the_one_site_uses_the_constant_inside_the_vanderwaals_branch():
    found: list[str] = []
    for path, tree in _trees(SRC):
        rel = path.relative_to(ROOT).as_posix()
        for node in _covolume_floor_sites(tree):
            second = node.args[1]
            name = second.id if isinstance(second, ast.Name) else ast.unparse(second)
            fn = _enclosing_function(tree, node)
            found.append(f"{rel}:{node.lineno}:{fn}:{name}")
    assert len(found) == 1, f"expected exactly one co-volume floor site, got {found}"
    rel, line, fn, name = found[0].split(":")
    assert rel == f"src/LBM/{SITE_FILE}", f"unexpected site file {rel}"
    assert name == FLOOR, f"site uses {name!r}, expected the single-sourced {FLOOR}"
    assert fn == ENCLOSING_FUNCTION, f"the floor must live in {ENCLOSING_FUNCTION}, got {fn}"
    body = _tree(ROOT / "src" / "LBM" / SITE_FILE)
    for f_node in ast.walk(body):
        if isinstance(f_node, ast.FunctionDef) and f_node.name == ENCLOSING_FUNCTION:
            assert "VANDERWAALS" in ast.unparse(f_node), (
                f"{ENCLOSING_FUNCTION} no longer selects on VANDERWAALS -- "
                "the floor must stay in the vdW-only branch"
            )
            break
    else:  # pragma: no cover - guarded by the leg above
        pytest.fail(f"{ENCLOSING_FUNCTION} not found in {SITE_FILE}")


def test_the_floor_stays_unreachable_in_the_in_tree_corpus():
    b = _module_literal(CORPUS, B_NAME)
    assert isinstance(b, float) and b > 0.0, f"{CORPUS.name} lost its {B_NAME} literal"
    operative = 1.0 - b * 1.0  # rho at the LU reference density of those legs
    gap = operative / FLOOR_VALUE
    assert gap >= GAP_MIN, (
        f"the co-volume floor is now within {gap:.1f}x of the corpus denominator "
        f"(b={b}, 1-b*rho={operative}) -- 'unreachable, so no derivation needed' is no "
        "longer a true statement, and util.constant." + FLOOR + " needs one"
    )


def test_no_case_file_declares_the_vanderwaals_eos():
    yaml_files = sorted(CONFIGS.rglob("*.yaml"))
    assert len(yaml_files) > 20, f"only {len(yaml_files)} case files read -- gate has no teeth"
    offenders: list[str] = []
    for path in yaml_files:
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            body = line.split("#", 1)[0]
            if re.search(r"\bvanderwaals\b", body, re.IGNORECASE):
                offenders.append(f"{path.relative_to(ROOT).as_posix()}:{i}")
    assert offenders == [], (
        "a case file now runs the vdW EOS -- the unreachability claim above only "
        f"covers the tests/ corpus, so re-derive the floor's value: {offenders}"
    )


def test_the_scanners_have_teeth(tmp_path: pathlib.Path) -> None:
    bare = tmp_path / "bare.py"
    bare.write_text(
        "import taichi as ti\n"
        "def f(B, rho):\n"
        "    denom = ti.max(1.0 - B * rho, 1e-3)\n"
        "    return denom\n",
        encoding="utf-8",
    )
    named = tmp_path / "named.py"
    named.write_text(
        "import taichi as ti\n"
        "from ..util.constant import VDW_COVOLUME_FLOOR\n"
        "def f(B, rho):\n"
        "    denom = ti.max(1.0 - B * rho, VDW_COVOLUME_FLOOR)\n"
        "    return denom\n",
        encoding="utf-8",
    )
    # The bare literal is caught by the floor scanner and NOT by the site scanner
    # (the site scanner sees both, which is why the caller distinguishes them) --
    assert _bare_covolume_floors(_tree(bare)) == [3]
    assert _bare_covolume_floors(_tree(named)) == []
    assert len(_covolume_floor_sites(_tree(named))) == 1
    # ... and a near miss must not count: the co-volume shape is 1.0 minus something.
    near = tmp_path / "near.py"
    near.write_text(
        "def f(x):\n"
        "    return max(x - 1.0, 1e-3)\n",
        encoding="utf-8",
    )
    assert _covolume_floor_sites(_tree(near)) == []
    assert _bare_covolume_floors(_tree(near)) == []
