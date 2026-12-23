"""test_slbm_w_pull_single_source.py — the SLBM diffusion-number pull is one constant pair.

SLBM parameterises its rate set -- and the IBM force weight that mirrors it --
with the diffusion-number blend ``w = min(SLBM_W_PULL_SLOPE * nu_lu,
SLBM_W_PULL_CEIL)``.  Until that pair was three parallel bare
literals: the BGK collision channel and the MRT rate set in
``LBM2D/_flow.py``, and the IBM force weight in ``common/_ibm.py``.  A change to
one copy was invisible from the other two, and the copies disagreeing is
exactly the defect class the IBM force-weight audit was about.

The constants live in ``src/LBM/util/constant.py`` with the number UNCHANGED
(this module machine-asserts the values), because the audit is explicit that
5.98 is a CALIBRATION and not a derivation -- its derived replacement would be
``2*nu_lu``, a factor of three away -- and 0.95 is an explicit stability ceiling
(above ``w = 0.95`` the run goes NaN).  A leg pins that the caveat is still
stated next to the definitions: single-sourcing a fitted number must not launder
it into a derived one.

Pure AST + tokenize, zero JIT, default lane.
"""

from __future__ import annotations

import ast
import pathlib
import tokenize

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "LBM"
DEFINITION = SRC / "util" / "constant.py"

SLOPE = "SLBM_W_PULL_SLOPE"
CEIL = "SLBM_W_PULL_CEIL"
VALUES = {SLOPE: 5.98, CEIL: 0.95}

#: The three call sites, by file: the two SLBM rate-set channels in 2D and the
#: IBM force weight that has to stay in sync with them.
SITES = {"LBM2D/_flow.py": 2, "common/_ibm.py": 1}

#: ``tokenize`` yields the source text of a NUMBER token, so ``180.95`` in the
#: species table is not a hit -- only a token that *is* the constant.
LITERALS = {"5.98", "0.95"}


def _tree_files() -> list[pathlib.Path]:
    """Every ``*.py`` under ``src/LBM`` except the definition file."""
    return sorted(p for p in SRC.rglob("*.py") if p != DEFINITION)


def _bare_literals(path: pathlib.Path) -> list[tuple[int, str]]:
    """``(line, text)`` for every bare ``5.98`` / ``0.95`` NUMBER token."""
    out: list[tuple[int, str]] = []
    with path.open("rb") as fh:
        for tok in tokenize.tokenize(fh.readline):
            if tok.type == tokenize.NUMBER and tok.string in LITERALS:
                out.append((tok.start[0], tok.string))
    return out


def _module_literals(path: pathlib.Path) -> dict[str, object]:
    """Values assigned to the two constant names in ``path`` (literals only)."""
    out: dict[str, object] = {}
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Constant):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id in VALUES:
                out[target.id] = node.value.value
    return out


def _pull_sites(path: pathlib.Path) -> list[int]:
    """Lines of ``min(SLOPE * <expr>, CEIL)`` calls in ``path``.

    The shape is pinned, not just the names: a site that swapped the factor and
    the ceiling would keep both identifiers and still be wrong.
    """
    out: list[int] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if not isinstance(node, ast.Call) or len(node.args) != 2:
            continue
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
        if name != "min":
            continue
        left, right = node.args
        if (
            isinstance(right, ast.Name)
            and right.id == CEIL
            and isinstance(left, ast.BinOp)
            and isinstance(left.op, ast.Mult)
            and isinstance(left.left, ast.Name)
            and left.left.id == SLOPE
        ):
            out.append(node.lineno)
    return sorted(out)


def _imports_of(path: pathlib.Path) -> set[str]:
    """Names imported from ``..util.constant`` in ``path``."""
    out: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module == "util.constant":
            out.update(alias.name for alias in node.names)
    return out


def _comment_block_above(lines: list[str], start_line: int) -> list[str]:
    """The contiguous ``#`` block ending just above ``start_line`` (1-based)."""
    out: list[str] = []
    i = start_line - 2
    while i >= 0 and lines[i].lstrip().startswith("#"):
        out.append(lines[i])
        i -= 1
    return list(reversed(out))


def test_the_pair_is_defined_once_with_the_shipped_values():
    """A rename must not quietly change the number: the gate re-reads the value."""
    assert _module_literals(DEFINITION) == VALUES, (
        f"{SLOPE} / {CEIL} must be defined exactly once each in "
        f"src/LBM/util/constant.py, holding the shipped values {VALUES}; found "
        f"{_module_literals(DEFINITION)}"
    )


def test_no_bare_literal_is_left_in_the_source_tree():
    """No second copy, anywhere: the whole tree, not a hand-written file list."""
    files = _tree_files()
    assert len(files) > 50, (
        f"only {len(files)} source file(s) scanned under src/LBM -- a scan that "
        f"read nothing must not report green"
    )
    hits = [
        f"{path.relative_to(ROOT).as_posix()}:{line}={text}"
        for path in files
        for line, text in _bare_literals(path)
    ]
    assert not hits, (
        f"the SLBM diffusion-number pull is spelled out again at {hits} -- that "
        f"is how the three copies drifted apart before (audit section 3.3); "
        f"import {SLOPE} / {CEIL} from util.constant instead"
    )


def test_the_three_sites_use_the_names_and_keep_the_shape():
    """The sites must be the known three, with the ceiling outside the product."""
    found = {
        path.relative_to(SRC).as_posix(): len(_pull_sites(path))
        for path in _tree_files()
        if _pull_sites(path)
    }
    assert found == SITES, (
        f"the SLBM pull sites moved: expected {SITES}, found {found}.  If a "
        f"fourth channel appeared, add it to SITES so it is single-sourced too; "
        f"if one vanished, delete the constants and this module together"
    )


@pytest.mark.parametrize("rel", sorted(SITES))
def test_the_using_modules_import_the_names(rel):
    """Using the names without importing them is a rename that never compiled."""
    imported = _imports_of(SRC / rel)
    missing = sorted({SLOPE, CEIL} - imported)
    assert not missing, (
        f"{rel} uses {missing} but does not import it/them from ..util.constant"
    )


def test_the_calibration_caveat_is_still_stated():
    """Single-sourcing a fitted number must not launder it into a derived one."""
    lines = DEFINITION.read_text(encoding="utf-8").splitlines()
    first = next(
        i for i, line in enumerate(lines, start=1) if line.startswith(SLOPE)
    )
    note = "\n".join(_comment_block_above(lines, first))
    assert "CALIBRATION" in note, (
        f"the comment block above {SLOPE} no longer says CALIBRATION; 5.98 is a "
        f"fitted number (the derived value is 2*nu_lu) and a reader must not "
        f"mistake it for a derivation"
    )
    assert "2*nu_lu" in note, (
        f"the note above {SLOPE} must keep naming the derived value it replaced "
        f"(2*nu_lu), so the gap is visible rather than implied"
    )


def test_the_scanners_have_teeth(tmp_path):
    """Both scanners must find what they claim on a known input."""
    planted = tmp_path / "probe.py"
    planted.write_text(
        "from ..util.constant import SLBM_W_PULL_CEIL, SLBM_W_PULL_SLOPE\n"
        "\n"
        "def f(nu, visco):\n"
        "    w_pull = min(SLBM_W_PULL_SLOPE * nu, SLBM_W_PULL_CEIL)\n"
        "    legacy = min(5.98 * visco, 0.95)\n"
        "    swapped = min(SLBM_W_PULL_CEIL * nu, SLBM_W_PULL_SLOPE)\n"
        "    return w_pull, legacy, swapped\n",
        encoding="utf-8",
    )
    assert _pull_sites(planted) == [4], (
        "the shape scanner missed the single-source call, or accepted the "
        "legacy literal (line 5) or the swapped call (line 6)"
    )
    assert _bare_literals(planted) == [(5, "5.98"), (5, "0.95")], (
        "the literal scanner missed the bare 5.98 / 0.95 on line 5"
    )

    note = tmp_path / "note.py"
    note.write_text(
        "# CALIBRATION, not a derivation: 2*nu_lu\n"
        "SLBM_W_PULL_SLOPE = 5.98\n",
        encoding="utf-8",
    )
    lines = note.read_text(encoding="utf-8").splitlines()
    assert "CALIBRATION" in "\n".join(_comment_block_above(lines, 2)), (
        "the caveat scanner cannot see a one-line note"
    )
    assert _comment_block_above([SLOPE + " = 5.98"], 1) == [], (
        "a definition with no comment above it must yield an empty block, not a "
        "false positive from an unrelated line"
    )
