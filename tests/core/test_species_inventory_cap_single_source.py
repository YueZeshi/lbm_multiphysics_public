"""test_species_inventory_cap_single_source.py — the species-inventory cap is one constant across three formats.

Audit §七 #3 (`` §二 #5/#6 and
§七 #3): the FIX-species (solid / liquid film) inventory cap

    specie.S = ti.min(<new S>, ti.max(<local rho>, 1.0))

was written as **three parallel bare literals** — `LBM2D/_step_sources.py:581`
and `:836`, `LBM3D/_step_sources.py:366` — with no single source and no gate, so
a change to one copy was invisible from the other two.

Why the floor exists (the assertable half): `rho_local` dips below the lattice
reference density on acoustic fluctuations while LU non-dimensionalise density by
rho0, so rho0 = 1 is a **unit convention, not a fit**.  Without the floor that
O(Ma²) dip clips legitimate O(1) solid inventory, i.e. the cap silently becomes a
solid-phase mass sink.  Why a solid inventory is capped by the *gas* density at
all has no derivation — it stays registered as an underived guard (audit §二
#5/#6), and `util/constant.py` says so out loud rather than pretending.

These legs pin the single source, the absence of the bare literal, the fact that
all three sites run the same arithmetic, and that the scanners have teeth.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "LBM"
CONST = "RHO_INVENTORY_FLOOR"
CONSTANT_FILE = SRC / "util" / "constant.py"
CAP_FILES = {
    "LBM2D/_step_sources.py": 2,
    "LBM3D/_step_sources.py": 1,
}


# ─────────────────────────────────────────────────────────────── scanners ──
def _func_name(node: ast.AST) -> str | None:
    """Call target's bare name: ``ti.max`` -> ``max``, ``min`` -> ``min``."""
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Name):
        return node.id
    return None


def _mentions_rho(node: ast.AST) -> bool:
    return any(
        (isinstance(sub, ast.Attribute) and "rho" in sub.attr)
        or (isinstance(sub, ast.Name) and "rho" in sub.id)
        for sub in ast.walk(node)
    )


def _cap_calls(tree: ast.AST) -> list[ast.Call]:
    """``max(<expr>, RHO_INVENTORY_FLOOR)``-shaped caps in one module."""
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and _func_name(node.func) == "max"
        and any(isinstance(a, ast.Name) and a.id == CONST for a in node.args)
    ]


def _bare_rho_caps(tree: ast.AST) -> list[str]:
    """``max(<rho-ish>, 1.0)`` with a bare literal — the pre- shape."""
    hits = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or _func_name(node.func) != "max":
            continue
        if len(node.args) < 2:
            continue
        second = node.args[1]
        if not (isinstance(second, ast.Constant) and second.value == 1.0):
            continue
        if _mentions_rho(node.args[0]):
            hits.append(f"line {node.lineno}: {ast.unparse(node)}")
    return hits


def _min_wraps(tree: ast.AST, cap: ast.AST) -> bool:
    """True when some ``min(...)`` call has this cap inside one of its args."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or _func_name(node.func) != "min":
            continue
        if any(any(sub is cap for sub in ast.walk(a)) for a in node.args):
            return True
    return False


def _shape(node: ast.AST) -> str:
    """Leaf-folded shape signature (identifiers/subscripts collapse to ``<v>``)."""
    if isinstance(node, ast.Call):
        return f"{_func_name(node.func)}({', '.join(_shape(a) for a in node.args)})"
    if isinstance(node, ast.Name) and node.id == CONST:
        return CONST
    return "<v>"


def _module(path: pathlib.Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"))


def _tree_sources() -> list[pathlib.Path]:
    return sorted(SRC.rglob("*.py"))


# ────────────────────────────────────────────────────────────────── legs ──
def test_the_constant_is_defined_once_and_is_the_lattice_reference_density():
    definitions = []
    for path in _tree_sources():
        for node in ast.walk(_module(path)):
            if not isinstance(node, ast.Assign):
                continue
            if not any(
                isinstance(t, ast.Name) and t.id == CONST for t in node.targets
            ):
                continue
            definitions.append((path, node))
    assert len(definitions) == 1, (
        f"{CONST} must have exactly one definition in src/LBM, found "
        f"{[f'{p.relative_to(ROOT).as_posix()}:{n.lineno}' for p, n in definitions]}"
    )
    path, node = definitions[0]
    assert path == CONSTANT_FILE, (
        f"{CONST} is defined in {path.relative_to(ROOT).as_posix()}, not in "
        f"util/constant.py -- the single source for lattice constants"
    )
    value = node.value
    assert isinstance(value, ast.Constant) and value.value == 1.0, (
        f"{CONST} must stay 1.0 (rho0 = 1 is the LU convention, not a tunable): "
        f"found {ast.unparse(value)}"
    )


def test_no_bare_rho_cap_literal_is_left_in_the_source():
    offenders = [
        f"{path.relative_to(ROOT).as_posix()} {hit}"
        for path in _tree_sources()
        for hit in _bare_rho_caps(_module(path))
    ]
    assert not offenders, (
        f"bare `max(<rho>, 1.0)` cap(s) survived at {offenders}: route them "
        f"through {CONST} so the three formats cannot drift apart silently"
    )


def test_every_cap_site_uses_the_constant_and_is_wrapped_in_a_min():
    found: dict[str, list[ast.Call]] = {}
    for path in _tree_sources():
        tree = _module(path)
        caps = _cap_calls(tree)
        if caps:
            found[path.relative_to(SRC).as_posix()] = (tree, caps)  # type: ignore[assignment]
    got = {k: len(v[1]) for k, v in found.items()}  # type: ignore[index]
    assert got == CAP_FILES, (
        f"expected exactly {CAP_FILES} cap site(s) using {CONST}, found {got}: "
        f"a new format copy must be added here deliberately, and a disappearance "
        f"means the cap was dropped (that is a physics change, not a rename)"
    )
    for rel, (tree, caps) in found.items():  # type: ignore[misc]
        for cap in caps:
            assert _min_wraps(tree, cap), (
                f"{rel}: the cap at line {cap.lineno} is not wrapped in a "
                f"ti.min(...) -- an unclamped lower bound would let the cap act "
                f"as a *source* instead of a ceiling"
            )


def test_all_three_caps_are_the_same_arithmetic():
    shapes = {}
    for path in _tree_sources():
        for cap in _cap_calls(_module(path)):
            shapes.setdefault(_shape(cap), []).append(
                f"{path.relative_to(SRC).as_posix()}:{cap.lineno}"
            )
    assert list(shapes) == [f"max(<v>, {CONST})"], (
        f"the cap is not one shape across the formats: {shapes} -- the repo has "
        f"paid for 'same role, different arithmetic' more than once"
    )


def test_the_scanners_have_teeth(tmp_path):
    """Both scanners must find what they look for, on a known input.

    Without this leg a typo in the walkers turns every assertion above green
    while it reads nothing.
    """
    bare = tmp_path / "bare.py"
    bare.write_text(
        "import taichi as ti\n"
        "\n"
        "@ti.func\n"
        "def f(specie, i, dS):\n"
        "    specie.S[i] = ti.min(specie.S[i] + dS, ti.max(self.rho1[i], 1.0))\n",
        encoding="utf-8",
    )
    fixed = tmp_path / "fixed.py"
    fixed.write_text(
        "import taichi as ti\n"
        "from ..util.constant import RHO_INVENTORY_FLOOR\n"
        "\n"
        "@ti.func\n"
        "def f(specie, i, dS):\n"
        "    specie.S[i] = ti.min(specie.S[i] + dS, ti.max(self.rho1[i], 1.0))\n"
        "\n"
        "@ti.func\n"
        "def g(specie, i, dS):\n"
        "    specie.S[i] = ti.min(specie.S[i] + dS, ti.max(self.rho1[i], RHO_INVENTORY_FLOOR))\n",
        encoding="utf-8",
    )
    assert len(_bare_rho_caps(_module(bare))) == 1, (
        "the bare-literal scanner missed max(rho, 1.0)"
    )
    bare_in_fixed = _bare_rho_caps(_module(fixed))
    assert len(bare_in_fixed) == 1, (
        f"the bare-literal scanner flagged the wrong number of sites: {bare_in_fixed}"
    )
    tree = _module(fixed)
    caps = _cap_calls(tree)
    assert len(caps) == 1, f"the constant-cap scanner found {len(caps)} cap(s), expected 1"
    assert _shape(caps[0]) == f"max(<v>, {CONST})", (
        f"shape folding is wrong: {_shape(caps[0])}"
    )
    assert _min_wraps(tree, caps[0]), "the min-wrapper detector missed a wrapped cap"


@pytest.mark.parametrize("rel", sorted(CAP_FILES))
def test_the_cap_files_import_the_constant(rel):
    """A used-but-unimported name is an F821 the Taichi trace would never reach."""
    tree = _module(SRC / rel)
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
    }
    assert CONST in imported, (
        f"{rel} uses {CONST} but never imports it: found imports {sorted(imported)}"
    )
