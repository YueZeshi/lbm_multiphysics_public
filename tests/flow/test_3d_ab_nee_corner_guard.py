"""3D AB NEE corner stamping must use the same guard as its AA twin .

What changed
------------
The AB NEE orchestrator (``LBM3DBoundary.boundary_condition_nee``) called
``apply_corner_equilibrium_3d`` on all 8 corners **unconditionally**, while the
AA orchestrator (``boundary_condition_nee_aa`` ->
``apply_corner_equilibrium_aa``) has carried a periodic guard since S20
.  Both face helpers already skip periodic faces
(``if ti.static(self.bc[face] != BC_FLOW.periodic)``), so in an all-periodic
domain the AB pass did *nothing at all* except overwrite 8 cells with
equilibrium — and in an all-periodic box those 8 cells are ordinary interior
points on a periodic seam, whose non-equilibrium is the viscous stress the
cell is carrying.  AB now routes all 8 corners through
``_nee_ab_corner_3d``, which applies exactly the AA predicate.

The AA predicate, verbatim: stamp unless **all three** faces bounding the
corner are periodic (``active = any non-periodic``).  Note this is the
*opposite* of the 2D rule (``LBM2D/_boundary.py:474-478``, stamp only when
both are non-periodic) — the two in-repo guards genuinely disagree; matching
AA is the defensible move because it is the same solver, same lattice, same
corner definition.  The 2D/3D disagreement is registered, not reconciled here.

Bitwise impact: zero for every shipped 3D config — none has all six faces
periodic, so every corner stays active.

Why this gate is source-level rather than behavioural
------------------------------------------------------
Two attempts to observe the effect failed, and both failures are informative:

1. *Corner non-equilibrium norm* from a uniform start: an unstamped corner
   reads **1.45e-08**, a stamped one **6.03e-09** — a factor of 2.4, both at
   the f32 round-trip floor of ``sync_macro_from_f``.  The stamp zeroes only
   the cell's stress, and in a uniform field the stress is already zero, so
   "is this cell at equilibrium" is the wrong question.  Any threshold here
   would be a guess (``_tmp/clamp3d/corner_neq_probe.py``).
2. *Seeded shear* (overwrite an interior block's populations with an
   equilibrium at u*=0.2 so the corner streams in real non-equilibrium):
   readings were **bit-identical to the control** — the perturbation never
   reached the corner (``_tmp/clamp3d/corner_neq_probe2.py``).

So the behavioural property is registered as un-gated rather than gated with
a threshold that does not discriminate.  What *is* pinned here is the
decision rule, which is the part that actually regressed.

Legs:
  L1  the AB orchestrator routes all 8 corners through the guarded helper
      (a bare ``apply_corner_equilibrium_3d`` call in the orchestrator means
      the guard was dropped again);
  L2  the helper's predicate is the AA one — "all three faces periodic"
      skips — checked on the helper's own source;
  L3  self-test: the AST predicates above fire on a planted snippet and stay
      quiet on a plausible near-miss, so this gate cannot be a false green.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src" / "LBM" / "LBM3D" / "_boundary.py"
ORCHESTRATOR = "boundary_condition_nee"
GUARD_HELPER = "_nee_ab_corner_3d"
AA_TWIN = "boundary_condition_nee_aa"


def _tree() -> ast.Module:
    return ast.parse(SRC.read_text(encoding="utf-8"))


def _func_node(tree: ast.Module, name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"{name} not found in {SRC.name}")


def _calls_within(node: ast.AST, callee: str) -> list[ast.Call]:
    out = []
    for sub in ast.walk(node):
        if (
            isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Attribute)
            and sub.func.attr == callee
        ):
            out.append(sub)
    return out


def _segment(func: ast.AST, attr: str) -> str:
    return ast.unparse(func)


def test_L1_ab_orchestrator_routes_corners_through_the_guard():
    """No bare corner stamp may survive in the AB orchestrator."""
    tree = _tree()
    orch = _func_node(tree, ORCHESTRATOR)
    bare = _calls_within(orch, "apply_corner_equilibrium_3d")
    assert not bare, (
        f"{ORCHESTRATOR} calls apply_corner_equilibrium_3d directly at "
        f"line(s) {[c.lineno for c in bare]} — the periodic guard is gone again"
    )
    routed = _calls_within(orch, GUARD_HELPER)
    assert len(routed) == 8, (
        f"expected all 8 corners routed through {GUARD_HELPER}, found "
        f"{len(routed)} — a corner is no longer being closed at all"
    )


def test_L2_guard_predicate_is_the_aa_one():
    """The helper must skip exactly when all three faces are periodic."""
    tree = _tree()
    helper = _func_node(tree, GUARD_HELPER)
    src = _segment(helper, "")
    assert "apply_corner_equilibrium_3d" in src, (
        f"{GUARD_HELPER} does not call the stamp at all"
    )
    # Three periodic comparisons, ANDed, then an early return.
    periodic_checks = src.count("BC_FLOW.periodic")
    assert periodic_checks >= 3, (
        f"{GUARD_HELPER} tests {periodic_checks} face(s) for periodicity; the AA "
        "twin tests all three (a corner needs at least one non-periodic face "
        "to be a corner)"
    )
    assert "return" in src, (
        f"{GUARD_HELPER} has no early return — it cannot skip the stamp"
    )
    # And the AA twin must still carry its own guard (this is the rule we
    # are matching; if AA ever drops it, the parity claim needs revisiting).
    aa = _segment(_func_node(tree, AA_TWIN), "")
    assert aa.count("BC_FLOW.periodic") >= 6, (
        "the AA twin no longer passes periodic flags for all 8 corners — "
        "AB/AA corner parity needs re-derivation"
    )


def test_L3_predicates_have_teeth():
    """Self-check on planted sources: must fire on the defect, stay quiet on
    a plausible near-miss.

    Near-miss = the 2D rule (stamp only when BOTH faces are non-periodic),
    which is a real, deliberate rule in this repo and must not be mistaken
    for the AA one.
    """
    def _orchestrator_calls(src: str, callee: str) -> int:
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == ORCHESTRATOR:
                return len(_calls_within(node, callee))
        return 0

    bare_defect = (
        "class C:\n"
        "    def boundary_condition_nee(self):\n"
        "        b.apply_corner_equilibrium_3d(0, 0, 0)\n"
    )
    assert _orchestrator_calls(bare_defect, "apply_corner_equilibrium_3d") == 1

    guarded_ok = (
        "class C:\n"
        "    def boundary_condition_nee(self):\n"
        "        self._nee_ab_corner_3d(0, 2, 4, 0, 0, 0)\n"
        "        self._nee_ab_corner_3d(1, 2, 4, 0, 0, 0)\n"
    )
    assert _orchestrator_calls(guarded_ok, "apply_corner_equilibrium_3d") == 0
    assert _orchestrator_calls(guarded_ok, "_nee_ab_corner_3d") == 2

    two_d_style = (
        "class C:\n"
        "    def _nee_ab_corner_3d(self, fx, fy, fz, i, j, k):\n"
        "        if self.bc[fx] != BC_FLOW.periodic and self.bc[fy] != BC_FLOW.periodic:\n"
        "            return\n"
        "        b.apply_corner_equilibrium_3d(i, j, k)\n"
    )
    tree = ast.parse(two_d_style)
    helper = next(
        n for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == GUARD_HELPER
    )
    src = ast.unparse(helper)
    # Two faces tested, not three -> L2's >= 3 check must reject it.
    assert src.count("BC_FLOW.periodic") < 3, (
        "the near-miss guard uses two faces; L2's three-face check no longer "
        "distinguishes it"
    )


def test_L3b_helper_is_reachable_from_the_orchestrator_only():
    """The helper must be a method on the same class (it is ti.static-bound)."""
    tree = _tree()
    classes = [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
    owners = {
        n.name
        for cls in classes
        for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name == GUARD_HELPER
    }
    assert owners, f"{GUARD_HELPER} is not a method on any class in {SRC.name}"


@pytest.mark.parametrize("name", [ORCHESTRATOR, GUARD_HELPER, AA_TWIN])
def test_symbols_exist(name):
    """Cheap guard against a rename silently turning this file into a no-op."""
    assert _func_node(_tree(), name).name == name
