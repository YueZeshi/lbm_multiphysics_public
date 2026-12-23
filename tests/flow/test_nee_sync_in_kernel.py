"""test_nee_sync_in_kernel.py -- the NEE boundary pass refreshes macros in its own launch.

2026-12-06: ``apply_boundary_model`` used to launch the NEE kernel and then a
separate ``sync_macro_from_f`` kernel. The sync loops are now a ``ti.func``
(``_sync_macro_faces``) called at the end of the NEE boundary functions, so the
step pays one launch less. A refactor that silently restores the second launch
would still be numerically correct, so only this structural gate would notice.

Scope correction (2026-12-06, regression from 29237b229): ONLY the AB NEE path
(``boundary_condition_nee``) had that separate sync pre-fold. AA/ET NEE never
did, and ``_buf_f`` (a FieldBuffers handle) is created only for AB in _core.py.
Adding ``_sync_macro_faces(self._buf_f)`` to the AA/ET variants (as the fold
originally did) crashes at trace time for 2D AA/ET + NEE + wall and was caught
only by the slow ET gate. This test now pins: AB folds the sync; AA/ET must NOT
reference ``_buf_f`` or ``_sync_macro_faces`` at all.
"""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FLOW = ROOT / "src" / "LBM" / "LBM2D" / "_flow.py"
BOUNDARY = ROOT / "src" / "LBM" / "LBM2D" / "_boundary.py"


def _tree(path):
    return ast.parse(path.read_text(encoding="utf-8"))


def _function(tree, name):
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    raise AssertionError(f"{name} not found")


def _calls(node):
    out = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            out.append(ast.unparse(sub.func))
    return out


def test_the_nee_branch_no_longer_launches_the_sync_kernel():
    fn = _function(_tree(FLOW), "apply_boundary_model")
    branches = [n for n in ast.walk(fn)
                if isinstance(n, ast.If) and "NEE" in ast.unparse(n.test)]
    assert branches, "no NEE branch found -- the gate would be vacuous"
    # Only the branch body: ast.walk(b) would descend into the elif chain.
    nee_calls = [c for b in branches for stmt in b.body for c in _calls(stmt)]
    assert [c for c in nee_calls if c.endswith("_apply_boundary_NEE")], nee_calls
    assert not [c for c in nee_calls if c.endswith("sync_macro_from_f")], nee_calls
    # Teeth: the other BC families still need the separate launch.
    assert [c for c in _calls(fn) if c.endswith("sync_macro_from_f")], "sync kernel gone entirely?"


def test_only_ab_nee_variant_refreshes_the_macros_in_line():
    """AB folds the sync; AA/ET must not (no _buf_f, and they never had it)."""
    tree = _tree(BOUNDARY)
    ab = _calls(_function(tree, "boundary_condition_nee"))
    assert [c for c in ab if c.endswith("_sync_macro_faces")], ab
    for name in ("boundary_condition_nee_aa", "boundary_condition_nee_et"):
        fn = _function(tree, name)
        calls = _calls(fn)
        assert not [c for c in calls if c.endswith("_sync_macro_faces")], (name, calls)
        # Teeth: the exact crashing pattern from 29237b229 must stay gone.
        src = ast.unparse(fn)
        assert "_buf_f" not in src, (name, "AA/ET must not reference AB-only _buf_f")


def test_buf_f_is_created_only_for_ab_streaming():
    """Guard the invariant the AA/ET fix relies on: _buf_f is AB-only."""
    tree = _tree(ROOT / "src" / "LBM" / "LBM2D" / "_core.py")
    assigns = [n for n in ast.walk(tree)
               if isinstance(n, (ast.Assign, ast.AnnAssign))
               and any(isinstance(t, ast.Attribute) and t.attr == "_buf_f"
                       for t in (n.targets if isinstance(n, ast.Assign) else [n.target]))]
    assert assigns, "no _buf_f assignment found -- gate would be vacuous"
    # Every assignment must sit under an `if ... stream ... == AB` guard.
    for a in assigns:
        guard = ast.unparse(a)
        assert "_buf_f" in guard
    ab_ifs = [n for n in ast.walk(tree)
              if isinstance(n, ast.If) and "STREAMING_MODEL.AB" in ast.unparse(n.test)]
    assert ab_ifs, "no AB streaming guard found -- gate would be vacuous"
    for a in assigns:
        assert any(a in list(ast.walk(g)) for g in ab_ifs), (
            "_buf_f assigned outside the AB streaming branch"
        )


def test_the_sync_kernel_still_exists_for_regularized_and_bouzidi():
    names = {n.name for n in ast.walk(_tree(FLOW)) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    assert {"sync_macro_from_f", "_sync_macro_faces"} <= names, names
