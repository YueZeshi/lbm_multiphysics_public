"""Gate: the SLBM u-slbm sync is folded into the scalar-BC kernel launch.

The sync used to be a separate ``_slbm_sync_u`` kernel launched immediately
before ``_slbm_apply_scalar_bc``. Folding it in saves one launch, but is
numerically invisible (bitwise-identical), so only a structural gate notices a
refactor that restores the second launch. Liveness leg: the fold must be the
FIRST statement of the kernel's body (before the BC faces are written), and
both SLBM step wrappers must call the scalar-BC kernel exactly once.
"""
import ast
from pathlib import Path

FLOW = Path(__file__).resolve().parents[2] / "src" / "LBM" / "LBM2D" / "_flow.py"
TREE = ast.parse(FLOW.read_text(encoding="utf-8"))


def _fn(name):
    for n in ast.walk(TREE):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name:
            return n
    raise AssertionError(f"{name} not found")


def _calls(node):
    return [ast.unparse(s.func) for s in ast.walk(node) if isinstance(s, ast.Call)]


def test_no_standalone_sync_kernel_or_call():
    names = {n.name for n in ast.walk(TREE)
             if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    assert "_slbm_sync_u" not in names, "the standalone sync kernel is back"


def test_sync_is_folded_first_in_scalar_bc():
    bc = _fn("_slbm_apply_scalar_bc")
    stmts = [s for s in bc.body if not (isinstance(s, ast.Expr)
             and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str))]
    sync = [s for s in stmts if isinstance(s, ast.For)
            and "u_slbm" in ast.unparse(s) and "ti.grouped" in ast.unparse(s)]
    assert len(sync) == 1, [ast.unparse(s) for s in stmts]
    bc_calls = [s for s in stmts if "_apply_scalar_AA_bc" in ast.unparse(s)]
    assert bc_calls and stmts.index(sync[0]) < stmts.index(bc_calls[0]), \
        "the sync must run before the BC faces are written"


def test_both_step_wrappers_call_scalar_bc_once():
    for name in ("step_bgk", "step_mrt"):
        fn = _fn(name)
        hits = [c for c in _calls(fn) if c.endswith("_slbm_apply_scalar_bc")]
        assert len(hits) == 1, (name, hits)
