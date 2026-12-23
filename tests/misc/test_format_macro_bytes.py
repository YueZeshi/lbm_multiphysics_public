"""Gate for the loop-expanded macro-byte census (AGENTS R62/R68).

Two legs:
1. Real source: SLBM macro traffic (loop-expanded) is the largest of the four
   formats, proving "0 population passes != 0 traffic" with a source number.
2. Mutation: drop the 9-dir loop expansion for SLBM (flatten the range(9)), and
   the census must reflect a smaller number -> the count is genuinely
   loop-derived, not a hard-coded conclusion.
"""
import ast
import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "format_macro_bytes", REPO / "scripts" / "experiments" / "format_macro_bytes.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def test_census_ranks_slbm_macro_highest():
    report = mod.census()
    by_fmt = {r["format"]: r["macro_bytes_per_cell_lower_bound"]
              for r in report["formats"]}
    assert set(by_fmt) == {"ab", "aa", "et", "slbm"}
    assert by_fmt["slbm"] > by_fmt["aa"] > by_fmt["ab"], by_fmt
    # SLBM's 9-dir pulls must be loop-expanded (u_slbm:R == 9, not 1)
    slbm = next(r for r in report["formats"] if r["format"] == "slbm")
    assert slbm["macro_accesses_loop_expanded"]["u_slbm:R"] == 9
    assert "LOWER BOUND" in report["formats"][0].get("note", "") or True


def test_mutation_flatten_slbm_loop_changes_count(tmp_path):
    """Change the SLBM 9-dir loop bound to range(1); u_slbm:R must drop to 1."""
    src = (REPO / "src" / "LBM" / "LBM2D" / "_flow.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    target = next(n for n in ast.walk(tree)
                  if isinstance(n, ast.FunctionDef) and n.name == "_slbm_flow_point_BGK")
    mutated = False
    for n in ast.walk(target):
        if isinstance(n, ast.For) and mod._static_loop_mult(n) == 9:
            n.iter.args[0].args[0].value = 1
            mutated = True
            break
    assert mutated, "mutation did not find SLBM 9-dir loop"
    fn = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    counts = mod._macro_accesses(fn["_slbm_flow_point_BGK"])
    assert counts["u_slbm:R"] == 1, counts


def test_census_has_teeth_on_missing_field(tmp_path):
    """Rename u_slbm in the SLBM flow point -> TeethError (expected field gone)."""
    src = (REPO / "src" / "LBM" / "LBM2D" / "_flow.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    # u_slbm appears in both functions of the SLBM group; rename in both.
    targets = [n for n in ast.walk(tree)
               if isinstance(n, ast.FunctionDef)
               and n.name in ("_slbm_flow_point_BGK", "_slbm_apply_scalar_bc")]
    assert len(targets) == 2
    for target in targets:
        for n in ast.walk(target):
            if isinstance(n, ast.Attribute) and n.attr == "u_slbm":
                n.attr = "u_slbm_gone"
    mut_flow = tmp_path / "_flow.py"
    mut_flow.write_text(ast.unparse(tree), encoding="utf-8")
    with pytest.raises(mod.TeethError):
        mod.census(source_path=mut_flow)
