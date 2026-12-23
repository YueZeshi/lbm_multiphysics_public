"""Gate for the source-grounded AB FLOP census (AGENTS R62/R68).

Three legs:
1. Real source: BGK collide > MRT collide (Guo shifted-velocity path is heavier),
   BGK total is a positive lower bound, and a `.dot()` contributes DOT_FLOP=5.
2. Mutation: flatten the BGK 9-direction loop to range(1), and the counted FLOP
   must drop -- the number is genuinely loop-derived, not a hard-coded verdict.
3. TEETH: rename the collide kernel -> TeethError instead of a stale number.
"""
import ast
import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "ab_flop_census", REPO / "scripts" / "experiments" / "ab_flop_census.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def test_census_flop_lower_bounds():
    report = mod.census()
    per = report["per_kernel"]
    assert set(per) == {"ab_step_fluid_bgk", "ab_step_fluid_mrt",
                        "ab_macro_flow_kernel"}
    assert per["ab_step_fluid_bgk"]["flop_per_cell_lower_bound"] > 0
    assert per["ab_step_fluid_mrt"]["flop_per_cell_lower_bound"] > 0
    assert per["ab_macro_flow_kernel"]["flop_per_cell_lower_bound"] > 0
    # BGK's shifted-velocity Guo path is heavier than MRT in this accounting.
    assert (per["ab_step_fluid_bgk"]["flop_per_cell_lower_bound"]
            > per["ab_step_fluid_mrt"]["flop_per_cell_lower_bound"])
    assert mod.DOT_FLOP == 5  # 3-component dot = 3 mul + 2 add
    assert report["ab_bgk_flop_per_cell"] == (
        per["ab_step_fluid_bgk"]["flop_per_cell_lower_bound"]
        + per["ab_macro_flow_kernel"]["flop_per_cell_lower_bound"])


def test_compute_speed_is_derived_from_mlups_and_flops():
    report = mod.census()
    roof = REPO / "tests" / "docs" / "experiments" / "gpu_roofline_2026-12-05.json"
    cs = mod.compute_speed(report, 100.0, roof)
    # 100 MLUPS * flop/cell / 1000 = flop/10 GFLOP/s (definition in tool).
    assert abs(cs["actual_gflops"] - report["ab_bgk_flop_per_cell"] / 10) < 1e-6
    assert 0 < cs["fraction_of_fma_peak"] < 1


def test_mutation_flatten_bgk_loop_changes_count():
    src = (REPO / "src" / "LBM" / "LBM2D" / "_flow.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    target = next(n for n in ast.walk(tree)
                  if isinstance(n, ast.FunctionDef) and n.name == "ab_step_fluid_bgk")
    baseline = mod._count_stmts(target.body)
    mutated = False
    for n in ast.walk(target):
        if isinstance(n, ast.For) and mod._static_loop_mult(n) == 9:
            n.iter.args[0].args[0].value = 1
            mutated = True
            break
    assert mutated, "mutation did not find BGK 9-dir loop"
    after = mod._count_stmts(target.body)
    assert after < baseline, (baseline, after)


def test_census_has_teeth_on_missing_kernel(tmp_path):
    src = (REPO / "src" / "LBM" / "LBM2D" / "_flow.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef) and n.name == "ab_step_fluid_bgk":
            n.name = "ab_step_fluid_bgk_gone"
    mut_flow = tmp_path / "_flow.py"
    mut_flow.write_text(ast.unparse(tree), encoding="utf-8")
    with pytest.raises(mod.TeethError):
        mod.census(source_path=mut_flow)
