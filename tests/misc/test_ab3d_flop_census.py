"""Gate for the source-grounded 3D AB FLOP census (AGENTS R62/R68).

Four legs:
1. Real source: the 19-direction static loop and dot products are present, the
   BGK collide lower bound exceeds the 2D 9-direction collide bound (19 vs 9
   directions), and the total is collide + macro.
2. Stored evidence: the committed census JSON is reproducible from the current
   source (FLOP/cell and dot counts match), and the compute-speed figure is
   derived from MLUPS x FLOP/cell against the measured FMA peak.
3. Mutation: flatten the 19-direction loop to range(1) and the counted FLOP
   must drop -- the number is loop-derived, not hard-coded.
4. TEETH: rename the collide function -> TeethError instead of a stale number.
"""
import ast
import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "ab3d_flop_census", REPO / "scripts" / "experiments" / "ab3d_flop_census.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)
EVIDENCE = REPO / "tests" / "docs" / "experiments" / "ab3d_flop_census_2026-12-07.json"


def test_census_flop_lower_bounds():
    report = mod.census()
    per = report["per_function"]
    assert set(per) == {"_ab_fluid_point", "_ab_macro_flow_sparse"}
    assert per["_ab_fluid_point"]["flop_per_cell_lower_bound"] > 0
    assert per["_ab_macro_flow_sparse"]["flop_per_cell_lower_bound"] > 0
    assert mod.DOT_FLOP == 5
    assert mod.EXPECTED_DIRS == 19
    assert per["_ab_fluid_point"]["dot_calls"] > 0
    # 19 directions cost more arithmetic than the 2D 9-direction collision.
    assert (per["_ab_fluid_point"]["flop_per_cell_lower_bound"]
            > 340)
    assert report["ab3d_bgk_flop_per_cell"] == (
        per["_ab_fluid_point"]["flop_per_cell_lower_bound"]
        + per["_ab_macro_flow_sparse"]["flop_per_cell_lower_bound"])


def test_stored_evidence_reproduces():
    stored = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    report = mod.census()
    assert stored["census"]["ab3d_bgk_flop_per_cell"] == report["ab3d_bgk_flop_per_cell"]
    for name, info in report["per_function"].items():
        assert (stored["census"]["per_function"][name]["flop_per_cell_lower_bound"]
                == info["flop_per_cell_lower_bound"])
    roof = REPO / "tests" / "docs" / "experiments" / "gpu_roofline_2026-12-05.json"
    cs = mod.compute_speed(report, stored["compute_speed"]["mlups"], roof)
    assert cs["actual_gflops"] == stored["compute_speed"]["actual_gflops"]
    assert cs["fraction_of_fma_peak"] == stored["compute_speed"]["fraction_of_fma_peak"]


def test_mutation_flatten_19dir_loop_changes_count():
    src = (REPO / "src" / "LBM" / "LBM3D" / "_evolution.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    target = next(n for n in ast.walk(tree)
                  if isinstance(n, ast.FunctionDef) and n.name == "_ab_fluid_point")
    baseline = mod._count_stmts(target.body)
    mutated = False
    for n in ast.walk(target):
        # Flatten every 19-dir loop: the first is in the MRT branch (not counted),
        # the counted one is in the BGK else-arm, so mutate all to be robust.
        if isinstance(n, ast.For) and mod._static_loop_mult(n) == 19:
            n.iter.args[0].args[0].value = 1
            mutated = True
    assert mutated, "mutation did not find 19-dir loop"
    assert mod._count_stmts(target.body) < baseline


def test_census_has_teeth_on_missing_function(tmp_path):
    src = (REPO / "src" / "LBM" / "LBM3D" / "_evolution.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef) and n.name == "_ab_fluid_point":
            n.name = "_ab_fluid_point_gone"
    mut = tmp_path / "_evolution.py"
    mut.write_text(ast.unparse(tree), encoding="utf-8")
    with pytest.raises(mod.TeethError):
        mod.census(source_path=mut)
