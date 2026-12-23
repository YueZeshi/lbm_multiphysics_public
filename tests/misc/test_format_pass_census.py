"""Gate for the cross-format population-pass census (AGENTS R62/R68).

Two legs:
1. The census reads the real source and reports all four formats' pass counts.
2. Mutation: remove SLBM's ``u_slbm`` macro reconstruction -> TeethError must fire
   (the census cannot silently keep claiming SLBM has zero population passes).
"""
import ast
import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "format_pass_census", REPO / "scripts" / "experiments" / "format_pass_census.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def test_census_reads_all_four_formats():
    report = mod.census()
    by_fmt = {r["format"]: r["population_passes"] for r in report["formats"]}
    assert by_fmt == {"ab": 2, "aa": 1, "et": 1, "slbm": 0}
    assert report["source"].endswith("_flow.py")
    assert report["evolution_source"].endswith("_evolution.py")
    # Caveat: 0 pop passes must not be read as "0 traffic". SLBM still pulls
    # rho/u_slbm inside its 9-dir loop; the report must carry that caveat + flag.
    assert "NOT a traffic" in report["caveat"]
    slbm = next(r for r in report["formats"] if r["format"] == "slbm")
    assert slbm["macro_reconstruction_in_loop"] is True


def test_mutation_slbm_loses_macro_reconstruction_has_teeth(tmp_path):
    """Drop the ``u_slbm`` attribute in SLBM's flow point; census must FAIL."""
    src = (REPO / "src" / "LBM" / "LBM2D" / "_flow.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    target = next(n for n in ast.walk(tree)
                  if isinstance(n, ast.FunctionDef) and n.name == "_slbm_flow_point_BGK")
    mutated = False
    for n in ast.walk(target):
        if isinstance(n, ast.Attribute) and n.attr == "u_slbm":
            n.attr = "u_slbm_removed"
            mutated = True
    assert mutated, "mutation did not find u_slbm in the SLBM flow point"
    mut_flow = tmp_path / "_flow.py"
    mut_flow.write_text(ast.unparse(tree), encoding="utf-8")
    evo = (REPO / "src" / "LBM" / "LBM2D" / "_evolution.py")
    with pytest.raises(mod.TeethError):
        mod.census(source_path=mut_flow, evolution_path=evo)


def test_mutation_slbm_9dir_macro_pull_has_teeth(tmp_path):
    """Remove only the 9-dir rho neighbour pull; the caveat leg must FAIL."""
    src = (REPO / "src" / "LBM" / "LBM2D" / "_flow.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    target = next(n for n in ast.walk(tree)
                  if isinstance(n, ast.FunctionDef) and n.name == "_slbm_flow_point_BGK")
    loop = next(n for n in ast.walk(target)
                if isinstance(n, ast.For) and mod._has_static_range9(n))
    mutated = False
    for n in ast.walk(loop):
        if isinstance(n, ast.Attribute) and n.attr == "rho":
            n.attr = "rho_removed"
            mutated = True
    assert mutated, "mutation did not find rho pull inside SLBM 9-dir loop"
    mut_flow = tmp_path / "_flow.py"
    mut_flow.write_text(ast.unparse(tree), encoding="utf-8")
    evo = REPO / "src" / "LBM" / "LBM2D" / "_evolution.py"
    with pytest.raises(mod.TeethError):
        mod.census(source_path=mut_flow, evolution_path=evo)
