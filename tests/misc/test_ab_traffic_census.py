"""Gate for the AB traffic census (AGENTS R62: it must have teeth).

Two legs:
1. The census on the real source succeeds and reports the expected population
   traffic (144 B/cell = 2 kernels x 9 dirs x 2 (read+write) x 4 B).
2. Mutation: rename a declared field in a copy of the source so the load/store
   pattern disappears -> TeethError.  A census that never fails is useless.
"""

import ast
import sys

import pytest

from tests.harness import REPO, add_path

add_path("scripts", "experiments")

import ab_traffic_census as census_mod  # noqa: E402


def test_census_reads_real_source():
    r = census_mod.census()
    names = {row["kernel"] for row in r["kernels"]}
    assert {"ab_step_fluid_bgk", "ab_step_fluid_mrt", "ab_macro_flow_kernel"} <= names
    for row in r["kernels"]:
        assert row["directions"] == 9
        assert row["observed_load_nodes"] >= 1
        assert row["observed_store_nodes"] >= 1


def test_census_has_teeth_on_renamed_store_field(tmp_path):
    src = census_mod.FLOW.read_text(encoding="utf-8")
    # Rename the *parameter* f_out in the BGK kernel to a name the census does
    # not expect, so its declared store field is absent inside the loop.
    tree = ast.parse(src)
    target = next(n for n in ast.walk(tree)
                  if isinstance(n, ast.FunctionDef) and n.name == "ab_step_fluid_bgk")

    class Rename(ast.NodeTransformer):
        def visit_Name(self, node):
            if node.id == "f_out":
                node.id = "f_renamed"
            return node

    target.args.args[-1].arg = "f_renamed"
    Rename().visit(target)
    mutated = ast.unparse(tree)
    p = tmp_path / "flow_mutated.py"
    p.write_text(mutated, encoding="utf-8")
    with pytest.raises(census_mod.TeethError, match="f_out"):
        census_mod.census(p)


def test_census_3d_reads_real_source():
    """3D AB has TWO population passes over D3Q19 (same as 2D): collide reads
    f_comp and streams into F_comp in one pass, macro copies F_comp -> f_comp."""
    r = census_mod.census_3d()
    by_name = {row["func"]: row for row in r["funcs"]}
    assert {"_ab_fluid_point", "_ab_stream_fluid_pop", "_ab_macro_flow_sparse"} <= set(by_name)
    assert r["passes_per_step"] == 2
    assert r["population_accesses"] == 4
    assert r["directions"] == 19
    # The collide no longer stores the population back; the streaming func no
    # longer loads it.  Pinning the split makes a silent re-introduction of the
    # third pass (or a lost access) fail here.
    assert by_name["_ab_fluid_point"]["observed_load_nodes"] >= 1
    assert by_name["_ab_fluid_point"]["observed_store_nodes"] == 0
    assert by_name["_ab_stream_fluid_pop"]["observed_load_nodes"] == 0
    assert by_name["_ab_stream_fluid_pop"]["observed_store_nodes"] >= 1
    assert by_name["_ab_macro_flow_sparse"]["observed_load_nodes"] >= 1
    assert by_name["_ab_macro_flow_sparse"]["observed_store_nodes"] >= 1
    for row in r["funcs"]:
        assert row["directions"] == 19


def test_census_3d_has_teeth_on_renamed_store_field(tmp_path):
    """Rename `_ab_macro_flow_sparse`'s f_stream load -> census must reject."""
    src = census_mod.EVOLUTION_3D.read_text(encoding="utf-8")
    tree = ast.parse(src)
    target = next(n for n in ast.walk(tree)
                  if isinstance(n, ast.FunctionDef)
                  and n.name == "_ab_macro_flow_sparse")

    class Rename(ast.NodeTransformer):
        def visit_Name(self, node):
            # f_stream is a ti.template() parameter, i.e. a bare Name (the old
            # F_comp was an attribute of self).
            if node.id == "f_stream":
                node.id = "f_stream_renamed"
            return node

    Rename().visit(target)
    p = tmp_path / "evo3d_mutated.py"
    p.write_text(ast.unparse(tree), encoding="utf-8")
    with pytest.raises(census_mod.TeethError, match="f_stream"):
        census_mod.census_3d(p)


def test_census_3d_has_teeth_on_lost_loop(tmp_path):
    """Drop the range(19) loop in `_ab_fluid_point` -> census must reject."""
    src = census_mod.EVOLUTION_3D.read_text(encoding="utf-8")
    tree = ast.parse(src)
    target = next(n for n in ast.walk(tree)
                  if isinstance(n, ast.FunctionDef)
                  and n.name == "_ab_fluid_point")

    class DropLoops(ast.NodeTransformer):
        def visit_For(self, node):
            call = node.iter
            if (isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Attribute)
                    and call.func.attr == "static"
                    and call.args
                    and isinstance(call.args[0], ast.Call)
                    and getattr(call.args[0].func, "id", None) == "range"
                    and call.args[0].args
                    and isinstance(call.args[0].args[0], ast.Constant)
                    and call.args[0].args[0].value == 19):
                return None
            return node

    DropLoops().visit(target)
    p = tmp_path / "evo3d_noloop.py"
    p.write_text(ast.unparse(tree), encoding="utf-8")
    with pytest.raises(census_mod.TeethError, match="range\\(19\\)"):
        census_mod.census_3d(p)


def test_pass_count_2d_is_two_groups_not_three_kernels():
    """BGK and MRT are one collide+stream pass; macro a second -> 2 passes.

    Regression guard for deb7d0a5b: adding 3D support switched the 2D pass
    count to len(kernels)==3, silently inflating bandwidth 79.5 -> 107.6 GB/s
    and the fused bound 2.0x -> 3.0x.  The identical load/store signature and
    mutually-exclusive collision dispatch mean they are ONE pass.
    """
    assert census_mod.passes_2d() == 2
    groups = {name: spec["pass_group"] for name, spec in census_mod.KERNELS.items()}
    assert groups["ab_step_fluid_bgk"] == groups["ab_step_fluid_mrt"] == "collide_stream"
    assert groups["ab_macro_flow_kernel"] == "macro"
    assert census_mod.passes_2d() * 9 * 2 * 4 == 144  # source-grounded population B/cell


def test_pass_count_2d_has_teeth():
    """A third distinct pass_group must be counted: function reads source config."""
    mutated = {k: dict(v) for k, v in census_mod.KERNELS.items()}
    mutated["extra_pass"] = {"read": 1, "write": 1, "dims": 9,
                             "load": "x", "store": "y", "pass_group": "third"}
    assert census_mod.passes_2d(mutated) == 3


def test_cli_reproduces_stored_evidence(tmp_path):
    """The CLI must emit 144 B / 79.5 GB/s / 2.0x, matching the stored evidence.

    This locks main()'s derivation, where the regression actually lived.
    """
    import json
    import subprocess

    roof = tmp_path / "roof.json"
    roof.write_text(json.dumps({"measured": {"copy_gbs": 216.2}}), encoding="utf-8")
    out = tmp_path / "report.json"
    subprocess.run([sys.executable, str(REPO / "scripts/experiments/ab_traffic_census.py"),
                    "--format", "2d", "--mlups", "389.92",
                    "--roofline", str(roof), "--out", str(out)],
                   check=True, capture_output=True, text=True)
    r = json.loads(out.read_text(encoding="utf-8"))
    assert r["population_passes_per_step"] == 2
    assert r["population_bytes_per_cell"] == 144
    assert r["total_bytes_per_cell"] == 204
    assert r["achieved_bandwidth_gbs"] == 79.5
    assert r["fused_traffic_reduction_vs_current"] == 2.0


def test_census_has_teeth_on_stale_aux_field(tmp_path):
    """The 60 B aux estimate must not silently survive a field rename.

    Rename ``self.LBM.drho`` in the BGK kernel so the field the estimate counts
    is no longer accessed; the census must reject the stale estimate.
    """
    src = census_mod.FLOW.read_text(encoding="utf-8")
    tree = ast.parse(src)
    target = next(n for n in ast.walk(tree)
                  if isinstance(n, ast.FunctionDef) and n.name == "ab_step_fluid_bgk")

    class Rename(ast.NodeTransformer):
        def visit_Attribute(self, node):
            if node.attr == "drho":
                node.attr = "drho_renamed"
            return node

    Rename().visit(target)
    p = tmp_path / "flow_stale_aux.py"
    p.write_text(ast.unparse(tree), encoding="utf-8")
    with pytest.raises(census_mod.TeethError, match="stale"):
        census_mod.census(p)
