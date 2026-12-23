"""Source-grounded LOWER BOUND on arithmetic (FLOP) per cell per step for 3D AB.

Why this exists
---------------
The user asked (m01183) for the GPU maximum/actual *bandwidth and compute speed*
and the reasons.  Bandwidth is source-grounded for both 2D (`ab_traffic_census.py`)
and 3D (`ab_traffic_census.py --format 3d`); the *compute-speed* numerator was
grounded for 2D by `ab_flop_census.py`, but the 3D figure in the dated bandwidth
report ("3D AB lower") remained a hand estimate.  This instrument counts the
arithmetic in the 3D AB hot functions directly from the AST so that number is
reproducible and falsifiable too (AGENTS G1/R63/R68/R72).

What it counts (a conservative LOWER BOUND)
-------------------------------------------
- Each arithmetic BinOp (Add/Sub/Mult/Div/Pow) = 1 FLOP.
- ``a.dot(b)`` on a 3-component lattice vector = 3 mul + 2 add = 5 FLOP.
- A ``ti.static(range(N))`` loop body is multiplied by N (compile-time unroll).
- The compile-time-exclusive *collision model* branch takes the BGK (working)
  arm, matching the default `collision_model=BGK` used by the step-perf probe.
  Other compile-time-exclusive branches (EOS/temperature/chemistry) take the
  CHEAPER arm, so the number holds for every such configuration.
- Calls into other ``@ti.func`` helpers (``force``, streaming, scalar collide)
  count 0 here: their arithmetic is deliberately excluded, keeping this a lower
  bound.  Vector-scalar products count as a single BinOp.

What it is NOT (AGENTS R63/R72)
-------------------------------
- NOT a measured FLOP/s or instruction count (FMA fusion, helper arithmetic).
- NOT a speed ranking and NOT the full step (BC/sync/scalar kernels excluded).
- Has TEETH: the hot functions, the 19-direction static loop and the dot
  products must be present in source, else census FAILS instead of reporting a
  stale number.

Usage
-----
    .venv/Scripts/python.exe scripts/experiments/ab3d_flop_census.py \
        --roofline tests/docs/experiments/gpu_roofline_2026-12-05.json \
        --mlups 77.41 \
        --out tests/docs/experiments/ab3d_flop_census_2026-12-07.json
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO = Path(__file__).resolve().parents[2]
EVOLUTION = REPO / "src" / "LBM" / "LBM3D" / "_evolution.py"
WIDTH = 3  # e19 / v / F are ti.Vector.field(3) in 3D; see LBM3D/_core.py
ARITH = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)
# 3D AB step = full-function collision (`_ab_fluid_point`) + F->f macro recovery.
KERNELS = {
    "_ab_fluid_point": "collide",
    "_ab_macro_flow_sparse": "macro",
}
EXPECTED_DIRS = 19
DOT_FLOP = 2 * WIDTH - 1  # 3 mul + 2 add


class TeethError(RuntimeError):
    """A declared arithmetic structure was not found in source."""


def _funcs(tree: ast.AST) -> dict[str, ast.FunctionDef]:
    return {n.name: n for n in ast.walk(tree)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}


def _is_static(node: ast.AST) -> bool:
    return (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == "static")


def _static_loop_mult(node: ast.AST) -> int:
    if isinstance(node, ast.For) and isinstance(node.iter, ast.Call) \
            and isinstance(node.iter.func, ast.Attribute) \
            and node.iter.func.attr == "static" and node.iter.args:
        arg = node.iter.args[0]
        if (isinstance(arg, ast.Call) and getattr(arg.func, "id", "") == "range"
                and len(arg.args) == 1 and isinstance(arg.args[0], ast.Constant)):
            return int(arg.args[0].value)
    return 1


def _is_continue_guard(node: ast.If) -> bool:
    return len(node.body) == 1 and isinstance(node.body[0], ast.Continue)


def _is_collision_model_branch(node: ast.If) -> bool:
    """The `if ti.static(self.collision_model == COLLISION_MODEL.MRT)` branch.

    We count its BGK (else) arm explicitly rather than the cheaper arm: the
    step-perf probe runs the default BGK model, so this is the working path.
    """
    if not _is_static(node.test):
        return False
    return "collision_model" in ast.unparse(node.test)


def _count_stmts(stmts: list[ast.AST]) -> int:
    return sum(_count_node(s) for s in stmts)


def _count_node(node: ast.AST) -> int:
    if isinstance(node, ast.For):
        return _static_loop_mult(node) * _count_stmts(node.body)
    if isinstance(node, ast.If):
        if _is_collision_model_branch(node):
            # Default BGK is the `else` arm; MRT calls an external kernel (0 here).
            return _count_stmts(node.orelse)
        if _is_static(node.test):
            return min(_count_stmts(node.body), _count_stmts(node.orelse))
        if _is_continue_guard(node):
            return _count_stmts(node.orelse)
        return max(_count_stmts(node.body), _count_stmts(node.orelse))
    if isinstance(node, ast.BinOp) and isinstance(node.op, ARITH):
        return 1 + _count_node(node.left) + _count_node(node.right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
            and node.func.attr == "dot":
        return DOT_FLOP
    total = 0
    for _field, val in ast.iter_fields(node):
        if isinstance(val, list):
            for x in val:
                if isinstance(x, ast.AST):
                    total += _count_node(x)
        elif isinstance(val, ast.AST):
            total += _count_node(val)
    return total


def _has_static_range(fn: ast.FunctionDef, n: int) -> bool:
    return any(_static_loop_mult(node) == n and _static_loop_mult(node) > 1
               for node in ast.walk(fn) if isinstance(node, ast.For))


def _dot_calls(fn: ast.FunctionDef) -> int:
    return sum(1 for node in ast.walk(fn)
               if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
               and node.func.attr == "dot")


def census(source_path: Path = EVOLUTION) -> dict:
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    fns = _funcs(tree)
    per_function = {}
    for name, role in KERNELS.items():
        fn = fns.get(name)
        if fn is None:
            raise TeethError(f"{name!r} missing in {source_path}")
        if not _has_static_range(fn, EXPECTED_DIRS):
            raise TeethError(f"{name}: no ti.static(range({EXPECTED_DIRS})) loop found")
        if role == "collide" and _dot_calls(fn) == 0:
            raise TeethError(f"{name}: no .dot() calls found (vector width unknown)")
        per_function[name] = {
            "role": role,
            "flop_per_cell_lower_bound": _count_stmts(fn.body),
            "dot_calls": _dot_calls(fn),
        }
    collide = per_function["_ab_fluid_point"]["flop_per_cell_lower_bound"]
    macro = per_function["_ab_macro_flow_sparse"]["flop_per_cell_lower_bound"]
    return {
        "source": str(source_path.relative_to(REPO)),
        "vector_width": WIDTH,
        "dot_flop": DOT_FLOP,
        "static_directions": EXPECTED_DIRS,
        "collision_model_counted": "BGK (default; else arm of the MRT static branch)",
        "per_function": per_function,
        "ab3d_bgk_flop_per_cell": collide + macro,
    }


def compute_speed(census_report: dict, mlups: float, roofline_path: Path) -> dict:
    roofline_path = Path(roofline_path).resolve()
    roof = json.loads(roofline_path.read_text(encoding="utf-8"))
    fma = roof["measured"]["fma_gflops"]
    flop_per_cell = census_report["ab3d_bgk_flop_per_cell"]
    # 1 MLUPS * 1 FLOP/cell = 1e6 FLOP/s = 0.001 GFLOP/s.
    actual_gflops = mlups * flop_per_cell / 1e3
    return {
        "mlups": mlups,
        "flop_per_cell": flop_per_cell,
        "actual_gflops": round(actual_gflops, 2),
        "measured_fma_peak_gflops": fma,
        "fraction_of_fma_peak": round(actual_gflops / fma, 6),
        "roofline_source": str(roofline_path.relative_to(REPO)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--roofline", help="roofline JSON with measured.fma_gflops")
    ap.add_argument("--mlups", type=float, help="step-perf MLUPS for compute-speed estimate")
    args = ap.parse_args()
    if bool(args.roofline) != bool(args.mlups):
        print("--roofline and --mlups must be given together", file=sys.stderr)
        raise SystemExit(2)
    try:
        report = census()
    except TeethError as exc:
        print(f"NO TEETH / census invalid: {exc}", file=sys.stderr)
        raise SystemExit(2)
    out = {
        "kind": "ab3d_flop_census",
        "note": ("Source-derived LOWER BOUND on scalar arithmetic (FLOP/cell) for the 3D AB "
                 "hot functions. NOT a measured FLOP/s or instruction count: FMA fusion and "
                 "helper ti.func arithmetic are excluded. Compile-time-exclusive EOS/temperature/"
                 "chemistry branches take the cheaper arm; the collision-model branch takes the "
                 "default BGK arm. No MLUPS restated unless --mlups/--roofline given "
                 "(AGENTS R63/R68/R72)."),
        "census": report,
    }
    if args.roofline:
        out["compute_speed"] = compute_speed(report, args.mlups, Path(args.roofline))
    outpath = Path(args.out)
    outpath.parent.mkdir(parents=True, exist_ok=True)
    outpath.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for name, info in report["per_function"].items():
        print(f"{name:>24}: {info['flop_per_cell_lower_bound']:>4} FLOP/cell")
    print(f"3D AB BGK total: {report['ab3d_bgk_flop_per_cell']} FLOP/cell")
    if "compute_speed" in out:
        cs = out["compute_speed"]
        print(f"compute speed: {cs['actual_gflops']} GFLOP/s = "
              f"{cs['fraction_of_fma_peak']*100:.2f}% of measured FMA peak")
    print(f"evidence: {outpath}")


if __name__ == "__main__":
    main()
