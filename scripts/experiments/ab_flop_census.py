"""Source-grounded LOWER BOUND on arithmetic (FLOP) per cell per step for the 2D AB kernels.

Why this exists
---------------
The GPU bandwidth analysis (`tests/docs/experiments/gpu_bandwidth_analysis_2026-12-06.md`)
grounded the *bandwidth* numerator in an AST census (`ab_traffic_census.py`), but the
*compute-speed* numerator ("~250 FLOP/cell") was a hand estimate.  This instrument
counts the arithmetic operations in the AB hot kernels directly from the AST so the
compute-side number is reproducible and falsifiable too (AGENTS G1/R63/R68).

What it counts (a conservative LOWER BOUND)
-------------------------------------------
- Each arithmetic BinOp (Add/Sub/Mult/Div/Pow) = 1 FLOP.
- ``a.dot(b)`` on the 3-component D2Q9 vectors = 3 mul + 2 add = 5 FLOP.
- A ``ti.static(range(N))`` loop body is multiplied by N (compile-time unroll).
- Compile-time-exclusive ``ti.static(if)`` branches contribute the CHEAPER arm
  (min), so the number holds for every compile-time configuration.
- A runtime ``if …: continue`` guard contributes its fall-through arm.
- Other runtime branches contribute the heavier arm (the working path).

What it is NOT (AGENTS R63/R72)
--------------------------------
- NOT a measured FLOP/s and NOT a hardware instruction count: real codegen may
  fuse mul+add into FMA, and vector-scalar products are counted conservatively as
  a single op.  It is a source-derived lower bound on scalar arithmetic.
- NOT a speed ranking, NOT the full step (BC/scalar/sync kernels are out of
  scope), and it restates no cross-tree MLUPS.
- Has TEETH: the named kernels, the 9-direction static loop and the dot products
  must be present in source; otherwise census FAILS instead of reporting a stale
  number.

Usage
-----
    .venv/Scripts/python.exe scripts/experiments/ab_flop_census.py \
        --roofline tests/docs/experiments/gpu_roofline_2026-12-05.json \
        --mlups 389.92 \
        --out tests/docs/experiments/ab_flop_census_2026-12-07.json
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
FLOW = REPO / "src" / "LBM" / "LBM2D" / "_flow.py"
WIDTH = 3  # e9 / v / F are ti.Vector.field(3) in 2D; see LBM2D/_core.py:616
ARITH = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)
# AB BGK step = collide (one of BGK/MRT) + macro recovery.
KERNELS = {
    "ab_step_fluid_bgk": "collide",
    "ab_step_fluid_mrt": "collide",
    "ab_macro_flow_kernel": "macro",
}
EXPECTED_DIRS = 9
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


def _count_stmts(stmts: list[ast.AST]) -> int:
    return sum(_count_node(s) for s in stmts)


def _count_node(node: ast.AST) -> int:
    if isinstance(node, ast.For):
        return _static_loop_mult(node) * _count_stmts(node.body)
    if isinstance(node, ast.If):
        if _is_static(node.test):
            # compile-time exclusive: lower bound holds for the cheaper config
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


def census(source_path: Path = FLOW) -> dict:
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    fns = _funcs(tree)
    per_kernel = {}
    for name, role in KERNELS.items():
        fn = fns.get(name)
        if fn is None:
            raise TeethError(f"{name!r} missing in {source_path}")
        if not _has_static_range(fn, EXPECTED_DIRS):
            raise TeethError(f"{name}: no ti.static(range({EXPECTED_DIRS})) loop found")
        if role == "collide" and _dot_calls(fn) == 0:
            raise TeethError(f"{name}: no .dot() calls found (vector width unknown)")
        per_kernel[name] = {
            "role": role,
            "flop_per_cell_lower_bound": _count_stmts(fn.body),
            "dot_calls": _dot_calls(fn),
        }
    # BGK and MRT are mutually exclusive collision models; the BGK path is the
    # one measured by the step-perf probe (default collision_model=BGK).
    bgk = per_kernel["ab_step_fluid_bgk"]["flop_per_cell_lower_bound"]
    macro = per_kernel["ab_macro_flow_kernel"]["flop_per_cell_lower_bound"]
    return {
        "source": str(source_path.relative_to(REPO)),
        "vector_width": WIDTH,
        "dot_flop": DOT_FLOP,
        "per_kernel": per_kernel,
        "ab_bgk_flop_per_cell": bgk + macro,
        "ab_mrt_flop_per_cell": per_kernel["ab_step_fluid_mrt"]["flop_per_cell_lower_bound"] + macro,
    }


def compute_speed(census_report: dict, mlups: float, roofline_path: Path) -> dict:
    roofline_path = Path(roofline_path).resolve()
    roof = json.loads(roofline_path.read_text(encoding="utf-8"))
    fma = roof["measured"]["fma_gflops"]
    flop_per_cell = census_report["ab_bgk_flop_per_cell"]
    # MLUPS = 1e6 cells/s; FLOP/s = 1e6 * flop_per_cell = flop_per_cell/1e6 GFLOP/s...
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
        "kind": "ab_flop_census",
        "note": ("Source-derived LOWER BOUND on scalar arithmetic (FLOP/cell) for the 2D AB "
                 "hot kernels. NOT a measured FLOP/s or instruction count: FMA fusion and "
                 "vector ops are counted conservatively. Compile-time-exclusive branches "
                 "take the cheaper arm. No MLUPS restated unless --mlups/--roofline given "
                 "(AGENTS R63/R68/R72)."),
        "census": report,
    }
    if args.roofline:
        out["compute_speed"] = compute_speed(report, args.mlups, Path(args.roofline))
    outpath = Path(args.out)
    outpath.parent.mkdir(parents=True, exist_ok=True)
    outpath.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for name, info in report["per_kernel"].items():
        print(f"{name:>24}: {info['flop_per_cell_lower_bound']:>4} FLOP/cell")
    print(f"AB BGK total: {report['ab_bgk_flop_per_cell']} FLOP/cell")
    if "compute_speed" in out:
        cs = out["compute_speed"]
        print(f"compute speed: {cs['actual_gflops']} GFLOP/s = "
              f"{cs['fraction_of_fma_peak']*100:.2f}% of measured FMA peak")
    print(f"evidence: {outpath}")


if __name__ == "__main__":
    main()
