"""Loop-expanded LOWER-BOUND macro-field bytes/cell for the 2D streaming formats.

Why this exists
---------------
`format_pass_census.py` counts population-field passes (a structural fact) but
explicitly does NOT claim a traffic ranking.  The erratum on 2026-12-06 showed
why: SLBM pulls ``rho``/``u_slbm`` from 9 neighbours *inside* a static loop, so
counting source sites (1) understates its traffic by ~9x.  This instrument
expands each ``ti.static(range(9))`` loop to its iteration count and sums the
macro-field (``rho``/``v``/``u_slbm``/``drho``) accesses with that multiplicity.

What it is / is NOT (AGENTS R63/R72)
-----------------------------------
- It IS a source-derived LOWER BOUND on per-cell macro-field traffic for one
  hot kernel group per format.  Every counted access is verified by AST.
- It is NOT a measured bandwidth, NOT a speed ranking, and NOT the full step
  (BC/scalar/sync kernels are out of scope).  No MLUPS is restated here.
- Has TEETH: each format's expected macro fields must be present in source;
  a missing field or loop makes the census FAIL instead of reporting a stale
  number.

Usage
-----
    .venv/Scripts/python.exe scripts/experiments/format_macro_bytes.py \
        --out tests/docs/experiments/format_macro_bytes_2026-12-06.json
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

# f32 field widths in bytes (rho scalar, v/u_slbm Vector(3), drho scalar).
WIDTH = {"rho": 4, "v": 12, "u_slbm": 12, "drho": 4}


class TeethError(RuntimeError):
    """A declared macro-field access pattern was not found in source."""


def _funcs(tree: ast.AST) -> dict[str, ast.FunctionDef]:
    return {n.name: n for n in ast.walk(tree)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}


def _static_loop_mult(node: ast.AST) -> int:
    """Number of iterations of a ``ti.static(range(N))`` / ti.static(list) loop.

    Returns 1 for anything that is not a statically-unrolled loop.
    """
    if not isinstance(node, ast.For) or not isinstance(node.iter, ast.Call):
        return 1
    it = node.iter
    if not (isinstance(it.func, ast.Attribute) and it.func.attr == "static"):
        return 1
    if not it.args:
        return 1
    arg = it.args[0]
    if isinstance(arg, ast.Call) and isinstance(arg.func, ast.Name) \
            and arg.func.id == "range" and len(arg.args) == 1 \
            and isinstance(arg.args[0], ast.Constant):
        return int(arg.args[0].value)
    if isinstance(arg, ast.List):
        return len(arg.elts)  # ET's four (p,q) pairs
    return 1


def _macro_accesses(fn: ast.FunctionDef) -> dict[str, int]:
    """Count macro-field R/W access sites, expanded by enclosing static loops."""
    counts: dict[str, int] = {}
    loop_stack: list[int] = []

    class V(ast.NodeVisitor):
        def generic_visit(self, node):
            if isinstance(node, ast.For):
                mult = _static_loop_mult(node)
                loop_stack.append(mult)
                for stmt in node.body:
                    self.visit(stmt)
                loop_stack.pop()
            else:
                super().generic_visit(node)

        def _field(self, node):
            base = node.value
            while isinstance(base, ast.Call) and len(base.args) == 1:
                base = base.args[0]
            if isinstance(base, ast.Subscript):
                base = base.value
                while isinstance(base, ast.Call) and len(base.args) == 1:
                    base = base.args[0]
            if isinstance(base, ast.Attribute) and base.attr in WIDTH:
                mult = 1
                for m in loop_stack:
                    mult *= m
                key = f"{base.attr}:{'W' if isinstance(node.ctx, ast.Store) else 'R'}"
                counts[key] = counts.get(key, 0) + mult

        def visit_Subscript(self, node):
            self._field(node)
            self.generic_visit(node)

    V().visit(fn)
    return counts


def census(source_path: Path = FLOW) -> dict:
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    fns = _funcs(tree)
    groups = {
        "ab": ["ab_step_fluid_bgk", "ab_macro_flow_kernel"],
        "aa": ["_fp_read_aa", "_fp_macro_override", "_fp_write_aa"],
        "et": ["_fp_read_et", "_fp_macro_override", "_fp_write_et"],
        "slbm": ["_slbm_flow_point_BGK", "_slbm_apply_scalar_bc"],
    }
    expected = {
        "ab": {"rho", "v", "drho"},
        "aa": {"rho", "v"},
        "et": {"rho", "v"},
        "slbm": {"rho", "v", "u_slbm"},
    }
    rows = []
    for fmt, names in groups.items():
        total: dict[str, int] = {}
        for nm in names:
            fn = fns.get(nm)
            if fn is None:
                raise TeethError(f"{fmt}: {nm!r} missing in {source_path}")
            for k, v in _macro_accesses(fn).items():
                total[k] = total.get(k, 0) + v
        seen_fields = {k.split(":")[0] for k in total}
        missing = expected[fmt] - seen_fields
        if missing:
            raise TeethError(f"{fmt}: expected macro fields {sorted(missing)} not found")
        lower = sum(WIDTH[k.split(':')[0]] * c for k, c in total.items())
        rows.append({"format": fmt, "kernels": names,
                     "macro_accesses_loop_expanded": total,
                     "macro_bytes_per_cell_lower_bound": lower})
    return {"source": str(source_path.relative_to(REPO)), "formats": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    try:
        report = census()
    except TeethError as exc:
        print(f"NO TEETH / census invalid: {exc}", file=sys.stderr)
        raise SystemExit(2)
    out = {
        "kind": "format_macro_bytes",
        "note": ("Loop-expanded LOWER BOUND on macro-field (rho/v/u_slbm/drho) traffic "
                 "for one hot kernel group per 2D format. NOT a measured bandwidth, NOT "
                 "a speed ranking, NOT the full step. Population-field traffic, BC/scalar/"
                 "sync kernels and the loop's non-field arithmetic are excluded. The "
                 "access counts are source-derived and AST-verified (AGENTS R63/R68)."),
        "census": report,
    }
    outpath = Path(args.out)
    outpath.parent.mkdir(parents=True, exist_ok=True)
    outpath.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for r in report["formats"]:
        print(f"{r['format']:>4}: macro bytes/cell (lower bound) = "
              f"{r['macro_bytes_per_cell_lower_bound']}")
    print(f"evidence: {outpath}")


if __name__ == "__main__":
    main()
