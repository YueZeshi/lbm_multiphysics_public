"""Source-derived population-field pass census for the 2D streaming formats.

Why this exists
---------------
The user asked (2026-12-06) for an analysis of *why* the four 2D streaming
formats land at different MLUPS.  One structural factor is fully derivable from
source without a GPU: how many times per step a format sweeps the 9-direction
population field (``f_comp`` / ``F_comp``).  This instrument locates each format's
hot kernel(s) in ``src/LBM/LBM2D/`` and verifies by AST that the declared access
pattern is actually present.  A refactor that removes a pop pass makes the
census FAIL (NO TEETH), not silently report a stale count.

The four formats
----------------
- AB (``ab_step_fluid_*`` + ``ab_macro_flow_kernel``): collide+stream writes
  ``f_out[k][ip]`` then macro copies ``F_comp -> f_comp``.  TWO population passes.
- AA / ET (``_fp_read_*`` + ``_fp_write_*`` inside one in-place kernel): pull the
  9 neighbours from ``f_comp`` and write back to ``f_comp`` in one sweep.
  ONE population pass (ET adds small boundary strip snapshots).
- SLBM (``_slbm_flow_point_*``): NO population field at all -- it reconstructs
  the equilibrium from macro fields ``rho``/``v`` and last-step ``u_slbm``.
  ZERO population passes; only macro-field traffic.

Design constraints (AGENTS R62/R63/R68/R72)
-------------------------------------------
- Pure stdlib; no Taichi/LBM import, no JIT; CPU-fast.
- Has TEETH: each format's signature must be present; an empty/missing census
  raises TeethError and the script exits 2.
- MLUPS values, if supplied, are annotated as *historical/mixed-tree* -- the
  script deliberately does NOT assert a speed ranking from them; only the
  source-derived pass count is a current-tree claim.

Usage
-----
    .venv/Scripts/python.exe scripts/experiments/format_pass_census.py \
        --out tests/docs/experiments/format_pass_census_2026-12-06.json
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
EVOLUTION = REPO / "src" / "LBM" / "LBM2D" / "_evolution.py"


class TeethError(RuntimeError):
    """A declared population-access pattern was not found in source."""


def _funcs(tree: ast.AST) -> dict[str, ast.FunctionDef]:
    return {n.name: n for n in ast.walk(tree)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}


def _has_static_range9(node: ast.AST) -> bool:
    """True for ``for .. in ti.static(range(9))`` (AB/AA/SLBM 9-dir sweep)."""
    for n in ast.walk(node):
        if not isinstance(n, ast.For) or not isinstance(n.iter, ast.Call):
            continue
        it = n.iter
        if not (isinstance(it.func, ast.Attribute) and it.func.attr == "static"):
            continue
        if not it.args or not isinstance(it.args[0], ast.Call):
            continue
        rng = it.args[0]
        if isinstance(rng.func, ast.Name) and rng.func.id == "range" \
                and len(rng.args) == 1 and isinstance(rng.args[0], ast.Constant) \
                and rng.args[0].value == 9:
            return True
    return False


def _has_static_pair_sweep(node: ast.AST) -> bool:
    """True for ET's 9-dir in-place sweep over ``ti.static([(p,q), ...])``.

    ET iterates the 8 non-rest directions as 4 reflected (p,q) pairs via a
    ``for p, q in ti.static([...])`` loop (plus the rest slot read separately).
    """
    for n in ast.walk(node):
        if not isinstance(n, ast.For) or not isinstance(n.iter, ast.Call):
            continue
        it = n.iter
        if not (isinstance(it.func, ast.Attribute) and it.func.attr == "static"):
            continue
        if not it.args or not isinstance(it.args[0], ast.List):
            continue
        if len(it.args[0].elts) == 4:  # the four (p,q) pairs
            return True
    return False


def _pop_attrs(node: ast.AST) -> dict[str, int]:
    counts: dict[str, int] = {}
    for n in ast.walk(node):
        if isinstance(n, ast.Attribute) and n.attr in ("f_comp", "F_comp"):
            counts[n.attr] = counts.get(n.attr, 0) + 1
    return counts


def _decorated(node: ast.FunctionDef, attr: str) -> bool:
    for d in node.decorator_list:
        t = d.func if isinstance(d, ast.Call) else d
        if isinstance(t, ast.Attribute) and t.attr == attr:
            return True
    return False


def census(source_path: Path = FLOW, evolution_path: Path = EVOLUTION) -> dict:
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    evo_tree = ast.parse(evolution_path.read_text(encoding="utf-8"))
    fns = _funcs(tree)
    evo_fns = _funcs(evo_tree)

    rows: list[dict] = []

    # AB: two passes. collide+stream kernel has a range(9); macro kernel has
    # its own range(9). Both are @ti.kernel.
    for k in ("ab_step_fluid_bgk", "ab_macro_flow_kernel"):
        fn = fns.get(k)
        if fn is None or not _decorated(fn, "kernel") or not _has_static_range9(fn):
            raise TeethError(f"AB: {k!r} missing / not @ti.kernel / no ti.static(range(9))")
    rows.append({"format": "ab", "population_passes": 2,
                 "verified_kernels": ["ab_step_fluid_bgk", "ab_macro_flow_kernel"],
                 "note": "collide+stream writes F_comp; macro copies F_comp->f_comp"})

    # AA / ET: one in-place pass. read and write helpers each have a range(9)
    # and touch f_comp. ET additionally needs its strip-snapshot kernel.
    for fmt, read, write in (("aa", "_fp_read_aa", "_fp_write_aa"),
                             ("et", "_fp_read_et", "_fp_write_et")):
        rfn, wfn = fns.get(read), fns.get(write)
        if rfn is None or wfn is None:
            raise TeethError(f"{fmt.upper()}: {read!r}/{write!r} missing")
        sweep = _has_static_range9 if fmt == "aa" else _has_static_pair_sweep
        if not (sweep(rfn) and sweep(wfn)):
            raise TeethError(f"{fmt.upper()}: read/write helper lost its 9-dir static sweep")
        if not (_pop_attrs(rfn).get("f_comp", 0) > 0
                and _pop_attrs(wfn).get("f_comp", 0) > 0):
            raise TeethError(f"{fmt.upper()}: read/write helper lost f_comp access")
        if fmt == "et":
            snap = evo_fns.get("_et_snapshot_strips")
            if snap is None or not _decorated(snap, "kernel"):
                raise TeethError("ET: _et_snapshot_strips @ti.kernel missing")
        rows.append({"format": fmt, "population_passes": 1,
                     "verified_helpers": [read, write],
                     "note": "one in-place f_comp sweep (pull neighbours + write back)"
                             + ("; plus boundary strip snapshots" if fmt == "et" else "")})

    # SLBM: ZERO population passes. Its flow point must NOT touch f_comp/F_comp,
    # and must reconstruct from macro fields (u_slbm present, range(9) loop).
    sfn = fns.get("_slbm_flow_point_BGK")
    if sfn is None or not _decorated(sfn, "func"):
        raise TeethError("SLBM: _slbm_flow_point_BGK @ti.func missing")
    if _pop_attrs(sfn):
        raise TeethError(f"SLBM: flow point now touches the population field: {_pop_attrs(sfn)}")
    if not _has_static_range9(sfn):
        raise TeethError("SLBM: flow point lost its range(9) equilibrium reconstruction")
    attrs = {n.attr for n in ast.walk(sfn) if isinstance(n, ast.Attribute)}
    if "u_slbm" not in attrs or "rho" not in attrs or "v" not in attrs:
        raise TeethError("SLBM: flow point lost macro-field reconstruction (rho/v/u_slbm)")
    # Caveat with teeth: zero population passes does NOT mean zero/low traffic.
    # SLBM reconstructs the equilibrium from macro fields INSIDE the 9-direction
    # loop (rho[nb] / u_slbm[nb] neighbour pulls).  Verify those reads are still
    # there, so "0 passes = least traffic" can never be asserted from this census.
    loop9 = next((n for n in ast.walk(sfn)
                  if isinstance(n, ast.For) and _has_static_range9(n)), None)
    if loop9 is None:
        raise TeethError("SLBM: cannot locate the 9-dir reconstruction loop for the caveat")
    loop_attrs = {n.attr for n in ast.walk(loop9) if isinstance(n, ast.Attribute)}
    if not ("rho" in loop_attrs and "u_slbm" in loop_attrs):
        raise TeethError("SLBM: 9-dir macro reconstruction lost rho/u_slbm neighbour pulls")
    rows.append({"format": "slbm", "population_passes": 0,
                 "verified_func": "_slbm_flow_point_BGK",
                 "note": "no population field; reconstructs from rho/v/u_slbm macro fields "
                         "INSIDE the 9-dir loop (rho[nb]/u_slbm[nb] pulls) -- zero pop "
                         "passes is NOT zero traffic",
                 "macro_reconstruction_in_loop": True})

    return {"source": str(source_path.relative_to(REPO)),
            "evolution_source": str(evolution_path.relative_to(REPO)),
            "formats": rows,
            "caveat": ("Population-pass count is a structural descriptor, NOT a traffic "
                       "or speed ranking. SLBM has 0 population passes but pulls rho and "
                       "u_slbm from 9 neighbours per cell; archived MLUPS are mixed-tree "
                       "and are deliberately not restated (AGENTS G1/R72).")}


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
        "kind": "format_pass_census",
        "note": ("Source-derived population-field pass count per 2D streaming format. "
                 "This is a CURRENT-TREE structural claim. MLUPS readings are NOT "
                 "restated here: archived values come from mixed trees/dates and are "
                 "not a controlled speed ranking (AGENTS G1/R72)."),
        "census": report,
    }
    outpath = Path(args.out)
    outpath.parent.mkdir(parents=True, exist_ok=True)
    outpath.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for r in report["formats"]:
        print(f"{r['format']:>4}: {r['population_passes']} population pass(es)")
    print(f"evidence: {outpath}")


if __name__ == "__main__":
    main()
