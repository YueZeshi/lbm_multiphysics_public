"""Reproducible per-cell traffic census for the 2D AB flow path.

Why this exists
---------------
The "we only use ~25 % of GPU bandwidth" claim needs a defensible numerator
(bytes/cell/step) and denominator (measured copy bandwidth).  The numerator had
been a back-of-envelope "~150 B" in a docstring.  This instrument derives it from
the kernel source instead: it locates the hot AB kernels in ``src/LBM/LBM2D/``
and verifies, by AST, that each declared population access pattern is actually
present (a kernel that is refactored away makes the census FAIL, not silently
report a stale number).  It then computes population traffic in bytes/cell/step,
combines it with a measured MLUPS and the roofline's measured copy bandwidth, and
reports achieved GB/s plus the fused-kernel lower bound.

Design constraints (AGENTS R62/R63/R68)
---------------------------------------
- Pure stdlib; no Taichi/LBM import, no JIT; runs on CPU in the default lane.
- Has TEETH: if a declared kernel or its population-load/store pattern is absent,
  exit non-zero.  An empty census is never a pass.
- Every reported number is derived from `--mlups`, `--bytes-per-cell` and source;
  nothing is hard-coded as a conclusion.

Usage
-----
    .venv/Scripts/python.exe scripts/experiments/ab_traffic_census.py \
        --mlups 389.92 --roofline _tmp/roofline.json \
        --out tests/docs/experiments/ab_traffic_census_2026-12-06.json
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
EVOLUTION_3D = REPO / "src" / "LBM" / "LBM3D" / "_evolution.py"

# 3D AB moves populations through TWO full passes per step, same as 2D:
#   _ab_fluid_point       (collide + hand the value to streaming): read f_in
#   _ab_stream_fluid_pop  (stream, template k): write f_out
#   _ab_macro_flow_sparse (macro):              read f_stream, write f_next
# Before 2026-12-08 the collide wrote f_comp back and streaming re-read it, i.e.
# THREE passes; the write-back was removed (guide 4.15), and 2026-12-08 later
# parameterized the buffers (f_in/f_out/f_stream/f_next are ti.template handles,
# copy mode passes f_comp/F_comp).  D3Q19 = 19 dirs.  The streaming func has NO
# range loop -- it is instantiated per k from a range(19) caller -- so its
# census pattern is checked anywhere in the func body, not inside a loop.
KERNELS_3D = {
    "_ab_fluid_point": {"dims": 19, "load": "f_in", "store": None,
                        "in_loop": True},
    "_ab_stream_fluid_pop": {"dims": 19, "load": None, "store": "f_out",
                             "in_loop": False},
    "_ab_macro_flow_sparse": {"dims": 19, "load": "f_stream", "store": "f_next",
                              "in_loop": True},
}

# Per-kernel population access signature, grounded in the kernel bodies below.
# (read / write counts are per lattice direction; the direction loop is 9-wide.)
#   ab_step_fluid_bgk/_mrt: read f_in[k][i], write f_out[k][ip] (or LR bounceback)
#   ab_macro_flow_kernel:   read f_stream[s][i], write f_next[s][i]  (the F->f copy)
# `_ab_copy_back_kernel` and `_ab_macro_sum_kernel` are the experiment-mode split
# of the same macro kernel, so they are counted instead of `ab_macro_flow_kernel`
# only when PINGPONG_ENABLED; the default (shipping) path is the fused one.
KERNELS = {
    "ab_step_fluid_bgk": {"read": 1, "write": 1, "dims": 9,
                          "load": "f_in", "store": "f_out",
                          "pass_group": "collide_stream"},
    "ab_step_fluid_mrt": {"read": 1, "write": 1, "dims": 9,
                          "load": "f_in", "store": "f_out",
                          "pass_group": "collide_stream"},
    "ab_macro_flow_kernel": {"read": 1, "write": 1, "dims": 9,
                             "load": "f_stream", "store": "f_next",
                             "pass_group": "macro"},
}

# Auxiliary (non-population) per-cell traffic, f32, upper-bound estimate.
# collision: rho(4R) v(12R) wall_mask(4R) solid(4R) drho(4R+4W)
# macro:     wall_mask(4R) solid(4R) v(12W) rho(4W)
AUX_BYTES_PER_CELL = 60  # deliberately an upper bound; population part is exact

# The fields the aux estimate above accounts for.  ``census()`` verifies each
# still appears as a ``self.LBM.<field>`` access in the matching kernel body;
# if one is renamed/removed the census raises NO TEETH instead of silently
# carrying a stale 60 B into the bandwidth argument.
AUX_FIELDS_EXPECTED = {
    "ab_step_fluid_bgk": {"rho", "v", "wall_mask", "solid", "drho"},
    "ab_macro_flow_kernel": {"rho", "v", "wall_mask", "solid"},
}
# Not per-cell aux traffic: compile-time lattice tables, domain sizes, flags and
# static-branch-only fields (rhos/TF/TS only under chemistry/temperature).
_AUX_NON_TRAFFIC = {
    "e9", "w9", "LR", "nx", "ny", "nz", "bc", "eos", "chemistry", "guo_shift",
    "_sparse_iter", "_chem_active", "_pres_on", "_pres_source_momentum",
    "rhos", "TF", "TS",
}


class TeethError(RuntimeError):
    """The census could not verify a declared pattern against source."""


def passes_2d(kernels: dict | None = None) -> int:
    """Number of population passes the shipping 2D AB path makes per step.

    Count DISTINCT ``pass_group`` values, not kernels: BGK and MRT are mutually
    exclusive collision models (only one is compiled per run) but both implement
    the SAME collide+stream pass, so counting kernels counts that pass twice.
    Deriving from pass_group keeps the figure accurate if a third collision
    model is added, and gives the gate a stable source-grounded contract.
    """
    kernels = KERNELS if kernels is None else kernels
    return len({spec["pass_group"] for spec in kernels.values()})


def _is_ti_kernel(fn: ast.FunctionDef) -> bool:
    for d in fn.decorator_list:
        target = d.func if isinstance(d, ast.Call) else d
        if isinstance(target, ast.Attribute) and target.attr == "kernel":
            return True
    return False


def _base_name(node: ast.AST) -> str | None:
    """Resolve the base identifier of a subscript, unwrapping ti.static(...) calls
    and inner subscripts (``ti.static(f_out[k])[ip[0], ip[1]]`` -> ``f_out``)."""
    cur = node
    while True:
        if isinstance(cur, ast.Call):
            if len(cur.args) != 1:
                return None
            cur = cur.args[0]
        elif isinstance(cur, ast.Subscript):
            cur = cur.value
        else:
            break
    if isinstance(cur, ast.Name):
        return cur.id
    if isinstance(cur, ast.Attribute):
        return cur.attr
    return None


def _static_range_top(node: ast.AST) -> int | None:
    """Return N for ``for x in ti.static(range(N))`` else None."""
    if not isinstance(node, ast.For) or not isinstance(node.iter, ast.Call):
        return None
    it = node.iter
    if not (isinstance(it.func, ast.Attribute) and it.func.attr == "static"):
        return None
    if not it.args or not isinstance(it.args[0], ast.Call):
        return None
    rng = it.args[0]
    if not (isinstance(rng.func, ast.Name) and rng.func.id == "range"):
        return None
    if len(rng.args) != 1 or not isinstance(rng.args[0], ast.Constant):
        return None
    return rng.args[0].value


def _walk_loads_stores(body: list[ast.stmt]) -> tuple[list[str], list[str]]:
    """Collect population-field base names in load and store positions."""
    loads: list[str] = []
    stores: list[str] = []

    class V(ast.NodeVisitor):
        def visit_Subscript(self, node: ast.Subscript) -> None:
            base = _base_name(node.value)
            if base is not None:
                if isinstance(node.ctx, ast.Store):
                    stores.append(base)
                else:
                    loads.append(base)
            self.generic_visit(node)

    for stmt in body:
        V().visit(stmt)
    return loads, stores


def _is_ti_func(fn: ast.FunctionDef) -> bool:
    for d in fn.decorator_list:
        target = d.func if isinstance(d, ast.Call) else d
        if isinstance(target, ast.Attribute) and target.attr == "func":
            return True
    return False


def census_3d(source_path: Path = EVOLUTION_3D) -> dict:
    """Source-derived population traffic for the 3D AB flow path (D3Q19).

    The 3D AB path has TWO population passes (same as 2D since 2026-12-08):
    collide reads f_comp and hands the value to streaming, streaming writes
    F_comp, macro copies F_comp -> f_comp.
    Has TEETH: a missing kernel / decorator / range(19) loop / declared
    load-store pattern raises TeethError.
    """
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    fns = {n.name: n for n in ast.walk(tree)
           if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    rows = []
    for name, spec in KERNELS_3D.items():
        fn = fns.get(name)
        if fn is None:
            raise TeethError(f"3D: func {name!r} not found in {source_path}")
        if not _is_ti_func(fn):
            raise TeethError(f"3D: {name!r} is not a @ti.func any more")
        if spec["in_loop"]:
            loops = [n for n in ast.walk(fn) if _static_range_top(n) == spec["dims"]]
            if not loops:
                raise TeethError(f"3D: {name!r}: expected ti.static(range({spec['dims']}))")
            loads: list[str] = []
            stores: list[str] = []
            for loop in loops:
                l, s = _walk_loads_stores(loop.body)
                loads.extend(l)
                stores.extend(s)
        else:
            loads, stores = _walk_loads_stores(fn.body)
        n_load = sum(1 for b in loads if b == spec["load"]) if spec["load"] else 0
        n_store = sum(1 for b in stores if b == spec["store"]) if spec["store"] else 0
        if (spec["load"] and n_load < 1) or (spec["store"] and n_store < 1):
            raise TeethError(
                f"3D: {name!r}: expected load {spec['load']!r}/store {spec['store']!r} "
                f"but got loads={loads} stores={stores}"
            )
        rows.append({
            "func": name,
            "directions": spec["dims"],
            "load_field": spec["load"],
            "store_field": spec["store"],
            "observed_load_nodes": n_load,
            "observed_store_nodes": n_store,
            "pattern_checked_in_loop": spec["in_loop"],
        })
    # A "pass" is one read + one write of the population set: derive it from the
    # verified signatures instead of hardcoding it, so a refactor cannot desync
    # the byte figure from the AST.
    accesses = sum(1 for s in KERNELS_3D.values() if s["load"]) + sum(
        1 for s in KERNELS_3D.values() if s["store"])
    return {"source": str(source_path.relative_to(REPO)), "funcs": rows,
            "passes_per_step": accesses // 2, "population_accesses": accesses,
            "directions": 19}


def _aux_fields(fn: ast.AST) -> set[str]:
    """Collect ``self.LBM.<field>`` names referenced in a kernel body."""
    found: set[str] = set()
    for n in ast.walk(fn):
        if (isinstance(n, ast.Attribute) and isinstance(n.value, ast.Attribute)
                and isinstance(n.value.value, ast.Name) and n.value.value.id == "self"
                and n.value.attr == "LBM"):
            found.add(n.attr)
    return found


def census(flow_path: Path = FLOW) -> dict:
    tree = ast.parse(flow_path.read_text(encoding="utf-8"))
    kernels = {n.name: n for n in ast.walk(tree)
               if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}

    rows = []
    for name, spec in KERNELS.items():
        fn = kernels.get(name)
        if fn is None:
            raise TeethError(f"kernel {name!r} not found in {flow_path}")
        if not _is_ti_kernel(fn):
            raise TeethError(f"{name!r} is not a @ti.kernel any more")
        loops = [n for n in ast.walk(fn) if _static_range_top(n) is not None]
        tops = {_static_range_top(n) for n in loops}
        if spec["dims"] not in tops:
            raise TeethError(
                f"{name!r}: expected ti.static(range({spec['dims']})) but found {sorted(tops)}"
            )
        # Aggregate over ALL 9-wide direction loops (BGK has one fused loop,
        # MRT has a separate gather loop and scatter loop).
        loads: list[str] = []
        stores: list[str] = []
        for loop in loops:
            if _static_range_top(loop) == spec["dims"]:
                l, s = _walk_loads_stores(loop.body)
                loads.extend(l)
                stores.extend(s)
        n_load = sum(1 for b in loads if b == spec["load"])
        n_store = sum(1 for b in stores if b == spec["store"])
        if n_load < 1 or n_store < 1:
            raise TeethError(
                f"{name!r}: expected load {spec['load']!r}/store {spec['store']!r} "
                f"inside the direction loops, got loads={loads} stores={stores}"
            )
        # Anchor the aux byte estimate to source: every field it accounts for
        # must still be accessed in this kernel, else the 60 B is stale.
        expected_aux = AUX_FIELDS_EXPECTED.get(name)
        observed_aux = _aux_fields(fn) - _AUX_NON_TRAFFIC
        if expected_aux is not None:
            missing = expected_aux - observed_aux
            if missing:
                raise TeethError(
                    f"{name!r}: aux estimate assumes fields {sorted(missing)} "
                    f"but they are no longer accessed in the kernel body "
                    f"(observed aux fields: {sorted(observed_aux)}); "
                    f"AUX_BYTES_PER_CELL is stale"
                )
        rows.append({
            "kernel": name,
            "directions": spec["dims"],
            "loads_per_direction": spec["read"],
            "stores_per_direction": spec["write"],
            "load_field": spec["load"],
            "store_field": spec["store"],
            "observed_load_nodes": n_load,
            "observed_store_nodes": n_store,
            "observed_aux_fields": sorted(observed_aux),
        })

    return {"source": str(flow_path.relative_to(REPO)), "kernels": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--format", choices=("2d", "3d"), default="2d")
    ap.add_argument("--mlups", type=float, required=True,
                    help="measured MLUPS of the same format/grid/point (from a GPU A/B evidence JSON)")
    ap.add_argument("--roofline", required=True,
                    help="gpu_roofline.py JSON with measured.copy_gbs")
    ap.add_argument("--bytes-per-cell", type=float, default=None,
                    help="override derived population+aux bytes/cell (default: derived)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    try:
        report = census() if args.format == "2d" else census_3d()
    except TeethError as exc:
        print(f"NO TEETH / census invalid: {exc}", file=sys.stderr)
        raise SystemExit(2)

    roof = json.loads(Path(args.roofline).read_text(encoding="utf-8"))
    copy_gbs = float(roof["measured"]["copy_gbs"])

    # Population traffic is derived from the source-verified census: each pass
    # is one load + one store per direction (f32 = 4 B).  2D ships 2 passes over
    # D2Q9; 3D ships 2 passes over D3Q19 (collide+stream, macro F->f) since the
    # 2026-12-08 fusion.  Derive the count from the rows so a refactor cannot
    # desync the byte figure from the AST-verified structure.
    dirs = report["kernels"][0]["directions"] if args.format == "2d" else report["directions"]
    n_passes = passes_2d() if args.format == "2d" else report["passes_per_step"]
    pop_bytes = n_passes * dirs * 2 * 4  # passes × dirs × (read+write) × 4 B
    aux = AUX_BYTES_PER_CELL
    bpc = args.bytes_per_cell if args.bytes_per_cell is not None else pop_bytes + aux

    achieved_gbs = args.mlups * 1e6 * bpc / 1e9
    # Population-only figure is the defensible lower bound (no aux estimate).
    achieved_pop_gbs = args.mlups * 1e6 * pop_bytes / 1e9
    # Fused pull-based kernel lower bound: each population read once + written
    # once per step (neighbours read from registers within one launch).
    fused_pop_bytes = dirs * 4 * 2  # dirs read + dirs write
    fused_bpc = fused_pop_bytes + aux
    fused_gbs = args.mlups * 1e6 * fused_bpc / 1e9
    # Achieved GB/s if the fused kernel actually reached the same MLUPS (upper
    # bound on the bandwidth saving of fusion at fixed update rate).
    fused_fraction = fused_gbs / copy_gbs

    out = {
        "kind": "ab_traffic_census",
        "format": args.format,
        "note": ("population bytes/cell are source-derived (AST-verified); aux is an "
                 "upper-bound estimate. Fused bound assumes collision+stream+macro "
                 "in one pull-based kernel, each population read once and written once. "
                 "3D has two population passes (fused collide+stream, F->f macro), "
                 "like 2D."),
        "mlups": args.mlups,
        "population_passes_per_step": n_passes,
        "directions_per_cell": dirs,
        "population_bytes_per_cell": pop_bytes,
        "aux_bytes_per_cell_upper_bound": aux,
        "total_bytes_per_cell": bpc,
        "achieved_bandwidth_gbs": round(achieved_gbs, 1),
        "achieved_population_only_gbs": round(achieved_pop_gbs, 1),
        "measured_copy_bandwidth_gbs": copy_gbs,
        "fraction_of_measured_copy": round(achieved_gbs / copy_gbs, 3),
        "fraction_population_only": round(achieved_pop_gbs / copy_gbs, 3),
        "fused_lower_bound_bytes_per_cell": fused_bpc,
        "fused_achieved_bandwidth_gbs_at_same_mlups": round(fused_gbs, 1),
        "fused_fraction_of_measured_copy": round(fused_fraction, 3),
        "fused_traffic_reduction_vs_current": round(pop_bytes / fused_pop_bytes, 3),
        "roofline_source": args.roofline,
        "census": report,
    }
    outpath = Path(args.out)
    outpath.parent.mkdir(parents=True, exist_ok=True)
    outpath.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"population {pop_bytes} B/cell + aux<={aux} = {bpc} B/cell | "
          f"achieved {achieved_gbs:.1f} GB/s = {achieved_gbs/copy_gbs:.0%} of measured copy")
    print(f"fused bound {fused_bpc} B/cell -> {fused_pop_bytes and pop_bytes/fused_pop_bytes:.1f}x "
          f"less population traffic (ceiling, not a measurement)")
    print(f"evidence: {outpath}")


if __name__ == "__main__":
    main()
