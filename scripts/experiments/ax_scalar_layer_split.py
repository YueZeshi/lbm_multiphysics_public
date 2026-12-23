"""One-shot splitter: move the ax D2Q5 scalar layer out of AxialFlowSolver.

Motivation (user TODO in _evolution.py): "flow 这个类不应该有温度和化学场的信息".
This is a PURE CODE MOVE: every @ti.func / @ti.kernel body is copied
byte-for-byte into ``LBM_ax/_step_sources.py`` as ``AxialScalarSolver`` so the
compiled statement sequences - and therefore every f32 trajectory - are
unchanged. The move is only safe because the seam is provably call-free in
both directions; this script re-proves that before writing anything.

Usage:
    python scripts/experiments/ax_scalar_layer_split.py            # dry run
    python scripts/experiments/ax_scalar_layer_split.py --apply    # write
"""

import argparse
import ast
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src" / "LBM" / "LBM_ax" / "_flow.py"
DST = REPO / "src" / "LBM" / "LBM_ax" / "_step_sources.py"

# The 37 members that stay (flow: distributions, force, BC stamping, macro).
FLOW_METHODS = [
    "_geq", "_porosity", "_acceleration", "_ext_acc", "_acceleration_at_velocity",
    "_macro_local", "_source", "_mrt_source_moments", "_collide_mrt", "_wall_mrt",
    "init_flow_strict", "ab_step_fluid", "ab_inject_pyro_mass", "wall_pair_probe",
    "_aa_wall_m_out", "aa_prepare_wall", "aa_step_local_reverse", "_aa_twisted_read",
    "aa_prepare_wall_twisted", "aa_step_neighbor_scatter", "aa_macro_from_twisted",
    "aa_step_gather_canonical", "aa_macro_from_comp", "ab_macro_from_G",
    # the plain_feq / plain_force / plain_source / plain_macro_precompute /
    # init_flow_plain / ab_step_fluid_plain / ab_macro_from_G_plain family left
    # here when the plain-f Zhou2008 format was removed 
    "strict_raw_velocity", "open_z_missing_pop_bc", "_z_flow_bc_point",
    "apply_flow_BC", "swap_G",
]

# The 30 members that move (TF / TS / species transport).
SCALAR_METHODS = [
    "_nb_exchange_q1", "_ab_scalar_read", "_species_density_gradient",
    "_ab_scalar_collide", "_ab_scalar_stream", "_effective_solid_k",
    "_solid_diffusivity", "_fluid_diffusivity", "step_ab_scalar_sources",
    "_emissivity_local", "_substep_face_flux_TF", "_substep_face_flux_TS",
    "_substep_face_flux_sp", "_radial_substep_flux_pass", "_radial_substep_book_pass",
    "_stream_H_TF", "_stream_H_TS", "_stream_H_sp", "_reseed_scalar_face",
    "_reseed_scalar_face_outflow", "_open_z_scalar_missing",
    "sync_scalar_g_at_boundary", "_fluid_capacity_model", "step_ab_macro_scalar",
    "apply_scalar_BC", "reset_scalar_G", "swap_scalar_G",
    "init_scalar_g_from_S", "copy_scalar_g_to_G",
]

# Module-level constants defined in the header and the side that consumes them.
EXPECTED_CONSTS = {
    "_Z_FACE_OUTLET": "scalar",
    "_Z_FACE_INLET": "scalar",
    "_Z_FACE_DIRECTED": "scalar",
    "_D2Q5_LR": "scalar",
}

NEW_DOCSTRING = '''"""LBM_ax._step_sources — D2Q5 scalar transport (temperature + species).

Split out of ``AxialFlowSolver`` because the flow class must not carry the
thermal/species state. Pure code move: every kernel body is byte-identical to
its ``_flow.py`` original, so the compiled statement sequences (and all f32
trajectories) are unchanged.
"""
'''

# Two stale blocks live in the flow half and belong to neither layer: an
# over-indented comment orphaned under the class statement, and a banner
# describing the removed legacy AA flow path.  Matched by pattern, not by the
# banner's exact rule width (the ═ run is 67 characters in the file).
ORPHAN_RE = re.compile(r"class AxialFlowSolver:\n"
                       r"(?: {8}# [^\n]*\n){3}\n")
BANNER_RE = re.compile(r"^ {4}# \u2550+$\n"                             # opening rule
                       r" {4}# Flow initialisation / AB streaming[^\n]*\n"
                       r"(?: {4}#[^\n]*\n){2}"                          # continuation
                       r"^ {4}# \u2550+$\n\n", re.MULTILINE)            # closing rule


def method_span(node):
    return min([node.lineno] + [d.lineno for d in node.decorator_list]), node.end_lineno


def names_in(source):
    try:
        tree = ast.parse(source)
    except IndentationError:
        tree = ast.parse("class _Ctx:\n" + source)  # class-body fragment
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}


def analyse(lines):
    text = "".join(lines)
    tree = ast.parse(text)
    cls = next(n for n in tree.body
               if isinstance(n, ast.ClassDef) and n.name == "AxialFlowSolver")
    funcs = [n for n in cls.body
             if isinstance(n, ast.FunctionDef) and n.name != "__init__"]
    order = [f.name for f in funcs]
    if order != FLOW_METHODS + SCALAR_METHODS:
        raise SystemExit(
            "method roster drifted:\n"
            f"  unexpected/missing flow:   {set(order[:len(FLOW_METHODS)]) ^ set(FLOW_METHODS)}\n"
            f"  unexpected/missing scalar: {set(order[len(FLOW_METHODS):]) ^ set(SCALAR_METHODS)}\n"
            f"  roster now: {order}")
    cls_start = min([cls.lineno] + [d.lineno for d in cls.decorator_list]) - 1
    cut = method_span(funcs[len(FLOW_METHODS)])[0] - 1
    header, flow_body, scalar_body = lines[:cls_start], lines[cls_start:cut], lines[cut:]
    if "".join(flow_body).count("\n    def ") != len(FLOW_METHODS) + 1:  # + __init__
        raise SystemExit("flow half def count mismatch")
    if "".join(scalar_body).count("\n    def ") != len(SCALAR_METHODS):
        raise SystemExit("scalar half def count mismatch")
    for name in SCALAR_METHODS:
        if any(f"self.{name}(" in ln for ln in flow_body):
            raise SystemExit(f"seam not call-free: flow half calls self.{name}()")
    for name in FLOW_METHODS:
        if any(f"self.{name}(" in ln for ln in scalar_body):
            raise SystemExit(f"seam not call-free: scalar half calls self.{name}()")
    if any(".flow." in ln for ln in scalar_body):
        raise SystemExit("scalar half references a .flow. handle")
    return tree, header, flow_body, scalar_body, cls_start, cut


def classify(tree, flow_src, scalar_src):
    """Resolve which half needs each module-level symbol.

    A name is claimed by the half whose method bodies reference it; module-level
    constants are claimed the same way, and a name that appears only inside a
    constant's own value inherits that constant's owner (propagated to a
    fixpoint, since constants may build on each other).
    """
    used_flow, used_scalar = names_in(flow_src), names_in(scalar_src)
    stmts = [n for n in tree.body if isinstance(n, ast.ImportFrom) and n.col_offset == 0]
    consts_nodes = [n for n in tree.body
                    if isinstance(n, ast.Assign) and n.col_offset == 0
                    and isinstance(n.targets[0], ast.Name)
                    and n.targets[0].id.startswith("_")]
    imports = {}
    for node in stmts:
        for a in node.names:
            imports[a.asname or a.name.split(".")[0]] = (node, a)
    side = {sym: set() for sym in imports}
    side.update({n.targets[0].id: set() for n in consts_nodes})
    for sym in side:
        if sym in used_flow:
            side[sym].add("flow")
        if sym in used_scalar:
            side[sym].add("scalar")
    deps = {n.targets[0].id: {x.id for x in ast.walk(n.value) if isinstance(x, ast.Name)}
            for n in consts_nodes}
    for _ in range(4):  # fixpoint; the graph is 2 links deep at most
        changed = False
        for name, own in deps.items():
            for dep in own:
                if dep in side and side[dep] != side[dep] | side[name]:
                    before = side[dep]
                    side[dep] = side[dep] | side[name]
                    changed = changed or side[dep] != before
        if not changed:
            break
    table = {sym: _fmt(s) for sym, s in side.items() if sym in imports}
    consts = {name: _fmt(side[name]) for name in deps}
    return stmts, table, consts, consts_nodes


def _fmt(s):
    return "both" if len(s) > 1 else (next(iter(s)) if s else "dead")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="write the two files")
    args = ap.parse_args()

    if not SRC.exists():
        raise SystemExit(f"missing {SRC}")
    if DST.exists():
        raise SystemExit(f"refusing to run twice: {DST} already exists")

    lines = SRC.read_text(encoding="utf-8").splitlines(keepends=True)
    tree, header, flow_body, scalar_body, cls_start, cut = analyse(lines)
    stmts, table, consts, consts_nodes = classify(tree, "".join(flow_body),
                                             "".join(scalar_body))

    print(f"seam: _flow.py line {cut + 1} "
          f"({len(flow_body)} flow lines / {len(scalar_body)} scalar lines)")
    print("\nimport ownership:")
    for sym, side in sorted(table.items(), key=lambda kv: (kv[1], kv[0])):
        print(f"  {side:7s} {sym}")
    print("\nmodule-level constants:")
    for name, side in consts.items():
        print(f"  {side:7s} {name}")

    bad = {k: v for k, v in consts.items() if EXPECTED_CONSTS.get(k) != v}
    if bad:
        raise SystemExit(f"constant ownership drifted from EXPECTED_CONSTS: {bad}")
    dead = sorted(k for k, v in table.items() if v == "dead")
    if dead:
        raise SystemExit(f"imports used by neither half (dead?): {dead}")
    print("\nsymbols duplicated into both halves: "
          + (", ".join(sorted(k for k, v in table.items() if v == "both")) or "none"))

    if not args.apply:
        print("\ndry run only; pass --apply to write.")
        return

    def import_block(side):
        out = []
        for node in stmts:
            keep = [a for a in node.names
                    if table[a.asname or a.name.split(".")[0]] in (side, "both")]
            if not keep:
                continue
            mod = "." * node.level + (node.module or "")
            frags = [a.name + (f" as {a.asname}" if a.asname else "") for a in keep]
            if len(frags) == 1 and len(f"from {mod} import {frags[0]}") <= 88:
                out.append(f"from {mod} import {frags[0]}\n")
            else:
                out.append(f"from {mod} import (\n"
                           + "".join(f"    {f},\n" for f in frags) + ")\n")
        return out

    def const_block(side):
        names = [n for n, s in consts.items() if s in (side, "both")]
        if not names:
            return []
        if len(names) != len(consts):
            raise SystemExit("module constants split across halves: the leading comment "
                             "blocks would be lost - move them by hand.")
        start = min(n.lineno for n in consts_nodes)
        i = start - 2
        while i >= 0 and lines[i].lstrip().startswith("#"):
            i -= 1
        end = max(n.end_lineno for n in consts_nodes)
        return ["".join(lines[i + 1:end])]

    new = [NEW_DOCSTRING, "\n", "import taichi as ti\n", "\n"]
    new += import_block("scalar") + ["\n"] + const_block("scalar")
    class_doc = ('    """TF / TS / species: source stamping, per-link radial closure,\n'
                 '    streaming, macro recovery and boundary reseeding."""\n\n')
    new += ["\n\n", "@ti.data_oriented\n", "class AxialScalarSolver:\n", class_doc,
            "    def __init__(self, lb):\n        self.LBM = lb\n\n"]
    new += scalar_body
    scalar_text = "".join(new)

    flow_text = (header[0] + "\nimport taichi as ti\n\n"
                 + "".join(import_block("flow")) + "\n"
                 + "".join(const_block("flow")) + "\n"
                 + "".join(lines[cls_start:cut]))
    flow_text, n = ORPHAN_RE.subn("class AxialFlowSolver:\n", flow_text, count=1)
    if n != 1:
        raise SystemExit("orphan comment under the class statement: expected exactly 1, "
                         f"matched {n}")
    flow_text, n = BANNER_RE.subn("", flow_text, count=1)
    if n != 1:
        raise SystemExit("dead 'Flow initialisation / AB streaming' banner: expected "
                         f"exactly 1, matched {n}")

    # Every check runs on the in-memory texts: a half-written split would
    # otherwise leave DST in place and block the re-run.
    orig = "".join(lines)
    ocls = next(node for node in ast.parse(orig).body if isinstance(node, ast.ClassDef))
    obodies = {f.name: ast.get_source_segment(orig, f) for f in ocls.body
               if isinstance(f, ast.FunctionDef)}
    seen = {}
    for label, text in (("_flow.py", flow_text), (DST.name, scalar_text)):
        c2 = next(node for node in ast.parse(text).body
                  if isinstance(node, ast.ClassDef))
        names = [f.name for f in c2.body if isinstance(f, ast.FunctionDef)]
        if len(names) != len(set(names)):
            raise SystemExit(f"duplicate def in {label}: {names}")
        clash = (set(names) & set(seen)) - {"__init__"}  # both classes have one
        if clash:
            raise SystemExit(f"{sorted(clash)} land in both halves: "
                             f"{label} and {seen[sorted(clash)[0]]}")
        for f in c2.body:
            if isinstance(f, ast.FunctionDef):
                if ast.get_source_segment(text, f) != obodies[f.name]:
                    raise SystemExit(f"body changed: {label}::{f.name}")
                seen[f.name] = label
        print(f"{label}: class {c2.name}, {len(names) - 1} methods, "
              "all bodies byte-identical")
    lost = set(obodies) - set(seen)
    if lost:
        raise SystemExit(f"methods dropped by the split: {sorted(lost)}")

    DST.write_text(scalar_text, encoding="utf-8", newline="")
    SRC.write_text(flow_text, encoding="utf-8", newline="")
    for path, text in ((SRC, flow_text), (DST, scalar_text)):
        if path.read_text(encoding="utf-8") != text:
            raise SystemExit(f"did not round-trip: {path}")
    print(f"_flow.py: {len(lines)} -> {len(flow_text.splitlines(True))} lines")


if __name__ == "__main__":
    main()
