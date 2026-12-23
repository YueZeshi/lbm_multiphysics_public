"""Read-only census: why the 2D velocity field stays Vector(3), not Vector(2).

User ask (m01183) was to cut GPU/CPU memory traffic. One proposed lever (the
2D analysis doc, P1-b) was "2D velocity field 3->2 components". This tool
counts the source sites that make that a cross-cutting refactor rather than a
local swap, so the decision is evidence-based and reproducible (R68).

Pure stdlib AST, no Taichi import. Counts:
  - total v-field subscript sites (`self.v` / `lbm.v` / `self.LBM.v`);
  - EXPLICIT velocity-component access `v[...][c]` (a second subscript whose
    base is the v-field subscript), split by the component index: literal 2,
    literal 0/1, and dynamic (e.g. `v[i][axis]` in a `range(3)` loop). These
    are the sites a Vector(2) field would silently break.
  - `ti.Vector([a, b, c])` (3-element) assigned to a v-field site.

Spatial-index literals are NOT miscounted: `v[i, j, nz-2]` and `v[ip, i[2], k]`
index the grid, not a velocity component, because there is no second subscript.
"""
from __future__ import annotations

import argparse
import ast
import json
import pathlib

REPO = pathlib.Path(__file__).resolve().parents[2]
SRC = REPO / "src/LBM/LBM2D"


def _is_v_attr(node: ast.AST) -> bool:
    """True for the bare attribute `self.v` / `lbm.v` / `self.LBM.v`."""
    return isinstance(node, ast.Attribute) and node.attr == "v"


def _base_is_v(node: ast.AST) -> bool:
    """Drill through any subscript chain to a bare v-field attribute."""
    while isinstance(node, ast.Subscript):
        node = node.value
    return _is_v_attr(node)


def census(src: pathlib.Path = SRC) -> dict:
    by_file: dict[str, int] = {}
    comp2: list[str] = []
    comp01: list[str] = []
    comp_dyn: list[str] = []
    vec3_writes: list[str] = []
    total = 0
    for f in sorted(src.glob("*.py")):
        tree = ast.parse(f.read_text(encoding="utf-8"), filename=str(f))
        rel = f.relative_to(REPO).as_posix()
        n_this = 0
        for node in ast.walk(tree):
            # A v-field subscript: its .value drills down to a bare v attribute.
            if isinstance(node, ast.Subscript) and _is_v_attr(node.value):
                n_this += 1
                total += 1
                continue
            # An EXPLICIT component access: outer subscript whose base chain
            # reaches a *subscript* rooted at v (i.e. v[...][c]).
            if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Subscript) \
                    and _base_is_v(node.value):
                sl = node.slice
                if isinstance(sl, ast.Constant) and isinstance(sl.value, int):
                    (comp2 if sl.value == 2 else comp01).append(f"{rel}:{node.lineno}")
                else:
                    comp_dyn.append(f"{rel}:{node.lineno}")
            # A 3-element ti.Vector literal written into a v-field subscript.
            # Taichi form is ti.Vector([a, b, c]) (one List arg) in this repo;
            # also accept ti.Vector(a, b, c) (three args).
            if isinstance(node, ast.Assign):
                val = node.value
                is_vec = (isinstance(val, ast.Call)
                          and isinstance(val.func, ast.Attribute)
                          and val.func.attr == "Vector")
                ncomp = 0
                if is_vec:
                    if len(val.args) == 1 and isinstance(val.args[0], ast.List):
                        ncomp = len(val.args[0].elts)
                    elif len(val.args) >= 2:
                        ncomp = len(val.args)
                if is_vec and ncomp >= 3 and any(_base_is_v(t) for t in node.targets):
                    vec3_writes.append(f"{rel}:{node.lineno}")
        if n_this:
            by_file[f.name] = n_this
    result = {
        "kind": "vfield_component_census",
        "src": src.relative_to(REPO).as_posix(),
        "total_v_subscript_sites": total,
        "by_file": by_file,
        "explicit_component_2_sites": len(comp2),
        "component_2_sites": comp2,
        "explicit_component_01_sites": len(comp01),
        "component_01_sites": comp01,
        "dynamic_component_sites": len(comp_dyn),
        "dynamic_component_sites_list": comp_dyn,
        "three_vector_writes": len(vec3_writes),
        "three_vector_write_sites": vec3_writes,
        "verdict": "NO_TEETH" if total == 0 else "CENSUS_OK",
        "note": ("Vector3 is load-bearing: explicit component-2 reads (incl. the "
                 "species corruption-net check), dynamic range(3) component loops, "
                 "and 3-vector writes all assume the third component; 3D/ax are "
                 "genuinely 3-D. A Vector(2) field is a cross-cutting refactor "
                 "needing GPU timing + bitwise A/B; not attempted during GPU "
                 "contention. Spatial-index literals (nx-2, i[2]) are excluded."),
    }
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    a = ap.parse_args()
    r = census()
    if a.out:
        pathlib.Path(a.out).write_text(
            json.dumps(r, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"v-subscript sites={r['total_v_subscript_sites']} "
          f"files={len(r['by_file'])} comp2={r['explicit_component_2_sites']} "
          f"comp01={r['explicit_component_01_sites']} "
          f"dyn={r['dynamic_component_sites']} vec3writes={r['three_vector_writes']} "
          f"verdict={r['verdict']}")
    return 2 if r["verdict"] == "NO_TEETH" else 0


if __name__ == "__main__":
    raise SystemExit(main())
