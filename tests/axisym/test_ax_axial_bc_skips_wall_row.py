"""Gate: the axial inlet/outlet stamp must not touch the radial WALL row.

Role:
    Pins the fix in ``src/LBM/LBM_ax/_flow.py::apply_flow_BC``.  The
    axial (z-face) BC used to loop ``range(self.LBM.nr)``, i.e. it stamped the
    inlet/outlet macros onto ``i = nr-1`` -- the WALL ROW, whose outer face is
    r = R and which the radial wall closure owns.  Stamping u_z = bc_v on a
    no-slip row injects mass that has nowhere to go; measured symptom was the
    density argmax pinned at the inlet x wall corner [r, z] = [0.0535, 0] while
    the 1 mm bed leg diverged (benchmarks/park3_ax/dh_uniform_probe,
     section 8).
    2D already excludes its wall rows (``LBM2D/_flow.py`` uses
    ``range(1, lbm.nx - 1)``); ax row 0 is a REAL cell (the axis is its left
    face), so only the upper bound moves.
Callers:
    pytest (fast lane, no Taichi).
"""

import ast
from pathlib import Path

FLOW = Path(__file__).resolve().parents[2] / "src" / "LBM" / "LBM_ax" / "_flow.py"


def _apply_flow_bc_ast():
    """Parse the module and return the ``apply_flow_BC`` function node."""
    source = FLOW.read_text(encoding="utf-8")
    assert source, f"{FLOW} read back empty -- the gate would be vacuous"
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "apply_flow_BC":
            return node
    raise AssertionError(
        "apply_flow_BC not found in LBM_ax/_flow.py -- the gate has NO TEETH "
        "(renamed or deleted?); re-point it before trusting a green run")


def _outer_loop_bound(fn):
    """Return the unparsed upper bound of the ``for i in range(...)`` loop."""
    hits = []
    for node in ast.walk(fn):
        if not isinstance(node, ast.For):
            continue
        target = node.target
        it = node.iter
        if not isinstance(target, ast.Name) or target.id != "i":
            continue
        if not (isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "range"):
            continue
        hits.append(node)
    assert len(hits) == 1, (
        f"expected exactly one `for i in range(...)` in apply_flow_BC, found {len(hits)} "
        "-- the loop shape this gate pins changed")
    call = hits[0].iter
    assert len(call.args) == 1, "range() gained a start bound: re-derive the wall-row rule"
    return ast.unparse(call.args[0])


def test_axial_bc_loop_stops_before_the_wall_row():
    bound = _outer_loop_bound(_apply_flow_bc_ast())
    assert bound == "self.LBM.nr - 1", (
        f"apply_flow_BC loops over `{bound}`; it must stop at `self.LBM.nr - 1`. "
        "Stamping the wall row (i = nr-1) with the axial BC forces u_z = bc_v on a "
        "no-slip row and injects mass at the inlet x wall corner "
        "(see docs/design/compressible_lbm_feasibility_2026-10-20.md section 8)")


def test_the_gate_reads_the_real_kernel_body():
    """Activity leg: the parsed body must contain the solid>0 guard we still rely on."""
    fn = _apply_flow_bc_ast()
    body = ast.unparse(fn)
    assert "solid[" in body, (
        "apply_flow_BC no longer shows the `solid[i, j] <= 0` guard -- either it was moved into "
        "the helper or this gate is reading the wrong body")
    assert "_z_flow_bc_point" in body, "apply_flow_BC no longer calls _z_flow_bc_point"


def test_2d_keeps_its_wall_rows_out_of_the_same_stamp():
    """Cross-format anchor: 2D excludes BOTH wall rows, so ax excluding one is the conservative case."""
    src = (Path(__file__).resolve().parents[2] / "src" / "LBM" / "LBM2D" / "_flow.py").read_text(
        encoding="utf-8")
    assert "for i in range(1, lbm.nx - 1):" in src, (
        "LBM2D/_flow.py no longer loops `range(1, lbm.nx - 1)` over its BC points -- re-check "
        "whether 2D now stamps a wall row, which would make the ax convention look arbitrary")
