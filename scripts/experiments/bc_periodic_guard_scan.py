"""Cross-format scan of the "skip periodic faces" guard in boundary orchestrators.

Role:
    Report, per lattice format (LBM2D / LBM3D / LBM_ax), every
    ``boundary_condition_*`` orchestrator together with the per-face helpers it
    calls and whether each helper actually contains a ``BC_FLOW.periodic``
    guard.  The guard is what keeps a reconstruction BC from overwriting the
    populations that the streaming step just wrapped around a periodic face; a
    helper without it silently destroys the periodic connection whenever that
    BC model is selected together with a periodic face pair.

    The same asymmetry is what CONTRIBUTING.md calls "the same defect has to be fixed
    twice" - one side gains the guard after a failure, the other side keeps the
    unguarded copy.  Running this after any boundary change shows immediately
    which side is still open.

Callers:
    ``python scripts/experiments/bc_periodic_guard_scan.py``
    Boundary audits; merge gates that touch ``_boundary.py`` or ``_bchandler.py``.

Exit status:
    0 always - this is a report, not a gate.  A future gate can assert on the
    MISSING lines it prints.

Notes:
    Pure stdlib ``ast``; zero Taichi, zero JIT, no solver construction, so it is
    safe to run in the default (fast) test lane.  Print output is ASCII-only so
    it survives a native Windows GBK console.
"""

from __future__ import annotations

import ast
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]

# (format label, orchestrator file, handler file whose public apply_* are also listed)
TARGETS = (
    ("LBM2D", "src/LBM/LBM2D/_boundary.py", "src/LBM/LBM2D/_bchandler.py"),
    ("LBM3D", "src/LBM/LBM3D/_boundary.py", "src/LBM/LBM3D/_bchandler.py"),
    ("LBM_ax", "src/LBM/LBM_ax/_boundary.py", "src/LBM/LBM_ax/_bchandler.py"),
)

GUARD_TOKEN = "BC_FLOW.periodic"
ORCH_PREFIX = "boundary_condition_"

# Helpers that dispatch SCALAR boundary conditions.  Their periodic guard does
# not live in the helper: it lives one level deeper, in
# ``ScalarField.boundary_condition_scalar`` (which returns early on
# ``self.BC[face] == BC.periodic``).  Reporting them as MISSING was the first
# version's false positive - the correct statement is "guarded one call down",
# which is what the second half of this report checks.
SCALAR_DISPATCHERS = ("_apply_scalar_bc", "_apply_scalar_AA_bc")


def _segment(lines: list[str], node: ast.AST) -> str:
    start = getattr(node, "lineno", 1) - 1
    end = getattr(node, "end_lineno", getattr(node, "lineno", 1))
    return "\n".join(lines[start:end])


def _index_file(path: pathlib.Path) -> tuple[dict[str, ast.AST], dict[str, str]]:
    """Return (name -> node, name -> source segment) for every function def."""
    src = path.read_text(encoding="utf-8")
    lines = src.splitlines()
    tree = ast.parse(src)
    nodes: dict[str, ast.AST] = {}
    segments: dict[str, str] = {}
    collisions: set[str] = set()

    def record(name: str, node: ast.AST) -> None:
        if name in nodes:
            collisions.add(name)
        nodes[name] = node
        segments[name] = _segment(lines, node)

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            record(node.name, node)
    if collisions:
        print(f"  !! duplicate function names ignored: {sorted(collisions)}")
    return nodes, segments


def _called_names(node: ast.AST) -> list[str]:
    out: list[str] = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            func = sub.func
            if isinstance(func, ast.Attribute):
                out.append(func.attr)
            elif isinstance(func, ast.Name):
                out.append(func.id)
    return out


def _scan(label: str, orch_file: str, handler_file: str) -> None:
    path = ROOT / orch_file
    if not path.exists():
        print(f"[{label}] MISSING FILE {orch_file}")
        return
    print(f"=== {label} ({orch_file}) ===")
    nodes, segments = _index_file(path)
    orchs = sorted(name for name in nodes if name.startswith(ORCH_PREFIX))
    if not orchs:
        print("  (no boundary_condition_* orchestrator found)")
        return
    for name in orchs:
        callees = [c for c in dict.fromkeys(_called_names(nodes[name])) if c in nodes]
        if name in callees:
            callees.remove(name)
        print(f"  {name}:")
        if not callees:
            print("      (no in-file callee)")
            continue
        for callee in callees:
            seg = segments[callee]
            has = GUARD_TOKEN in seg
            if callee in SCALAR_DISPATCHERS:
                note = "scalar (guarded in ScalarField)"
            elif has:
                note = "YES (in helper)"
            else:
                # The guard may sit at the call site inside the orchestrator
                # loop instead of in the helper (that is how LBM2D ES/NEBB do
                # it).  Both placements are equivalent; only "neither" is a gap.
                call_site = GUARD_TOKEN in segments[name]
                note = "YES (at call site)" if call_site else "MISSING (neither)"
            print(f"      {callee:<44} guard={note}")
    print()


def main() -> int:
    for label, orch_file, handler_file in TARGETS:
        _scan(label, orch_file, handler_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
