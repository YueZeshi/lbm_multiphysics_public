"""Gate: the periodic-face guard on boundary orchestrators.

Role:
    Pin the cross-format invariant that keeps a reconstruction BC from
    overwriting the populations the streaming step just wrapped around a
    periodic face.  Without the guard a BC model silently destroys the periodic
    coupling: the corner equilibrium pass feq-resets a seam column every step,
    discarding its shear, which is how the stationary NX-wavelength wave and the
    NX-dependent Poiseuille amplitude deficit were produced (LBM2D).

    The guard lives at one of two equivalent places -- inside the per-face
    helper, or at the call site in the orchestrator loop -- so the gate accepts
    either and fails only on "neither".

Callers:
    ``pytest tests/misc/test_bc_periodic_guard_scan.py``
    Default lane (no JIT, no solver, pure ``ast``).

Scope (deliberately narrow):
    Only ``BC_MODEL.NEE`` is asserted.  NEE is the constructor default in both
    formats (``LBM2D/_core.py`` and ``LBM3D/_core.py``) and the only model
    reachable from a config file, so its guard is load-bearing for every
    production run.  The ES/BOUZIDI/REGULARIZED/NEBB-AB gaps are real and are
    recorded in the audit report, but they are not pinned here: pinning a known
    gap would make the gate red today and would need a physical-leg A/B to
    justify flipping.  ``scripts/experiments/bc_periodic_guard_scan.py`` prints
    the full matrix.
"""

from __future__ import annotations

import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCANNER = ROOT / "scripts" / "experiments" / "bc_periodic_guard_scan.py"

# (label, file, orchestrator, helpers that must carry the guard)
NEE_EXPECTATIONS = (
    ("LBM2D", "src/LBM/LBM2D/_boundary.py", "boundary_condition_nee", ("_nee_face",)),
    (
        "LBM2D",
        "src/LBM/LBM2D/_boundary.py",
        "boundary_condition_nee_aa",
        ("_nee_aa_face_gate",),
    ),
    (
        "LBM3D",
        "src/LBM/LBM3D/_boundary.py",
        "boundary_condition_nee",
        ("_nee_3d_face_x", "_nee_3d_face_y", "_nee_3d_face_z"),
    ),
    (
        "LBM3D",
        "src/LBM/LBM3D/_boundary.py",
        "boundary_condition_nee_aa",
        ("_nee_aa_3d_face_x", "_nee_aa_3d_face_y", "_nee_aa_3d_face_z"),
    ),
)

GUARD_TOKEN = "BC_FLOW.periodic"


def _segments(path: pathlib.Path) -> dict[str, str]:
    """Map every function name to its source text (stdlib ast, no import)."""
    import ast

    src = path.read_text(encoding="utf-8")
    lines = src.splitlines()
    out: dict[str, str] = {}
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            start = node.lineno - 1
            end = getattr(node, "end_lineno", node.lineno)
            out[node.name] = "\n".join(lines[start:end])
    return out


class TestNeePeriodicGuard:
    """NEE is the default model -- its periodic guard must exist in both formats."""

    @pytest.mark.parametrize(
        "label,relpath,orchestrator,helpers",
        NEE_EXPECTATIONS,
        ids=[f"{e[0]}:{e[2]}" for e in NEE_EXPECTATIONS],
    )
    def test_nee_helpers_guard_periodic_faces(self, label, relpath, orchestrator, helpers):
        path = ROOT / relpath
        assert path.exists(), f"{label} boundary file missing: {relpath}"
        segs = _segments(path)
        assert orchestrator in segs, f"{label}: {orchestrator} not found"
        orch_src = segs[orchestrator]
        for helper in helpers:
            assert helper in segs, f"{label}: helper {helper} not found"
            guarded = GUARD_TOKEN in segs[helper] or GUARD_TOKEN in orch_src
            assert guarded, (
                f"{label}: {helper} has no periodic guard in itself nor at the "
                f"call site in {orchestrator}. A periodic face would be "
                f"reconstructed instead of wrapped."
            )


class TestScannerHasTeeth:
    """The report instrument must actually read the files it claims to read."""

    def test_scanner_reports_orchestrators_for_both_formats(self):
        assert SCANNER.exists(), f"scanner missing: {SCANNER}"
        proc = subprocess.run(
            [sys.executable, str(SCANNER)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        assert proc.returncode == 0, proc.stderr
        combined = proc.stdout
        # Teeth: the two production formats must each enumerate orchestrators.
        assert "=== LBM2D ===" in combined or "=== LBM2D (" in combined
        assert "=== LBM3D ===" in combined or "=== LBM3D (" in combined
        assert "boundary_condition_nee:" in combined
        # If every orchestrator vanished (bad glob / moved file) the report
        # would be an empty green sheet -- refuse to accept that.
        assert combined.count("guard=") >= len(NEE_EXPECTATIONS), (
            f"scanner reported only {combined.count('guard=')} rows; "
            f"expected at least {len(NEE_EXPECTATIONS)}"
        )
