"""Role: prove a merge A/B's two git refs actually differ on the code path the
probe measures, so a speedup cannot come from an unexercised fold.

Callers: maintainers reading a ``merge_gpu_ab`` evidence JSON; the gate
``tests/misc/test_ab_path_difference_validator.py``.

The first merge A/B in this session measured ``--bc periodic`` while claiming
to test the NEE boundary sync fold. The probe never entered the NEE branch, so
the two arms were identical on the measured path and the reading was noise.
That was caught by hand. This tool makes the check mechanical: extract the
on-path functions from both trees via ``git show`` (no worktree, no import of
Taichi), compare their source, and refuse to call the arms distinguishable
unless at least one on-path function differs.
"""

from __future__ import annotations

import argparse
import ast
import json
import pathlib
import subprocess

REPO = pathlib.Path(__file__).resolve().parents[2]

FLOW = "src/LBM/LBM2D/_flow.py"
BND = "src/LBM/LBM2D/_boundary.py"
EVOL3D = "src/LBM/LBM3D/_evolution.py"

# Functions that the probe actually executes, grouped by the dial that gates
# them. A fold in a function NOT on this list cannot affect the measurement.
STREAMING_FUNCS = (
    (FLOW, "ab_step_fluid_bgk"),
    (FLOW, "ab_step_fluid_mrt"),
    (FLOW, "ab_macro_flow"),
    (FLOW, "ab_macro_flow_kernel"),
    (FLOW, "ab_buffers"),
    (FLOW, "ab_current_buffer"),
    (FLOW, "ab_previous_buffer"),
)
SLBM_FUNCS = (
    (FLOW, "_slbm_apply_scalar_bc"),
    (FLOW, "step_ab_scalar_sources"),
    (FLOW, "step_ab_macro_scalar"),
)
NEE_FUNCS = (
    (FLOW, "apply_boundary_model"),
    (FLOW, "sync_macro_from_f"),
    (FLOW, "_sync_macro_faces"),
    (BND, "boundary_condition_nee"),
    (BND, "_apply_boundary_NEE"),
    (BND, "_nee_aa"),
    (BND, "_nee_et"),
)


# 3D probe functions (LBM3D/_evolution.py) that the step actually executes for
# each streaming model. The clock/parity mirrors live in `step` itself and in
# the `_advance_time`/`time_lattice` helpers, which every streaming model calls.
STEP3D_FUNCS = (
    (EVOL3D, "step"),
    (EVOL3D, "_advance_time"),
    (EVOL3D, "time_lattice"),
    (EVOL3D, "sync_time_to_device"),
)
AB3D_FUNCS = (
    (EVOL3D, "ab_step_fluid"),
    (EVOL3D, "step_ab_bc_tail"),
)
AA3D_FUNCS = (
    (EVOL3D, "_step_aa"),
    (EVOL3D, "_advance_even_step"),
)
SLBM3D_FUNCS = (
    (EVOL3D, "_slbm_source_step_kernel"),
)
NEE3D_FUNCS = (
    (EVOL3D, "sync_macro_from_f"),
    (EVOL3D, "_sync_macro_cell_3d"),
)
ALL_FILES = (FLOW, BND, EVOL3D)


def on_path_functions(streaming: str, bc: str, fmt: str = "2d"
                      ) -> tuple[tuple[str, str], ...]:
    """Functions the probe runs for this (format, streaming, bc) combination."""
    if fmt == "3d":
        funcs = list(STEP3D_FUNCS)
        if streaming == "ab":
            funcs += list(AB3D_FUNCS)
        elif streaming == "aa":
            funcs += list(AA3D_FUNCS)
        elif streaming == "slbm":
            funcs += list(SLBM3D_FUNCS)
        if bc in ("nee-box", "nee-wall"):
            funcs += list(NEE3D_FUNCS)
        return tuple(dict.fromkeys(funcs))
    # 2D (original behaviour).
    funcs = list(STREAMING_FUNCS if streaming == "ab" else ())
    if streaming == "slbm":
        funcs += list(SLBM_FUNCS)
    # A periodic probe never enters apply_boundary_model's NEE branch; only
    # include the boundary functions when the fixture actually has walls.
    if bc in ("nee-box", "nee-wall"):
        funcs += list(NEE_FUNCS)
    return tuple(dict.fromkeys(funcs))


def extract_functions(ref: str) -> dict[str, str]:
    """Map ``file::func`` -> source text for every function in the two files.

    Uses ``git show`` so no worktree is created and no Taichi import happens.
    Decorator lines are included so a ``@ti.kernel`` -> ``@ti.func`` change is
    visible as a difference.
    """
    out: dict[str, str] = {}
    for path in ALL_FILES:
        src = subprocess.run(
            ["git", "show", f"{ref}:{path}"],
            cwd=str(REPO), capture_output=True, text=True,
            encoding="utf-8", errors="replace", check=False,
        )
        if src.returncode != 0:
            continue
        tree = ast.parse(src.stdout)
        lines = src.stdout.splitlines(keepends=True)
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            start = min([node.lineno] + [d.lineno for d in node.decorator_list]) - 1
            end = node.end_lineno or node.lineno
            out[f"{path}::{node.name}"] = "".join(lines[start:end])
    return out


def compare(before: dict[str, str], after: dict[str, str]) -> dict[str, bool]:
    """True for a function that changed, was added, or was removed."""
    keys = set(before) | set(after)
    return {k: before.get(k) != after.get(k) for k in keys}


def classify(changed: dict[str, bool], streaming: str, bc: str,
             fmt: str = "2d") -> str:
    """Pure verdict: distinguishable arms vs a vacuous A/B.

    ``NO_TEETH`` is reserved for an empty on-path set: the tool must not
    silently pass when the dial combination names no functions at all.
    """
    on_path = on_path_functions(streaming, bc, fmt)
    if not on_path:
        return "NO_TEETH"
    keys = [f"{path}::{name}" for path, name in on_path]
    return ("ARMS_DISTINGUABLE"
            if any(changed.get(k, False) for k in keys)
            else "VACUOUS_AB")


def validate_evidence(path: pathlib.Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    before_ref = data["before_ref"]
    after_ref = data.get("after_ref") or subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=str(REPO),
        capture_output=True, text=True, encoding="utf-8", check=True,
    ).stdout.strip()
    before = extract_functions(before_ref)
    after = extract_functions(after_ref)
    changed = compare(before, after)
    streaming = data.get("streaming", "ab")
    bc = data.get("bc", "periodic")
    fmt = data.get("format", "2d")
    verdict = classify(changed, streaming, bc, fmt)
    diffs = sorted(k for k, v in changed.items() if v)
    return {
        "kind": "ab_path_difference",
        "evidence": str(path),
        "before_ref": before_ref, "after_ref": after_ref,
        "format": fmt,
        "streaming": streaming, "bc": bc,
        "on_path": [f"{p}::{n}" for p, n in on_path_functions(
            streaming, bc, fmt)],
        "changed_functions": diffs,
        "verdict": verdict,
        "note": ("A merge A/B is only interpretable when the two trees differ "
                 "on a function the probe actually executes. A periodic fixture "
                 "cannot measure a NEE boundary fold; VACUOUS_AB means any "
                 "speedup is noise. NO_TEETH means the dial combination named "
                 "no on-path functions."),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--evidence", required=True, help="merge_gpu_ab evidence JSON")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    report = validate_evidence(pathlib.Path(args.evidence))
    pathlib.Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in
                      ("before_ref", "after_ref", "streaming", "bc",
                       "changed_functions", "verdict")}, indent=2))
    return 0 if report["verdict"] == "ARMS_DISTINGUABLE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
