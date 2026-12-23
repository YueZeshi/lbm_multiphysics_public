"""CPU bitwise A/B for the ax ``ab_step_fluid`` two-loop -> one-loop merge.

The shipped ``ab_step_fluid`` (src/LBM/LBM_ax/_flow.py) has TWO top-level
struct-fors: the full-grid collide/stream over ``self.LBM.rho`` and the
halfway outer-wall closure (Eq.48-50) ``for j in range(self.LBM.nz)``.  Taichi
lowers each top-level struct-for into its own GPU launch.  This script tests
the feasibility of folding the wall closure into the main loop behind
``if i == iw`` so both run in ONE launch.

Write-slot audit (why no write-after-read race): at row ``i_w=nr-1`` the main
loop's inward directions (k=3,7,6) write ``G_buffer[i_w-1][k]`` and bounce-back
writes ``G_buffer[i_w][opp]``; the wall closure writes ``G_buffer[i_w][3/7/6]``.
Both read only the OLD ``G_comp`` (this kernel writes G_buffer, never G_comp),
so reordering is race-free.

Method (R34/R69, source-only -- never edits the shipped tree):
  * before tree = ``git archive HEAD src`` (verbatim two loops);
  * after tree  = same archive with ONLY the wall block re-indented under the
    main loop's ``if i == iw`` (no arithmetic touched; AST-equivalent body);
  * two fresh processes run the SAME small pure-flow ax AB channel; both use
    ``LBM_AX_SWAP_FOLD=0`` to isolate the loop-merge from the swap-fold flag;
  * every dynamic field must be BITWISE identical and both arms must be live.

Verdict contract:
  * BITWISE_IDENTICAL -- all six fields cell-for-cell equal, live gradient;
  * NO -- any field drifts, or a degenerate (dead) field makes the claim vacuous.

The launch-count reduction (3 -> 1 for ab_step_fluid) is a separate GPU
observation recorded in tests/docs/experiments/ax_loopmerge_launch_count_*;
this CPU script does NOT claim a speedup (R59/R34: profiler timing is
instrumented and host CPU may be contended).  Evidence -> tests/docs/ (R68).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PROBE = REPO / "scripts" / "experiments" / "ax_swap_fold_probe.py"
OUT = REPO / "tests" / "docs" / "experiments" / "ax_loopmerge_bitwise_2026-12-07.json"
STEPS = 40
FIELDS = ("G_comp", "G_buffer", "rho", "v", "v_raw", "drho")


def extract_src(ref: str, dest: Path) -> None:
    """``git archive <ref> src`` into dest (no worktree, no checkout)."""
    dest.mkdir(parents=True, exist_ok=True)
    data = subprocess.check_output(["git", "-C", str(REPO), "archive", ref, "src"])
    with tarfile.open(fileobj=__import__("io").BytesIO(data)) as tf:
        # filter="data" is the safe extract filter (Python 3.12+ backport);
        # avoids the 3.14 default-filter deprecation warning.
        try:
            tf.extractall(dest, filter="data")
        except TypeError:  # older Python without the filter kwarg
            tf.extractall(dest)


def transform_after(src_root: Path) -> None:
    """Re-indent ab_step_fluid's wall block under `if i == iw` (verbatim body)."""
    p = src_root / "src" / "LBM" / "LBM_ax" / "_flow.py"
    lines = p.read_text(encoding="utf-8").split("\n")
    start = next(i for i, l in enumerate(lines) if l.strip() == "def ab_step_fluid(self):")
    main_for = next(i for i in range(start, len(lines)) if lines[i] == "        for i, j in self.LBM.rho:")
    wall_for = next(i for i in range(main_for, len(lines)) if lines[i] == "        for j in range(self.LBM.nz):")
    end = next(i for i in range(wall_for, len(lines)) if lines[i].strip() == "@ti.kernel")
    iw_line = next(i for i in range(wall_for - 10, wall_for) if lines[i] == "        iw = self.LBM.nr - 1")
    head = lines[start:main_for + 1]
    main_body = lines[main_for + 1:iw_line]
    wall_block = lines[iw_line:end]
    merged = []
    for l in wall_block:
        if l == "        for j in range(self.LBM.nz):":
            merged.append("            if i == iw:")
        elif l == "":
            merged.append(l)
        elif l.startswith("        "):
            merged.append("    " + l)
        else:
            merged.append(l)
    new = head + main_body + merged
    p.write_text("\n".join(lines[:start] + new + lines[end:]), encoding="utf-8")


def run_arm(src_root: Path, npz: Path) -> dict:
    env = os.environ.copy()
    env["LBM_AX_SWAP_FOLD"] = "0"          # isolate loop-merge from swap-fold
    env["PYTHONPATH"] = str(src_root / "src")
    env["TI_CPU_MULTI_THREAD"] = "0"
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[key] = "1"
    proc = subprocess.run(
        [sys.executable, str(PROBE), str(npz), str(STEPS)],
        env=env, capture_output=True, text=True, encoding="utf-8", cwd=str(REPO),
    )
    if proc.returncode != 0:
        raise RuntimeError(f"arm failed (src={src_root}): {proc.stdout}\n{proc.stderr}")
    return {"stdout": proc.stdout.strip()}


def compare(before: dict, after: dict) -> dict:
    import numpy as np
    per_field = {}
    for name in FIELDS:
        a, b = before[name], after[name]
        per_field[name] = {
            "bitwise_equal": bool(a.tobytes() == b.tobytes()),
            "max_abs_diff": float(np.abs(a - b).max()),
            "finite": bool(np.isfinite(a).all() and np.isfinite(b).all()),
        }
    all_eq = all(v["bitwise_equal"] for v in per_field.values())
    live = bool(np.abs(before["G_buffer"]).max() > 1e-6)
    verdict = "BITWISE_IDENTICAL" if (all_eq and live) else "NO"
    return {"verdict": verdict, "all_fields_bitwise_equal": bool(all_eq),
            "live_gradient": bool(live), "per_field": per_field}


def main() -> int:
    if not PROBE.exists():
        raise SystemExit(f"missing probe: {PROBE}")
    ref = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                  text=True, encoding="utf-8").strip()
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        before_root, after_root = td / "before", td / "after"
        extract_src(ref, before_root)
        extract_src(ref, after_root)
        transform_after(after_root)
        ab_npz, aa_npz = td / "before.npz", td / "after.npz"
        arms = {"before_two_loops": run_arm(before_root, ab_npz),
                "after_merged_loop": run_arm(after_root, aa_npz)}
        import numpy as np
        result = compare(dict(np.load(ab_npz)), dict(np.load(aa_npz)))
    report = {
        "kind": "ax_loopmerge_cpu_bitwise_ab",
        "date": "2026-12-07",
        "tree": ref,
        "streaming": "AB", "collision": "BGK", "grid": [16, 16],
        "steps": STEPS, "fp": "f64", "swap_fold_flag": "0 (isolated)",
        "arms": arms, **result,
        "note": "Both arms read old G_comp only; wall closure writes G_buffer[iw][3/7/6] "
                "disjoint from main-loop inward/bounce writes => reorder race-free. "
                "CPU-only: NO speedup claim. GPU launch-count reduction is a separate "
                "instrumented observation (R59/R34).",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"verdict={result['verdict']} -> {OUT}")
    return 0 if result["verdict"] != "NO" else 1


if __name__ == "__main__":
    raise SystemExit(main())
