"""Three-arm check that the ax ab_step_fluid two-loop->one-loop fold preserves
the wall closure even when the outer-wall row holds a solid cell (R70 active leg).

The earlier pure-flow bitwise A/B (ax_loopmerge_bitwise_ab.py) had solid=0
everywhere, so the main loop's `if solid[i,j]>=1: continue` never fired and the
folded wall closure always ran.  This script adds the missing active case:

  before  : shipped two loops; wall closure runs for every j (incl. solid cell)
  merge   : folded; main-loop `continue` skips the folded closure at the solid cell
  nowall  : folded but closure disabled (`if False`) -- proves the closure is live

Verdict contract:
  SOLID_WALL_SAFE  -- before==merge on all fields (fold preserves end-of-step
                      state) AND before!=nowall on at least one field (closure
                      demonstrably live => the equivalence is not vacuous)
  NO               -- otherwise (fold drifts, or the closure is dead/absent)

Read-only on the shipping tree (git archive HEAD src into a temp dir). CPU-only;
NO speedup claim (R59/R34). Evidence -> tests/docs/ (R68).
"""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
PROBE = REPO / "scripts/experiments/ax_loopmerge_solid_probe.py"
OUT = REPO / "tests/docs/experiments/ax_loopmerge_solid_wall_2026-12-07.json"
STEPS = 40
FIELDS = ("G_comp", "G_buffer", "rho", "v", "v_raw", "drho")

# Reuse the shipped transform + archive helpers (single source of truth).
_LM = REPO / "scripts/experiments/ax_loopmerge_bitwise_ab.py"
_spec = importlib.util.spec_from_file_location("ax_lm_bitwise", _LM)
lm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lm)


def run_arm(src_root: Path, npz: Path) -> None:
    env = os.environ.copy()
    env["LBM_AX_SWAP_FOLD"] = "0"          # isolate from swap-fold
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


def disable_wall(src_root: Path) -> None:
    p = src_root / "src/LBM/LBM_ax/_flow.py"
    t = p.read_text(encoding="utf-8")
    marker = "            if i == iw:\n"
    assert t.count(marker) == 1, "folded wall marker not unique -- refactor?"
    p.write_text(t.replace(marker, "            if False:\n", 1), encoding="utf-8")


def main() -> int:
    if not PROBE.exists():
        raise SystemExit(f"missing probe: {PROBE}")
    ref = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                  text=True, encoding="utf-8").strip()
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        roots = {k: td / k for k in ("before", "merge", "nowall")}
        for r in roots.values():
            lm.extract_src(ref, r)
        lm.transform_after(roots["merge"])
        lm.transform_after(roots["nowall"])
        disable_wall(roots["nowall"])
        arrays = {}
        for k, r in roots.items():
            npz = td / f"{k}.npz"
            run_arm(r, npz)
            arrays[k] = dict(np.load(npz))

    def eq(a, b):
        return {n: bool(arrays[a][n].tobytes() == arrays[b][n].tobytes()) for n in FIELDS}

    def maxd(a, b):
        return {n: float(np.abs(arrays[a][n] - arrays[b][n]).max()) for n in FIELDS}

    before_merge = eq("before", "merge")
    before_nowall = eq("before", "nowall")
    fold_preserves = all(before_merge.values())
    closure_live = not all(before_nowall.values())
    verdict = "SOLID_WALL_SAFE" if (fold_preserves and closure_live) else "NO"
    report = {
        "kind": "ax_loopmerge_solid_wall_three_arm",
        "date": "2026-12-07",
        "tree": ref,
        "streaming": "AB", "collision": "BGK", "grid": [16, 16],
        "steps": STEPS, "fp": "f64", "swap_fold_flag": "0 (isolated)",
        "solid_wall_cell": [15, 8],
        "before_eq_merge": before_merge,
        "before_eq_nowall": before_nowall,
        "maxdiff_before_nowall": maxd("before", "nowall"),
        "fold_preserves_all_fields": bool(fold_preserves),
        "wall_closure_live": bool(closure_live),
        "verdict": verdict,
        "note": (
            "before==merge on all fields => fold preserves end-of-step state at the "
            "solid wall cell; before!=nowall => the wall closure is demonstrably live, "
            "so the equivalence is non-vacuous. CPU-only: NO speedup claim. "
            "Complements ax_loopmerge_bitwise_2026-12-07.json (pure flow, solid=0)."
        ),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"verdict={verdict} -> {OUT}")
    return 0 if verdict != "NO" else 1


if __name__ == "__main__":
    raise SystemExit(main())
