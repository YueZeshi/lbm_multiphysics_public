"""Prove the 2D SLBM u-slbm sync fold (dd9d87b85) is numerically invisible.

Runs the same probe with PYTHONPATH pointed at (a) the pre-fold tree and (b)
the current tree, and compares rho/v/u_slbm bitwise after N steps for BOTH
collision models. The fold moved the u_slbm <- v copy from a standalone kernel
into the head of _slbm_apply_scalar_bc; only a runtime A/B proves the launch
order still satisfies "after v is final, before the next pull".

The before tree is a git worktree at ``aba088116`` (parent of the NEE fold;
also an ancestor of dd9d87b85^). Between that tree and HEAD the ONLY 2D source
change is dd9d87b85 plus the NEE fold (irrelevant to periodic SLBM).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PROBE = REPO / "scripts" / "experiments" / "slbm_fold_probe.py"
OUT = REPO / "tests" / "docs" / "experiments" / "slbm_fold_bitwise_ab_2026-12-06.json"
BEFORE_REF = "aba088116"
BEFORE_SRC = REPO / "_tmp" / "wt-merge-before" / "src"
STEPS = 30
FIELDS = ("rho", "v", "u_slbm")


def run_arm(src: Path, npz: Path, collision: str) -> dict:
    if not (src / "LBM" / "LBM2D" / "_flow.py").exists():
        raise SystemExit(f"missing solver source under {src}")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(src)
    env["TI_CPU_MULTI_THREAD"] = "0"
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[key] = "1"
    proc = subprocess.run(
        [sys.executable, str(PROBE), str(npz), str(STEPS), collision],
        env=env, capture_output=True, text=True, encoding="utf-8", cwd=str(REPO),
    )
    if proc.returncode != 0:
        raise RuntimeError(f"arm src={src} {collision} failed:\n{proc.stdout}\n{proc.stderr}")
    return {"src": str(src), "collision": collision, "steps": STEPS}


def build_report(arms: list, per_collision: dict, after_ref: str) -> dict:
    """Pure verdict builder so the ruling can be gated without re-running GPU/CPU."""
    verdict = "BITWISE_IDENTICAL"
    # Never let an empty/partial A/B rule "identical" by vacuous truth.
    if set(per_collision) != {"bgk", "mrt"} or any(
        set(fields) != set(FIELDS) for fields in per_collision.values()
    ):
        verdict = "NO"
    for fields in per_collision.values():
        for entry in fields.values():
            if not entry["bitwise_equal"]:
                verdict = "NO"
    return {
        "kind": "slbm_fold_bitwise_ab",
        "date": "2026-12-06",
        "change": "dd9d87b85 perf(2d): fold SLBM u-slbm sync into scalar BC kernel",
        "before": f"git worktree at {BEFORE_REF} (_tmp/wt-merge-before)",
        "after": f"current tree at {after_ref}",
        "grid": [48, 24], "steps": STEPS, "fp": "f64", "streaming": "SLBM",
        "arms": arms,
        "per_collision": per_collision,
        "verdict": verdict,
        "note": "Before tree also predates the NEE fold; periodic SLBM never reaches NEE, so that commit is inert here. Both arms run the same current-tree probe driver.",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--before-src", default=str(BEFORE_SRC))
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    import numpy as np
    arms = []
    per_collision = {}
    scratch = REPO / "_tmp" / "slbm_fold_ab"
    scratch.mkdir(parents=True, exist_ok=True)
    for collision in ("bgk", "mrt"):
        before_npz = scratch / f"before_{collision}.npz"
        after_npz = scratch / f"after_{collision}.npz"
        arms.append(run_arm(Path(args.before_src), before_npz, collision))
        arms.append(run_arm(REPO / "src", after_npz, collision))
        a, b = dict(np.load(before_npz)), dict(np.load(after_npz))
        per_field = {}
        for name in FIELDS:
            x, y = a[name], b[name]
            per_field[name] = {
                "bitwise_equal": bool(x.tobytes() == y.tobytes()),
                "max_abs_diff": float(np.abs(x - y).max()),
            }
        per_collision[collision] = per_field

    after_ref = subprocess.check_output(
        ["git", "rev-parse", "--short", "HEAD"], cwd=REPO, text=True
    ).strip()
    report = build_report(arms, per_collision, after_ref)
    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"verdict={report['verdict']} -> {args.out}")
    return 0 if report["verdict"] == "BITWISE_IDENTICAL" else 1


if __name__ == "__main__":
    raise SystemExit(main())
