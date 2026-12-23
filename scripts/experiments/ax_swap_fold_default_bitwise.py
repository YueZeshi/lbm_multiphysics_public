"""Prove the flag-OFF (=0 legacy opt-out) path matches the pre-change tree.

Runs the same pure-flow ax AB probe with PYTHONPATH pointed at (a) a clean
worktree at the pre-change commit and (b) the current tree with LBM_AX_SWAP_FOLD=0,
then compares all dumped fields bitwise. A ti.static(False) branch must not
shift codegen; this checks it does not.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PROBE = REPO / "scripts" / "experiments" / "ax_swap_fold_probe.py"
CLEAN_SRC = REPO / "_tmp" / "wt-ax-swap" / "src"
OUT = REPO / "tests" / "docs" / "experiments" / "ax_swap_fold_default_bitwise_2026-12-06.json"
STEPS = 30
FIELDS = ("G_comp", "G_buffer", "rho", "v", "v_raw", "drho")


def run_arm(src: Path, flag: str, npz: Path) -> dict:
    env = os.environ.copy()
    env["LBM_AX_SWAP_FOLD"] = flag
    env["PYTHONPATH"] = str(src)
    env["TI_CPU_MULTI_THREAD"] = "0"
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[key] = "1"
    proc = subprocess.run(
        [sys.executable, str(PROBE), str(npz), str(STEPS)],
        env=env, capture_output=True, text=True, encoding="utf-8", cwd=str(REPO),
    )
    if proc.returncode != 0:
        raise RuntimeError(f"arm src={src} flag={flag} failed: {proc.stdout}\n{proc.stderr}")
    return {"src": str(src), "flag": flag}


def main() -> int:
    if not CLEAN_SRC.exists():
        raise SystemExit(f"missing clean worktree src: {CLEAN_SRC}")
    with tempfile.TemporaryDirectory() as td:
        clean_npz, ship_npz = Path(td) / "clean.npz", Path(td) / "ship.npz"
        arms = [run_arm(CLEAN_SRC, "0", clean_npz), run_arm(REPO / "src", "0", ship_npz)]
        import numpy as np
        clean = dict(np.load(clean_npz))
        ship = dict(np.load(ship_npz))
    per_field = {}
    for name in FIELDS:
        a, b = clean[name], ship[name]
        per_field[name] = {
            "bitwise_equal": bool(a.tobytes() == b.tobytes()),
            "max_abs_diff": float(np.abs(a - b).max()),
        }
    all_equal = all(v["bitwise_equal"] for v in per_field.values())
    report = {
        "kind": "ax_swap_fold_default_path_bitwise",
        "date": "2026-12-06",
        "clean_tree": "worktree _tmp/wt-ax-swap @ 9f8878f15 (pre-change HEAD)",
        "current_tree_flag": "LBM_AX_SWAP_FOLD=0",
        "grid": [16, 16], "steps": STEPS, "fp": "f64", "streaming": "AB",
        "arms": arms,
        "all_fields_bitwise_identical": bool(all_equal),
        "per_field": per_field,
        "verdict": "SHIPPED_PATH_BITWISE_IDENTICAL" if all_equal else "NO",
        "note": "ti.static(False) rollover-fold branches compile out; default path unchanged.",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"verdict={report['verdict']} -> {OUT}")
    return 0 if all_equal else 1


if __name__ == "__main__":
    raise SystemExit(main())
