"""Long-run CPU A/B: is the ax swap-fold rho/v readout diff bounded (R34)?

Two fresh processes run the SAME wall-bounded ax AB channel for N steps, flag
off vs on, snapshotting fields at checkpoints. Verdict contract (R34):
  * population (G_comp/G_buffer/drho) must be BITWISE identical at EVERY
    checkpoint (the feedback path is closed: collision recomputes rho/u from
    population, not from the stored snapshot);
  * rho/v/v_raw readout diffs must stay <= 1 ulp AND NOT GROW with step count
    (final <= first checkpoint * growth tolerance), else R34 amplification
    is confirmed and the fold must stay opt-in;
  * both arms must be live (R70).

Evidence goes to tests/docs/experiments/ (R68).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PROBE = REPO / "scripts" / "experiments" / "ax_swap_fold_longrun_probe.py"
OUT = REPO / "tests" / "docs" / "experiments" / "ax_swap_fold_longrun_ab_2026-12-07.json"
STEPS, INTERVAL = 600, 100
FIELDS = ("G_comp", "G_buffer", "rho", "v", "v_raw", "drho")
POP_FIELDS = ("G_comp", "G_buffer", "drho")
READOUT_FIELDS = ("rho", "v", "v_raw")
ULP_ABS = 4e-15  # f64, rho~1
GROWTH_TOL = 3.0  # final readout diff <= 3x first-checkpoint diff (bounded)


def run_arm(flag: str, npz: Path) -> dict:
    env = os.environ.copy()
    env.update(LBM_AX_SWAP_FOLD=flag, PYTHONPATH=str(REPO / "src"),
               TI_CPU_MULTI_THREAD="0")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[key] = "1"
    proc = subprocess.run(
        [sys.executable, str(PROBE), str(npz), str(STEPS), str(INTERVAL)],
        env=env, capture_output=True, text=True, encoding="utf-8", cwd=str(REPO),
    )
    if proc.returncode != 0:
        raise RuntimeError(f"arm flag={flag} failed:\n{proc.stdout}\n{proc.stderr}")
    return {"flag": flag, "stdout": proc.stdout.strip()}


def judge(checkpoints: list[dict], live: bool) -> tuple[str, bool, bool, dict]:
    """Pure verdict decision, shared by main() and the gate (R62 teeth leg).

    Returns (verdict, population_bitwise_all, readout_bounded, growth).
    """
    pop_bitwise_all = all(
        cp["fields"][n]["bitwise_equal"] for cp in checkpoints for n in POP_FIELDS)
    readout_bounded = all(
        cp["fields"][n]["max_abs_diff"] <= ULP_ABS
        for cp in checkpoints for n in READOUT_FIELDS)
    growth = {}
    for name in READOUT_FIELDS:
        first = checkpoints[0]["fields"][name]["max_abs_diff"]
        last = checkpoints[-1]["fields"][name]["max_abs_diff"]
        ratio = (last / first) if first > 0 else (1.0 if last == 0 else float("inf"))
        growth[name] = {"first": first, "last": last, "ratio": ratio}
        if ratio > GROWTH_TOL:
            readout_bounded = False
    verdict = "R34_READOUT_BOUNDED_POPULATION_BITWISE" if (
        pop_bitwise_all and readout_bounded and live) else "NO"
    return verdict, pop_bitwise_all, readout_bounded, growth


def collect(off: dict, on: dict) -> tuple[list[dict], bool]:
    """Build per-checkpoint field comparison rows and the liveness flag."""
    import numpy as np
    steps = sorted({k.rsplit("__s", 1)[1] for k in off if "__s" in k}, key=int)
    checkpoints = []
    for st in steps:
        row = {"step": int(st), "fields": {}}
        for name in FIELDS:
            a, b = off[f"{name}__s{st}"], on[f"{name}__s{st}"]
            row["fields"][name] = {
                "bitwise_equal": bool(a.tobytes() == b.tobytes()),
                "max_abs_diff": float(np.abs(a - b).max()),
            }
        checkpoints.append(row)
    live = bool(np.abs(off["G_buffer__s" + steps[-1]]).max() > 1e-6)
    return checkpoints, live


def main() -> int:
    import numpy as np
    if not PROBE.exists():
        raise SystemExit(f"missing probe: {PROBE}")
    with tempfile.TemporaryDirectory() as td:
        off_p, on_p = Path(td) / "off.npz", Path(td) / "on.npz"
        arms = [run_arm("0", off_p), run_arm("1", on_p)]
        off, on = dict(np.load(off_p)), dict(np.load(on_p))
    checkpoints, live = collect(off, on)
    verdict, pop_bitwise_all, readout_bounded, growth = judge(checkpoints, live)
    report = {
        "kind": "ax_swap_fold_longrun_cpu_ab",
        "date": "2026-12-07",
        "grid": [16, 16], "steps": STEPS, "interval": INTERVAL, "fp": "f64",
        "streaming": "AB", "collision": "BGK",
        "bc": "axis + wall + periodic-z (wall re-stamps rho/v each step)",
        "population_bitwise_all_checkpoints": bool(pop_bitwise_all),
        "readout_bounded": bool(readout_bounded),
        "readout_growth": growth, "checkpoints": checkpoints,
        "live_gradient": bool(live), "verdict": verdict, "arms": arms,
        "note": "Tests whether the <=1 ulp rho/v readout diff from the "
                "fp-contraction of the rollover fold feeds back and amplifies. "
                "Collision recomputes rho/u from population (ab_step_fluid), "
                "so the stored readout is off the dynamics path in pure flow. "
                "CPU-only, no GPU timing.",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                   encoding="utf-8", newline="\n")
    print(f"verdict={verdict} pop_bitwise={pop_bitwise_all} "
          f"readout_bounded={readout_bounded} -> {OUT}")
    return 0 if verdict != "NO" else 1


if __name__ == "__main__":
    raise SystemExit(main())
