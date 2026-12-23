"""Run the 879 K radiation / birth-enthalpy 2x2 and then hand the GPU back to the six-temperature sweep.

Role:
    One leg per subprocess (AGENTS R07: a single CUDA context, no concurrent long runs),
    DONE-marked legs skipped, then the six-temperature `final_u01` sweep is resumed so the
    interruption only costs the wall time of these three legs.
Callers: operator (2026-10-23 "also test the birth-enthalpy channel").

Corners run (all else identical to `ax_T879_final_u01.yaml` of the corrected baseline):
    ax_T879_eps_of        eps 0.2366 (OpenFOAM P1 border equivalent), endo OFF
    ax_T879_eps_of_endo   eps 0.2366, endo ON
    ax_T879_endo          eps ramp 0.70->0.92 (Park Eq. 15), endo ON
The fourth corner (ramp, endo OFF) is the baseline leg already in the sweep.

Usage:
    .venv/Scripts/python.exe scripts/experiments/ax_rad_ab_879_runner.py
    .venv/Scripts/python.exe scripts/experiments/ax_rad_ab_879_runner.py --no-resume
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LEGDIR = REPO / "benchmarks/park3_ax/rad_ab_879_2026-10-23"
LOGDIR = REPO / "runs/rad_ab_879_2026-10-23"
SWEEP = REPO / "scripts/experiments/ax_final_u01_runner.py"

ORDER = ["ax_T879_eps_of", "ax_T879_eps_of_endo", "ax_T879_endo"]

ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "TI_CPU_MULTI_THREAD": "0",
}


def done(log: Path) -> bool:
    return log.exists() and "DONE in " in log.read_text(encoding="utf-8", errors="replace")[-4000:]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-resume", action="store_true", help="do not restart the six-temperature sweep")
    args = ap.parse_args()

    LOGDIR.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update(ENV)
    py = str(REPO / ".venv/Scripts/python.exe")
    leg_runner = str(REPO / "scripts/experiments/run_ax_leg.py")

    for name in ORDER:
        cfg = LEGDIR / f"{name}.yaml"
        log = LOGDIR / f"{name}.log"
        out = LOGDIR / f"{name}.stdout.log"
        if not cfg.exists():
            raise SystemExit(f"missing config {cfg}")
        if done(log):
            print(f"SKIP {name}: already DONE", flush=True)
            continue
        t0 = time.time()
        print(f"START {name} at {time.strftime('%H:%M:%S')}", flush=True)
        with out.open("w", encoding="utf-8") as fh:
            proc = subprocess.run([py, leg_runner, str(cfg), str(log.relative_to(REPO))],
                                  cwd=str(REPO), env=env, stdout=fh,
                                  stderr=subprocess.STDOUT, text=True)
        el = time.time() - t0
        ok = done(log)
        print(f"{'DONE' if ok else f'FAILED exit={proc.returncode}'} {name} in {el:.1f} s", flush=True)
        if not ok:
            print(f"ABORT: {name} did not finish; see {log.relative_to(REPO)}", flush=True)
            return proc.returncode or 1

    if not args.no_resume:
        print("resuming the six-temperature sweep ...", flush=True)
        return subprocess.run([py, str(SWEEP)], cwd=str(REPO), env=env).returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
