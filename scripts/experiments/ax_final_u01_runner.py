"""Run the ALL-CORRECTED six-temperature family (u = 0.010 m/s).

Legs carry darcy-high 6.0e10, gas cp NASA-7, solid alpha mixture/derived
against the FROZEN t=0 reference density (`rhos_ref`, second pass)
and the 0.70 -> 0.92 emissivity ramp (Park Table 7 / Eq. 15), inlet 0.010 m/s.

Serial by construction: the ax solver binds a CUDA context and the repo rule
(AGENTS R07) forbids concurrent long runs -- two legs in one process would also
re-create the "9 Taichi solvers in one session" crash.  One leg per subprocess,
logs under runs/tscan_u01_/, DONE-marked legs are skipped so the
sweep can be re-invoked after an interruption.

Usage:
    .venv/Scripts/python.exe scripts/experiments/ax_tscan_u01_runner.py
    .venv/Scripts/python.exe scripts/experiments/ax_tscan_u01_runner.py --only T736
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LEGDIR = REPO / "benchmarks/park3_ax/final_u01_2026-10-22"
LOGDIR = REPO / "runs/final_u01_2026-10-22"

# Order: cheapest first so an early failure shows up in minutes, the two long
# ones (688/633) last.  Matches LEVELS in ax_tscan_u01_leg_maker.py.
ORDER = [879, 831, 736, 783, 688, 633]

ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "TI_CPU_MULTI_THREAD": "0",
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", default=None, help="run one level, e.g. T736")
    ap.add_argument("--after-log", default=None,
                    help="wait until this runner log says DONE before starting "
                         "(lets one GPU leg chain behind another)")
    args = ap.parse_args()

    LOGDIR.mkdir(parents=True, exist_ok=True)
    if args.after_log:
        wait = REPO / args.after_log if not Path(args.after_log).is_absolute() else Path(args.after_log)
        print(f"waiting for {args.after_log} to finish ...", flush=True)
        while True:
            try:
                if "DONE in " in wait.read_text(encoding="utf-8", errors="replace")[-4000:]:
                    break
            except OSError:
                pass
            time.sleep(20.0)
        print(f"predecessor finished, starting at {time.strftime('%H:%M:%S')}", flush=True)

    levels = ORDER
    if args.only:
        levels = [int(args.only.strip().lstrip("Tt"))]

    env = dict(os.environ)
    env.update(ENV)
    py = str(REPO / ".venv/Scripts/python.exe")
    runner = str(REPO / "scripts/experiments/run_ax_leg.py")

    t_all = time.time()
    for level in levels:
        cfg = LEGDIR / f"ax_T{level}_final_u01.yaml"
        # run_ax_leg.py opens this path itself (FileHandler, mode "w"); stdout
        # goes to a SEPARATE file so two writers never share one log.
        log = LOGDIR / f"ax_T{level}_final_u01.log"
        out = LOGDIR / f"ax_T{level}_final_u01.stdout.log"
        if not cfg.exists():
            raise SystemExit(f"missing config {cfg}")
        if log.exists() and "DONE in " in log.read_text(encoding="utf-8", errors="replace")[-4000:]:
            print(f"SKIP T{level}: {log.name} already DONE", flush=True)
            continue
        t0 = time.time()
        print(f"START T{level} -> {log.relative_to(REPO)}", flush=True)
        with out.open("w", encoding="utf-8") as fh:
            proc = subprocess.run(
                [py, runner, str(cfg), str(log.relative_to(REPO))],
                cwd=str(REPO), env=env, stdout=fh, stderr=subprocess.STDOUT, text=True,
            )
        el = time.time() - t0
        # `run_ax_leg.py` can exit non-zero after a clean finish (the Taichi
        # runtime tears down mid-exit), so the DONE marker in the log -- not the
        # exit code -- decides success; a genuinely failed leg has no marker.
        finished = (log.exists()
                    and "DONE in " in log.read_text(encoding="utf-8", errors="replace")[-4000:])
        status = "DONE" if finished else f"FAILED exit={proc.returncode}"
        print(f"{status} T{level} in {el:.1f} s ({el / 3600:.2f} h)", flush=True)
        if not finished:
            print(f"ABORT: T{level} did not finish; see {log.relative_to(REPO)}", flush=True)
            return proc.returncode or 1

    print(f"ALL DONE in {(time.time() - t_all) / 3600:.2f} h", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
