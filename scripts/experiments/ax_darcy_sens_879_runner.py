"""Serial driver for the 879 K Darcy-coefficient sensitivity family .

Role:
    Runs the five legs produced by ``ax_darcy_sens_879_leg_maker.py`` one at a
    time, each in its own subprocess (the ax solver binds a CUDA context; AGENTS
    R07 forbids concurrent long runs, and two solvers in one process crash the
    Taichi runtime).  A leg whose log already carries ``DONE in`` is skipped, so
    an interrupted sweep resumes where it stopped.
Callers: none (command-line driver; results consumed by
    ``scripts/experiments/ax_darcy_sens_879_analyze.py``).

Usage:
    .venv/Scripts/python.exe scripts/experiments/ax_darcy_sens_879_runner.py
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LEGDIR = REPO / "benchmarks/park3_ax/darcy_sens_879_2026-10-22"
LOGDIR = REPO / "runs/darcy_sens_879_2026-10-22"
ORDER = ["dc0", "dc1e6", "dc1e7", "dc1e8", "dc1e9", "dc1e10", "dc1e11"]

ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "TI_CPU_MULTI_THREAD": "0",
}


def main() -> int:
    sys.stdout.reconfigure(errors="replace")
    LOGDIR.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update(ENV)
    for tag in ORDER:
        cfg = LEGDIR / f"ax_T879_sens_{tag}.yaml"
        log = LOGDIR / f"ax_T879_sens_{tag}.log"
        if log.is_file() and "DONE in" in log.read_text(encoding="utf-8", errors="replace"):
            print(f"[skip] {tag}: already DONE", flush=True)
            continue
        print(f"[run ] {tag}: {cfg.relative_to(REPO)}", flush=True)
        t0 = time.time()
        proc = subprocess.run(
            [sys.executable, "scripts/experiments/run_ax_leg.py",
             str(cfg), str(log.relative_to(REPO))],
            cwd=str(REPO), env=env, capture_output=True, text=True,
            encoding="utf-8", errors="replace",
        )
        (LOGDIR / f"ax_T879_sens_{tag}.stdout.log").write_text(
            proc.stdout + proc.stderr, encoding="utf-8")
        elapsed = time.time() - t0
        done = "DONE in" in (log.read_text(encoding="utf-8", errors="replace")
                             if log.is_file() else "")
        print(f"[{'done' if done else 'FAIL'}] {tag} in {elapsed:.0f} s "
              f"(exit {proc.returncode})", flush=True)
        if not done:
            tail = (proc.stdout + proc.stderr).strip().splitlines()[-12:]
            print("\n".join(tail), flush=True)
            return 1
    print("ALL LEGS DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
