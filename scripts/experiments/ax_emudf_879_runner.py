"""Run the 879 K emissivity-UDF legs serially .

Role:
    Two legs from ``ax_emudf_879_leg_maker.py``; per-leg subprocess, R07 thread
    env pinned, logs under ``runs/emudf_879_/``.  A leg whose log
    already says ``DONE in`` is skipped.
Callers: ``ax_chain_after_alglane.py`` (queue) or by hand.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LEGDIR = REPO / "benchmarks/park3_ax/emudf_879_2026-10-22"
LOGDIR = REPO / "runs/emudf_879_2026-10-22"
ORDER = ["dh6e10_emudf", "dc2p5e6_emudf", "dh6e10_sdderived_emudf"]

ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "TI_CPU_MULTI_THREAD": "0",
}


def run_leg(cfg: Path, log: Path, env: dict[str, str]) -> bool:
    if log.is_file() and "DONE in" in log.read_text(encoding="utf-8", errors="replace"):
        print(f"[skip] {cfg.stem}: already DONE", flush=True)
        return True
    print(f"[run ] {cfg.stem}", flush=True)
    proc = subprocess.run(
        [sys.executable, "scripts/experiments/run_ax_leg.py", str(cfg),
         str(log.relative_to(REPO))],
        cwd=str(REPO), env=env, capture_output=True, text=True,
        encoding="utf-8", errors="replace",
    )
    (log.with_suffix(".stdout.log")).write_text(proc.stdout + proc.stderr, encoding="utf-8")
    done = log.is_file() and "DONE in" in log.read_text(encoding="utf-8", errors="replace")
    print(f"[{'done' if done else 'FAIL'}] {cfg.stem} (exit {proc.returncode})", flush=True)
    if not done:
        print("\n".join((proc.stdout + proc.stderr).strip().splitlines()[-12:]), flush=True)
    return done


def main() -> int:
    sys.stdout.reconfigure(errors="replace")
    LOGDIR.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update(ENV)
    for tag in ORDER:
        t0 = time.time()
        if not run_leg(LEGDIR / f"ax_T879_{tag}.yaml", LOGDIR / f"ax_T879_{tag}.log", env):
            return 1
        print(f"      ({time.time() - t0:.0f} s)", flush=True)
    print("ALL EMUDF LEGS DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
