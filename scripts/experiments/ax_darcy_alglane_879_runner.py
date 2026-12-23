"""Serial driver for the 879 K algebraic-drag A/B legs (2026-10-22).

Role:
    Runs the three ``*_alglane`` legs one at a time, each in its own subprocess
    (AGENTS R07).  These legs are the ``darcy-high -> darcy`` control for the
    question "is the pressure-carrier plateau a solver artefact?": the algebraic
    lane applies ``a = -beta u`` and has no half-shifted equilibrium velocity,
    so if the plateau comes from the exponential integrator's ``u_eq -> u0/2``
    residue, these legs seal the pellet and the carrier peak should climb with
    ``D_c`` (or blow up at 1e11) instead of sitting at rho_lat ~ 3.27.
Callers: none (command-line driver).

Usage:
    .venv/Scripts/python.exe scripts/experiments/ax_darcy_alglane_879_runner.py
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LEGDIR = REPO / "benchmarks/park3_ax/darcy6e10_879_2026-10-22"
LOGDIR = REPO / "runs/darcy_alglane_879_2026-10-22"
ORDER = ["dc1e8_alglane", "dc1e9_alglane", "dc1e11_alglane"]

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
        cfg = LEGDIR / f"ax_T879_{tag}.yaml"
        log = LOGDIR / f"ax_T879_{tag}.log"
        if not cfg.is_file():
            print(f"[miss] {tag}: {cfg.relative_to(REPO)}", flush=True)
            return 1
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
        (LOGDIR / f"ax_T879_{tag}.stdout.log").write_text(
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
