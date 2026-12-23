"""One sequential GPU queue for the 2026-10-22 corrected-parameter campaign.

Role:
    Run, in order on the single GPU (AGENTS R07):
      1. restore the darcy-6e10 baseline leg whose sampling directory was wiped
         by a leg-maker bug that pointed an emissivity leg at the parent's paths;
      2. the emissivity-UDF legs (eps 0.7 -> 0.92 ramp, Park Table 7 + Eq.15);
      3. the remaining u = 0.010 six-temperature legs;
      4. the corrected-parameter six-temperature family (derived solid alpha +
         eps ramp).
    Plain sequential subprocess calls -- no log-marker waiting, because the
    earlier marker chain stalled on a UTF-16 Tee log.
Callers: none (background job).

Usage:
    .venv/Scripts/python.exe scripts/experiments/ax_queue_2026-10-22.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

RESTORE = (
    "benchmarks/park3_ax/darcy6e10_879_2026-10-22/ax_T879_dh6e10.yaml",
    "runs/darcy6e10_879_2026-10-22/ax_T879_dh6e10.log",
)
STAGES = (
    "ax_emudf_879_runner.py",
    "ax_tscan_u01_runner.py",
    "ax_tscan_corr_u01_runner.py",
)


def run(argv: list[str], label: str) -> int:
    print(f"[queue] -> {label}", flush=True)
    proc = subprocess.run([sys.executable, *argv], cwd=str(REPO), text=True,
                          encoding="utf-8", errors="replace")
    print(f"[queue] {label} exit {proc.returncode}", flush=True)
    return proc.returncode


def main() -> int:
    sys.stdout.reconfigure(errors="replace")
    failed = []
    if run(["scripts/experiments/run_ax_leg.py", *RESTORE], "restore dh6e10") != 0:
        failed.append("restore dh6e10")
    for script in STAGES:
        if run([f"scripts/experiments/{script}"], script) != 0:
            failed.append(script)
    print(f"[queue] done; failures: {failed or 'none'}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
