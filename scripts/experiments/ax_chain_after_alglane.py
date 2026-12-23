"""GPU queue: wait for the alglane A/B legs, then run the emissivity-UDF legs,
then resume the six-temperature sweep (AGENTS R07: one solver at a time).

Role:
    File-marker wait + sequential subprocess drivers, so a long queue survives
    without a human babysitting the GPU.
Callers: none (background job).

Usage:
    .venv/Scripts/python.exe scripts/experiments/ax_chain_after_alglane.py
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ALGLANE_LOG = REPO / "runs/darcy_alglane_879_2026-10-22_runner.log"
POLL_S = 20.0
WAIT_TIMEOUT_S = 3 * 3600


def wait_marker(path: Path, marker: str, timeout_s: float) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if path.is_file():
            text = path.read_text(encoding="utf-8", errors="replace")
            if marker in text:
                return True
        time.sleep(POLL_S)
    return False


def run(script: str) -> int:
    print(f"[chain] -> {script}", flush=True)
    proc = subprocess.run([sys.executable, f"scripts/experiments/{script}"],
                          cwd=str(REPO), text=True, encoding="utf-8", errors="replace")
    print(f"[chain] {script} exit {proc.returncode}", flush=True)
    return proc.returncode


def main() -> int:
    sys.stdout.reconfigure(errors="replace")
    print("[chain] waiting for the alglane legs to finish ...", flush=True)
    if not wait_marker(ALGLANE_LOG, "ALL LEGS DONE", WAIT_TIMEOUT_S):
        print("[chain] alglane never reported ALL LEGS DONE; starting anyway", flush=True)
    if run("ax_emudf_879_runner.py") != 0:
        print("[chain] emissivity legs failed; queue stops", flush=True)
        return 1
    if run("ax_tscan_u01_runner.py") != 0:
        print("[chain] six-temperature sweep failed", flush=True)
        return 1
    print("[chain] QUEUE EMPTY: all requested legs done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
