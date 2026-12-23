"""GPU queue tail: after the running chain empties, run the CORRECTED-parameter
six-temperature sweep (2026-10-22).

Role:
    File-marker wait on the previous chain's final line, then one sequential
    subprocess driver, so the corrected family follows the u=0.010 family on the
    single GPU without a human babysitting it (AGENTS R07).
Callers: none (background job).

Why a separate queue instead of appending to ax_chain_after_alglane.py: that
process is already running, so editing it would not take effect.

Usage:
    .venv/Scripts/python.exe scripts/experiments/ax_chain_corr_after.py
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CHAIN_LOG = REPO / "runs/ax_chain_2026-10-22.log"
DONE_MARKER = "QUEUE EMPTY"
ALT_MARKER = "queue stops"
POLL_S = 20.0
WAIT_TIMEOUT_S = 8 * 3600


def wait_chain(timeout_s: float) -> str:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if CHAIN_LOG.is_file():
            text = CHAIN_LOG.read_text(encoding="utf-8", errors="replace")
            if DONE_MARKER in text:
                return DONE_MARKER
            if ALT_MARKER in text or "sweep failed" in text:
                return ALT_MARKER
        time.sleep(POLL_S)
    return "timeout"


def main() -> int:
    sys.stdout.reconfigure(errors="replace")
    print("[corr] waiting for the u=0.010 chain to empty ...", flush=True)
    why = wait_chain(WAIT_TIMEOUT_S)
    print(f"[corr] woke on marker: {why}", flush=True)
    if why == "timeout":
        return 1
    proc = subprocess.run([sys.executable, "scripts/experiments/ax_tscan_corr_u01_runner.py"],
                          cwd=str(REPO), text=True, encoding="utf-8", errors="replace")
    print(f"[corr] corrected sweep exit {proc.returncode}", flush=True)
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
