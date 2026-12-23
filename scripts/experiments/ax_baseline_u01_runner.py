"""Run the baseline family (six temperatures) in parallel.

Each leg gets its own subprocess and its own log; a leg that already logged
``DONE in`` is skipped, so the runner is restartable.  Output directories are
whatever the leg YAML declares (``runs/{sampling,vtk,ckpt}_ax_T<K>_baseline_u01``).

Usage::

    .venv/Scripts/python.exe scripts/experiments/ax_baseline_u01_runner.py
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LEGS = (879, 831, 736, 783, 688, 633)
CFG_DIR = ROOT / "benchmarks" / "park3_ax" / "baseline_u01_2026-10-24"
LOG_DIR = ROOT / "runs" / "baseline_u01_2026-10-24"
PY = ROOT / ".venv" / "Scripts" / "python.exe"
DRIVER = ROOT / "scripts" / "experiments" / "run_ax_leg.py"

ENV = dict(os.environ)
for key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    ENV[key] = "1"
ENV["TI_CPU_MULTI_THREAD"] = "0"


def read_log(path: Path) -> str:
    """Logs written through PowerShell redirection may be UTF-16."""
    if not path.exists():
        return ""
    raw = path.read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16")
    return raw.decode("utf-8", errors="replace")


def done(path: Path) -> bool:
    return bool(re.search(r"DONE in", read_log(path)))


def main() -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    procs: dict[int, subprocess.Popen] = {}
    for level in LEGS:
        cfg = CFG_DIR / f"ax_T{level}_baseline_u01.yaml"
        log = LOG_DIR / f"T{level}.log"
        if not cfg.exists():
            raise SystemExit(f"missing leg {cfg}")
        if done(log):
            print(f"T{level}: SKIP (already DONE)")
            continue
        out = open(LOG_DIR / f"T{level}.out.log", "w", encoding="utf-8")
        procs[level] = subprocess.Popen(
            [str(PY), str(DRIVER), str(cfg), str(log)],
            cwd=str(ROOT),
            env=ENV,
            stdout=out,
            stderr=subprocess.STDOUT,
        )
        print(f"T{level}: started pid={procs[level].pid}")

    while procs:
        time.sleep(20)
        for level, proc in list(procs.items()):
            code = proc.poll()
            if code is None:
                continue
            procs.pop(level)
            ok = done(LOG_DIR / f"T{level}.log")
            print(f"T{level}: exit={code} done_marker={ok}", flush=True)
    print("ALL DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
