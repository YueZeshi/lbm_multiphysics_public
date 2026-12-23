"""Run the constant-alpha six-temperature scan AFTER the derived-alpha scan ends.

Role:
    Waits for the `final_u01` scan log to say ALL DONE (or to disappear), then
    runs `benchmarks/park3_ax/constalpha_u01_2026-10-22/` -- the same six legs
    with `thermalPropertiesSolid.thermalDiff: constant 1.6534e-7` instead of
    `derived` -- so the two scans differ in exactly one physical knob.
    One leg per subprocess, DONE-marked legs skipped, serial on the GPU (R07).
Callers: operator (2026-10-22 "constant alpha scan" request).

Usage:
    .venv/Scripts/python.exe scripts/experiments/ax_constalpha_u01_runner.py
    .venv/Scripts/python.exe scripts/experiments/ax_constalpha_u01_runner.py --no-wait
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LEGDIR = REPO / "benchmarks/park3_ax/constalpha_u01_2026-10-22"
LOGDIR = REPO / "runs/constalpha_u01_2026-10-22"
WAIT_LOG = REPO / "runs/final_u01_2026-10-22_scan.log"
ORDER = [879, 831, 736, 783, 688, 633]

ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "TI_CPU_MULTI_THREAD": "0",
}


def wait_for_scan(logs: list[Path], timeout_h: float = 6.0) -> bool:
    """Block until every log reports ALL DONE (the derived-alpha scan by default)."""
    deadline = time.time() + timeout_h * 3600.0
    while time.time() < deadline:
        if all(("ALL DONE" in read_log(p) or "ALL LEGS DONE" in read_log(p))
               for p in logs if p.exists()) and all(p.exists() for p in logs):
            return True
        time.sleep(30.0)
    return False


def read_log(path: Path) -> str:
    """Read a runner log whatever PowerShell wrote it with (Tee-Object emits UTF-16)."""
    raw = path.read_bytes()
    if raw[:2] == b"\xff\xfe":
        return raw.decode("utf-16-le", errors="replace")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("utf-16-le", errors="replace")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-wait", action="store_true", help="start immediately")
    ap.add_argument("--only", default=None, help="run one level, e.g. T736")
    ap.add_argument("--after-log", action="append", default=None,
                    help="only start once this runner log says ALL DONE (repeatable); "
                         "default: the derived-alpha scan log")
    args = ap.parse_args()

    LOGDIR.mkdir(parents=True, exist_ok=True)
    if not args.no_wait:
        logs = ([p if p.is_absolute() else REPO / p for p in map(Path, args.after_log)]
                if args.after_log else [WAIT_LOG])
        print("waiting for " + ", ".join(str(p.relative_to(REPO)) for p in logs), flush=True)
        if not wait_for_scan(logs):
            print("TIMEOUT waiting for the queued scan", flush=True)
            return 1
        print(f"predecessor scan finished, starting at {time.strftime('%H:%M:%S')}", flush=True)

    levels = ORDER
    if args.only:
        levels = [int(args.only.strip().lstrip("Tt"))]

    env = dict(os.environ)
    env.update(ENV)
    py = str(REPO / ".venv/Scripts/python.exe")
    runner = str(REPO / "scripts/experiments/run_ax_leg.py")

    t_all = time.time()
    for level in levels:
        cfg = LEGDIR / f"ax_T{level}_constalpha_u01.yaml"
        log = LOGDIR / f"ax_T{level}_constalpha_u01.log"
        out = LOGDIR / f"ax_T{level}_constalpha_u01.stdout.log"
        if not cfg.exists():
            raise SystemExit(f"missing config {cfg}")
        if log.exists() and "DONE in " in read_log(log)[-4000:]:
            print(f"SKIP T{level}: already DONE", flush=True)
            continue
        t0 = time.time()
        print(f"START T{level} -> {log.relative_to(REPO)}", flush=True)
        with out.open("w", encoding="utf-8") as fh:
            proc = subprocess.run(
                [py, runner, str(cfg), str(log.relative_to(REPO))],
                cwd=str(REPO), env=env, stdout=fh, stderr=subprocess.STDOUT, text=True,
            )
        el = time.time() - t0
        finished = (log.exists()
                    and "DONE in " in read_log(log)[-4000:])
        status = "DONE" if finished else f"FAILED exit={proc.returncode}"
        print(f"{status} T{level} in {el:.1f} s ({el / 3600:.2f} h)", flush=True)
        if not finished:
            print(f"ABORT: T{level}; see {log.relative_to(REPO)}", flush=True)
            return proc.returncode or 1

    print(f"ALL DONE in {(time.time() - t_all) / 3600:.2f} h", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
