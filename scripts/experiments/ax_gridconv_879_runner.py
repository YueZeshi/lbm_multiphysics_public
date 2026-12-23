"""Run the 879 K grid/time-step refinement legs after the running scans finish.

Role:
    Serialises behind `runs/constalpha_u01_2026-10-22_scan.log` (the constant-alpha
    six-temperature scan) and then runs, from the same `final_u01` baseline leg:
      1. temporal-only   DX 1e-3, DT 2.5e-3   (2x steps)
      2. spatial + fine  DX 5e-4, DT 2.5e-3   (4x cells, 2x steps)
    together with the already finished baseline (DX 1e-3, DT 5e-3) this gives
    separate temporal and spatial error estimates (R07: serial, one GPU).
Callers: operator (2026-10-22 "check grid convergence").

Usage:
    .venv/Scripts/python.exe scripts/experiments/ax_gridconv_879_runner.py
    .venv/Scripts/python.exe scripts/experiments/ax_gridconv_879_runner.py --no-wait
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LEGDIR = REPO / "benchmarks/park3_ax/gridconv_879_2026-10-22"
LOGDIR = REPO / "runs/gridconv_879_2026-10-22"
WAIT_LOGS = (
    REPO / "runs/final_u01_2026-10-22_scan.log",
)
ORDER = ("dx1e3_dt2p5e3", "dx5e4_dt2p5e3", "dx5e4_dt6p25e4")

ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "TI_CPU_MULTI_THREAD": "0",
}


def all_done() -> bool:
    for log in WAIT_LOGS:
        if not log.exists():
            return False
        if "ALL DONE" not in read_log(log):
            return False
    return True


def wait_for_scans(timeout_h: float = 8.0) -> bool:
    deadline = time.time() + timeout_h * 3600.0
    while time.time() < deadline:
        if all_done():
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
    ap.add_argument("--no-wait", action="store_true")
    ap.add_argument("--only", default=None, help="one tag, e.g. dx5e4_dt2p5e3")
    ap.add_argument("--also-wait", default=None,
                    help="extra runner log (relative to the repo) to wait for before starting")
    args = ap.parse_args()

    LOGDIR.mkdir(parents=True, exist_ok=True)
    if args.also_wait:
        extra = REPO / args.also_wait
        while not extra.exists() or "ALL DONE" not in read_log(extra):
            time.sleep(30.0)
        print(f"{args.also_wait}: ALL DONE, continuing", flush=True)
    if not args.no_wait:
        print("waiting for the derived-alpha scan ...", flush=True)
        if not wait_for_scans():
            print("TIMEOUT waiting for the scan logs", flush=True)
            return 1
        print(f"scans finished, starting grid convergence at {time.strftime('%H:%M:%S')}", flush=True)

    tags = (args.only,) if args.only else ORDER
    env = dict(os.environ)
    env.update(ENV)
    py = str(REPO / ".venv/Scripts/python.exe")
    runner = str(REPO / "scripts/experiments/run_ax_leg.py")

    t_all = time.time()
    for tag in tags:
        cfg = LEGDIR / f"ax_T879_gridconv_{tag}.yaml"
        log = LOGDIR / f"ax_T879_gridconv_{tag}.log"
        out = LOGDIR / f"ax_T879_gridconv_{tag}.stdout.log"
        if not cfg.exists():
            raise SystemExit(f"missing config {cfg}")
        if log.exists() and "DONE in " in read_log(log)[-4000:]:
            print(f"SKIP {tag}: already DONE", flush=True)
            continue
        t0 = time.time()
        print(f"START {tag} -> {log.relative_to(REPO)}", flush=True)
        with out.open("w", encoding="utf-8") as fh:
            proc = subprocess.run(
                [py, runner, str(cfg), str(log.relative_to(REPO))],
                cwd=str(REPO), env=env, stdout=fh, stderr=subprocess.STDOUT, text=True,
            )
        el = time.time() - t0
        ok = log.exists() and "DONE in " in read_log(log)[-4000:]
        print(f"{'DONE' if ok else f'FAILED exit={proc.returncode}'} {tag} in {el:.1f} s "
              f"({el / 3600:.2f} h)", flush=True)
        if not ok:
            return proc.returncode or 1

    print(f"ALL DONE in {(time.time() - t_all) / 3600:.2f} h", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
