"""Run a queue of ax legs serially, optionally after another log reports DONE.

Role:
    One GPU, many small legs.  This runner waits for an upstream log to print ``DONE in``
    (encoding-tolerant), then runs each ``--configs`` entry through
    ``scripts/experiments/run_ax_leg.py`` with the R07 thread pinning, skipping legs whose
    own log already says ``DONE in`` so an interrupted queue can be resumed by re-running
    the same command.
Callers:
    a background job started by the operator, e.g. the six-temperature emissivity matrix::

        python scripts/experiments/ax_leg_queue_runner.py \
            --after-log runs/dev_short_2026-10-23/ax_T879_dev_short_u01.log \
            --log-dir runs/eps_matrix_2026-10-23 \
            --configs benchmarks/park3_ax/dev_short_2026-10-23/ax_T633_dev_short_e0.30.yaml ...
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PY = REPO / ".venv/Scripts/python.exe" if os.name == "nt" else REPO / ".venv/bin/python"
ENV_KEYS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "TI_CPU_MULTI_THREAD",
)


def read_log(path: Path) -> str:
    raw = path.read_bytes() if path.exists() else b""
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16", errors="replace")
    return raw.decode("utf-8", errors="replace")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--log-dir", default="runs/queue_2026-10-23")
    ap.add_argument("--after-log", default=None)
    ap.add_argument("--poll", type=float, default=20.0)
    ap.add_argument("--timeout", type=float, default=8 * 3600.0)
    args = ap.parse_args()

    log_dir = Path(args.log_dir)
    if not log_dir.is_absolute():
        log_dir = REPO / log_dir
    log_dir.mkdir(parents=True, exist_ok=True)

    if args.after_log:
        wait = Path(args.after_log)
        if not wait.is_absolute():
            wait = REPO / wait
        t0 = time.time()
        while time.time() - t0 < args.timeout:
            if "DONE in" in read_log(wait) or "ALL DONE" in read_log(wait):
                print(f"upstream done: {wait.name}", flush=True)
                break
            time.sleep(args.poll)
        else:
            print(f"timeout waiting for {wait}", flush=True)
            return 2

    env = dict(os.environ)
    for key in ENV_KEYS:
        env[key] = "0" if key == "TI_CPU_MULTI_THREAD" else "1"

    failures = 0
    for cfg_arg in args.configs:
        cfg = Path(cfg_arg)
        if not cfg.is_absolute():
            cfg = REPO / cfg
        if not cfg.exists():
            print(f"MISSING {cfg}", flush=True)
            failures += 1
            continue
        log = log_dir / f"{cfg.stem}.log"
        if "DONE in" in read_log(log):
            print(f"SKIP (done) {cfg.stem}", flush=True)
            continue
        print(f"START {cfg.stem}", flush=True)
        t0 = time.time()
        with log.open("a", encoding="utf-8") as fh:
            proc = subprocess.run(
                [str(PY), str(REPO / "scripts/experiments/run_ax_leg.py"), str(cfg), str(log)],
                cwd=REPO, env=env, stdout=fh, stderr=subprocess.STDOUT,
            )
        ok = "DONE in" in read_log(log)
        dt = time.time() - t0
        print(f"{'DONE' if ok else 'FAIL'} {cfg.stem} in {dt:.1f} s", flush=True)
        failures += 0 if ok else 1
    print(f"ALL DONE failures={failures}", flush=True)
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
