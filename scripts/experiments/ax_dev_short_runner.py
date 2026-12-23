"""Run the short-domain dev leg once the running production leg releases the GPU.

Role:
    Development legs are queued behind production runs on a single GPU.  This waiter
    blocks until the leg named by ``--after-log`` prints ``DONE in`` (or ``ALL DONE``),
    then runs the dev leg through ``scripts/experiments/run_ax_leg.py`` with the R07
    thread pinning.  Log parsing is encoding-tolerant (PowerShell redirections write
    UTF-16, python writes UTF-8).
Callers:
    a background job started by the operator::

        python scripts/experiments/ax_dev_short_runner.py \
            --config benchmarks/park3_ax/dev_short_2026-10-23/ax_T879_dev_short_u01.yaml \
            --after-log runs/epsfit_2026-10-23/ax_T879_epsfit_e0.54.log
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
    ap.add_argument("--config", required=True)
    ap.add_argument("--log", default=None, help="log file for the dev leg")
    ap.add_argument("--after-log", default=None, help="wait for DONE in this log first")
    ap.add_argument("--poll", type=float, default=20.0, help="seconds between polls")
    ap.add_argument("--timeout", type=float, default=6 * 3600.0)
    args = ap.parse_args()

    cfg = Path(args.config)
    if not cfg.is_absolute():
        cfg = REPO / cfg
    log = Path(args.log) if args.log else REPO / "runs/dev_short_2026-10-23" / f"{cfg.stem}.log"
    if not log.is_absolute():
        log = REPO / log
    log.parent.mkdir(parents=True, exist_ok=True)

    if args.after_log:
        wait = Path(args.after_log)
        if not wait.is_absolute():
            wait = REPO / wait
        t0 = time.time()
        while time.time() - t0 < args.timeout:
            txt = read_log(wait)
            if "DONE in" in txt or "ALL DONE" in txt:
                print(f"upstream finished: {wait.name}", flush=True)
                break
            time.sleep(args.poll)
        else:
            print(f"timeout waiting for {wait.name}", flush=True)
            return 2

    env = dict(os.environ)
    for key in ENV_KEYS:
        env[key] = "0" if key == "TI_CPU_MULTI_THREAD" else "1"
    cmd = [str(PY), str(REPO / "scripts/experiments/run_ax_leg.py"), str(cfg), str(log)]
    print("run:", " ".join(cmd), flush=True)
    t0 = time.time()
    with log.open("a", encoding="utf-8") as fh:
        proc = subprocess.run(cmd, cwd=REPO, env=env, stdout=fh, stderr=subprocess.STDOUT)
    print(f"exit {proc.returncode} in {time.time() - t0:.1f} s -> {log}", flush=True)
    return 0 if "DONE in" in read_log(log) else 1


if __name__ == "__main__":
    sys.exit(main())
