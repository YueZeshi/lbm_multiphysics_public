"""Run the "OpenFOAM solid properties" arm (879 K) after the queued scans finish.

Role:
    Single-leg runner for `benchmarks/park3_ax/ofprops_879_/ax_T879_ofprops.yaml`
    (the final_u01 879 K leg with the solid k/cp swapped to the upstream OF pairing,
    see `scripts/experiments/ax_ofprops_879_leg_maker.py`).  It waits for the log
    of whatever scan is currently on the GPU, then runs one leg in its own
    subprocess with the R07 thread pinning.
Callers: operator .

Usage:
    .venv/Scripts/python.exe scripts/experiments/ax_ofprops_879_runner.py --after-log runs/gridconv_fine__scan.log
    .venv/Scripts/python.exe scripts/experiments/ax_ofprops_879_runner.py --no-wait
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CFG = REPO / "benchmarks/park3_ax/ofprops_879_2026-10-22/ax_T879_ofprops.yaml"
LOG = REPO / "runs/ofprops_879_2026-10-22/ax_T879_ofprops.log"
OUT = REPO / "runs/ofprops_879_2026-10-22/ax_T879_ofprops.stdout.log"

ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "TI_CPU_MULTI_THREAD": "0",
}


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
    ap.add_argument("--after-log", default=None, help="runner log to wait for (relative to the repo)")
    ap.add_argument("--no-wait", action="store_true")
    args = ap.parse_args()

    if args.after_log and not args.no_wait:
        gate = REPO / args.after_log
        print(f"waiting for {args.after_log} ...", flush=True)
        while not gate.exists() or "ALL DONE" not in read_log(gate):
            time.sleep(30.0)
        print(f"{args.after_log}: ALL DONE, starting at {time.strftime('%H:%M:%S')}", flush=True)

    LOG.parent.mkdir(parents=True, exist_ok=True)
    if LOG.exists() and "DONE in " in read_log(LOG)[-4000:]:
        print("SKIP: leg already DONE")
        return 0

    env = dict(os.environ)
    env.update(ENV)
    t0 = time.time()
    print(f"START {CFG.name} -> {LOG.relative_to(REPO)}", flush=True)
    with OUT.open("w", encoding="utf-8") as fh:
        proc = subprocess.run(
            [str(REPO / ".venv/Scripts/python.exe"),
             str(REPO / "scripts/experiments/run_ax_leg.py"),
             str(CFG), str(LOG.relative_to(REPO))],
            cwd=str(REPO), env=env, stdout=fh, stderr=subprocess.STDOUT, text=True,
        )
    el = time.time() - t0
    ok = LOG.exists() and "DONE in " in read_log(LOG)[-4000:]
    print(f"{'DONE' if ok else f'FAILED exit={proc.returncode}'} in {el:.1f} s ({el / 3600:.2f} h)", flush=True)
    return 0 if ok else (proc.returncode or 1)


if __name__ == "__main__":
    sys.exit(main())
