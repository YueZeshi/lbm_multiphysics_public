"""Report steady-state LBM throughput from a runner log.

Role:
    Turn one runner log into the arch-comparison numbers (MLUPS, ms/step,
    steps/s) used in `tests/docs/experiments/park6_3d_2026-11-01/README.md` §7.19.
    Reads both logging channels: the per-window ``__LBM_PROGRESS__ {...}`` JSON
    and the legacy ``Execution time:..s, Total:..s, MLUPS=X`` summary line.  The
    first ``--skip`` windows are dropped because they include JIT warm-up
    (the runner only starts counting after ``mlups_ready``).

Callers:
    Manual runs only (arch benchmarks); nothing in `src/` imports it.

Usage:
    python scripts/experiments/report_lbm_progress.py <log> --cells 0.84337 [--skip 5]

Cells are given in MILLIONS (0.84337 = 843 370 cells).
"""
from __future__ import annotations

import argparse
import json
import re
import sys

MLUPS_SUMMARY = re.compile(r"MLUPS\s*=\s*([0-9.]+)")
PROGRESS = re.compile(r"__LBM_PROGRESS__ (\{.*\})")


def read_log_text(path: str) -> str:
    """Read a log written by PowerShell ``*>`` (UTF-16LE) or plain UTF-8."""
    with open(path, "rb") as handle:
        raw = handle.read()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16", errors="replace")
    return raw.decode("utf-8-sig", errors="replace")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--cells", type=float, required=True, help="cell count in millions")
    ap.add_argument("--skip", type=int, default=5, help="drop the first N windows (JIT warm-up)")
    ap.add_argument("--json", action="store_true", help="emit one JSON object instead of text")
    args = ap.parse_args()

    text = read_log_text(args.log)
    vals = [float(m) for m in MLUPS_SUMMARY.findall(text)]
    for blob in PROGRESS.findall(text):
        try:
            value = float(json.loads(blob)["mlups"])
        except (KeyError, ValueError):
            continue
        if value > 0:
            vals.append(value)
    vals = vals[args.skip :]
    if not vals:
        print(f"log={args.log}\nNO TEETH: no MLUPS window found (wrong log or run too short)", file=sys.stderr)
        return 2
    vals.sort()
    med = vals[len(vals) // 2]
    steps_per_s = med * 1e6 / (args.cells * 1e6)
    payload = {
        "log": args.log,
        "windows": len(vals),
        "mlups_median": round(med, 4),
        "mlups_min": round(vals[0], 4),
        "mlups_max": round(vals[-1], 4),
        "cells_m": args.cells,
        "ms_per_step": round(1000.0 / steps_per_s, 4),
        "steps_per_s": round(steps_per_s, 4),
    }
    if args.json:
        print(json.dumps(payload))
    else:
        print(f"log={args.log}  windows={len(vals)}  median={med:.2f} MLUPS  "
              f"min={vals[0]:.2f}  max={vals[-1]:.2f}")
        print(f"step cost = {payload['ms_per_step']:.2f} ms/step at {args.cells:.5f} M cells "
              f"({steps_per_s:.2f} steps/s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
