#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Run the park3 ax three-reaction legs at all six temperatures SERIALLY.

Role:
    Serial twin of ``park3_ax3r_run_fixed_2026-10-29.py``.  That runner fans
    the legs out over a process pool; measured on this machine, six concurrent
    4.86 M-cell legs starve each other (each drops to ~0.15 core) while one leg
    alone holds ~0.85 core and ~35 steps/s, so serial gives the higher
    aggregate throughput and earlier first results.  Legs run cheapest-first so
    a finished temperature can be read while later legs are still stepping.
Callers:
    Manual experiment driver (2026-10-29 temperature sweep).  Comparison:
    ``scripts/experiments/park3_ax3r_compare.py --runs runs/park3_ax3r_2026-10-29
    --out tests/docs/experiments/park3_ax3r_2026-10-29``.

Usage:
    python scripts/experiments/park3_ax3r_run_serial_2026-10-29.py [CFG ...]
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import json
import os
import subprocess
import sys
import time
from pathlib import Path

# On this i7-1260P (4 P + 8 E logical CPUs) an unpinned leg measured 10.8 steps/s
# versus 20 steps/s pinned to logical CPUs 0-7 at High priority, so every leg is
# pinned from birth instead of trusting the OS scheduler.
P_CORES_MASK = 0x00FF
PIN_ON_WINDOWS = os.name == "nt"
_HIGH_PRIORITY_CLASS = 0x00000080
_ACCESS = 0x0200 | 0x1000  # PROCESS_SET_INFORMATION | PROCESS_QUERY_LIMITED_INFORMATION

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = [f"configs/park3_ax3r_2026-10-29/T{t}.yaml" for t in (879, 831, 783, 736, 688, 633)]

LOGDIR = ROOT / "runs" / "park3_ax3r_2026-10-29" / "LOG"
LOGDIR.mkdir(parents=True, exist_ok=True)

ENV = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PYTHONIOENCODING="utf-8",
           OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
           NUMEXPR_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1",
           TI_CPU_MULTI_THREAD="0", TI_CPU_MAX_NUM_THREADS="1")


def pin_child(pid: int) -> None:
    """Best-effort P-core pin + High priority for a freshly started leg."""
    if not PIN_ON_WINDOWS:
        return
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    handle = k32.OpenProcess(_ACCESS, False, pid)
    if not handle:
        print(f"  (pin skipped for pid {pid}: cannot open)", flush=True)
        return
    k32.SetProcessAffinityMask(wt.HANDLE(handle), ctypes.c_size_t(P_CORES_MASK))
    k32.SetPriorityClass(wt.HANDLE(handle), _HIGH_PRIORITY_CLASS)
    k32.CloseHandle(wt.HANDLE(handle))


def run_one(cfg: str) -> dict:
    name = Path(cfg).stem
    log = LOGDIR / f"{name}.log"
    rec = LOGDIR / f"{name}_exit.json"
    started = time.time()
    with log.open("w", encoding="utf-8", newline="\n") as out:
        proc = subprocess.Popen(
            [sys.executable, "-u", "-X", "utf8", "src/cli.py", "-c", str(ROOT / cfg)],
            cwd=str(ROOT), env=ENV, stdout=out, stderr=subprocess.STDOUT,
            encoding="utf-8")
        pin_child(proc.pid)
        returncode = proc.wait()
    record = {"name": name, "cfg": cfg, "returncode": returncode,
              "wall_seconds": time.time() - started, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    rec.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def main() -> int:
    cfgs = sys.argv[1:] or CONFIGS
    print(f"serial run: {len(cfgs)} legs, cheapest first", flush=True)
    records = []
    for i, cfg in enumerate(cfgs, 1):
        print(f"[{i}/{len(cfgs)}] start {cfg}", flush=True)
        rec = run_one(cfg)
        records.append(rec)
        print(f"[{i}/{len(cfgs)}] done  {json.dumps(rec)}", flush=True)
    ok = sum(1 for r in records if r["returncode"] == 0)
    print(f"DONE: {ok}/{len(records)} legs exited 0", flush=True)
    return 0 if ok == len(records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
