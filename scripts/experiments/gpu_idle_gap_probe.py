"""Measure whether the GPU ever frees long enough for a settle-gated A/B.

Role:
    Poll ``nvidia-smi`` compute-app PIDs for a window and report the longest
    continuous idle run plus idle fraction. Read-only: never builds a CUDA
    context, so it cannot itself disturb a running job or reset another
    job's settle timer.

Callers:
    docs/devlog/2026-12/2026-12-06.md (operational blocker for queued A/Bs);
    invoked manually, no automated caller.

Why:
    The queued merge/SLBM/ax A/B jobs gate on ``--settle-seconds 60``: they
    fire only after 60 s of continuous GPU idle. If an external long run
    leaves gaps shorter than that, the jobs can never fire and waiting for
    readings is futile. This probe answers that question with data instead
    of guesswork.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import time
from datetime import datetime, timezone

REPO = pathlib.Path(__file__).resolve().parents[2]


def compute_pids():
    r = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
        capture_output=True, text=True,
    )
    # A WDDM "[N/A]" entry is a stale marker, not a live compute PID.
    return parse_compute_pids(r.stdout)


def settle_achievable(longest_idle_s, threshold_s):
    """Pure verdict: is a settle gate satisfiable given the longest gap?"""
    return (longest_idle_s is not None and threshold_s > 0
            and longest_idle_s >= threshold_s)


def parse_compute_pids(csv_text):
    """Parse nvidia-smi --query-compute-apps csv; WDDM '[N/A]' is stale."""
    return [x.strip() for x in csv_text.splitlines()
            if x.strip() and x.strip() not in ("N/A", "[N/A]")]


def measure(window_s, interval_s):
    samples = []
    t0 = time.monotonic()
    while time.monotonic() - t0 < window_s:
        samples.append((time.monotonic(), bool(compute_pids())))
        time.sleep(interval_s)

    best = idle_start = None
    for ts, busy in samples:
        if not busy and idle_start is None:
            idle_start = ts
        elif busy and idle_start is not None:
            gap = ts - idle_start
            best = gap if best is None else max(best, gap)
            idle_start = None
    if idle_start is not None and samples:
        gap = samples[-1][0] - idle_start
        best = gap if best is None else max(best, gap)

    idle_frac = (sum(1 for _, busy in samples if not busy) / len(samples)
                 if samples else 0.0)
    return {
        "kind": "gpu_idle_gap_probe",
        "window_s": window_s,
        "interval_s": interval_s,
        "samples": len(samples),
        "idle_fraction": round(idle_frac, 4),
        "longest_continuous_idle_s": (round(best, 1) if best is not None else None),
        "ended_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=float, default=240.0)
    ap.add_argument("--interval", type=float, default=2.0)
    ap.add_argument("--settle-threshold", type=float, default=60.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rep = measure(args.window, args.interval)
    rep["settle_threshold_s"] = args.settle_threshold
    rep["settle_achievable"] = settle_achievable(
        rep["longest_continuous_idle_s"], args.settle_threshold)
    pathlib.Path(args.out).write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
