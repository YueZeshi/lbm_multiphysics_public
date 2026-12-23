"""Measure the per-kernel-launch cost on this machine.

Role:
    Host-side probe that sizes the ceiling of "merge the small kernels" work:
    if one launch costs X microseconds, dropping k launches per step saves k*X.
Callers:
    scripts/experiments/ax_launch_overhead.py --arch cuda

The two arms run the SAME total work in one field sweep; the split arm pays N
extra launches over the same data, so the difference divided by (N - 1) is the
launch cost. Nothing here touches the solver.
"""
import argparse
import json
import pathlib
import statistics
import time

import taichi as ti

N = 1024 * 1024


def build(arch):
    ti.init(arch=arch, log_level=ti.WARN, offline_cache=True)


def run(arch, n_kernels, repeats):
    build(arch)
    a = ti.field(float, shape=N)
    a.fill(1.0)
    chunk = N // n_kernels

    @ti.kernel
    def one(lo: ti.i32, hi: ti.i32):
        for i in range(lo, hi):
            a[i] += 1.0

    def sweep(n):
        for k in range(n):
            one(k * chunk, (k + 1) * chunk)

    sweep(n_kernels)  # warm up / JIT
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        sweep(n_kernels)
        ti.sync()
        times.append((time.perf_counter() - t0) * 1e6)
    return statistics.median(times)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--out")
    args = ap.parse_args()
    arch = ti.cuda if args.arch == "cuda" else ti.cpu
    arm1 = run(arch, 1, args.repeats)
    arm16 = run(arch, 16, args.repeats)
    per_launch = (arm16 - arm1) / 15.0
    report = {
        "arch_requested": args.arch,
        "elements": N,
        "one_launch_us": round(arm1, 3),
        "sixteen_launches_us": round(arm16, 3),
        "per_launch_us": round(per_launch, 3),
        "repeats": args.repeats,
        "note": "Same sweep work; the split arm pays 15 extra launches.",
    }
    print(json.dumps(report, indent=2))
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
