"""Unit costs of the ax host budget -- median of repeated passes.

Contamination control: the first version of this probe ran while a solver
profiling job was still executing and read ~2x high on the kernel-call rows.
This version runs every row in 3 interleaved passes and prints the median of
the three, plus the spread, so a contaminated or thermally-noisy machine is
visible in the output instead of being baked into a single number.

Usage:
    python scripts/experiments/ax_host_unit_cost.py [--threads N] [--reps N]
"""

from __future__ import annotations

import argparse
import statistics
import time

import taichi as ti


def measure(fn, n: int) -> float:
    fn()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t0) / n * 1e6


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--reps", type=int, default=8000)
    ap.add_argument("--passes", type=int, default=3)
    args = ap.parse_args()

    ti.init(arch=ti.cpu, cpu_max_num_threads=args.threads)
    n = args.reps

    sc = ti.field(ti.f32, shape=())
    small = ti.field(ti.f32, shape=(4, 4))
    big = ti.field(ti.f32, shape=(41, 600))

    @ti.kernel
    def one_serial():
        small[0, 0] = 1.0

    @ti.kernel
    def serial_plus_grid_small():
        small[0, 0] = 1.0
        for i, j in small:  # noqa: B007
            small[i, j] = small[i, j] + 1.0

    @ti.kernel
    def serial_plus_grid_big():
        small[0, 0] = 1.0
        for i, j in big:  # noqa: B007
            big[i, j] = big[i, j] + 1.0

    rows = {
        "python read  field[None]": (lambda: sc[None], n),
        "python write field[None]": (lambda: sc.__setitem__(None, 1.0), n),
        "kernel call, 1 serial task": (one_serial, n),
        "kernel call, + parallel grid (4x4)": (serial_plus_grid_small, n // 4),
        "kernel call, + parallel grid (41x600)": (serial_plus_grid_big, n // 8),
        "python lambda no-op (floor)": (lambda: None, n),
    }

    results: dict[str, list[float]] = {k: [] for k in rows}
    for _ in range(args.passes):
        for label, (fn, reps) in rows.items():
            results[label].append(measure(fn, reps))

    print(f"threads={args.threads}  arch=x64  reps={n}  passes={args.passes}")
    print(f"{'operation':<40}{'median':>10}{'min':>10}{'max':>10}")
    print("-" * 70)
    for label in rows:
        vals = results[label]
        print(
            f"{label:<40}{statistics.median(vals):>10.2f}"
            f"{min(vals):>10.2f}{max(vals):>10.2f}"
        )
    print()
    med = {k: statistics.median(v) for k, v in results.items()}
    print(
        "derived: parallel-task cost (4x4)   = "
        f"{med['kernel call, + parallel grid (4x4)'] - med['kernel call, 1 serial task']:.2f} us"
    )
    print(
        "derived: extra work at 41x600 grid = "
        f"{med['kernel call, + parallel grid (41x600)'] - med['kernel call, + parallel grid (4x4)']:.2f} us"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
