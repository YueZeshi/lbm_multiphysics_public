"""Is the Taichi x64 range-for actually running in parallel here?

The earlier sweeps worked at 110k cells, where the ~90 us launch floor masks the
compute (a 19-FLOP chain over 110k cells costs ~130 us of actual work).  This
test uses a workload large enough (2M cells x 64 FLOP) that the compute dominates
launch overhead by >10x, so a missing thread pool cannot hide behind it.  It also
tries an explicit `ti.loop_config(parallelize=N)`.

Usage:
    .venv/Scripts/python.exe scripts/bench/taichi_parallel_check.py
"""
import time

import taichi as ti

N = 2_000_000
INNER = 64


def measure(label, threads, use_loop_config):
    ti.reset()
    ti.init(arch=ti.cpu, cpu_max_num_threads=threads)
    f = ti.field(float, shape=(N,))
    o = ti.field(float, shape=(N,))
    f.fill(1.0)

    @ti.kernel
    def heavy():
        for i in f:
            if use_loop_config:
                pass
            x = f[i]
            acc = 0.0
            for k in ti.static(range(INNER)):
                acc = acc * 0.999 + x * (1.0 + 0.001 * k)
            o[i] = acc

    @ti.kernel
    def heavy_par():
        ti.loop_config(parallelize=16)
        for i in f:
            x = f[i]
            acc = 0.0
            for k in ti.static(range(INNER)):
                acc = acc * 0.999 + x * (1.0 + 0.001 * k)
            o[i] = acc

    kern = heavy_par if use_loop_config else heavy
    for _ in range(3):
        kern()
    ti.sync()
    t0 = time.perf_counter()
    for _ in range(5):
        kern()
    ti.sync()
    ms = (time.perf_counter() - t0) / 5 * 1e3
    gflop = N * INNER * 2 / (ms * 1e-3) / 1e9
    print(f"PARALLEL {label:38s} {ms:8.2f} ms/launch   {gflop:8.2f} GFLOP/s")


measure("threads=1 default loop", 1, False)
measure("threads=16 default loop", 16, False)
measure("threads=16 loop_config(parallelize=16)", 16, True)
measure("threads=1 loop_config(parallelize=16)", 1, True)
