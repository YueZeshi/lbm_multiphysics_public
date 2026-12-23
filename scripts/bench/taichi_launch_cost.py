"""Standalone Taichi cost floor: kernel launch, scalar RMW, and thread scaling.

No LBM code involved.  Answers three questions the solver benchmarks raised:
  1. what does a bare kernel launch cost on this Taichi/x64 build;
  2. what does a device scalar read cost;
  3. does the x64 backend actually parallelise a dense range-for here?

NOTE: no `from __future__ import annotations` -- it turns the kernel parameter
annotations into strings, which Taichi's extract_arguments() cannot resolve.
"""
import os
import time

import taichi as ti

ti.init(arch=ti.cpu)
cfg = ti.lang.impl.current_cfg()
print(f"TILAUNCH cfg.cpu_max_num_threads={cfg.cpu_max_num_threads} "
      f"async_mode={getattr(cfg, 'async_mode', '?')} cpu_count={os.cpu_count()}")

N = 110592
f1 = ti.field(float, shape=(N,))
o1 = ti.field(float, shape=(N,))
s0 = ti.field(float, shape=())


@ti.kernel
def k_empty():
    pass


@ti.kernel
def k_scalar_rmw():
    s0[None] += 1.0


@ti.kernel
def k_grid_light():
    for i in f1:
        o1[i] = f1[i] * 2.0


@ti.kernel
def k_grid_heavy():
    for i in f1:
        x = f1[i]
        acc = 0.0
        for k in ti.static(range(19)):
            acc += x * (1.0 + 0.1 * k) - acc * 0.01
        o1[i] = acc


for _ in range(20):
    k_empty()
    k_scalar_rmw()
    k_grid_light()
    k_grid_heavy()
ti.sync()


def timeit(label, fn, n=2000):
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    ti.sync()
    us = (time.perf_counter() - t0) / n * 1e6
    print(f"TILAUNCH {label:30s} {us:10.3f} us/call")
    return us


timeit("empty kernel", k_empty)
timeit("scalar field RMW kernel", k_scalar_rmw)
timeit("grid light (110k cells, 1 mul)", k_grid_light)
timeit("grid heavy (110k x 19 FLOP-chain)", k_grid_heavy, 200)
timeit("scalar read s0[None]", lambda: s0[None], 5000)
timeit("f1.to_numpy() (110k)", lambda: f1.to_numpy(), 100)
