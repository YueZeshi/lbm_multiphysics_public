"""Benchmark: per-BC-model JIT compile cost (bchandler 待办 ②的数据支撑).

Measures, per boundary_condition_model, the first-step wall time (dominated by
Taichi JIT of the boundary kernel + pipeline) and the steady-state step time.
The first solver pays the full pipeline JIT; subsequent models isolate their
own boundary-kernel JIT (flow/scalar kernels are process-cached).
"""
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")

import taichi as ti

ti.init(arch=ti.cpu, default_fp=ti.f32)

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import BC_MODEL

MODELS = [
    ("NEE", BC_MODEL.NEE),
    ("NEBB", BC_MODEL.NEBB),
    ("ES", BC_MODEL.ES),
    ("REGULARIZED", BC_MODEL.REGULARIZED),
    ("BOUZIDI", BC_MODEL.BOUZIDI),
]

print(f"{'model':<14}{'step1 JIT (s)':>14}{'steady ms/step':>16}")
for name, model in MODELS:
    s = LBM2DSolver(X=0.05, Y=0.025, dx=0.0025, dt=0.001, name=f"bench_bc_{name}")
    s.set_viscosity(1e-5)
    s.boundary_condition_model = model
    s.init_simulation()
    t0 = time.perf_counter()
    s.step()
    t1 = time.perf_counter()
    s.step()
    t2 = time.perf_counter()
    n = 8
    t3 = time.perf_counter()
    for _ in range(n):
        s.step()
    t4 = time.perf_counter()
    print(f"{name:<14}{t1 - t0:>14.2f}{(t4 - t3) / n * 1e3:>16.2f}")
