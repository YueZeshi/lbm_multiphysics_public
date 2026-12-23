"""Quantify per-step host<->device sync overhead of the ax AB pipeline.

The AB step issues ~8 kernels and ~7 ``ti.sync()`` calls per step (see
``_evolution._step_ab``).  On CUDA/Windows every sync is a full device
synchronisation, so for the small AX grids the step is likely sync/launch-bound
rather than compute-bound.  This script measures the same run with and without
the syncs (a no-op patch) to size that overhead - it is the evidence behind the
"reduce syncs / fuse kernels" optimisation, not a correctness experiment.

Usage:
    .venv/Scripts/python.exe scripts/bench_ax_sync_overhead.py [--arch gpu] [--steps 200]
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import taichi as ti  # noqa: E402


def build(arch, config, mode):
    from ruamel.yaml import YAML

    from LBM.run.runner import SimulationRunner

    with open(config, encoding="utf8") as f:
        cfg = YAML().load(f)
    cfg["basic"]["arch"] = arch
    logger = logging.getLogger("syncbench")
    logger.addHandler(logging.StreamHandler(sys.stdout))
    logger.setLevel(logging.WARNING)
    runner = SimulationRunner(cfg, logger)
    runner._load_all()
    lb = runner.lb
    runner._load_initial()
    lb.init_simulation()
    return lb


def timed(lb, steps):
    for _ in range(5):
        lb.step()
    ti.sync()
    t0 = time.perf_counter()
    for _ in range(steps):
        lb.step()
    ti.sync()
    return (time.perf_counter() - t0) / steps * 1e3


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="gpu")
    ap.add_argument("--config", default="configs/thick_particle_ax_dt5e4.yaml")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--mode", type=int, default=20)
    a = ap.parse_args()

    ti.init(arch=ti.cuda if a.arch == "gpu" else ti.cpu, default_fp=ti.f32,
            offline_cache=True,
            offline_cache_file_path=os.path.join(os.getcwd(), ".taichi_cache", "ticache"))
    lb = build(a.arch, a.config, a.mode)
    ref = timed(lb, a.steps)
    code_ok = bool(np.all(np.isfinite(lb.sp_S[1].to_numpy())))

    real_sync = ti.sync
    ti.sync = lambda *a_, **k_: None            # no-op: same-stream ordering holds
    try:
        nosync = timed(lb, a.steps)
    finally:
        ti.sync = real_sync

    print(f"arch={a.arch} config={a.config} mode={a.mode} steps={a.steps}")
    print(f"  with ti.sync()   : {ref:8.3f} ms/step")
    print(f"  without ti.sync(): {nosync:8.3f} ms/step")
    print(f"  sync overhead    : {ref - nosync:8.3f} ms/step "
          f"({(ref - nosync) / ref * 100:5.1f} % of the step)")
    print(f"  field finite after the no-sync run: {code_ok}")
