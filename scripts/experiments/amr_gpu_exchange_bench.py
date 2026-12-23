#!/usr/bin/env python3
"""A/B wall-clock probe for AMR coupling with CPU and GPU Taichi backends.

Role:
    Runs the same static two-level fixed-grid AMR case on a chosen Taichi
    backend and reports wall clock per coarse step. The baseline tree uses
    host DDF round trips in the coupling; the current tree uses cached Taichi
    kernels. Not a gate; read the JSON output.
Callers:
    Human operators via ``.venv/Scripts/python.exe scripts/experiments/amr_gpu_exchange_bench.py``.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import taichi as ti

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=("cpu", "gpu"), default="cpu")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    ti.init(arch=ti.cpu if args.arch == "cpu" else ti.gpu, cpu_max_num_threads=1)

    from LBM.amr import FixedAMR2D, RefinementRegion  # noqa: E402
    from LBM.util.flag import BC_FLOW  # noqa: E402

    amr = FixedAMR2D(
        X=0.128, Y=0.064, dx=0.001, dt=0.001,
        regions=(RefinementRegion(40, 80, 15, 49),),
        r=2, halo=1, bcs=(BC_FLOW.periodic,) * 4,
        viscosity=1e-5,
    )
    amr.init_simulation()
    amr.set_uniform_flow(rho=1.0, ux=0.02, uy=0.005)
    import time

    for _ in range(args.warmup):
        amr.step(1)
    m0 = amr.mass()
    t0 = time.perf_counter()
    amr.step(args.steps)
    elapsed = time.perf_counter() - t0
    report = {
        "arch": args.arch,
        "tree": str(ROOT),
        "coarse_grid": [128, 64],
        "patch": [40, 80, 15, 49],
        "r": 2,
        "warmup_steps": args.warmup,
        "timed_coarse_steps": args.steps,
        "ms_per_coarse_step": round(1000.0 * elapsed / args.steps, 4),
        "mass_drift": float(amr.mass() / m0 - 1.0),
        "finite": bool(np.isfinite(amr._read_coarse_f()).all()),
    }
    print(json.dumps(report, indent=2))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)


if __name__ == "__main__":
    main()
