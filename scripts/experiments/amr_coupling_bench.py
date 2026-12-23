#!/usr/bin/env python3
"""Wall-clock probe for the fixed-grid AMR coarse/fine coupling on CPU.

The 2D solver step itself is already covered by the GPU-host-bound ledger
(docs/dev/gpu-optimization-iteration-guide.md §4.7). This probe isolates the
AMR orchestration cost: host round trips and per-interface Python loops that
run once per coarse step in addition to the two levels' own solver steps.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import taichi as ti

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
ti.init(arch=ti.cpu, cpu_max_num_threads=1, debug=False)

from LBM.amr import FixedAMR2D, RefinementRegion  # noqa: E402
from LBM.util.flag import BC_FLOW


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    amr = FixedAMR2D(
        X=0.128, Y=0.064, dx=0.001, dt=0.001,
        regions=(RefinementRegion(40, 80, 15, 49),),
        r=2, halo=1, bcs=(BC_FLOW.periodic,) * 4,
        viscosity=1e-5,
    )
    amr.init_simulation()
    amr.set_uniform_flow(rho=1.0, ux=0.02, uy=0.005)
    for _ in range(args.warmup):
        amr.step(1)
    m0 = amr.mass()
    t0 = time.perf_counter()
    amr.step(args.steps)
    elapsed = time.perf_counter() - t0
    report = {
        "tree": "see git rev-parse HEAD",
        "backend": "taichi.cpu, cpu_max_num_threads=1",
        "coarse_grid": [128, 64],
        "patch": [40, 80, 15, 49],
        "r": 2,
        "warmup_steps": args.warmup,
        "timed_coarse_steps": args.steps,
        "wall_s": round(elapsed, 6),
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
