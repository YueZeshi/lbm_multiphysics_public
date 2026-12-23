# -*- coding: utf-8 -*-
"""Quick 2D DEM cost probe on this machine (CPU, single thread).

Measures the fused step kernel at a fixed field capacity of 1024 slots while
varying the ACTIVE particle count and the packing distance. The kernel loops
over capacity, so the fixed cost is visible; contact pairs add to it.

Run:
  .venv/Scripts/python.exe scripts/experiments/dem_perf_probe_2d_2026-12-01.py
"""
import json
import math
import os
import subprocess
import time
from pathlib import Path

for _name in (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "TI_CPU_MULTI_THREAD",
):
    os.environ.setdefault(_name, "1")

import numpy as np
import taichi as ti

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "tests/docs/experiments/dem_perf_probe_2d_2026-12-01.json"
CAPACITY = 1024
DT = 1e-5
RADIUS = 2.5e-4
DENSITY = 2500.0
WARMUP = 20
TIMED = 200

ti.init(arch=ti.cpu, default_fp=ti.f64, cpu_max_num_threads=1)
from DEM import DEMSystem  # noqa: E402


def git_short():
    out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                         capture_output=True, text=True, encoding="utf-8", errors="replace",
                         check=False)
    return out.stdout.strip() or "unknown"


def run(count, spacing_factor):
    spacing = spacing_factor * 2.0 * RADIUS
    side = int(math.ceil(math.sqrt(count)))
    domain = side * spacing + 2.0 * RADIUS
    system = DEMSystem(ndim=2, max_particles=CAPACITY, dt=DT, seed=0)
    system.set_material(restitution=0.5, friction=0.3, normal_stiffness=1e4)
    system.set_gravity(np.array([0.0, -9.81]))
    system.set_domain(np.zeros(2), np.full(2, domain))
    system.set_wall_bc("project")
    gx, gy = np.meshgrid(np.arange(side), np.arange(side))
    pos = np.column_stack([(gx.ravel() + 0.5) * spacing, (gy.ravel() + 0.5) * spacing])[:count]
    pos += RADIUS
    system.add_particles(pos=pos, vel=np.zeros_like(pos),
                         radius=np.full(count, RADIUS), density=DENSITY)
    system.step(WARMUP)
    t0 = time.perf_counter()
    system.step(TIMED)
    t1 = time.perf_counter()
    return {
        "active_particles": count,
        "spacing_over_diameter": spacing_factor,
        "substeps": system._substeps(),
        "ms_per_frame": (t1 - t0) * 1000.0 / TIMED,
    }


def main():
    rows = []
    for factor, label in ((4.0, "sparse"), (1.0, "contacting")):
        for count in (1, 120, 400, 1024):
            row = run(count, factor)
            row["layout"] = label
            rows.append(row)
            print(f"{label:11s} N={count:4d}  {row['ms_per_frame']:8.3f} ms/frame  substeps={row['substeps']}")
    payload = {
        "commit": git_short(),
        "machine": "current workspace host, Windows, Taichi 1.7.4 CPU x64, f64, 1 thread",
        "note": "capacity fixed at 1024; the fused kernel loops over capacity, not active count",
        "rows": rows,
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
