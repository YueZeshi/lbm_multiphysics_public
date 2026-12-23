"""Per-step wall-clock cost of the three solvers (2D plane / 3D / ax).

One format per process: the config loader calls `ti.init()` once and Taichi
cannot be re-initialised inside the same interpreter (repo rule: "门按模块分进程").

The fixture is intentionally minimal — periodic driving with a body force so the
kernels stay active — because the point is the PER-STEP COST, not a physics
number. Physics validation is `scripts/bench/benchmark_suite.py`'s job.

Two timings are reported:
  host_ms : wall time of the bare `lb.step()` loop (kernel submission / Python
            host path).  On CPU this also includes whatever the runtime executes
            inline before returning.
  total_ms: same loop plus the trailing `ti.sync()` (adds the device tail).
  host_share = host_ms / total_ms.  A value near 1.0 means the step is host- or
  launch-bound; well below 1.0 means device-compute-bound.

Usage (run one format per process):
    .venv/Scripts/python.exe scripts/bench/three_format_step_bench.py --format 2d
    .venv/Scripts/python.exe scripts/bench/three_format_step_bench.py --format 3d --thermal
    .venv/Scripts/python.exe scripts/bench/three_format_step_bench.py --format ax --chem
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, REPO)

import taichi as ti  # noqa: E402

from LBM.config._case_factory import build_case  # noqa: E402

_AX_BC = {"left": "symmetric", "right": "wall", "up": "periodic", "down": "periodic"}
_2D_BC = {"left": "periodic", "right": "periodic", "down": "wall", "up": "wall"}
# left=inlet + periodic y is the ONLY branch that reaches LBM2D's per-step
# host loop `for j in range(ny): rho[0, j, 0] = 1.0` (_evolution.py)
_2D_BC_INLET = {"left": "inlet", "right": "outlet", "down": "periodic", "up": "periodic"}
_3D_BC = {"left": "periodic", "right": "periodic", "down": "wall", "up": "wall",
          "forward": "wall", "back": "wall"}

_DEFAULT_GRID = {"2d": (256, 64, 1), "3d": (48, 48, 48), "ax": (64, 128, 1)}


def make_config(a):
    common = dict(dx=a.dx, dt=a.dt, viscosity=a.nu, arch="cpu",
                  temperature=a.thermal, chemistry=a.chem,
                  streaming=a.streaming, collision=a.collision)
    if a.format == "2d":
        bc2d = _2D_BC_INLET if a.bc_set == "inlet_periodic" else _2D_BC
        cfg = build_case(dim=2, nx=a.nx, ny=a.ny, name="bench2d",
                         bc=bc2d, body_force=[a.force, 0.0, 0.0],
                         inlet_velocity=[0.01, 0.0, 0.0], **common)
    elif a.format == "ax":
        cfg = build_case(dim=2, axisym=True, nx=a.nx, ny=a.ny, name="benchax",
                         bc=_AX_BC, body_force=[a.force, 0.0, 0.0], **common)
    else:
        cfg = build_case(dim=3, nx=a.nx, ny=a.ny, nz=a.nz, name="bench3d",
                         bc=_3D_BC, body_force=[a.force, 0.0, 0.0], **common)
    # No output side effects: this is a timing fixture.
    cfg["outputControl"]["vtk"]["interval"] = 1e9
    cfg["outputControl"]["log"]["interval"] = 1e9
    return cfg


def build(cfg):
    from LBM.run.runner import SimulationRunner

    logger = logging.getLogger("bench")
    logger.addHandler(logging.NullHandler())
    logger.setLevel(logging.WARNING)
    runner = SimulationRunner(cfg, logger)
    # ``run()`` is what normally sets the mode; we drive the steps ourselves.
    # ``verify`` keeps the output intervals suppressed.
    runner.mode = "verify"
    runner._load_all()
    lb = runner.lb
    runner._load_initial()
    lb.init_simulation()
    return lb


def cells_of(lb, fmt):
    if fmt == "ax":
        return int(lb.nr) * int(lb.nz)
    nx = int(getattr(lb, "nx"))
    ny = int(getattr(lb, "ny"))
    nz = int(getattr(lb, "nz", 1))
    return nx * ny * (nz if fmt == "3d" else 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--format", required=True, choices=["2d", "3d", "ax"])
    ap.add_argument("--nx", type=int, default=0)
    ap.add_argument("--ny", type=int, default=0)
    ap.add_argument("--nz", type=int, default=0)
    ap.add_argument("--dx", type=float, default=1e-3)
    ap.add_argument("--dt", type=float, default=1e-4)
    ap.add_argument("--nu", type=float, default=1e-5)
    ap.add_argument("--force", type=float, default=1e-6)
    ap.add_argument("--streaming", default="ab", choices=["ab", "aa", "slbm"])
    ap.add_argument("--collision", default="bgk", choices=["bgk", "mrt"])
    ap.add_argument("--thermal", action="store_true")
    ap.add_argument("--chem", action="store_true")
    ap.add_argument("--bc-set", default="closed", choices=["closed", "inlet_periodic"])
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=5)
    a = ap.parse_args()

    dnx, dny, dnz = _DEFAULT_GRID[a.format]
    a.nx = a.nx or dnx
    a.ny = a.ny or dny
    a.nz = a.nz or dnz
    if a.format == "3d" and a.nz == 1:
        a.nz = dnz

    cfg = make_config(a)
    t_build0 = time.perf_counter()
    lb = build(cfg)
    t_build = time.perf_counter() - t_build0
    for _ in range(a.warmup):
        lb.step()
    ti.sync()

    t0 = time.perf_counter()
    for _ in range(a.steps):
        lb.step()
    host = time.perf_counter() - t0
    ti.sync()
    total = time.perf_counter() - t0

    n = cells_of(lb, a.format)
    tag = f"{a.format}/{a.streaming}/{a.collision}"
    if a.thermal:
        tag += "+T"
    if a.chem:
        tag += "+C"
    print(f"BENCH format={tag} grid={a.nx}x{a.ny}" + (f"x{a.nz}" if a.format == "3d" else "")
          + f" cells={n} steps={a.steps}")
    print(f"BENCH   build_incl_JIT = {t_build:8.2f} s")
    print(f"BENCH   host_ms/step   = {host / a.steps * 1e3:8.4f}")
    print(f"BENCH   total_ms/step  = {total / a.steps * 1e3:8.4f}")
    print(f"BENCH   host_share     = {host / total:8.4f}")
    print(f"BENCH   MLUPS          = {n * a.steps / total / 1e6:8.4f}")

    # Activity self-check: a dead fixture would time the same as an active one.
    try:
        import numpy as np
        v = getattr(lb, "v", None)
        if v is not None:
            arr = v.to_numpy()
            print(f"BENCH   |v|max         = {float(np.abs(arr).max()):.6e}"
                  f"  finite={bool(np.all(np.isfinite(arr)))}")
    except Exception as exc:  # noqa: BLE001
        print(f"BENCH   |v| check skipped ({type(exc).__name__})")


if __name__ == "__main__":
    main()
