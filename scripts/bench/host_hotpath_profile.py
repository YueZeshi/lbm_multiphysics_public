"""Python (host-path) breakdown of one solver step, via cProfile.

Motivation: the Taichi kernel profiler shows that for the small/medium grids the
CPU step spends most of its wall time OUTSIDE the kernels (2D: ~0.40 ms of
kernels inside 1.22 ms/step; ax: ~0.32 of 1.29).  That makes the host path -- the
per-step Python glue, device->host scalar reads and per-launch overhead -- the
optimisation target, so this script attributes it per function.

Usage:
    .venv/Scripts/python.exe scripts/bench/host_hotpath_profile.py --format 2d --steps 200
"""
from __future__ import annotations

import argparse
import cProfile
import io
import logging
import os
import pstats
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, REPO)

from LBM.config._case_factory import build_case  # noqa: E402

_AX_BC = {"left": "symmetric", "right": "wall", "up": "periodic", "down": "periodic"}
_2D_BC = {"left": "periodic", "right": "periodic", "down": "wall", "up": "wall"}
_3D_BC = {"left": "periodic", "right": "periodic", "down": "wall", "up": "wall",
          "forward": "wall", "back": "wall"}
_DEFAULT_GRID = {"2d": (256, 64, 1), "3d": (48, 48, 48), "ax": (64, 128, 1)}


def make_config(a):
    common = dict(dx=a.dx, dt=a.dt, viscosity=a.nu, arch="cpu",
                  temperature=a.thermal, chemistry=a.chem,
                  streaming=a.streaming, collision=a.collision)
    if a.format == "2d":
        cfg = build_case(dim=2, nx=a.nx, ny=a.ny, name="hp2d",
                         bc=_2D_BC, body_force=[a.force, 0.0, 0.0], **common)
    elif a.format == "ax":
        cfg = build_case(dim=2, axisym=True, nx=a.nx, ny=a.ny, name="hpax",
                         bc=_AX_BC, body_force=[a.force, 0.0, 0.0], **common)
    else:
        cfg = build_case(dim=3, nx=a.nx, ny=a.ny, nz=a.nz, name="hp3d",
                         bc=_3D_BC, body_force=[a.force, 0.0, 0.0], **common)
    cfg["outputControl"]["vtk"]["interval"] = 1e9
    cfg["outputControl"]["log"]["interval"] = 1e9
    return cfg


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
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--rows", type=int, default=30)
    a = ap.parse_args()
    dnx, dny, dnz = _DEFAULT_GRID[a.format]
    a.nx = a.nx or dnx
    a.ny = a.ny or dny
    a.nz = a.nz or dnz

    cfg = make_config(a)
    from LBM.run.runner import SimulationRunner

    logger = logging.getLogger("hp")
    logger.addHandler(logging.NullHandler())
    logger.setLevel(logging.WARNING)
    runner = SimulationRunner(cfg, logger)
    runner.mode = "verify"
    runner._load_all()
    lb = runner.lb
    runner._load_initial()
    lb.init_simulation()

    import taichi as ti
    for _ in range(5):
        lb.step()
    ti.sync()

    baseline_t0 = time.perf_counter()
    for _ in range(a.steps):
        lb.step()
    ti.sync()
    baseline = (time.perf_counter() - baseline_t0) / a.steps * 1e3

    pr = cProfile.Profile()
    pr.enable()
    for _ in range(a.steps):
        lb.step()
    ti.sync()
    pr.disable()

    print(f"HOSTPROFILE format={a.format} steps={a.steps} wall_ms/step={baseline:.4f}")
    buf = io.StringIO()
    st = pstats.Stats(pr, stream=buf)
    st.sort_stats("tottime").print_stats(a.rows)
    for line in buf.getvalue().splitlines():
        print("HP " + line)


if __name__ == "__main__":
    main()
