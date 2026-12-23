"""Per-kernel breakdown of one solver step (Taichi kernel profiler).

Answers "where does the per-step wall time actually go" with the runtime's own
instrument rather than by reading the pipeline: the Taichi kernel profiler
attributes device time per kernel, so the counts also expose how many launches
one step issues.

The profiler is injected through a `ti.init` wrapper because the config loader
owns the `ti.init` call (it does `ti.reset()` first, so pre-setting flags on a
different init would be wiped).

Usage:
    .venv/Scripts/python.exe scripts/bench/kernel_profile_step.py --format 2d --steps 50
    .venv/Scripts/python.exe scripts/bench/kernel_profile_step.py --format ax --thermal --steps 50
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

_init_orig = ti.init


def _init_profiled(*args, **kwargs):
    kwargs["kernel_profiler"] = True
    return _init_orig(*args, **kwargs)


ti.init = _init_profiled  # the loader resolves ti.init at call time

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
        cfg = build_case(dim=2, nx=a.nx, ny=a.ny, name="prof2d",
                         bc=_2D_BC, body_force=[a.force, 0.0, 0.0], **common)
    elif a.format == "ax":
        cfg = build_case(dim=2, axisym=True, nx=a.nx, ny=a.ny, name="profax",
                         bc=_AX_BC, body_force=[a.force, 0.0, 0.0], **common)
    else:
        cfg = build_case(dim=3, nx=a.nx, ny=a.ny, nz=a.nz, name="prof3d",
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
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--top", type=int, default=25)
    a = ap.parse_args()
    dnx, dny, dnz = _DEFAULT_GRID[a.format]
    a.nx = a.nx or dnx
    a.ny = a.ny or dny
    a.nz = a.nz or dnz

    cfg = make_config(a)
    from LBM.run.runner import SimulationRunner

    logger = logging.getLogger("prof")
    logger.addHandler(logging.NullHandler())
    logger.setLevel(logging.WARNING)
    runner = SimulationRunner(cfg, logger)
    runner.mode = "verify"
    runner._load_all()
    lb = runner.lb
    runner._load_initial()
    lb.init_simulation()

    for _ in range(a.warmup):
        lb.step()
    ti.sync()
    try:
        ti.profiler.clear_kernel_profiler_info()
    except Exception:  # noqa: BLE001
        pass
    t0 = time.perf_counter()
    for _ in range(a.steps):
        lb.step()
    ti.sync()
    total = time.perf_counter() - t0
    print(f"PROFILE format={a.format} steps={a.steps} total_ms/step={total / a.steps * 1e3:.4f}")
    print("PROFILE --- kernel table (self time) ---")
    if hasattr(ti.profiler, "print_kernel_profiler_info"):
        ti.profiler.print_kernel_profiler_info()
    try:
        records = ti.profiler.query_kernel_profiler_info()
        rows = []
        for name, rec in records.items():
            rows.append((getattr(rec, "total_time", 0.0), getattr(rec, "count", 0), name))
        rows.sort(reverse=True)
        for tt, cnt, name in rows[: a.top]:
            print(f"PROFILE   {tt:10.4f} ms total  {cnt:7d} calls  {tt / max(cnt, 1):9.4f} ms/call  {name}")
    except Exception as exc:  # noqa: BLE001
        print(f"PROFILE   query failed: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
