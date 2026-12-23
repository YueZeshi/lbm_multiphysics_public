"""Host-side fixed-cost budget of one step (microbenchmark).

Companion to `kernel_profile_step.py` (which side of the step is kernels) and
`host_hotpath_profile.py` (which Python function).  This one measures the
INDIVIDUAL fixed costs that a step pays regardless of grid size, so the
headroom can be sized before touching anything:

  * attribute access on the @ti.data_oriented solver (every `self.x` goes
    through the decorator's `__getattribute__`);
  * a device->host scalar read (`field[None]`);
  * `ti.sync()`;
  * an empty @ti.kernel launch, and a no-op launch over the grid;
  * `lb.step()` itself, for the ratio.

Usage:
    .venv/Scripts/python.exe scripts/bench/host_microbench.py --format 2d --reps 20000
"""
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
_3D_BC = {"left": "periodic", "right": "periodic", "down": "wall", "up": "wall",
          "forward": "wall", "back": "wall"}
_DEFAULT_GRID = {"2d": (256, 64, 1), "3d": (48, 48, 48), "ax": (64, 128, 1)}


@ti.kernel
def _empty_kernel():
    pass


def _micro(label, fn, reps):
    for _ in range(max(3, reps // 10)):
        fn()
    ti.sync()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    ti.sync()
    us = (time.perf_counter() - t0) / reps * 1e6
    print(f"MICRO {label:38s} {us:9.4f} us/call  ({reps} reps)")
    return us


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
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--reps", type=int, default=20000)
    a = ap.parse_args()
    dnx, dny, dnz = _DEFAULT_GRID[a.format]
    a.nx = a.nx or dnx
    a.ny = a.ny or dny
    a.nz = a.nz or dnz

    common = dict(dx=a.dx, dt=a.dt, viscosity=a.nu, arch="cpu", streaming="ab")
    if a.format == "2d":
        cfg = build_case(dim=2, nx=a.nx, ny=a.ny, name="mb2d",
                         bc=_2D_BC, body_force=[a.force, 0.0, 0.0], **common)
    elif a.format == "ax":
        cfg = build_case(dim=2, axisym=True, nx=a.nx, ny=a.ny, name="mbax",
                         bc=_AX_BC, body_force=[a.force, 0.0, 0.0], **common)
    else:
        cfg = build_case(dim=3, nx=a.nx, ny=a.ny, nz=a.nz, name="mb3d",
                         bc=_3D_BC, body_force=[a.force, 0.0, 0.0], **common)
    cfg["outputControl"]["vtk"]["interval"] = 1e9
    cfg["outputControl"]["log"]["interval"] = 1e9

    from LBM.run.runner import SimulationRunner

    logger = logging.getLogger("mb")
    logger.addHandler(logging.NullHandler())
    logger.setLevel(logging.WARNING)
    runner = SimulationRunner(cfg, logger)
    runner.mode = "verify"
    runner._load_all()
    lb = runner.lb
    runner._load_initial()
    lb.init_simulation()

    for _ in range(5):
        lb.step()
    ti.sync()
    t0 = time.perf_counter()
    for _ in range(a.steps):
        lb.step()
    ti.sync()
    step_us = (time.perf_counter() - t0) / a.steps * 1e6
    print(f"MICRO format={a.format} grid={a.nx}x{a.ny}"
          + (f"x{a.nz}" if a.format == "3d" else "")
          + f"  step = {step_us:.1f} us")
    print(f"MICRO {'-' * 60}")

    _micro("attr  lb.t", lambda: lb.t, a.reps)
    _micro("attr  lb.flow", lambda: lb.flow, a.reps)
    _micro("scalar read  lb.t[None]", lambda: lb.t[None], min(a.reps, 2000))
    _micro("ti.sync()", ti.sync, min(a.reps, 2000))
    _micro("empty @ti.kernel launch", _empty_kernel, min(a.reps, 2000))

    t_field = getattr(lb, "t", None)
    if t_field is not None:
        _micro("scalar WRITE  lb.t[None]=x",
               lambda: t_field.__setitem__(None, 0.0), min(a.reps, 2000))


if __name__ == "__main__":
    main()
