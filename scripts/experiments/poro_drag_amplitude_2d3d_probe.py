"""Porous-drag amplitude ladder, 2D vs 3D, all four `poro_model` lanes.

What it checks (correctness, not smoke)
---------------------------------------
Every lane is a *force law*. On a fully periodic uniform porous box the steady state
must be the root of that law::

    ERGUN / SPHERICAL : F = (eps*nu/perm)*u + beta*u^2
    DARCY             : F = eps*nu*Dc*u
    DARCY_HIGH        : F = eps*nu*Dc*u          (implicit lane, same closure)
    DARCYFORCHHEIMER  : F = eps*nu*Dc*u + eps*Fc*u^2

with, in both formats,

    perm = eps^3 / (1.000001 - eps)^2
    beta = 1.75 / sqrt(150 * eps * perm)

Two things this can catch that the existing ladders cannot:

* **2D vs 3D divergence (R13).** The ladders pin DARCY/DFC separately per format,
  each against its own numbers, so a format-specific factor stays invisible.
  Here the two formats face the identical fixture and the same closed form.
* **A second drag application.** 3D `_ab_macro_flow_sparse` divides v by the
  analytic implicit factor for SPHERICAL / DFC *after* the Guo force already
  applied the same drag; 2D removed that division entirely. If the division is a
  double count, 3D lands below its own closed form while 2D lands on it.

The closure is evaluated with the force law as WRITTEN in `darcy_force`, so a
deviation is a channel/bookkeeping defect, not a disagreement about physics.

Run: python scripts/experiments/poro_drag_amplitude_2d3d_probe.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import taichi as ti  # noqa: E402

from LBM.util.flag import (  # noqa: E402
    BC_FLOW,
    COLLISION_MODEL,
    PORO_MODEL,
    STREAMING_MODEL,
)

EPS = 0.5
NU = 0.0375
FX = 1.0e-4
K = 2.0        # 1/m^2, DARCY / DARCY_HIGH
FC = 2.0       # Forchheimer
STEPS = 6000

NX, NY, NZ = 12, 8, 8


def _perm(eps: float) -> float:
    return eps**3 / (1.000001 - eps) ** 2


def _u_ergun() -> float:
    perm = _perm(EPS)
    beta = 1.75 / math.sqrt(150.0 * EPS * perm)
    b = EPS * NU / perm
    return (-b + math.sqrt(b * b + 4.0 * beta * FX)) / (2.0 * beta)


def _u_darcy() -> float:
    return FX / (EPS * NU * K)


def _u_forchheimer() -> float:
    b = EPS * NU * K
    c = EPS * FC
    return (-b + math.sqrt(b * b + 4.0 * c * FX)) / (2.0 * c)


CLOSURE = {
    "ergun": (_u_ergun, _u_ergun),        # (2D expected, 3D expected)
    "darcy": (_u_darcy, _u_darcy),
    "darcy-high": (_u_darcy, _u_darcy),
    "darcyforchheimer": (_u_forchheimer, _u_forchheimer),
}


def _run_2d(lane: str) -> float:
    from LBM.LBM2D import LBM2DSolver

    s = LBM2DSolver(float(NX), float(NY), 1.0, 1.0, 1.0, f"probe2d_{lane}",
                    isThermal=False, isChemical=False, isPoro=True,
                    streaming_model=STREAMING_MODEL.AB,
                    collision_model=COLLISION_MODEL.BGK)
    s._allocate_fields()
    for face in range(4):
        s.set_BC(face, BC_FLOW.periodic)
    s.set_viscosity(NU)
    mask = np.ones((NX, NY), dtype=np.float32)[..., None]
    if lane == "ergun":
        s.poro_model = 0  # PORO_MODEL.SPHERICAL (default); force reads perm(eps)
    elif lane == "ergun-model":
        # `porousMedia.model: ergun` — 2D folds ERGUN into the SPHERICAL branch.
        s.poro_model = PORO_MODEL.ERGUN
    elif lane == "darcy":
        s.set_poro_Darcy(mask, K)
    elif lane == "darcy-high":
        s.set_poro_Darcy_high(mask, K)
    else:
        s.set_poro_Darcy_Forchheimer(mask, K, FC)
    s.ext_f[None] = [FX, 0.0, 0.0]
    s.init_simulation()
    s.solid.fill(EPS)
    s.init_simulation()
    for _ in range(STEPS):
        s.step()
    v = s.v.to_numpy()
    assert np.all(np.isfinite(v)), f"2D {lane}: NaN"
    return float(v[..., 0].mean())


def _run_3d(lane: str) -> float:
    from LBM.LBM3D import LBM3DSolver

    s = LBM3DSolver(float(NX), float(NY), float(NZ), 1.0, 1.0, f"probe3d_{lane}",
                    isThermal=False, isChemical=False, isPoro=True,
                    streaming_model=STREAMING_MODEL.AB,
                    collision_model=COLLISION_MODEL.BGK)
    for face in range(6):
        s.set_BC(face, BC_FLOW.periodic)
    s.set_viscosity(NU)
    mask = np.ones((NX, NY, NZ), dtype=np.float32)
    if lane == "ergun":
        s.poro_model = 0
    elif lane == "darcy":
        s.set_poro_Darcy(mask, K)
    elif lane == "darcy-high":
        s.set_poro_Darcy_high(mask, K)
    else:
        s.set_poro_Darcy_Forchheimer(mask, K, FC)
    s.ext_f[None] = ti.Vector([FX, 0.0, 0.0])
    s.init_simulation()
    s.solid.fill(EPS)
    s.init_simulation()
    for _ in range(STEPS):
        s.step()
    v = s.v.to_numpy()
    assert np.all(np.isfinite(v)), f"3D {lane}: NaN"
    return float(v[..., 0].mean())


LANES = ("ergun", "darcy", "darcy-high", "darcyforchheimer")


def _one(lane: str, dim: int) -> float:
    """Run a single lane in THIS process (Taichi re-traces a new ``poro_model``)."""
    ti.init(arch=ti.cpu, default_fp=ti.f32)
    return _run_2d(lane) if dim == 2 else _run_3d(lane)


if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--lane" in argv:
        # One leg per process, same discipline as run_tests_serialized.py: switching
        # `poro_model` inside one process makes Taichi re-trace `ti.func`s that embed
        # it as `ti.static`, which trips a kernel-cache assertion.
        lane = argv[argv.index("--lane") + 1]
        dim = int(argv[argv.index("--dim") + 1])
        print(f"{_one(lane, dim):.10e}")
        raise SystemExit(0)

    import subprocess

    print(f"eps={EPS} nu={NU} F={FX} K={K} Fc={FC} steps={STEPS} "
          f"domain 2D {NX}x{NY} / 3D {NX}x{NY}x{NZ}")
    print(f"{'lane':18s} {'u_2D':>12s} {'ana_2D':>12s} {'rel':>8s}   "
          f"{'u_3D':>12s} {'ana_3D':>12s} {'rel':>8s}   {'3D/2D':>7s}")
    for lane in LANES:
        got = {}
        for dim in (2, 3):
            out = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()),
                 "--lane", lane, "--dim", str(dim)],
                capture_output=True, text=True, cwd=str(ROOT),
            )
            if out.returncode != 0:
                print(f"{lane:18s} {dim}D FAILED: {out.stderr.strip().splitlines()[-1]}")
                got[dim] = float("nan")
            else:
                got[dim] = float(out.stdout.strip().splitlines()[-1])
        u2, u3 = got[2], got[3]
        a2, a3 = CLOSURE[lane][0](), CLOSURE[lane][1]()
        print(f"{lane:18s} {u2:12.6e} {a2:12.6e} {u2 / a2 - 1:+7.2%}   "
              f"{u3:12.6e} {a3:12.6e} {u3 / a3 - 1:+7.2%}   {u3 / u2:7.4f}")
