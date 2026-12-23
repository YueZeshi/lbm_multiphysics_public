"""Does 3D `_ab_macro_flow_sparse` re-apply the porous drag after the Guo force?

`_ab_macro_flow_sparse` divides v by the analytic implicit factor for
SPHERICAL / DARCYFORCHHEIMER, while `darcy_force` already applied the same drag
through the Guo force channel. The 2D twin removed that division long ago
("second drag application"). 3D kept it — and the NEE tail kernel
(`sync_macro_from_f`) recomputes v from f_comp and MASKS it, so the defect is
invisible on the default BC model and live on every other one.

Method (amplitude, nothing fitted)
----------------------------------
Fully periodic uniform porous box, body force F, settle, read u_ss, compare with
the force-only closed form of the implemented law

    F = (eps*nu/perm)*u + beta*u^2

A second drag lands u_ss ~1.3x BELOW that root.

One (lane, bc_model) leg per process: `bc_model` and `poro_model` are `ti.static`,
so switching them inside one process makes Taichi re-trace half-compiled kernels.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

NX, NY, NZ = 12, 8, 8
SOLID = 0.5
EPS = 1.0 - SOLID
NU = 0.0375
FX = 1.0e-4
STEPS = int(os.environ.get("PROBE_STEPS", "6000"))
# `NONE` 是关键一档：没有「步尾」BC 核 ⇒ `sync_macro_from_f` 不会用 f_comp 重算 v，
# 恢复态里的多孔修正（如果还在）就藏不住。NEBB/ES 在 3D 全周期夹具上 JIT 极慢
# （>400 s 编译），本仪器默认不跑；它们与 NONE 走同一条「无重算」路径。
BCS = tuple(os.environ.get("PROBE_BCS", "NEE,NONE").split(","))


def _closed_form() -> float:
    """Steady root of the ERGUN/SPHERICAL force law (the lane this probe defaults to)."""
    perm = EPS**3 / (1.000001 - EPS) ** 2
    b = EPS * NU / perm
    beta = 1.75 / math.sqrt(150.0 * EPS * perm)
    return (-b + math.sqrt(b * b + 4.0 * beta * FX)) / (2.0 * beta)


def _closed_form_for(lane: str) -> float:
    if lane == "darcyforchheimer":
        b = EPS * NU * 2.0          # K = 2.0 in `_one`
        c = EPS * 2.0               # Fc = 2.0 in `_one`
        return (-b + math.sqrt(b * b + 4.0 * c * FX)) / (2.0 * c)
    return _closed_form()


def _one(lane: str, bc_name: str) -> float:
    import taichi as ti

    from LBM.LBM3D import LBM3DSolver
    from LBM.util.flag import (
        BC_FLOW,
        BC_MODEL,
        COLLISION_MODEL,
        PORO_MODEL,
        STREAMING_MODEL,
    )

    ti.init(arch=ti.cpu, default_fp=ti.f32)
    s = LBM3DSolver(float(NX), float(NY), float(NZ), 1.0, 1.0, "recovery_dc",
                    isThermal=False, isChemical=False, isPoro=True,
                    streaming_model=STREAMING_MODEL.AB,
                    collision_model=COLLISION_MODEL.BGK)
    for f in range(6):
        s.set_BC(f, BC_FLOW.periodic)
    s.boundary_condition_model = getattr(BC_MODEL, bc_name)
    s.set_viscosity(NU)
    mask = np.ones((NX, NY, NZ), dtype=np.float32)
    if lane == "spherical":
        s.poro_model = PORO_MODEL.SPHERICAL
    elif lane == "ergun":
        s.poro_model = PORO_MODEL.ERGUN
    else:
        s.set_poro_Darcy_Forchheimer(mask, 2.0, 2.0)
    s.ext_f[None] = ti.Vector([FX, 0.0, 0.0])
    s.init_simulation()
    s.solid.fill(SOLID)
    s.init_simulation()
    for _ in range(STEPS):
        s.step()
    v = s.v.to_numpy()
    assert np.all(np.isfinite(v)), "NaN"
    return float(np.mean(v[..., 0]))


if __name__ == "__main__":
    if "--bc" in sys.argv:
        lane = sys.argv[sys.argv.index("--lane") + 1]
        bc_name = sys.argv[sys.argv.index("--bc") + 1]
        print(f"{_one(lane, bc_name):.10e}")
        raise SystemExit(0)

    ana = _closed_form()
    print(f"closed form (force law as written): {ana:.6e}   eps={EPS} nu={NU} F={FX}")
    print(f"{'lane':17s} {'bc_model':10s} {'u_ss':>13s} {'rel':>9s}")
    for lane in sys.argv[1:] or ("spherical",):
        a_lane = _closed_form_for(lane)
        for bc_name in BCS:
            out = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()),
                 "--lane", lane, "--bc", bc_name],
                capture_output=True, text=True, cwd=str(ROOT),
                env={**os.environ},
            )
            if out.returncode != 0:
                tail = (out.stderr.strip().splitlines() or ["?"])[-1]
                print(f"{lane:17s} {bc_name:10s} FAILED: {tail[:90]}")
                continue
            u = float(out.stdout.strip().splitlines()[-1])
            print(f"{lane:17s} {bc_name:10s} {u:13.6e} {u / a_lane - 1:+8.2%}")
