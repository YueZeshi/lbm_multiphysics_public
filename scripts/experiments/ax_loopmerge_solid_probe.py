"""Standalone ax pure-flow AB probe with ONE solid cell at the outer wall row.

Companion to ax_swap_fold_probe.py; used by ax_loopmerge_solid_wall_ab.py to
check the two-loop->one-loop fold stays bitwise-safe when the wall row holds a
solid cell (the main loop's `if solid[i,j]>=1: continue` then also skips the
folded wall closure, while the two-loop original runs it unconditionally).

Invoked as: python ax_loopmerge_solid_probe.py <out.npz> <steps>
"""
import os

os.environ.setdefault("TI_CPU_MULTI_THREAD", "0")

import sys

import numpy as np
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

out_path, steps = sys.argv[1], int(sys.argv[2])
ti.init(arch=ti.cpu, default_fp=ti.f64, offline_cache=False, device_memory_GB=0.5)

NR, NZ, NU = 16, 16, 0.2
s = LBM2DAxialSolver(
    Lx=float(NR), Ly=float(NR), nz=NZ, dx=1.0, dt=1.0,
    isPoro=False, streaming_model=STREAMING_MODEL.AB,
    collision_model=COLLISION_MODEL.BGK,
)
s.eos = 1
s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
s.visco = NU
s.rho.fill(1.0)
s.v.fill(0.0)
s.v_raw.fill(0.0)
s.solid.fill(0.0)
# One solid cell at the outer wall row (i=nr-1) and axial mid-plane.
s.solid[NR - 1, NZ // 2] = 1.0
s.init_simulation()


@ti.kernel
def _seed():
    for i, j in s.rho:
        s.rho[i, j] = 1.0 + 1e-3 * ti.sin(0.3 * i + 0.2 * j)
        s.v[i, j] = ti.Vector([1e-4 * i, 1e-4 * j, 0.0])


_seed()
s._seed_flow()

for _ in range(steps):
    s.step()

fields = {}
for name in ("G_comp", "G_buffer", "rho", "v", "v_raw", "drho"):
    fields[name] = np.ascontiguousarray(getattr(s, name).to_numpy())
np.savez(out_path, **fields)
print("saved", out_path, "steps", steps, "solid_wall_cell=1")
