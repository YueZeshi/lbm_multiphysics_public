"""Long-run ax pure-flow AB probe: dump fields at step checkpoints.

Runs a small wall-bounded ax channel for N steps, snapshotting the dynamic
fields every ``interval`` steps. LBM_AX_SWAP_FOLD=0 selects the legacy two-kernel
path (opt-out); =1 (default) folds the population rollover into ab_macro_from_G.
Used by ax_swap_fold_longrun_ab.py to
test whether the <=1 ulp rho/v readout difference (fp-contraction, R34) stays
bounded or amplifies via feedback across many steps.

Invocation: python ax_swap_fold_longrun_probe.py <out.npz> <steps> <interval>
"""
import os

os.environ.setdefault("TI_CPU_MULTI_THREAD", "0")

import sys

import numpy as np
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

out_path, steps, interval = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
ti.init(arch=ti.cpu, default_fp=ti.f64, offline_cache=False, device_memory_GB=0.5)

NR, NZ, NU = 16, 16, 0.2
s = LBM2DAxialSolver(
    Lx=float(NR), Ly=float(NR), nz=NZ, dx=1.0, dt=1.0,
    isPoro=False, streaming_model=STREAMING_MODEL.AB,
    collision_model=COLLISION_MODEL.BGK,
)
s.eos = 1
# axis + wall + periodic z: a genuine wall BC re-stamps rho/v each step (the
# suspected feedback path), so this is a stricter probe than a periodic box.
s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
s.visco = NU
s.rho.fill(1.0)
s.v.fill(0.0)
s.v_raw.fill(0.0)
s.solid.fill(0.0)
s.init_simulation()


@ti.kernel
def _seed():
    for i, j in s.rho:
        s.rho[i, j] = 1.0 + 1e-3 * ti.sin(0.3 * i + 0.2 * j)
        s.v[i, j] = ti.Vector([1e-4 * i, 1e-4 * j, 0.0])


_seed()
s._seed_flow()

snap = {}
for step in range(1, steps + 1):
    s.step()
    if step % interval == 0 or step == steps:
        for name in ("G_comp", "G_buffer", "rho", "v", "v_raw", "drho"):
            snap[f"{name}__s{step}"] = np.ascontiguousarray(
                getattr(s, name).to_numpy())
np.savez(out_path, **snap)
print("saved", out_path, "steps", steps, "checkpoints",
      sorted({k.rsplit("__s", 1)[1] for k in snap}, key=int))
