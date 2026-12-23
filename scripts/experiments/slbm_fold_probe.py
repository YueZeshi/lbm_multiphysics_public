"""Dump 2D SLBM rho/v/u_slbm after N steps for the fold bitwise A/B.

Used by ``slbm_fold_bitwise_ab.py``. The caller points PYTHONPATH at the tree
under test; this script itself is always the CURRENT tree's copy, so both arms
run identical driver code and differ only in solver source.
"""
import sys

import numpy as np
import taichi as ti

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

out, steps, collision = sys.argv[1], int(sys.argv[2]), sys.argv[3]
NX, NY, NU = 48, 24, 0.05
ti.init(arch=ti.cpu, default_fp=ti.f64)
cm = COLLISION_MODEL.MRT if collision == "mrt" else COLLISION_MODEL.BGK
s = LBM2DSolver(
    X=NX, Y=NY, Z=1.0, dx=1.0, dt=1.0, name=f"slbm_fold_{collision}",
    isThermal=False, isChemical=False, isPoro=False, isRadiation=False,
    streaming_model=STREAMING_MODEL.SLBM, collision_model=cm,
)
for face in range(4):
    s.set_BC(face, BC_FLOW.periodic)
s.set_viscosity(NU)
s.ext_f[None] = [0.001, 0.0004, 0.0]
s.slbm.init_slbm()
s.init_simulation()
s.init_kernel()
x, y = np.meshgrid(np.arange(NX), np.arange(NY), indexing="ij")
seed = (1.0 + 0.01 * np.sin(2 * np.pi * x / NX) * np.cos(2 * np.pi * y / NY))
vx = 0.01 * np.sin(2 * np.pi * y / NY)
vy = 0.01 * np.cos(2 * np.pi * x / NX)
zeros = np.zeros((NX, NY, 1))
s.rho.from_numpy(seed[:, :, None])
s.v.from_numpy(np.stack([vx[:, :, None], vy[:, :, None], zeros], axis=-1))
s.u_slbm.from_numpy(np.stack([vx[:, :, None], vy[:, :, None], zeros], axis=-1))
for _ in range(steps):
    s.step()
data = {k: np.asarray(getattr(s, k).to_numpy()) for k in ("rho", "v", "u_slbm")}
np.savez(out, **data)
print("wrote", out, "steps", steps, "collision", collision)
