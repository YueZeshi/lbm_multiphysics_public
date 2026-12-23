"""AB directed-z bitwise probe: hash the fields after a short duct run (R69).

Usage (from a tree root, one tree per run):
    STEPS=1 .venv/Scripts/python.exe scripts/experiments/ax_ab_z_bitwise_probe.py
Set ``SKIP_ZBC=1`` to disable the directed z stamp (control: upstream state).

The point of the hash is comparing two trees: run it once on the working tree
and once with ``PYTHONPATH`` pointing at a ``git archive`` of the base commit;
identical hashes mean the change is bit-neutral on the AB path.  The hash
depends on the probe's field list and step count, so compare only runs of the
SAME version of this script.
"""
import hashlib
import os
import sys

import LBM
import numpy as np
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

ti.init(arch=ti.cpu, offline_cache=True)
s = LBM2DAxialSolver(Lx=8.0, Ly=32.0, nz=32, dx=1.0, dt=1.0,
                     streaming_model=STREAMING_MODEL.AB,
                     collision_model=COLLISION_MODEL.BGK)
s.eos = 1
s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.inlet, BC_FLOW.outlet]
s.set_v_BC_value(2, [0.0, 0.01, 0.0])
s.set_rho_BC_value(2, 1.0)
s.set_rho_BC_value(3, 1.0)
s.visco = 0.03
s.rho.fill(1.0)
s.v.fill(0.0)
s.v_raw.fill(0.0)
s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
s.flow.init_flow_strict()
s.set_time_lattice(1.0)
if os.environ.get("SKIP_ZBC") == "1":
    s._z_directed_cached = False
for _ in range(int(os.environ.get("STEPS", "100"))):
    s.step()

h = hashlib.sha256()
for arr in (s.G_comp, s.rho, s.v, s.v_raw):
    h.update(np.ascontiguousarray(arr.to_numpy()).tobytes())
print("LBM_FILE", LBM.__file__)
print("HASH", h.hexdigest())
