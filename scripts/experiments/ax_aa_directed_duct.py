"""Driven-duct AA vs AB reading for the ax directed z-face closure (one per process).

Usage:
    .venv/Scripts/python.exe scripts/experiments/ax_aa_directed_duct.py <ab|aa> <steps> [out.npz]
Environment: NU=<kinematic viscosity in lattice units> (default 0.03).

Fixture: nr=9, nz=32, u_in=0.01 on the low z face (inlet), pressure outlet on
the high face, radial wall + axis, BGK.  Prints the peak velocity, density
range, axis-row radial velocity, the annulus-integrated mass flux per z column
(Q0 = inlet column, Q_dev = developed mean, Qspan = relative spread) and the
peak axial velocity.  One solver per process: the serialized runner rule (R60)
applies to multi-solver Taichi processes.

Reference readings (2026-12-09, develop @ 71534824a + the AA z-face branch,
Windows CPU): nu=0.25, 6000 steps -- AB Q_dev 2.00394 / AA 2.00350, AB uz_max
0.015724 / AA 0.015821.  AA conserves the MEAN flux along z but carries a 2dz
alternating component (0.1-0.5 % in the developed region, up to ~2 % at the
outlet columns); the periodic-z control below reads Qspan = 0, so it is a
directed-face boundary mode, not the AA interior scheme.
"""
import os
import sys

import numpy as np
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

streaming = {"ab": STREAMING_MODEL.AB, "aa": STREAMING_MODEL.AA}[sys.argv[1]]
steps = int(sys.argv[2])
out = sys.argv[3] if len(sys.argv) > 3 else None

ti.init(arch=ti.cpu, offline_cache=True)
s = LBM2DAxialSolver(Lx=8.0, Ly=32.0, nz=32, dx=1.0, dt=1.0,
                     streaming_model=streaming,
                     collision_model=COLLISION_MODEL.BGK,
                     single_buffer_aa=(streaming == STREAMING_MODEL.AA))
s.eos = 1
s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.inlet, BC_FLOW.outlet]
s.set_v_BC_value(2, [0.0, 0.01, 0.0])
s.set_rho_BC_value(2, 1.0)
s.set_rho_BC_value(3, 1.0)
s.visco = float(os.environ.get("NU", "0.03"))
s.rho.fill(1.0)
s.v.fill(0.0)
s.v_raw.fill(0.0)
s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
s.flow.init_flow_strict()
s.set_time_lattice(1.0)
for _ in range(steps):
    s.step()

v = s.v.to_numpy().astype(np.float64)
rho = s.rho.to_numpy().astype(np.float64)
r = s.r_field.to_numpy().astype(np.float64)[:int(s.nr)]
ring = 2.0 * np.pi * r * float(s.dx)
Q = (ring[:, None] * rho * v[:, :, 1]).sum(axis=0)
print(f"{sys.argv[1]}: steps={steps} vmax={np.abs(v).max():.6f} "
      f"rho=[{rho.min():.6f},{rho.max():.6f}] "
      f"axis_ur_max={np.abs(v[0, :, 0]).max():.3e} "
      f"Q_dev={Q[6:30].mean():.6e} Q0={Q[0]:.6e} "
      f"Qspan={(Q[6:30].max()/max(Q[6:30].min(),1e-30)-1):.3e} "
      f"uz_max={v[:, :, 1].max():.6e}")
if out:
    np.savez(out, v=v, rho=rho, Q=Q)
