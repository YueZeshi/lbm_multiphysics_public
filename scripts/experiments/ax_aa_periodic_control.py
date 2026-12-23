"""Control for the ax AA directed-face duct: PERIODIC z faces, body-force drive.

Usage:
    .venv/Scripts/python.exe scripts/experiments/ax_aa_periodic_control.py <ab|aa> <steps> [nu]

Every z column must be identical at steady state (periodic + fully developed),
so Qspan is a direct measure of any AA even-odd mode in the bulk.  Measured
2026-12-09 (Windows CPU, 6000 steps, nu=0.25): AB and AA both read Qspan = 0 and
Qmean 2.131028e-2 (AB) vs 2.132763e-2 (AA) -- the 2dz alternation seen in the
driven duct is therefore introduced by the directed-face boundary, not by the
AA interior scheme.
"""
import sys

import numpy as np
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

streaming = {"ab": STREAMING_MODEL.AB, "aa": STREAMING_MODEL.AA}[sys.argv[1]]
steps = int(sys.argv[2])
nu = float(sys.argv[3]) if len(sys.argv) > 3 else 0.25

ti.init(arch=ti.cpu, offline_cache=True)
s = LBM2DAxialSolver(Lx=8.0, Ly=32.0, nz=32, dx=1.0, dt=1.0,
                     streaming_model=streaming,
                     collision_model=COLLISION_MODEL.BGK,
                     single_buffer_aa=(streaming == STREAMING_MODEL.AA))
s.eos = 1
s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
s.visco = nu
s.rho.fill(1.0)
s.v.fill(0.0)
s.v_raw.fill(0.0)
s.ext_f[None] = ti.Vector([0.0, 2e-6, 0.0])
s.flow.init_flow_strict()
s.set_time_lattice(1.0)
for _ in range(steps):
    s.step()

v = s.v.to_numpy().astype(np.float64)
rho = s.rho.to_numpy().astype(np.float64)
r = s.r_field.to_numpy().astype(np.float64)[:int(s.nr)]
ring = 2.0 * np.pi * r * float(s.dx)
Q = (ring[:, None] * rho * v[:, :, 1]).sum(axis=0)
print(f"{sys.argv[1]}: steps={steps} nu={nu} Qmean={Q.mean():.6e} "
      f"Qspan={(Q.max()/Q.min()-1):.3e} uz_max={v[:, :, 1].max():.6e} "
      f"axis_ur={np.abs(v[0, :, 0]).max():.3e}")
