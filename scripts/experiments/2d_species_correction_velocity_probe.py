"""A/B the 2D species correction velocity on a mixture with unequal D.

Two species with different diffusivities and a sinusoidal mixture at rho=1.
sum(Y) starts at exactly 1; without the correction the diffusive fluxes sum to
a nonzero divergence and the pointwise mixture sum drifts.  One process per
arm: Taichi caches the traced kernel, so the compile-time flag cannot be
flipped between arms in one process.

Run:
    .venv/Scripts/python.exe scripts/experiments/2d_species_correction_velocity_probe.py
    $env:NO_CORR=1; .venv/Scripts/python.exe scripts/experiments/2d_species_correction_velocity_probe.py

PROBE_N selects the grid (default 8).  Recorded 2026-12-20 (N=16, 20 steps):
max|sum(Y)-1| = 1.124e-2 without the correction, 2.475e-4 with it.
"""
import os

import numpy as np
import taichi as ti

from LBM.util.flag import BC, BC_FLOW

ti.init(arch=ti.cpu, cpu_max_num_threads=1, default_fp=ti.f64, log_level=ti.ERROR)
from LBM.LBM2D import LBM2DSolver  # noqa: E402

N = int(os.environ.get("PROBE_N", "8"))
STEPS = 20

s = LBM2DSolver(
    X=N * 1e-3, Y=N * 1e-3, Z=1e-4, dx=1e-3, dt=1e-4,
    name="probe_uc", isThermal=False, isChemical=True,
)
s.set_BCs([BC_FLOW.periodic] * 4)
s.add_species("A", fixed=False, molar_mass=1.0)
s.add_species("N2", fixed=False, molar_mass=0.028)
s.set_inert_specie("N2")
s.set_specie_diff("A", 1e-4)
s.set_specie_diff("N2", 5e-4)
for name in ("A", "N2"):
    for face in range(4):
        s.set_specie_BC(name, face, BC.periodic)
s.set_species_diffusion_form("concentration")
s.init_simulation()
s.rho.fill(1.0)
s.v.fill(0)
s.init_kernel()

x = np.arange(N)[:, None, None] / N
a = 0.5 + 0.1 * np.cos(2 * np.pi * x)
shape = (N, N, 1)
s.species[0].S.from_numpy(np.broadcast_to(a, shape).astype(np.float32))
s.inertSpecie.S.from_numpy(np.broadcast_to(1.0 - a, shape).astype(np.float32))
s.init_kernel()

if os.environ.get("NO_CORR") == "1":
    s._correction_needed = False


def mixture():
    return s.species[0].S.to_numpy() + s.inertSpecie.S.to_numpy()


sum0 = float(mixture().sum())
dev0 = float(np.max(np.abs(mixture() - 1.0)))
for _ in range(STEPS):
    s.step()
sum1 = float(mixture().sum())
dev1 = float(np.max(np.abs(mixture() - 1.0)))
print(f"NO_CORR={os.environ.get('NO_CORR', '0')} sumY drift={sum1 - sum0:+.3e} "
      f"max|sumY-1|: {dev0:.3e} -> {dev1:.3e}")
