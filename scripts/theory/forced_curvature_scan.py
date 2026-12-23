"""CLEANEST consistency check: forced B-curvature vs unforced decay, same solver.

Forced pipe Poiseuille: u(r)=A-B*r^2, curvature B = F/(4*nu_eff) -> nu_eff_B = F/(4B).
Unforced decay: rate = nu_eff * lambda^2. If I measure BOTH on the same solver
and they give the same nu_eff, the bulk and force are consistent. If they
differ, the force path is biased.

To avoid the unknown discrete lambda, I use a RELATIVE method:
  - forced: nu_eff_B(nu) = F/(4*B(nu)) for nu = 0.1, 0.2, 0.4
  - check nu_eff_B(nu)/nu is constant (=> nu_eff ∝ nu, correct) or
    matches 0.5 + 1/(12nu) (=> the 0.5nu+1/12 relation)
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW


def run_forced(nr=40, nz=20, nu=0.2, F=2e-5, steps=50000):
    ti.init(arch=ti.cpu, cpu_max_num_threads=1, offline_cache=False)
    s = LBM2DAxialSolver(Lx=float(nr), Ly=float(nz), nz=nz, dx=1.0, dt=1.0)
    s.eos = 0
    s.visco = nu
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.rho.fill(1.0)
    s.ext_f[None] = ti.Vector([0.0, F, 0.0])

    @ti.kernel
    def init():
        for i, j in ti.ndrange(s.nr, s.nz):
            r = s.r_field[i]
            for k in ti.static(range(9)):
                s.G_comp[i, j][k] = r * s.w9[k]
                s.G_buffer[i, j][k] = r * s.w9[k]

    init()
    for _ in range(steps):
        s.step()
    uz = np.zeros(nr)
    for j in range(1, nz - 1):
        for i in range(nr):
            uz[i] += s.v[i, j][1]
    uz /= (nz - 2)
    rc = np.arange(nr) + 0.5
    A = np.column_stack([np.ones(nr), -rc**2])
    c, *_ = np.linalg.lstsq(A, uz, rcond=None)
    U_fit, B = c
    nu_eff = F / (4.0 * B)
    return U_fit, B, nu_eff, uz, rc


print("=== Forced-pipe curvature: nu_eff_B(nu) = F/(4B) ===")
print(f"{'nu':>6}{'U_fit':>10}{'B':>12}{'nu_eff_B':>10}{'nu_eff/nu':>10}{'0.5+1/(12nu)':>14}")
for nu in (0.1, 0.2, 0.4, 0.8):
    U_fit, B, nu_eff, uz, rc = run_forced(nu=nu, steps=50000)
    pred_ratio = 0.5 + 1.0 / (12.0 * nu)
    print(f"{nu:>6.1f}{U_fit:>10.6f}{B:>12.6e}{nu_eff:>10.5f}{nu_eff/nu:>10.4f}{pred_ratio:>14.4f}")
