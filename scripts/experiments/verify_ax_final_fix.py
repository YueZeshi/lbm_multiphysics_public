"""Final verification: ν_eff compensation (default ON) + geometric R_eff = nr + 2/3.

After the root-cause fix (tau = 6*nu/rho for r-ratio streaming), nu_eff = nu
exactly. The residual U_max bias is the PURE GEOMETRIC effective radius
R_eff = nr + 2/3 (axis at r=0.5 + wall bounce-back at r=nr). This script
verifies both, across nr and nu, for BGK and MRT.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL


def run(nr=40, nz=20, nu=0.2, F=2e-5, steps=50000, mrt=False):
    ti.init(arch=ti.cpu, cpu_max_num_threads=1, offline_cache=False)
    s = LBM2DAxialSolver(Lx=float(nr), Ly=float(nz), nz=nz, dx=1.0, dt=1.0,
                         collision_model=COLLISION_MODEL.MRT if mrt else COLLISION_MODEL.BGK)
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
    return uz


def analyse(uz, nr, nu, F):
    rc = np.array([(i + 0.5) for i in range(nr)])
    A = np.column_stack([np.ones(nr), -rc**2])
    coeff, *_ = np.linalg.lstsq(A, uz, rcond=None)
    U_fit, B = coeff
    R_fit = float(np.sqrt(U_fit / B)) if B > 0 else 0.0
    nu_fit = float(F * R_fit**2 / (4 * U_fit)) if U_fit > 0 else float("nan")
    ana = U_fit * (1 - (rc / R_fit) ** 2) if R_fit > 0 else uz
    l2 = float(np.sqrt(np.sum((uz - ana) ** 2) / max(np.sum(ana**2), 1e-30)))
    # Two theory references: R=nr (old) and R=nr+2/3 (geometric R_eff)
    U_old = F * nr**2 / (4 * nu)
    U_geo = F * (nr + 2.0 / 3.0) ** 2 / (4 * nu)
    return U_fit, R_fit, nu_fit, U_old, U_geo, l2


print("=== ν_eff compensation (default ON) verification ===")
print(f"{'nr':>4}{'nu':>5}{'coll':>5}{'U_max':>10}{'nu_eff':>9}{'dU(old R=nr)%':>14}{'dU(geo R=nr+2/3)%':>16}{'L2':>9}")
for nr, nu, steps in [(20, 0.2, 50000), (40, 0.2, 50000), (80, 0.2, 120000), (40, 0.4, 50000)]:
    for mrt in (False, True):
        uz = run(nr=nr, nu=nu, steps=steps, mrt=mrt)
        U_fit, R_fit, nu_fit, U_old, U_geo, l2 = analyse(uz, nr, nu, 2e-5)
        d_old = (U_fit - U_old) / U_old * 100
        d_geo = (U_fit - U_geo) / U_geo * 100
        coll = "MRT" if mrt else "BGK"
        print(f"{nr:>4}{nu:>5.2f}{coll:>5}{U_fit:>10.6f}{nu_fit:>9.5f}{d_old:>+14.2f}{d_geo:>+16.2f}{l2:>9.2e}")
