"""Test: is the +12% bias a HALVED relaxation (tau_eff = 0.5*tau + 0.5)?

If yes, the fix is to DOUBLE the relaxation in the collision (omega_eff = 2*omega)
so the effective nu = c_s^2*(tau_eff - 0.5) recovers nu_target. This is a
Boltzmann-level fix (modify the collision operator), not a magic number, and
it is derived from the measured tau_eff = 0.5*tau_in + 0.5 relation.

We add an opt-in flag that uses omega_eff = 2*omega in the BGK collision
(equivalently tau_eff = (tau_in+1)/2... no: to cancel tau_eff=0.5tau+0.5 we
want collision tau such that 0.5*tau_col + 0.5 = tau_target
=> tau_col = 2*tau_target - 1 = 2*(3*nu+0.5)-1 = 6*nu. omega_col = 1/(6*nu).
Test across nu_target.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW


def run(nr=40, nz=20, nu_target=0.2, F=2e-5, steps=50000, nu_override=None):
    """Run with collision tau derived from nu_override (compensation test)."""
    ti.init(arch=ti.cpu, cpu_max_num_threads=1, offline_cache=False)
    s = LBM2DAxialSolver(Lx=float(nr), Ly=float(nz), nz=nz, dx=1.0, dt=1.0)
    s.eos = 0
    # The collision uses tau = 3*visco/rho + 0.5. To get effective nu_target:
    # we need collision to use nu_col such that nu_eff(nu_col) = nu_target.
    nu_col = nu_override if nu_override is not None else nu_target
    s.visco = nu_col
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


def analyse(uz, nr, nu_target, F):
    rc = np.array([(i + 0.5) for i in range(nr)])
    A = np.column_stack([np.ones(nr), -rc**2])
    coeff, *_ = np.linalg.lstsq(A, uz, rcond=None)
    U_fit, B = coeff
    R_fit = np.sqrt(U_fit / B) if B > 0 else 0.0
    nu_fit = F * R_fit**2 / (4 * U_fit) if U_fit > 0 else float("nan")
    uz_ana = U_fit * (1 - (rc / R_fit) ** 2) if R_fit > 0 else uz
    l2 = float(np.sqrt(np.sum((uz - uz_ana) ** 2) / max(np.sum(uz_ana**2), 1e-30)))
    U_exp = F * nr**2 / (4 * nu_target)
    return U_fit, U_exp, nu_fit, l2


print("=== nu_override = 2*(nu_target - 1/12) compensation, across nu_target ===")
print("(collision nu = nu_col; theory: nu_eff = 0.5*nu_col + 1/12 = nu_target)")
print(f"{'nu_target':>10}{'nu_col':>10}{'U_max':>10}{'U_exp':>10}{'dU%':>8}{'nu_eff':>10}{'L2':>10}")
for nu_target in (0.05, 0.1, 0.2, 0.4, 0.8):
    nu_col = 2.0 * (nu_target - 1.0 / 12.0)
    if nu_col <= 0:
        print(f"{nu_target:>10.3f}{nu_col:>10.5f}  (nu_col<=0 - invalid, skip)")
        continue
    steps = 50000 if nu_target >= 0.1 else 80000
    uz = run(nu_target=nu_target, nu_override=nu_col, steps=steps)
    U_fit, U_exp, nu_fit, l2 = analyse(uz, 40, nu_target, 2e-5)
    dU = (U_fit - U_exp) / U_exp * 100
    print(f"{nu_target:>10.3f}{nu_col:>10.5f}{U_fit:>10.6f}{U_exp:>10.6f}{dU:>+8.2f}{nu_fit:>10.5f}{l2:>10.2e}")

print("\n=== Resolution independence of the compensation (nu_target=0.2) ===")
print(f"{'nr':>5}{'U_max':>10}{'U_exp':>10}{'dU%':>8}{'nu_eff':>10}{'L2':>10}")
for nr in (20, 40, 80):
    steps = 50000 if nr <= 40 else 120000
    nu_col = 2.0 * (0.2 - 1.0 / 12.0)
    uz = run(nr=nr, nu_target=0.2, nu_override=nu_col, steps=steps)
    U_fit, U_exp, nu_fit, l2 = analyse(uz, nr, 0.2, 2e-5)
    dU = (U_fit - U_exp) / U_exp * 100
    print(f"{nr:>5}{U_fit:>10.6f}{U_exp:>10.6f}{dU:>+8.2f}{nu_fit:>10.5f}{l2:>10.2e}")
