"""Isolate the +12% axial-Poiseuille bias source (Boltzmann-level investigation).

Question: the r-ratio streaming is exactly 1+dx/r (verified), so the streaming
factor itself is NOT the error. The bias must come from either:
  (a) the axis BC (r=0) discretization,
  (b) the wall BC (r=R) bounce-back curvature, or
  (c) the G-space collision / equilibrium (G_eq = r·f_eq) r-coupling.

This script inspects the steady-state rho/ur/uz profiles and also runs a
Nr-resolution series to see how the bias scales, to distinguish (a)/(b)/(c).
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW


def run(nr=40, nz=20, nu=0.2, F=2e-5, steps=50000):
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

    rho = np.zeros(nr)
    uz = np.zeros(nr)
    ur = np.zeros(nr)
    for j in range(1, nz - 1):
        for i in range(nr):
            rho[i] += s.rho[i, j]
            uz[i] += s.v[i, j][1]
            ur[i] += s.v[i, j][0]
    rho /= (nz - 2)
    uz /= (nz - 2)
    ur /= (nz - 2)
    return rho, uz, ur


def analyse(uz, nr, nu, F):
    rc = np.array([(i + 0.5) for i in range(nr)])
    A = np.column_stack([np.ones(nr), -rc**2])
    coeff, *_ = np.linalg.lstsq(A, uz, rcond=None)
    U_fit, B = coeff
    R_fit = np.sqrt(U_fit / B) if B > 0 else 0.0
    nu_fit = F * R_fit**2 / (4 * U_fit) if U_fit > 0 else float("nan")
    uz_ana = U_fit * (1 - (rc / R_fit) ** 2) if R_fit > 0 else uz
    l2 = float(np.sqrt(np.sum((uz - uz_ana) ** 2) / max(np.sum(uz_ana**2), 1e-30)))
    U_exp = F * nr**2 / (4 * nu)
    return U_fit, U_exp, R_fit, nu_fit, l2, uz_ana


print("=== Steady-state rho/u_r/u_z radial profiles (nr=40, 50k steps) ===")
rho, uz, ur = run()
print(f"{'i':>3}{'r':>6}{'rho':>10}{'ur':>12}{'uz':>12}")
for i in range(0, 40, 5):
    print(f"{i:>3}{(i+0.5):>6.1f}{rho[i]:>10.6f}{ur[i]:>12.3e}{uz[i]:>12.6f}")
print(f"rho range: {rho.min():.6f}..{rho.max():.6f}  (spread {(rho.max()-rho.min()):.2e})")
print(f"u_r max |abs|: {np.max(np.abs(ur)):.2e}  (should be ~0 for Poiseuille)")

print("\n=== Resolution series: bias scaling ===")
print(f"{'nr':>5}{'U_max':>10}{'U_exp':>10}{'dU%':>8}{'nu_eff':>10}{'nu_in':>8}{'dnu%':>8}{'L2':>10}")
for nr in (20, 40, 80):
    steps = 50000 if nr <= 40 else 120000
    rho, uz, ur = run(nr=nr, steps=steps)
    U_fit, U_exp, R_fit, nu_fit, l2, _ = analyse(uz, nr, 0.2, 2e-5)
    dU = (U_fit - U_exp) / U_exp * 100
    dnu = (nu_fit - 0.2) / 0.2 * 100
    print(f"{nr:>5}{U_fit:>10.6f}{U_exp:>10.6f}{dU:>+8.2f}{nu_fit:>10.6f}{0.2:>8.4f}{dnu:>+8.2f}{l2:>10.2e}")

print("\n=== Where does the +12% live? Compare axis-half vs wall-half ===")
rho, uz, ur = run(nr=40)
rc = np.array([(i + 0.5) for i in range(40)])
U_fit, U_exp, R_fit, nu_fit, l2, uz_ana = analyse(uz, 40, 0.2, 2e-5)
resid = (uz - uz_ana) / (U_fit + 1e-30) * 100  # % residual vs fitted parabola
print(f"{'i':>3}{'r':>6}{'uz':>12}{'uz_ana':>12}{'resid%':>10}")
for i in range(0, 40, 4):
    print(f"{i:>3}{rc[i]:>6.1f}{uz[i]:>12.6f}{uz_ana[i]:>12.6f}{resid[i]:>+10.3f}")
print(f"resid range: {resid.min():+.3f}..{resid.max():+.3f}  (uniform? {'yes' if resid.max()-resid.min()<0.5 else 'NO - local BC effect'})")

print("\n=== Is the nu_eff/nu_in ratio constant across nu_in? (multiplicative vs additive) ===")
print(f"{'nu_in':>8}{'U_max':>10}{'U_exp':>10}{'dU%':>8}{'nu_eff':>10}{'ratio nu_eff/nu_in':>18}")
for nu_in in (0.1, 0.2, 0.4, 0.8):
    rho, uz, ur = run(nr=40, nu=nu_in, steps=50000)
    U_fit, U_exp, R_fit, nu_fit, l2, _ = analyse(uz, 40, nu_in, 2e-5)
    dU = (U_fit - U_exp) / U_exp * 100
    ratio = nu_fit / nu_in if nu_in > 0 else float("nan")
    print(f"{nu_in:>8.3f}{U_fit:>10.6f}{U_exp:>10.6f}{dU:>+8.2f}{nu_fit:>10.6f}{ratio:>18.6f}")

print("\n=== Fixed nu=0.2, sweep F (force-linearity of the bias) ===")
print(f"{'F':>10}{'U_max':>10}{'U_exp':>10}{'dU%':>8}{'nu_eff':>10}{'nu_in':>8}")
for F in (5e-6, 1e-5, 2e-5, 4e-5):
    rho, uz, ur = run(nr=40, nu=0.2, F=F, steps=50000)
    U_fit, U_exp, R_fit, nu_fit, l2, _ = analyse(uz, 40, 0.2, F)
    dU = (U_fit - U_exp) / U_exp * 100
    print(f"{F:>10.0e}{U_fit:>10.6f}{U_exp:>10.6f}{dU:>+8.2f}{nu_fit:>10.6f}{0.2:>8.4f}")
