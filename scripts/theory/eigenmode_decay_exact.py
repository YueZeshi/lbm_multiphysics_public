"""UNambiguous unforced ν_eff: decay of the EXACT discrete eigenmode.

Round 1 used J0(λ₁r/R) with the CONTINUOUS eigenvalue — but the staggered-grid
discrete Laplacian has a different eigenvalue, so the measured ν_eff had ~5%
error. This script:
  1. Builds the exact discrete cylindrical Laplacian the ax scheme implements
     (staggered grid, axis no-flux, wall bounce-back)
  2. Computes its fundamental eigenvector (the true discrete mode)
  3. Initializes that EXACT mode in the ax solver (no force)
  4. Measures the decay rate and divides by the KNOWN discrete eigenvalue

→ ν_eff_unforced is then exact (no eigenvalue ambiguity).
If ν_eff_unforced = ν, the bias is purely in the force path (confirms round 1).
If ν_eff_unforced = τ/6 too, the bias is in streaming/collision itself.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW


def discrete_cyl_laplacian(nr):
    """Staggered-grid cylindrical Laplacian (1/r)d/dr(r d/dr), h=1.
    Cells at r_i=(i+0.5). Axis (i=0): r_{-1/2}=0 → no left flux.
    Wall at i=nr-1: u(nr)=0 (bounce-back edge) → no right flux.
    Returns (L, r) with (L u)_i = (1/r_i)[rp(u_{i+1}-u_i) - rm(u_i-u_{i-1})].
    """
    r = np.arange(nr) + 0.5
    rp = r + 0.5   # right faces r_i + h/2
    rm = r - 0.5   # left faces r_i - h/2
    L = np.zeros((nr, nr))
    for i in range(nr):
        if i < nr - 1:
            L[i, i + 1] = rp[i] / r[i]
        if i > 0:
            L[i, i - 1] = rm[i] / r[i]
        tot = 0.0
        if i < nr - 1:
            tot += rp[i] / r[i]
        if i > 0:
            tot += rm[i] / r[i]
        L[i, i] = -tot
    return L, r


def run_eigenmode_decay(nr=80, nz=8, nu=0.2, steps=30000):
    """Init the exact fundamental discrete eigenmode, no force, measure decay."""
    L, r = discrete_cyl_laplacian(nr)
    evals, evecs = np.linalg.eigh(-L)  # -L is SPD, evals = λ² (positive)
    # fundamental = smallest positive eigenvalue (evals[0] ~ 0 = constant mode?
    # The constant mode has λ²=0 (no decay). Find first > 1e-6.)
    idx = np.argmax(evals > 1e-6)
    lam2 = evals[idx]
    mode = evecs[:, idx]
    # normalize to peak = 1e-3
    mode = mode / np.max(np.abs(mode)) * 1e-3

    ti.init(arch=ti.cpu, cpu_max_num_threads=1, offline_cache=False)
    s = LBM2DAxialSolver(Lx=float(nr), Ly=float(nz), nz=nz, dx=1.0, dt=1.0)
    s.eos = 0
    s.visco = nu
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.rho.fill(1.0)
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])

    mode_field = ti.field(float, shape=(nr,))
    mode_field.from_numpy(mode.astype(np.float32))

    s.set_time_lattice(1.0)
    s.flow.init_flow_strict()

    @ti.kernel
    def init():
        for i, j in ti.ndrange(s.nr, s.nz):
            r = s.r_field[i]
            u0 = mode_field[i]
            for k in ti.static(range(9)):
                eu = s.e9[k][1] * u0
                f_eq = s.w9[k] * (1.0 + 3.0 * eu)
                s.G_comp[i, j][k] = r * f_eq
                s.G_buffer[i, j][k] = r * f_eq
            s.v[i, j][1] = u0

    init()
    times = []
    amps = []
    for t in range(steps):
        s.step()
        if t % 500 == 0:
            u_axis = float(s.v[0, nz // 2][1])
            times.append(t)
            amps.append(u_axis)
    return np.array(times), np.array(amps), lam2, mode, r


print("=== EXACT discrete-eigenmode decay: unambiguous ν_eff (unforced) ===")
for nu in (0.1, 0.2, 0.4):
    t, a, lam2, mode, r = run_eigenmode_decay(nu=nu, nr=80, steps=30000)
    mask = np.abs(a) > 1e-9
    if mask.sum() > 4:
        slope = np.polyfit(t[mask], np.log(np.abs(a[mask])), 1)[0]
        rate = -slope
        nu_eff = rate / lam2
        print(f"nu={nu}: lam^2={lam2:.6f}, rate={rate:.6e}, "
              f"nu_eff={nu_eff:.5f}  (nu={nu}, tau/6={0.5*nu+1/12:.5f})")
