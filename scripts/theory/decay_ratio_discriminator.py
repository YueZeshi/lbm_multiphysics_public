"""KEY DISCRIMINATOR: is the +12% bias from streaming/collision or the Guo force?

Unforced J0-mode decay gave nu_eff/nu ≈ 0.44 (constant), i.e. nu_eff ∝ nu,
NOT nu_eff = 0.5*nu + 1/12. If confirmed, the bias lives in the FORCED case
(Guo force injection), NOT the streaming/collision bulk.

This script measures the decay-rate RATIO between two nu values (eliminating
the unknown discrete eigenvalue / R convention) to cleanly decide:
  ratio = rate(nu1)/rate(nu2) = nu_eff(nu1)/nu_eff(nu2)
  - if nu_eff = 0.5*nu+1/12: ratio(0.1,0.2)=0.727, ratio(0.2,0.4)=0.647
  - if nu_eff = nu:          ratio(0.1,0.2)=0.500, ratio(0.2,0.4)=0.500
  - if nu_eff = c*nu:        ratio = 0.500 (c cancels)
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import taichi as ti
from scipy.special import j0

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW


def run_decay(nr=80, nz=8, nu=0.2, steps=15000):
    ti.init(arch=ti.cpu, cpu_max_num_threads=1, offline_cache=False)
    R = float(nr)
    s = LBM2DAxialSolver(Lx=R, Ly=float(nz), nz=nz, dx=1.0, dt=1.0)
    s.eos = 0
    s.visco = nu
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.rho.fill(1.0)
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])

    lam = 2.4048255577
    rc = (np.arange(nr) + 0.5)
    u0_host = 1e-3 * j0(lam * rc / R)
    u0_field = ti.field(float, shape=(nr,))
    u0_field.from_numpy(u0_host.astype(np.float32))

    s.set_time_lattice(1.0)
    s.flow.init_flow_strict()

    @ti.kernel
    def init():
        for i, j in ti.ndrange(s.nr, s.nz):
            r = s.r_field[i]
            u0 = u0_field[i]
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
        if t % 300 == 0:
            u_axis = float(s.v[0, nz // 2][1])
            times.append(t)
            amps.append(u_axis)
    return np.array(times), np.array(amps)


def fit_rate(t, a):
    """Fit decay rate: ln|a| = -rate*t + const. Return rate and R²."""
    mask = np.abs(a) > 1e-9
    if mask.sum() < 4:
        return np.nan, 0.0
    y = np.log(np.abs(a[mask]))
    x = t[mask]
    slope, intercept = np.polyfit(x, y, 1)
    # R²
    y_fit = slope * x + intercept
    ss_res = np.sum((y - y_fit) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    return -slope, 1.0 - ss_res / ss_tot


print("=== Decay-rate RATIO test (eliminates eigenvalue/R convention) ===")
rates = {}
for nu in (0.1, 0.2, 0.4):
    t, a = run_decay(nu=nu, steps=15000)
    rate, r2 = fit_rate(t, a)
    rates[nu] = rate
    print(f"nu={nu}: rate={rate:.6f}  (R²={r2:.4f})")

print()
if all(np.isfinite(rates[n]) for n in (0.1, 0.2, 0.4)):
    r12 = rates[0.1] / rates[0.2]
    r24 = rates[0.2] / rates[0.4]
    print(f"rate(0.1)/rate(0.2) = {r12:.4f}  (nu_eff=0.5nu+1/12 -> 0.727, nu_eff=nu -> 0.500)")
    print(f"rate(0.2)/rate(0.4) = {r24:.4f}  (nu_eff=0.5nu+1/12 -> 0.647, nu_eff=nu -> 0.500)")
    print()
    if abs(r12 - 0.5) < 0.08 and abs(r24 - 0.5) < 0.08:
        print("VERDICT: nu_eff ∝ nu (correct viscosity, c~0.44 from eigenvalue convention).")
        print("The +12% bias is NOT in streaming/collision — it lives in the Guo force injection!")
    else:
        print("VERDICT: ratios deviate from 0.5 -> nu_eff = 0.5nu + 1/12 (bulk streaming bias).")
