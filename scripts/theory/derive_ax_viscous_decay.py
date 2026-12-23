"""Decisive experiment: is ν_eff = 0.5ν + 1/12 from the streaming/collision
(or the Guo force)? Measure ν_eff via UNFORCED viscous decay (no body force).

The axisymmetric diffusion operator on a pipe (u(R)=0, ∂u/∂r(0)=0) has modes
J0(λ_n r/R) with λ_1 ≈ 2.4048. A J0 velocity field decays as exp(-ν λ² t/R²).
Measuring the decay rate gives ν_eff directly — with NO Guo force in play.

If ν_eff = 0.5ν+1/12 here too → the bias is in streaming/collision (bulk
f-BGK equivalence broken). If ν_eff = ν → the bias is in the Guo force.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
import taichi as ti
from scipy.special import j0

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW


def run_decay(nr=80, nz=8, nu=0.2, steps=40000, lam=2.4048255577):
    """Init u_z = U0*J0(lam*r/R) (fundamental pipe mode), no force, measure decay."""
    ti.init(arch=ti.cpu, cpu_max_num_threads=1, offline_cache=False)
    R = float(nr)
    s = LBM2DAxialSolver(Lx=R, Ly=float(nz), nz=nz, dx=1.0, dt=1.0)
    s.eos = 0
    s.visco = nu
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.rho.fill(1.0)
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])  # NO body force

    # Precompute J0 profile on host (can't call scipy in Taichi kernel)
    rc = (np.arange(nr) + 0.5)
    u0_host = 1e-3 * j0(lam * rc / R)
    u0_field = ti.field(float, shape=(nr,))
    u0_field.from_numpy(u0_host.astype(np.float32))

    # Skip the solver's first-step u=0 re-init by calling it ourselves first
    # (init_flow_G is invoked on first step when t<EPS). We init flow G, then
    # overwrite with the J0 profile. Also bump t to avoid re-init at step 0.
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
        if t % 500 == 0:
            u_axis = float(s.v[0, nz // 2][1])
            times.append(t)
            amps.append(u_axis)
    return np.array(times), np.array(amps)


print("=== UNFORCED J0-mode viscous decay: direct ν_eff measurement ===")
print("(no body force -> isolates streaming/collision from the Guo force)")
for nu in (0.1, 0.2, 0.4):
    t, a = run_decay(nu=nu, nr=80, steps=15000)
    lam = 2.4048255577
    R = 80.0
    print(f"  nu_in={nu}: t[:4]={t[:4]}, a[:4]={np.round(a[:4],8)}, "
          f"a[-2:]={np.round(a[-2:],8)}")
    mask = np.abs(a) > 1e-9
    if mask.sum() > 3:
        slope = np.polyfit(t[mask], np.log(np.abs(a[mask])), 1)[0]
        nu_eff = -slope / (lam**2 / R**2)
        pred = 0.5 * nu + 1.0 / 12.0
        print(f"  nu_in={nu}: nu_eff={nu_eff:.5f}  "
              f"pred 0.5*nu+1/12={pred:.5f}  (ratio {nu_eff/pred:.4f})  "
              f"nu itself = {nu:.2f}")
