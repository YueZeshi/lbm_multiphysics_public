"""Analyse pipe flow profile: fit effective R and nu from simulation data."""

import sys

import numpy as np

# Windows GBK consoles cannot encode the unicode superscripts used in the
# analysis prints — force UTF-8 output with lossy fallback.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

if __name__ == "__main__":
    sys.path.insert(0, "src")
    import taichi as ti

    from LBM.LBM_ax import LBM2DAxialSolver
    from LBM.util.flag import BC_FLOW

    nr, nz = 40, 20
    nu_LU = 0.2; F_z = 2e-5

    ti.init(arch=ti.cpu, offline_cache=False)
    s = LBM2DAxialSolver(Lx=float(nr), Ly=float(nz), nz=nz, dx=1.0, dt=1.0)
    s.eos = 0; s.visco = nu_LU
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.rho.fill(1.0)
    s.ext_f[None] = ti.Vector([0.0, F_z, 0.0])

    @ti.kernel
    def init():
        for i,j in ti.ndrange(s.nr, s.nz):
            r = s.r_field[i]
            for k in range(9):
                s.G_comp[i,j][k] = r * s.w9[k]
                s.G_buffer[i,j][k] = r * s.w9[k]
    init()

    for step in range(50000):
        s.step()

    # Profile: average over z, exclude 1 cell from each z-boundary for safety
    uz = np.zeros(nr)
    for j in range(nz):
        for i in range(nr):
            uz[i] += s.v[i,j][1]
    uz /= nz

    rc = np.array([(i+0.5) for i in range(nr)])  # cell centers
    # Fit parabola: u = A - B*r**2 → U_max = A, R = sqrt(A/B)
    A = np.column_stack([np.ones(nr), -rc**2])
    coeff, *_ = np.linalg.lstsq(A, uz, rcond=None)
    U_fit, B = coeff
    R_fit = np.sqrt(U_fit/B) if B > 0 else 0
    nu_fit = F_z * R_fit**2 / (4 * U_fit)

    print("Fit results:")
    print(f"  U_max = {U_fit:.6f} (expected {F_z*nr**2/(4*nu_LU):.6f})")
    print(f"  R_eff = {R_fit:.2f} LU (domain = {nr} LU)")
    print(f"  nu_eff = {nu_fit:.6f} (input = {nu_LU})")
    print(f"  Profile shape: u ∝ (1 - (r/{R_fit:.2f})²)")
    print("\nRadial profile validation:")
    uz_ana = U_fit * (1 - (rc/R_fit)**2)
    l2 = np.sqrt(np.sum((uz-uz_ana)**2)/np.sum(uz_ana**2))
    print(f"  Self-consistency L2 error = {l2:.4e}")
    print(f"\n{'r':>6} {'u_num':>10} {'u_fit':>10} {'u_exp(R=40)':>14}")
    for i in range(0, nr, max(1,nr//5)):
        u_exp = F_z*nr**2/(4*nu_LU)*(1-(rc[i]/nr)**2)
        print(f"{rc[i]:>6.1f} {uz[i]:>10.6f} {uz_ana[i]:>10.6f} {u_exp:>14.6f}")
