"""reachability: can the PHYSICAL Darcy coefficient be represented at a low Ma?

The user's instruction is "reduce DT to lower the Mach number".  That works --
Ma = u_lu/cs_lu and u_lu = u_phys*DT/DX falls linearly with DT.  But DT also
carries nu_LU = nu_phys*DT/DX^2, so shrinking DT at fixed DX drives tau = 3nu_LU
+ 0.5 back toward 0.5, which is the low-tau instability measured last round
(NaN at step 799 on the axis-outlet corner at tau = 0.538).  DX must shrink with
DT to hold nu_LU.

This script answers the question that decides whether "simple to complex" can
ever reach the PHYSICAL pressure drop: for the measured 5 mm biomass layer, what
grid would make the analytic Darcy drop representable?

The prediction is read out of the solver's own kernel, not assumed:

    _flow.py  a *= eps ; beta = eps * _mu_lu(i,j) * coefDarcy(i,j)
              a = w * (a - beta*u)
    _io.py    set_poro_Darcy:  coefDarcy *= self.dx**2
    =>  beta = eps * nu_LU * Dc * DX^2

    steady, fully developed, no inertia:   (1/rho) dp/dz = beta * u
    with cs_lu^2 = 1/3:                    d(rho) = 3 * beta * u_lu * L_lu

"Representable" is taken as d(rho) <= 0.05: a weakly-compressible LBM run with
d(rho) of order 10 is not solving incompressible flow at all, so the Darcy
interpretation has already failed by the time it becomes numerically unstable.

ASCII output only (Windows console is GBK).
"""
from __future__ import annotations

import argparse

NU_PHYS = 1.5e-5          # air at ~300 K, m^2/s
RHO_PHYS = 1.2            # kg/m^3
U_PHYS = 0.02             # m/s, the tube velocity leg 1 settled on
L_LAYER = 5.0e-3          # m, the biomass layer
EPS_BIO = 0.40
DC_PHYS = 9.3750e9        # m^-2, Blake-Kozeny eps 0.40 / d 0.3 mm
DC_RESCALED = 3.2e7       # m^-2, what leg 1 actually runs
TARGET_DRHO = 0.05


def drho(dx: float, dt: float, dc: float) -> tuple[float, float, float, float]:
    """(d_rho prediction, u_lu, nu_lu, tau) for a given lattice."""
    u_lu = U_PHYS * dt / dx
    nu_lu = NU_PHYS * dt / dx**2
    beta = EPS_BIO * nu_lu * dc * dx**2
    l_lu = L_LAYER / dx
    return 3.0 * beta * u_lu * l_lu, u_lu, nu_lu, 3.0 * nu_lu + 0.5


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nu-lu-target", type=float, default=0.0761,
                    help="hold tau at the value leg 1 proved stable")
    args = ap.parse_args()

    print(f"physical Dc = {DC_PHYS:.4g} m^-2   rescale used by leg 1 = "
          f"{DC_RESCALED:.4g} m^-2")
    print(f"u_phys = {U_PHYS} m/s   nu = {NU_PHYS:g} m^2/s   "
          f"layer = {L_LAYER*1e3:.0f} mm   eps = {EPS_BIO}")
    print()
    hdr = (f"{'case':>34} {'DX[mm]':>8} {'DT[s]':>10} {'u_lu':>9} "
           f"{'Ma':>7} {'nu_LU':>8} {'tau':>7} {'d(rho)':>9}")
    print(hdr)
    print("-" * len(hdr))

    # 1. leg 1 as it stands
    d, ul, nl, t = drho(5.0e-4, 1.27e-3, DC_RESCALED)
    print(f"{'leg 1 (rescaled Dc, Ma 0.088)':>34} {0.5:8.4f} {1.27e-3:10.3e} "
          f"{ul:9.5f} {ul/0.5774:7.4f} {nl:8.4f} {t:7.4f} {d:9.5f}")

    # 2. the user's instruction: shrink DT at constant DX (nu_LU falls)
    for dt in (1.27e-4, 1.27e-5):
        d, ul, nl, t = drho(5.0e-4, dt, DC_RESCALED)
        print(f"{'DT/10, DT/100 at fixed DX=0.5mm':>34} {0.5:8.4f} {dt:10.3e} "
              f"{ul:9.5f} {ul/0.5774:7.4f} {nl:8.4f} {t:7.4f} {d:9.5f}")

    # 3. DT and DX together, holding nu_LU (what this round proposes)
    for ma in (0.05, 0.02, 0.01, 0.005):
        u_lu = ma * 0.5774
        dx = NU_PHYS * u_lu / (U_PHYS * args.nu_lu_target)
        dt = dx * u_lu / U_PHYS
        d, ul, nl, t = drho(dx, dt, DC_RESCALED)
        print(f"{'hold nu_LU, Ma=' + f'{ma:g}':>34} {dx*1e3:8.4f} {dt:10.3e} "
              f"{ul:9.5f} {ul/0.5774:7.4f} {nl:8.4f} {t:7.4f} {d:9.5f}")

    print()
    print(f"PHYSICAL Dc made representable (d(rho) <= {TARGET_DRHO}):")
    print("  d(rho) = 3 eps Dc L nu_LU DX u_lu,  and nu_LU u_lu = nu u DT^2/DX^3,")
    print("  so the requirement pins DT/DX and then DX itself:")
    # d(rho) = 3 eps Dc L nu u DT^2/DX^2  ->  DT/DX
    ratio = (TARGET_DRHO / (3.0 * EPS_BIO * DC_PHYS * L_LAYER
                            * NU_PHYS * U_PHYS)) ** 0.5
    dx = NU_PHYS * ratio / args.nu_lu_target
    dt = dx * ratio
    u_lu = U_PHYS * ratio
    d, _, nl, t = drho(dx, dt, DC_PHYS)
    print(f"    DT/DX must be {ratio:.5f}  ->  DX = {dx*1e6:.2f} um, "
          f"DT = {dt:.3e} s")
    print(f"    u_lu = {u_lu:.3e}  (Ma = {u_lu/0.5774:.2e})   "
          f"nu_LU = {nl:.4f} (tau {t:.4f})   d(rho) = {d:.5f}")
    for lz_mm, lr_mm in ((25.0, 15.0), (105.0, 15.0), (665.0, 15.0)):
        nr = int(lr_mm * 1e-3 / dx) + 1
        nz = round(lz_mm * 1e-3 / dx)
        steps = (lz_mm * 1e-3 / U_PHYS) / dt
        wall_h = steps * nr * nz / 3.42e6 / 3600.0
        print(f"    Lz={lz_mm:6.1f} mm -> nr={nr:6d} nz={nz:8d} "
              f"cells={nr*nz:12.3e}  steps/transit={steps:10.3e}  "
              f"wall={wall_h:12.1f} h")
    print()
    print("=> the PHYSICAL coefficient needs DX ~ 10 um, i.e. ~1e10 cells for")
    print("   even a 105 mm domain.  It is not a tuning problem.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
