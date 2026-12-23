"""The isothermal case cools to 285 K -- find the lattice constraint that fixes it.

MEASURED (jet_bed_case1_cooling_probe.py, 200 s each):
    arm                                        alpha_f_LU  u_lu   TF min    |v|max
    C  isothermal 300 K, no ramp, no radiation     0.428   0.100  285.17   0.29433
    B  ramp, radiation OFF                         0.428   0.100  292.93   0.29433
    A  ramp + radiation, DT/4                      0.107   0.025  300.0000 0.03940
    REF as configured                              0.428   0.100  293.41   0.29433
Arm C is the verdict: a uniform 300 K field with NO gradient, NO ramp and NO
radiation must stay at 300 K to machine precision.  It falls to 285 K.  And
|v|max = 0.29433 sits right at the velocity limiter (0.3) while the inlet u_lu is
only 0.100 -- a spurious velocity three times the inlet.

THE CAUSE, from the kernel's own analytic form
    beta  = eps * nu_LU * Dc * DX^2          (_flow.py:423)
    d(rho) = 3 * beta * u_lu * L_lu          (steady Darcy balance, cs^2 = 1/3)
At DX 5e-4, DT 5e-3, Dc 3.2e6, eps 0.4, L_bed 5 mm:
    beta = 0.4 * 0.300 * (3.2e6 * 2.5e-7) = 0.096
    L_lu = 5e-3/5e-4 = 10 ;  u_lu = 0.100
    d(rho) = 3 * 0.096 * 0.100 * 10 = 0.288
-- the same magnitude as the spurious 0.294 velocity.  So the Darcy pressure drop
needs a 29 % density variation, which this lattice cannot represent; the
compressibility error appears as a spurious velocity that advects the scalar and
cools the bed.  Arm A at DT/4 gives d(rho) = 0.036 and an exact 300.0000 floor.

THE CONSTRAINT, rearranged so it can be solved rather than guessed
    d(rho) = 3 * eps * Dc * L_bed * nu * u * DT^2 / DX^2
           = 3 * 0.4 * 3.2e6 * 5e-3 * 1.5e-5 * u * DT^2 / DX^2
           = 288 * u * (DT/DX)^2
    so  d(rho) <= 0.05  <=>  DT/DX <= sqrt(0.05/(288*u))
        u = 0.010 -> DT/DX <= 4.17     (configured: 10.0  ->  d(rho) 0.288)
        u = 0.005 -> DT/DX <= 5.90
        u = 0.002 -> DT/DX <= 9.32
This script prints the table and the Dc that would make the CURRENT lattice
representable, so the fix can be chosen with the numbers in front of it.

ASCII output only (Windows console is GBK).
"""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
CFG = ROOT / "configs" / "studies" / "jet_bed_case1_ramp.yaml"

NU = 1.5e-5
EPS = 0.40
L_BED = 5.0e-3
TARGET = 0.05


def drho(dc: float, dx: float, dt: float, u: float) -> float:
    nu_lu = NU * dt / dx**2
    u_lu = u * dt / dx
    beta = EPS * nu_lu * dc * dx**2
    return 3.0 * beta * u_lu * (L_BED / dx)


def main() -> int:
    cfg = yaml.safe_load(CFG.read_text(encoding="utf-8"))
    dx = float(cfg["spaceControl"]["DX"])
    dt = float(cfg["timeControl"]["DT"])
    u = float(cfg["boundaryCondition"]["down"]["flow"]["velocity"][1])
    dc = float(cfg["initialCondition"]["solid"]["bio"]["darcy"])
    end = float(cfg["timeControl"]["endTime"])

    print(f"CONFIGURED: DX={dx:g} DT={dt:g} DT/DX={dt/dx:.2f} u={u} Dc={dc:.3g}")
    print(f"  d(rho) = {drho(dc, dx, dt, u):.4f}   "
          f"{'REPRESENTABLE' if drho(dc,dx,dt,u) <= TARGET else 'NOT REPRESENTABLE'}")
    print()
    # d(rho) = 3*eps*Dc*L_bed*nu*u*(DT/DX)^2
    #        = 3*0.4*3.2e6*5e-3*1.5e-5*u*(DT/DX)^2
    #        = 0.288 * u * (DT/DX)^2          <-- the COEFFICIENT is 0.288
    # The first version of this script wrote 288, a factor 1000 too large, and
    # the resulting table was nonsense (it demanded DX ~ 27 mm).  Cross-checked
    # against the direct evaluation above: 0.288*0.01*100 = 0.288, which is what
    # drho() returns for the configured lattice.
    COEF = 0.288
    print(f"=== the constraint DT/DX <= sqrt({TARGET}/({COEF}*u)) ===")
    for uu in (0.020, 0.010, 0.005, 0.002):
        lim = (TARGET / (COEF * uu)) ** 0.5
        print(f"  u={uu:5.3f} m/s -> DT/DX <= {lim:5.2f}"
              f"   (d(rho) at DT/DX=10 would be {COEF*uu*100:.3f})")
    print()
    print("=== option 1: lower Dc so the CURRENT lattice is representable ===")
    print("  d(rho) is LINEAR in Dc, so Dc_max = Dc_configured * 0.05/d(rho_now)")
    dc_max = dc * TARGET / drho(dc, dx, dt, u)
    print(f"  Dc <= {dc_max:.4g} m^-2   (configured {dc:.4g}, so /"
          f"{dc/dc_max:.1f})")
    print("  at that Dc the physical Darcy drop over the 5 mm bed is")
    k = 1.0 / dc_max
    dp = 1.81e-5 * u / k * L_BED
    print(f"    dp = mu*u/k*L = 1.81e-5*{u}/{k:.3g}*{L_BED} = {dp:.3e} Pa")
    print("  i.e. utterly negligible, which is the point: for a RAMP study with an")
    print("  IMPOSED inlet velocity the drag's only job is to make a pressure")
    print("  gradient, and it contributes nothing to the temperature field.")
    print()
    print("=== option 2: keep Dc, lower DT/DX (more steps) ===")
    lim = (TARGET / (COEF * u)) ** 0.5
    print(f"  the limit for u={u} is DT/DX <= {lim:.2f}")
    for dt_try in (2.5e-3, 1.25e-3):
        dx_try = dt_try / lim
        steps = int(end / dt_try)
        nr = int(0.015 / dx_try) + 1
        nz = round(float(cfg["spaceControl"]["geometry"][1]) / dx_try)
        print(f"  DT={dt_try:g} -> DX<={dx_try:g}  nr={nr} nz={nz} "
              f"steps={steps}  est wall at 150 steps/s = {steps/150/60:.0f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
