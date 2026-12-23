"""Role: report the lattice drag number a porous Dc lands on, and the substep count.

Callers: run by hand
         (``python scripts/experiments/ax_drag_envelope_report.py --dx 1e-3 --dt 5e-3``);
         evidence for ````.

WHY.  ``initialCondition.solid.darcy`` is a PHYSICAL permeability coefficient (m^-2)
that the loader scales to lattice units as ``coefDarcy_lu = Dc * dx**2``
(``src/LBM/LBM_ax/_io.py`` ``set_poro_Darcy``), and the drag then enters the
momentum equation as ``beta = eps * nu_lu * coefDarcy_lu``
(``src/LBM/LBM_ax/_flow.py`` ``_acceleration``).  Two things are decided by that one
number and neither is visible in the YAML:

* whether the default Pade lane is inside its admissible range -- the map
  ``u -> u/(1+beta/2)`` *reflects* for beta > 2, while the exact-exponential lane
  (``-darcy-high``) uses ``(1-exp(-beta))/beta`` and stays monotone for any beta;
* how many radial-FV scalar substeps the closure needs (``m = ceil(d_lu / 0.25)``),
  i.e. the wall-clock cost of a leg.

Because ``Dc * dx**2`` is what matters, halving DX multiplies the lattice drag by
four: the SAME physical permeability can be comfortably stable at one mesh and
explosive at another.  This script prints that mapping so a config's envelope is a
number, not a guess.
"""

from __future__ import annotations

import argparse
import math

# Parker-style values used by the 736 K park3 benchmark legs (benchmarks/park3_ax).
EPS_POROSITY = 0.6          # gas volume fraction inside the particle (1 - porosity 0.4)
CP_GAS = 1000.0             # J/(kg K), thermalPropertiesFluid.capacity
K_GAS = 0.0258              # W/(m K), the constant-conductivity legs
R_GAS = 8.314462618 / 0.0280134
P_REF = 101325.0
MU_305 = 1.872e-5           # sutherland As=1.67212e-06 Ts=170.672 at 305 K
MU_736 = 3.68e-5            # same at 736 K
T_RANGE = (305.0, 736.0)

DCS = [6.0e10, 1.0e9, 1.0e8, 1.0e7, 2.5e6, 2.5e5]


def beta_lu(dc_si: float, dx: float, dt: float, mu: float, eps: float) -> float:
    """Lattice drag coefficient the drag term actually uses."""
    dc_lu = dc_si * dx * dx
    nu_lu = mu * dt / (dx * dx)
    return eps * nu_lu * dc_lu


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dx", type=float, default=1e-3)
    ap.add_argument("--dt", type=float, default=5e-3)
    args = ap.parse_args()
    dx, dt = args.dx, args.dt
    ft = dt / dx**2

    print(f"dx={dx:g} m  dt={dt:g} s  eps={EPS_POROSITY}")
    print(f"alpha(lattice) at constant thermalDiff 1e-5 m^2/s: d_lu={1e-5 * ft:.3g}"
          f"  -> m={max(1, math.ceil(1e-5 * ft / 0.25))}")
    print(f"alpha(lattice) at constant thermalDiff 1e-4 m^2/s: d_lu={1e-4 * ft:.3g}"
          f"  -> m={max(1, math.ceil(1e-4 * ft / 0.25))}")
    print()
    header = (
        f"{'Dc [m^-2]':>11} {'Dc_lu':>10} "
        f"{'beta@305K':>10} {'beta@736K':>10} "
        f"{'Pade@305':>9} {'exp@305':>9} {'Pade@736':>9} {'exp@736':>9}"
    )
    print(header)
    print("-" * len(header))
    for dc in DCS:
        b305 = beta_lu(dc, dx, dt, MU_305, EPS_POROSITY)
        b736 = beta_lu(dc, dx, dt, MU_736, EPS_POROSITY)
        pade = lambda b: 1.0 / (1.0 + 0.5 * b)          # noqa: E731 - local shorthand
        exact = lambda b: (1.0 - math.exp(-b)) / b      # noqa: E731
        print(
            f"{dc:11.3g} {dc * dx * dx:10.3g} "
            f"{b305:10.4g} {b736:10.4g} "
            f"{pade(b305):9.4f} {exact(b305):9.4f} "
            f"{pade(b736):9.4f} {exact(b736):9.4f}"
        )
    print()
    print("beta = 2 is where the default Pade lane starts to reflect (u/(1+beta/2) < 0).")
    print("beta >~ 50 is where the two integrators disagree by more than 10x.")
    print()
    print("THERMAL SIDE (why gas diffusivity matters):")
    for T in T_RANGE:
        rho = P_REF / (R_GAS * T)
        alpha_phys = K_GAS / (rho * CP_GAS)
        print(f"  T={T:5.0f} K  rho={rho:.3f} kg/m^3  alpha=k/(rho*cp)={alpha_phys:.3e} m^2/s"
              f"   d_lu={alpha_phys * ft:.3g}"
              f"   m={max(1, math.ceil(alpha_phys * ft / 0.25))}")
    print("  the measured 736 K legs run alpha = 1e-5 m^2/s (d_lu 0.05, m=1), i.e. Pr = nu/alpha"
          " ~ 4-8; physical N2 gives Pr ~ 0.7 at both ends of the band.")


if __name__ == "__main__":
    main()
