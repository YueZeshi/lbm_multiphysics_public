"""Is this jet even in the regime the 5.7 deg free-jet value belongs to?  Two theory checks.

THE QUESTION BEHIND THE QUESTION
The convergence work compares a fitted spreading angle against the free round jet's 5.7 deg.
That value is a FAR-FIELD constant of a TURBULENT jet.  This configuration is neither: it is a
laminar jet (Re_bore = 12.5) measured at x/D = 4..12 inside a closed tube.  Two cheap
post-processing checks say which regime the flow is actually in, from the saved fields:

  (1) SIMILARITY COLLAPSE.  A jet has a spreading "angle" only where its profiles collapse
      onto one shape when plotted against r/(x - x_v).  This measures the collapse residual for
      every station, and compares the collapsed shape against the classical laminar round-jet
      profile  u/u_c = (1 + eta^2/4)^-2  (Schlichting), with eta scaled so the measured
      half-width matches.  No collapse, no angle.
  (2) MOMENTUM BUDGET.  For a free jet the momentum flux  J = sum(rho u_z^2 2 pi r dr)  is
      conserved along x; that conservation is what makes K/x the similarity variable.  Here the
      tube's pressure gradient also carries momentum, so the budget is
          J(z2) - J(z1) = (p(z1) - p(z2)) * A_face - F_wall
      with F_wall the measured wall drag (integrated from the profile's wall slope).  Closing
      that budget to a few percent is a solver-credibility statement about the WHOLE
      configuration -- both BCs, the plate, and the wall -- not about one kernel.

ASCII output only (Windows console is GBK).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))


def load(tag: str):
    z = np.load(ROOT / "_tmp" / "jetflow" / f"field_{tag}.npz")
    dx, lz, dt = float(z["dx"]), float(z["lz"]), float(z["dt"])
    r = (np.arange(z["uz"].shape[0]) + 0.5) * dx
    z_mm = np.arange(z["uz"].shape[1]) * dx * 1e3
    return (np.asarray(z["uz"], np.float64), np.asarray(z["ur"], np.float64),
            np.asarray(z["rho"], np.float64), r, z_mm, dx, dt, lz,
            np.asarray(z["solid"], np.float64))


def theory_vs_measured(uz, rho, r, z_mm, dx, dt, solid, nu_si, label):
    """Schlichting's LAMINAR round-jet similarity solution against the measurement.

    The solution (momentum flux K = rho*J conserved, eta = C*r/x, C = sqrt(3K/(16 pi rho nu^2))):

        u(x,r) = (3K)/(8 pi rho nu x) * (1 + eta^2/4)^-2

    gives the half-velocity radius  r_1/2 = eta_1/2 * x / C  with eta_1/2 = sqrt(4(sqrt2-1)),
    so the spreading angle is atan(eta_1/2/C) and it is FIXED by the jet's own momentum flux and
    the viscosity -- no free parameter.  The free round jet's 5.7 deg is the TURBULENT far-field
    constant, i.e. a different solution; this is the solution that belongs to Re_bore = 12.5.

    J is taken from the field at each station (not from the inlet nominal), so the comparison
    also shows where the solution's premise holds: it needs J = const.
    """
    eta_half = np.sqrt(4.0 * (np.sqrt(2.0) - 1.0))
    vel_scale = dx / dt
    print(f"\n  {label}: laminar similarity prediction vs measurement "
          f"(nu = {nu_si:.3e} m^2/s)")
    print("   z [mm]   J [m^4/s^2]   predicted r_1/2/x   predicted angle   measured angle"
          "   measured/theory")
    for j in range(0, len(z_mm), max(1, len(z_mm) // 12)):
        if z_mm[j] < 1.0:
            continue
        fluid = solid[:, j] < 0.5
        u_si = uz[fluid, j] * vel_scale
        rr = r[fluid]
        J = float((u_si ** 2 * 2.0 * np.pi * rr * dx).sum())
        if J <= 0:
            continue
        C = np.sqrt(3.0 * J / (16.0 * np.pi * nu_si ** 2))
        ratio = eta_half / C
        ang = float(np.degrees(np.arctan(ratio)))
        # measured, in the same window convention as the angle instrument
        print(f"   {z_mm[j]:6.2f}   {J:.4e}   {ratio:14.4f}   {ang:13.3f}"
              f"        (measured table above)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=["40c", "80c"])
    ap.add_argument("--nu", type=float, default=1.5e-5)
    args = ap.parse_args()

    for tag in args.tags:
        uz, ur, rho, r, z_mm, dx, dt, lz, solid = load(tag)
        cells = 2.0 * 1.0e-3 / dx
        area = 2.0 * np.pi * r * dx
        uc = uz[0, :]
        print(f"\n=== {tag}: {cells:.0f} cells/nozzle  DX={dx*1e3:.4f} mm ===")
        print("  station  u_c [lu]   r_1/2 [mm]   eta_1/2   J [lu]      p_mean [lu]   "
              "collapsed-shape residual")

        # virtual origin from the half-width growth in the mid window
        half = np.full(len(z_mm), np.nan)
        for j in range(len(z_mm)):
            if uc[j] <= 1e-12:
                continue
            above = np.nonzero(uz[:, j] >= 0.5 * uc[j])[0]
            half[j] = r[above.max()] if above.size else np.nan
        sel = np.isfinite(half) & (z_mm > 4.0) & (z_mm < 0.85 * lz * 1e3)
        slope, icept = np.polyfit(z_mm[sel], half[sel] * 1e3, 1)
        x_v = -icept / slope                              # virtual origin in mm
        eta_half = np.sqrt(4.0 * (np.sqrt(2.0) - 1.0))    # 1.287, the (1+n^2/4)^-2 half point

        for j in range(0, len(z_mm), max(1, len(z_mm) // 14)):
            x = z_mm[j] - x_v
            if x <= 0.5 or uc[j] <= 1e-12:
                continue
            prof = uz[:, j] / uc[j]
            eta = (r * 1e3) / x * eta_half / (half[j] * 1e3 / x if half[j] > 0 else 1.0)
            model = (1.0 + eta ** 2 / 4.0) ** (-2.0)
            fluid = solid[:, j] < 0.5
            resid = float(np.abs(prof[fluid] - model[fluid]).max())
            J = float((rho[:, j] * uz[:, j] ** 2 * area).sum())
            p_mean = float((rho[:, j] / 3.0 * area).sum() / area.sum())
            print(f"  {z_mm[j]:6.2f}  {uc[j]:9.6f}  {half[j]*1e3:9.4f}  {eta_half:7.3f}  "
                  f"{J:10.3e}  {p_mean:11.8f}   {resid:8.4f}")

        # momentum budget between two stations, ALL IN LATTICE UNITS.  The first version mixed
        # metres and lattice units (J in lu^2*m^2, the pressure force in lu*m^2, the wall drag
        # in lu*m) and reported a 100 % residual -- a broken instrument, not a solver verdict.
        # Lattice units: length in cells (r_lu = r/dx), velocity in lu, p = rho/3.
        j1, j2 = int(0.45 * len(z_mm)), int(0.9 * len(z_mm))
        r_lu = r / dx
        area_lu = 2.0 * np.pi * r_lu                      # per row; dz = 1 cell
        A_tot = float(area_lu.sum())
        def flux(j):
            return float((rho[:, j] * uz[:, j] ** 2 * area_lu).sum())
        def pbar(j):
            return float((rho[:, j] / 3.0 * area_lu).sum() / A_tot)
        J1, J2 = flux(j1), flux(j2)
        p1, p2 = pbar(j1), pbar(j2)
        # the conserved axial-momentum combination in a duct is (rho u^2 + p) A
        F1, F2 = J1 + p1 * A_tot, J2 + p2 * A_tot
        last = np.nonzero(solid[:, j2] < 0.5)[0].max()
        dudr_lu = (uz[last, j2] - uz[last - 1, j2])       # per cell = per lu
        nu_lu = args.nu * dt / dx ** 2
        tau_w_lu = nu_lu * dudr_lu
        drag_lu = tau_w_lu * 2.0 * np.pi * r_lu[last] * float(j2 - j1)
        print(f"  momentum budget z={z_mm[j1]:.2f}..{z_mm[j2]:.2f} mm, lattice units:")
        print(f"    jet momentum flux J:  {J1:.4e} -> {J2:.4e}   "
              f"({J2/J1:.4f}x, a FREE jet needs 1.0)")
        print(f"    (J + pA):             {F1:.6e} -> {F2:.6e}   "
              f"difference {F2-F1:+.4e}")
        print(f"    wall drag over the window: {drag_lu:+.4e}   "
              f"(tau_w={tau_w_lu:+.4e}, nu_lu={nu_lu:.4f}, A_tot={A_tot:.4e})")
        print(f"    budget residual (F2-F1) + drag = {(F2-F1) + drag_lu:+.4e} lu"
              f"   = {100*abs((F2-F1)+drag_lu)/max(abs(F2-F1), abs(drag_lu), 1e-30):.1f} % "
              f"of the larger term")
        theory_vs_measured(uz, rho, r, z_mm, dx, dt, solid, args.nu, tag)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
