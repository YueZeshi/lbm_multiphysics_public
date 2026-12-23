"""Audit finding F1, part 4: is 3D NEBB actually applying a no-slip wall?

Part 3 (`bc_f1_nebb_amplitude_2d.py`) established that in 2D, NEE and NEBB both
give the textbook Poiseuille amplitude (-0.444%) at this working point, so the
two models agree there.  In 3D they do NOT: NEE gives +1.301% but NEBB gives
-49.07%, i.e. NEBB drives less than half the analytic flow, yet it leaks no
mass.  A control that is half the right answer is not automatically a healthy
control, and it is not automatically broken either -- a wall that implements
the no-slip condition halfway would do exactly this.

The honest discriminator is the momentum balance, not the amplitude:

    body force input per cell      = ext_f * rho  (per unit volume, per step)
    wall momentum sink per unit area = rho * nu * du/dn at each wall
    steady state: total input == total sink

If NEBB's walls really remove momentum at the no-slip rate for the observed
profile, then the profile is a legitimate Poiseuille solution to a DIFFERENT
effective channel -- and the -49% means the effective half-height is ~sqrt of
it, i.e. the wall sits about halfway into the first cell.  That would be a
geometrical/staggered-grid convention issue, not a mass bug.

This probe measures, for each model, the near-wall velocity gradient in the
FIRST FLUID CELL on both sides, the implied wall stress, and compares the
momentum budget to the body-force input.  It reports:

  * u profile (mean over the periodic axes) -- shape AND scale
  * parabolic fit over interior cells, giving u_max_fit and the effective H
  * du/dn in the first cell vs u_max/H_geom for a true parabola
  * the ratio (integrated body force) / (integrated wall stress)
"""
from __future__ import annotations

import sys

import numpy as np
import taichi as ti

sys.path.insert(0, "src")

from LBM.LBM3D import LBM3DSolver  # noqa: E402
from LBM.util.flag import BC_FLOW, BC_MODEL, COLLISION_MODEL, STREAMING_MODEL  # noqa: E402

NU_LU = 0.1
FX_LU = 1e-4
NX, NY, NZ = 20, 16, 12
H_GEOM = NY - 1                    # on-grid walls => half-height in cells
DX, DT = 2.0e-4, 5.0e-5
STEPS = 8000


def build(model):
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    s = LBM3DSolver(NX * DX, NY * DX, NZ * DX, DX, DT, "f1n3d",
                    isThermal=False, isChemical=False,
                    collision_model=COLLISION_MODEL.BGK,
                    streaming_model=STREAMING_MODEL.AB)
    s.boundary_condition_model = model
    for face, bc in ((0, BC_FLOW.periodic), (1, BC_FLOW.periodic),
                     (2, BC_FLOW.wall), (3, BC_FLOW.wall),
                     (4, BC_FLOW.periodic), (5, BC_FLOW.periodic)):
        s.set_BC(face, bc)
    s.set_viscosity(NU_LU * DX * DX / DT)
    s.ext_f[None] = ti.Vector([FX_LU, 0.0, 0.0])
    s.init_simulation()
    return s


def march(s, steps=STEPS):
    for _ in range(steps):
        s.step()
    rho = s.rho.to_numpy()
    ux = s.v.to_numpy()[..., 0]          # (NX, NY, NZ)
    prof = ux.mean(axis=(0, 2))          # keep wall-normal y
    return np.asarray(prof, dtype=np.float64), np.asarray(rho, dtype=np.float64)


def analyse(tag, prof, rho):
    n = prof.size
    y = np.arange(n, dtype=np.float64)
    u_true = FX_LU * H_GEOM**2 / (8.0 * NU_LU)   # reference analytic max

    print()
    print("--- %s ---" % tag)
    print("  y   u_mean(y)")
    for j, u in enumerate(prof):
        print("  %-3d %+.8e" % (j, u))

    # interior = every cell that is not one of the two wall rows
    interior = slice(1, n - 1)
    # least-squares parabola u = a*(y - y0)^2 + c over interior cells
    coef = np.polyfit(y[interior], prof[interior], 2)
    a, b, c = coef
    y0 = -b / (2.0 * a) if a != 0 else float("nan")
    u_fit_max = c - b * b / (4.0 * a) if a != 0 else float("nan")
    resid = prof[interior] - np.polyval(coef, y[interior])
    rms = float(np.sqrt(np.mean(resid**2)))

    # effective half-height from the fitted curvature: for u = umax(1-(y/H)^2),
    # the leading coefficient is -umax/H^2
    h_eff = float(np.sqrt(abs(u_fit_max / a))) if (a != 0 and u_fit_max != 0) else float("nan")

    print("  parabola fit over interior: a=%+.6e  vertex y0=%.4f  u_fit_max=%+.8e"
          % (a, y0, u_fit_max))
    print("  fit rms residual = %.3e   (rel to u_fit_max: %.2e)"
          % (rms, rms / abs(u_fit_max) if u_fit_max else float("nan")))
    print("  u_max(searched) = %.8e   analytic(F*H^2/8nu) = %.8e   ratio = %.4f"
          % (np.max(np.abs(prof)), u_true, np.max(np.abs(prof)) / u_true))
    print("  effective half-height from curvature: H_eff = %.4f cells "
          "(geometry says %.1f)" % (h_eff, H_GEOM))

    # near-wall gradient in the first/last fluid cell vs true parabola slope
    rho_mean = float(np.mean(rho))
    dudn_lo = abs(prof[1] - prof[0])            # across wall row -> first fluid
    dudn_hi = abs(prof[-1] - prof[-2])
    slope_ref = 2.0 * u_true / H_GEOM           # |du/dn| at the wall for parabola
    print("  |du/dn| first fluid cell: lo=%.6e hi=%.6e  (parabola ref %.6e)"
          % (dudn_lo, dudn_hi, slope_ref))
    tau_lo = rho_mean * NU_LU * dudn_lo
    tau_hi = rho_mean * NU_LU * dudn_hi
    print("  wall stress (rho*nu*du/dn): lo=%.6e hi=%.6e" % (tau_lo, tau_hi))

    # momentum budget: body force input vs integrated wall stress
    # force input per unit volume drives the whole channel: total = F * volume
    # / area = F * H_geom (per unit wall area, counting both walls halves it)
    input_per_area = rho_mean * FX_LU * (n * 1.0) / 2.0
    sink_per_area = 0.5 * (tau_lo + tau_hi)
    print("  body-force input per unit wall area = %.6e" % input_per_area)
    print("  wall sink per unit wall area        = %.6e" % sink_per_area)
    print("  input/sink = %.4f" % (input_per_area / sink_per_area
                                   if sink_per_area else float("inf")))
    return {
        "u_max": float(np.max(np.abs(prof))),
        "u_fit_max": float(u_fit_max),
        "ratio": float(np.max(np.abs(prof)) / u_true),
        "H_eff": h_eff,
        "in_over_sink": float(input_per_area / sink_per_area) if sink_per_area else float("inf"),
    }


if __name__ == "__main__":
    print("=== F1 part 4: is 3D NEBB a no-slip wall? (momentum budget, not amplitude) ===")
    print("nu_lu=%g F_lu=%g NY=%d NX=%d NZ=%d steps=%d H_geom=%d cells"
          % (NU_LU, FX_LU, NY, NX, NZ, STEPS, H_GEOM))

    r_nee = analyse("3D NEE wall", *march(build(BC_MODEL.NEE)))
    r_nebb = analyse("3D NEBB wall", *march(build(BC_MODEL.NEBB)))

    print()
    print("=== verdict ===")
    print("  %-12s %-12s %-12s %-10s %-10s" %
          ("model", "u_max/u_true", "H_eff(cells)", "input/sink", "fit/u_true"))
    for name, r in (("NEE", r_nee), ("NEBB", r_nebb)):
        print("  %-12s %-12.4f %-12.4f %-10.4f %-10.4f"
              % (name, r["ratio"], r["H_eff"], r["in_over_sink"],
                 r["u_fit_max"] / (FX_LU * H_GEOM**2 / (8.0 * NU_LU))))
    print()
    print("  Read the input/sink column: a STEADY no-slip channel must balance")
    print("  body-force input against integrated wall stress, i.e. ratio ~ 1.")
    print("  A ratio far from 1 means the reported u_max is not a Poiseuille")
    print("  solution of THIS fixture -- either still transient, or the wall")
    print("  model is not removing momentum at the no-slip rate.")
    print("  H_eff says where the wall effectively sits: H_eff << H_geom means")
    print("  the no-slip plane has moved INSIDE the first fluid cell.")
