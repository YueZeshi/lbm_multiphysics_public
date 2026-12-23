#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Offline audit of the ``continuous`` band radiation book vs grid spacing.

The book (``src/LBM/app.py::_band_sv_continuous`` + ``GEO/sdf.py::
continuous_band_weights``) is

    sv_i = gain * A * w_i / V_i,     w_i ∝ a_s*exp(-a_s*d_i)*V_i,  Σ w_i = 1

so the TOTAL power ``P = gain*A*sigma*(Tamb^4 - T^4)`` is grid-independent by
construction.  What is NOT grid-independent is *where* it lands: the discrete
set of cells whose centres satisfy ``d_i <= band`` is a point-sampling of a
shell that is only ``band/dx`` cells thick.  When ``band/dx < 1`` the sampled
volume oscillates wildly with dx and the same 16 W is poured into an
arbitrary amount of solid — a numerical (discretisation) artefact, not a
physical error.

This script reproduces the book exactly on the analytic axisymmetric sphere
SDF (the branch the solver takes when the PLIC patches carry the true area)
for a ladder of dx, and reports what actually changes.
"""

from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

SIGMA = 5.670374419e-8
R = 12.7e-3          # Park macro-TGA pellet radius
Z0 = 0.150           # axial centre
A_SPHERE = 4.0 * math.pi * R**2
A_S = 180.0          # OF borderAs  [1/m]
LAMBDA = 1.5e-3      # OF borderL   [m]
T_AMB = 879.0
T0 = 305.0
RHO_APP = 630.0      # apparent solid density at t=0 (OF rho=1050, eps=0.4)
CP = 1800.0          # wood Cp
DOM = (0.053, 0.300)  # ax half-plane extent (r, z)


def band_audit(dx: float):
    nr = int(round(DOM[0] / dx))
    nz = int(round(DOM[1] / dx))
    r = (np.arange(nr) + 0.5) * dx
    z = (np.arange(nz) + 0.5) * dx
    # analytic SDF exactly as _band_sv_continuous builds it
    wgt = np.zeros((nr, nz))
    dist = np.sqrt(r[:, None] ** 2 + (z[None, :] - Z0) ** 2)
    solid = dist < R
    wgt = np.where(solid, r[:, None], 0.0)
    z0 = float((wgt * z[None, :]).sum() / max(wgt.sum(), 1e-30))
    sdf = R - np.sqrt(np.maximum(r[:, None] ** 2 + (z[None, :] - z0) ** 2, 0.0))

    # ax ring volume: 2*pi*r*dr*dz, broadcast to the (nr, nz) half-plane
    vol = np.broadcast_to(2.0 * np.pi * r[:, None] * dx * dx, (nr, nz)).copy()
    inside = solid
    gain = 1.0 - math.exp(-A_S * LAMBDA)
    depth = np.where(inside, sdf, np.inf)
    in_band = inside & (depth <= LAMBDA)
    w = np.where(in_band, A_S * np.exp(-A_S * np.clip(depth, 0.0, None)), 0.0)
    w = w * vol
    w = w / w.sum()
    sv = gain * A_SPHERE * w / np.where(vol > 0.0, vol, 1.0)

    v_band = float(vol[in_band].sum())
    v_solid = float(vol[inside].sum())
    # continuum shell volume for reference
    v_shell_exact = (4.0 / 3.0) * math.pi * (R**3 - (R - LAMBDA) ** 3)
    v_sphere_exact = (4.0 / 3.0) * math.pi * R**3
    # power-weighted mean deposition depth
    d_mean = float((w * np.clip(depth, 0.0, None)).sum())
    # total power check
    pw = gain * A_SPHERE * SIGMA * (T_AMB**4 - T0**4)
    cap = RHO_APP * CP
    return dict(
        dx=dx, nr=nr, nz=nz, gain=gain, area=A_SPHERE,
        cells=int(in_band.sum()), solid_cells=int(inside.sum()),
        v_solid=v_solid, v_band=v_band, v_shell_exact=v_shell_exact,
        v_ratio=v_band / v_shell_exact,
        vol_err=v_solid / v_sphere_exact - 1.0,
        d_mean=d_mean, d_max=float(np.max(np.where(inside, sdf, -1.0))),
        power=pw,
        dTdt_body=pw / (cap * v_solid),
        dTdt_band=pw / (cap * v_band),
        sv_min=float(sv[in_band].min()), sv_max=float(sv[in_band].max()),
        sv_mean=float(sv[in_band].mean()),
        # power fraction vs depth (continuum expectation in brackets)
        w=w, depth=depth, in_band=in_band, vol=vol,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dx", nargs="*", type=float,
                    default=[2.0e-3, 1.5e-3, 1.0e-3, 5.0e-4, 2.5e-4])
    ap.add_argument("--out", default="tests/docs/experiments/park3_band_radiation_dx")
    args = ap.parse_args()

    rows = [band_audit(d) for d in args.dx]
    # continuum reference: power share inside depth delta
    print(f"{'dx[mm]':>7} {'nr':>4} {'nl/dx':>6} {'cells':>6} "
          f"{'V_band[mm3]':>11} {'V_band/V_ex':>11} {'V_sol/V_sph':>11} "
          f"{'<d>[mm]':>8} {'P[W]':>7} {'dT/dt_body':>10} {'dT/dt_band':>10} "
          f"{'S/V mean':>9}")
    for r in rows:
        print(f"{r['dx']*1e3:7.2f} {r['nr']:4d} {LAMBDA/r['dx']:6.2f} {r['cells']:6d} "
              f"{r['v_band']*1e9:11.1f} {r['v_ratio']:11.3f} "
              f"{1.0+r['vol_err']:11.4f} {r['d_mean']*1e3:8.3f} "
              f"{r['power']:7.3f} {r['dTdt_body']:10.3f} {r['dTdt_band']:10.3f} "
              f"{r['sv_mean']:9.1f}")

    print("\ncontinuum expectation: V_shell = %.1f mm3 (%.1f%% of the sphere); "
          "uniform power per unit volume over 0..%.2f mm -> "
          "dT/dt_band = %.3f K/s"
          % (rows[0]['v_shell_exact'] * 1e9,
             100 * rows[0]['v_shell_exact'] / rows[0]['v_solid'] if False else
             100 * rows[0]['v_shell_exact'] / ((4/3)*math.pi*R**3),
             LAMBDA * 1e3,
             rows[0]['power'] / (RHO_APP * CP * rows[0]['v_shell_exact'])))

    print("\npower share vs depth (continuum: (1-e^-a*delta)/(1-e^-a*lambda)):")
    print(f"{'delta[mm]':>9} " + " ".join(f"{r['dx']*1e3:7.2f}" for r in rows)
          + "   continuum")
    for dl in (0.25e-3, 0.5e-3, 0.75e-3, 1.0e-3, 1.25e-3, 1.5e-3):
        cont = (1 - math.exp(-A_S * dl)) / (1 - math.exp(-A_S * LAMBDA))
        line = f"{dl*1e3:9.2f} " + " ".join(
            f"{float((r['w'] * (r['depth'] <= dl)).sum()):7.3f}" for r in rows)
        print(line + f"   {cont:7.3f}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out + ".csv", "w", encoding="utf-8") as fh:
        fh.write("dx_mm,nr,band_cells,V_band_mm3,V_band_over_exact,"
                 "V_solid_over_sphere,mean_depth_mm,P_W,dTdt_body_K_s,"
                 "dTdt_band_K_s,SV_mean_1_m\n")
        for r in rows:
            fh.write("%.4f,%d,%d,%.3f,%.4f,%.5f,%.4f,%.4f,%.4f,%.4f,%.2f\n"
                     % (r['dx'] * 1e3, r['nr'], r['cells'], r['v_band'] * 1e9,
                        r['v_ratio'], 1 + r['vol_err'], r['d_mean'] * 1e3,
                        r['power'], r['dTdt_body'], r['dTdt_band'], r['sv_mean']))
    print(f"\nwrote {args.out}.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
