#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Grid audit of radiation + heat transfer on the ACTUAL solver fields (t=0).

Reads the step-0 checkpoint of every grid leg and reports, on the real
``solid`` / ``rhos`` / ``TS_radiation_surface`` / ``TS_exchangeSurface``
fields:

* M = sum(rhos*V)                      -- is the pellet MASS grid-converged?
* P_rad = sum(eps*sigma*sv*dT4*V)      -- is the absorbed POWER grid-converged?
* P_conv = sum(h*SAV*dT*V)             -- convective dose (t=0, dT = 574 K)
* per-cell dT/dt = rad/(cp*rhos)       -- and its amplification vs the body
                                          average P/(cp*M)
The last column is the one that matters: the band book hands out power per
unit CELL volume while the capacity is per unit SOLID mass, so a cell whose
occupancy (rhos/rho_nom) is small heats faster than the body average by
exactly 1/occupancy.
"""

from __future__ import annotations

import glob
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SIGMA = 5.670374419e-8
R = 12.7e-3
Z_EXTENT = 0.300          # axial domain length -> dx = 0.3 / nz
T_AMB = 879.0
T0 = 305.0
CP_WOOD = 1800.0
V_SPHERE = (4.0 / 3.0) * math.pi * R**3
A_SPHERE = 4.0 * math.pi * R**2
GAIN = 1.0 - math.exp(-180.0 * 1.5e-3)
V_SHELL = (4.0 / 3.0) * math.pi * (R**3 - (R - 1.5e-3) ** 3)

LEGS = [
    ("dx=2.0 mm", "runs/park3_ax3r_2026-10-28/dx20scaled_ckpt_T879", 2.0e-3),
    ("dx=1.5 mm", "runs/park3_ax3r_2026-10-28/dx15scaled_ckpt_T879", 1.5e-3),
    ("dx=1.0 mm", "runs/park3_ax3r_2026-10-28/ckpt_T879", 1.0e-3),
    ("dx=0.5 mm", "runs/park3_ax3r_2026-10-28/dx05scaled_ckpt_T879", 5.0e-4),
]


def main() -> int:
    rows = []
    for name, rel, dx_cfg in LEGS:
        p = sorted(glob.glob(os.path.join(ROOT, rel, "step_0*.npz")))
        d = np.load(p[0])
        solid = np.asarray(d["solid"], dtype=float)
        rhos = np.asarray(d["rhos"], dtype=float)
        rs = np.asarray(d["TS_radiation_surface"], dtype=float)
        ex_s = np.asarray(d["TS_exchangeSurface"], dtype=float)
        ex_h = np.asarray(d["TS_exchangeCoef"], dtype=float)
        emis = np.asarray(d["TS_emissivity"], dtype=float)
        nr, nz = solid.shape
        dx = Z_EXTENT / nz
        assert abs(dx - dx_cfg) < 1e-9, (dx, dx_cfg)
        r = (np.arange(nr) + 0.5) * dx
        vol = np.broadcast_to(2.0 * np.pi * r[:, None] * dx * dx, (nr, nz)).copy()

        sv = rs / dx                           # 1/m  (the stored field is sv*dx)
        q4 = T_AMB**4 - T0**4
        rad = emis * SIGMA * sv * q4           # W per m^3 of CELL
        conv = ex_h * ex_s * (T_AMB - T0)      # W per m^3 of CELL

        m = rhos * vol
        act = (solid > 0) & (rhos > 1e-9)
        M = float(m[act].sum())
        P = float((rad * vol)[act].sum())
        Pc = float((conv * vol)[act].sum())
        rho_nom = float(rhos.max())

        band = (sv > 0) & act
        occ = rhos / rho_nom
        dT_loc = rad[band] / (CP_WOOD * np.maximum(rhos[band], 1e-30))
        dT_body = P / (CP_WOOD * M)
        amp = dT_loc / dT_body
        mb = m[band]
        rows.append(dict(
            name=name, nr=nr, nz=nz, dx=dx, cells=int(act.sum()),
            band=int(band.sum()), M=M, P=P, Pc=Pc, rho_nom=rho_nom,
            dT_body=dT_body,
            dT_band_mw=float((dT_loc * mb).sum() / max(mb.sum(), 1e-30)),
            amp_max=float(amp.max()) if amp.size else 0.0,
            amp_mw=float((amp * mb).sum() / max(mb.sum(), 1e-30)),
            occ_min=float(occ[band].min()) if band.any() else 0.0,
            occ_mean=float((occ[band] * vol[band]).sum() / vol[band].sum())
            if band.any() else 0.0,
            V_band=float(vol[band].sum()), V_occ=float((vol * occ)[act].sum()),
            exS_int=float((ex_s * vol)[act].sum()),
            exS_occ_corr=float((ex_s * vol)[act].sum() /
                               (1e5 * float((vol * occ)[act].sum()))),
        ))

    hdr = (f"{'leg':>10} {'nz':>4} {'cells':>6} {'band':>5} {'M[g]':>7} "
           f"{'V_occ/Vsph':>11} {'P_rad[W]':>9} {'P_conv[W]':>10} "
           f"{'dT/dt_body':>11} {'dT/dt_band':>11} {'amp_max':>8} {'amp_mw':>7} "
           f"{'V_band[mm3]':>11} {'occ_min':>8} {'intSAV/SAV/V':>12}")
    print(hdr)
    for r in rows:
        print(f"{r['name']:>10} {r['nz']:4d} {r['cells']:6d} {r['band']:5d} "
              f"{r['M']*1e3:7.3f} {r['V_occ']/V_SPHERE:11.4f} "
              f"{r['P']:9.4f} {r['Pc']:10.3f} "
              f"{r['dT_body']:11.4f} {r['dT_band_mw']:11.4f} "
              f"{r['amp_max']:8.2f} {r['amp_mw']:7.3f} "
              f"{r['V_band']*1e9:11.1f} {r['occ_min']:8.3f} "
              f"{r['exS_occ_corr']:12.4f}")

    print(f"\nanalytic: A={A_SPHERE:.6e} m^2  G={GAIN:.6f}  "
          f"P_rad,theory={GAIN*A_SPHERE*SIGMA*(T_AMB**4-T0**4):.4f} W")
    print(f"          V_sphere={V_SPHERE*1e9:.1f} mm^3  "
          f"shell(1.5 mm)={V_SHELL*1e9:.1f} mm^3 "
          f"({100*V_SHELL/V_SPHERE:.1f}% of the mass)")
    print(f"          M_exact = 630*Vsphere = {630*V_SPHERE*1e3:.3f} g; "
          f"P_conv,max = 2.0*1e5*574*Vsphere = "
          f"{2.0*1e5*(T_AMB-T0)*V_SPHERE:.1f} W")
    print("amp = local dT/dt / (body-average dT/dt); amp_mw is mass-weighted "
          "over the band.\nocc = rhos/rho_nom (solid occupancy of the cell).")
    print("intSAV/SAV/V = int(exchangeSurface dV)/(SAV*V_solid): 1.0 means the "
          "exchange area is occupancy-corrected.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
