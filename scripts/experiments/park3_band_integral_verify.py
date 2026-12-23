#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Compare the three band-weighting schemes on the REAL t=0 fields.

  1. centre        – original: point test d_i <= lambda, weight by cell volume
  2. solid         – fix 1: same point test, weight by occ*V_cell
  3. integral      – fix 3: per-cell volume integral of a_s*exp(-a_s*d)

The decisive metric is M_band/M — the fraction of the pellet that carries the
whole dose.  It must converge to the analytic shell fraction 31.4 % on every
grid; the mass-weighted amplification is exactly M/M_band, so anything else
is a direct heating-rate error.
"""

from __future__ import annotations

import glob
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
from LBM.GEO.sdf import band_cell_integrals  # noqa: E402

SIG = 5.670374419e-8
R, T_AMB, T0, CP = 12.7e-3, 879.0, 305.0, 1800.0
Z0 = 0.150
A_S, LAM = 180.0, 1.5e-3
V_SPHERE = (4.0 / 3.0) * math.pi * R**3
V_SHELL = (4.0 / 3.0) * math.pi * (R**3 - (R - LAM) ** 3)
A_SPHERE = 4.0 * math.pi * R**2
GAIN = 1.0 - math.exp(-A_S * LAM)
P_THEORY = GAIN * A_SPHERE * SIG * (T_AMB**4 - T0**4)

LEGS = [("dx=2.0", "runs/park3_ax3r_2026-10-28/dx20scaled_ckpt_T879"),
        ("dx=1.5", "runs/park3_ax3r_2026-10-28/dx15scaled_ckpt_T879"),
        ("dx=1.0", "runs/park3_ax3r_2026-10-28/ckpt_T879"),
        ("dx=0.5", "runs/park3_ax3r_2026-10-28/dx05scaled_ckpt_T879")]
SUBS = (4, 8, 16)


def schemes(d, sub):
    solid = np.asarray(d["solid"], float)
    rhos = np.asarray(d["rhos"], float)
    rs = np.asarray(d["TS_radiation_surface"], float)
    nr, nz = solid.shape
    dx = 0.300 / nz
    r = (np.arange(nr) + 0.5) * dx
    z = (np.arange(nz) + 0.5) * dx
    vol = np.broadcast_to(2 * np.pi * r[:, None] * dx * dx, (nr, nz)).copy()
    occ = np.clip(rhos / rhos.max(), 0.0, 1.0)
    act = (solid > 0) & (rhos > 1e-9)
    m = rhos * vol
    M = float(m[act].sum())
    sdf = R - np.sqrt(r[:, None] ** 2 + (z[None, :] - Z0) ** 2)
    depth = np.where(act, np.clip(sdf, 0.0, None), np.inf)
    raw = np.where(act & (depth <= LAM), A_S * np.exp(-A_S * np.clip(depth, 0, None)), 0.0)

    out = {}
    # 1. original: cell volume, point test
    out["centre"] = rs / dx
    # 2. solid-weighted point test
    w2 = raw * vol * occ
    out["solid"] = GAIN * A_SPHERE * (w2 / w2.sum()) / np.where(vol > 0, vol, 1.0)
    # 3. volume integral
    I, fill = band_cell_integrals((nr, nz), dx, R, Z0, A_S, LAM, sub=sub)
    I = np.where(fill>1e-12, occ*I/np.where(fill>1e-12,fill,1.0), 0.0) * act
    out["integral"] = GAIN * A_SPHERE * (I / I.sum()) / np.where(vol > 0, vol, 1.0)

    res = {}
    for name, sv in out.items():
        rad = SIG * sv * (T_AMB**4 - T0**4)
        P = float((rad * vol)[act].sum())
        b = (sv > 0) & act
        Mb = float(m[b].sum())
        dT = rad[b] / (CP * np.maximum(rhos[b], 1e-30))
        body = P / (CP * M)
        mb = m[b]
        pw = rad * vol
        dmean = float((pw[b] * np.clip(sdf[b], 0, None)).sum() / pw[b].sum())
        prof = max(abs(float(pw[b & (np.clip(sdf, 0, None) <= dl)].sum()) / pw[b].sum()
                       - (1 - math.exp(-A_S * dl)) / GAIN) for dl in (0.25e-3, 0.5e-3, 0.75e-3, 1.0e-3, 1.25e-3))
        res[name] = dict(P=P, Mb_frac=Mb / M, amp_mw=float(((dT / body) * mb).sum() / mb.sum()),
                         amp_max=float((dT / body).max()), cells=int(b.sum()),
                         Vb=float(vol[b].sum()), dmean=dmean, prof=prof)
    return res


def main() -> int:
    print(f"analytic: shell = {V_SHELL*1e9:.0f} mm^3 = "
          f"{100*V_SHELL/V_SPHERE:.1f}% of the mass  ->  amplification "
          f"{V_SPHERE/V_SHELL:.3f}   P_rad = {P_THEORY:.4f} W\n")
    hdr = (f"{'leg':>7} {'scheme':>9} {'P[W]':>8} {'<d>[mm]':>8} "
           f"{'prof_err':>9} {'M_band/M':>9} {'amp_mw':>8} {'amp_max':>8} {'cells':>6}")
    for name, rel in LEGS:
        d = np.load(sorted(glob.glob(os.path.join(ROOT, rel, "step_0*.npz")))[0])
        print(hdr)
        for sub in SUBS:
            res = schemes(d, sub)
            break
        for sch in ("centre", "solid", "integral"):
            if sch == "integral":
                for sub in SUBS:
                    r_ = schemes(d, sub)["integral"]
                    print(f"{name:>7} {sch+' s%d'%sub:>9} {r_['P']:8.4f} "
                          f"{r_['dmean']*1e3:8.3f} {r_['prof']:9.3f} {r_['Mb_frac']:9.4f} "
                          f"{r_['amp_mw']:8.3f} {r_['amp_max']:8.1f} {r_['cells']:6d}")
            else:
                r_ = res[sch]
                print(f"{name:>7} {sch:>9} {r_['P']:8.4f} {r_['dmean']*1e3:8.3f} "
                      f"{r_['prof']:9.3f} {r_['Mb_frac']:9.4f} {r_['amp_mw']:8.3f} "
                      f"{r_['amp_max']:8.1f} {r_['cells']:6d}")
        print()
    # analytic power-weighted mean depth of a_s*exp(-a_s*d) over the shell
    dd = np.linspace(0, LAM, 400001)
    dens = A_S * np.exp(-A_S * dd) * (R - dd) ** 2
    dref = float((dd * dens).sum() / dens.sum())
    print("analytic <d> = %.4f mm;  prof_err = max deviation of the cumulative\n"
          "power-vs-depth profile from the continuum (1-e^-a*d)/(1-e^-a*lambda).\n"
          "target: P -> %.4f W, <d> -> %.3f mm, prof_err -> 0 on EVERY grid."
          % (dref * 1e3, P_THEORY, dref * 1e3))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
