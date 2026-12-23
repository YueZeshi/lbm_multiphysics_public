#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Before/after check of the two P0 fixes on the REAL t=0 fields.

The checkpoints on disk were written by the OLD code, so this script rebuilds
both books offline from the stored ``solid`` / ``rhos`` / ``TS_radiation_surface``
fields and reports what each fix changes:

  fix 1  band book weighted by occ*V_cell instead of V_cell
  fix 2  exchangeCoef no longer multiplied by occupancy

Nothing here depends on the solver being re-run.
"""

from __future__ import annotations

import glob
import math
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SIG = 5.670374419e-8
R, T_AMB, T0, CP = 12.7e-3, 879.0, 305.0, 1800.0
V_SPHERE = (4.0 / 3.0) * math.pi * R**3
V_SHELL = (4.0 / 3.0) * math.pi * (R**3 - (R - 1.5e-3) ** 3)
A_SPHERE = 4.0 * math.pi * R**2
GAIN = 1.0 - math.exp(-180.0 * 1.5e-3)
P_RAD = GAIN * A_SPHERE * SIG * (T_AMB**4 - T0**4)
P_CONV = 2.0 * 1e5 * (T_AMB - T0) * V_SPHERE
A_S, LAM = 180.0, 1.5e-3

LEGS = [("dx=2.0", "runs/park3_ax3r_2026-10-28/dx20scaled_ckpt_T879"),
        ("dx=1.5", "runs/park3_ax3r_2026-10-28/dx15scaled_ckpt_T879"),
        ("dx=1.0", "runs/park3_ax3r_2026-10-28/ckpt_T879"),
        ("dx=0.5", "runs/park3_ax3r_2026-10-28/dx05scaled_ckpt_T879")]


def main() -> int:
    SPLIT = []
    print(f"theory: P_rad={P_RAD:.4f} W   P_conv={P_CONV:.1f} W   "
          f"shell = {100*V_SHELL/V_SPHERE:.1f}% of the mass -> converged "
          f"amplification {V_SPHERE/V_SHELL:.3f}\n")
    print(f"{'leg':>7} {'P_rad_old':>10} {'P_rad_new':>10} "
          f"{'amp_mw_old':>11} {'amp_mw_new':>11} {'amp_max_old':>12} "
          f"{'amp_max_new':>12} | {'Pconv_old':>10} {'Pconv_new':>10} "
          f"{'def_old%':>9} {'def_new%':>9}")
    for name, rel in LEGS:
        d = np.load(sorted(glob.glob(os.path.join(ROOT, rel, "step_0*.npz")))[0])
        solid = np.asarray(d["solid"], float)
        rhos = np.asarray(d["rhos"], float)
        rs = np.asarray(d["TS_radiation_surface"], float)
        es = np.asarray(d["TS_exchangeSurface"], float)
        eh = np.asarray(d["TS_exchangeCoef"], float)
        nr, nz = solid.shape
        dx = 0.300 / nz
        r = (np.arange(nr) + 0.5) * dx
        vol = np.broadcast_to(2 * np.pi * r[:, None] * dx * dx, (nr, nz)).copy()
        occ = rhos / rhos.max()
        act = (solid > 0) & (rhos > 1e-9)
        m = rhos * vol
        M = float(m[act].sum())

        # ---- radiation: rebuild both weightings from the stored shell ----
        sv_old = rs / dx                                  # as written by old code
        z = (np.arange(nz) + 0.5) * dx
        wgt = np.where(solid > 0, r[:, None], 0.0)
        z0 = float((wgt * z[None, :]).sum() / max(wgt.sum(), 1e-30))
        sdf = R - np.sqrt(r[:, None] ** 2 + (z[None, :] - z0) ** 2)
        depth = np.where(act, np.clip(sdf, 0.0, None), np.inf)
        inb = act & (depth <= LAM)
        raw = np.where(inb, A_S * np.exp(-A_S * np.clip(depth, 0, None)), 0.0)
        w_old = raw * vol
        w_new = raw * vol * occ
        w_old = w_old / w_old.sum()
        w_new = w_new / w_new.sum()
        sv_new = GAIN * A_SPHERE * w_new / np.where(vol > 0, vol, 1.0)

        def stats(sv):
            rad = SIG * sv * (T_AMB**4 - T0**4)
            P = float((rad * vol)[act].sum())
            b = (sv > 0) & act
            dT = rad[b] / (CP * np.maximum(rhos[b], 1e-30))
            body = P / (CP * M)
            mb = m[b]
            return P, float(((dT / body) * mb).sum() / mb.sum()), \
                float((dT / body).max())

        def split(sv):
            """power share vs mass share held by the low-occupancy (sliver) cells"""
            rad = SIG * sv * (T_AMB**4 - T0**4)
            pw = rad * vol
            b = (sv > 0) & act
            lo = b & (occ < 0.5)
            return (float(pw[lo].sum() / pw[b].sum()),
                    float(m[lo].sum() / m[b].sum()))

        P_o, amp_o, amax_o = stats(sv_old)
        P_n, amp_n, amax_n = stats(sv_new)
        pf_o, mf_o = split(sv_old)
        pf_n, mf_n = split(sv_new)
        SPLIT.append((name, pf_o, mf_o, pf_n, mf_n))

        # ---- convection: undo/redo the occupancy factor on h ----
        # stored eh = 2*occ (old); the fix stores eh = 2.  es = 1e5*occ (both).
        Pc_old = float((eh * es * (T_AMB - T0) * vol)[act].sum())
        eh_new = np.where(occ > 0, eh / np.maximum(occ, 1e-30), 0.0)
        Pc_new = float((eh_new * es * (T_AMB - T0) * vol)[act].sum())

        print(f"{name:>7} {P_o:10.4f} {P_n:10.4f} {amp_o:11.3f} {amp_n:11.3f} "
              f"{amax_o:12.1f} {amax_n:12.1f} | {Pc_old:10.2f} {Pc_new:10.2f} "
              f"{100*(Pc_old/P_CONV-1):9.2f} {100*(Pc_new/P_CONV-1):9.2f}")
    print("\npower share vs mass share of the sliver cells (occ < 0.5):")
    print(f"{'leg':>7} {'Pfrac_old':>10} {'Mfrac':>8} {'Pfrac_new':>10}")
    for name, pf_o, mf_o, pf_n, mf_n in SPLIT:
        print(f"{name:>7} {pf_o:10.3f} {mf_o:8.3f} {pf_n:10.3f}")
    print("\nP_rad must stay 15.9991 W (the total is weighting-independent);")
    print("amp_mw must move toward the converged %.3f; P_conv must move to "
          "%.1f W." % (V_SPHERE / V_SHELL, P_CONV))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
