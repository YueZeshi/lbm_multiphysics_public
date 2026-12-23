#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Four-panel figure: what grid refinement does to radiation / heat transfer.

(a) radiative power share vs depth (the Beer-Lambert band profile)
(b) the shell that receives all 16 W: its volume and mass-weighted heating
    amplification
(c) convective power deficit vs dx (the occupancy double count)
(d) early-time temperatures: deep interior (conduction only) and the
    equator probe (which lands in a PLIC sliver on coarse grids)
"""

from __future__ import annotations

import csv
import glob
import math
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SIG = 5.670374419e-8
R = 12.7e-3
T_AMB, T0, CP = 879.0, 305.0, 1800.0
V_SPHERE = (4.0 / 3.0) * math.pi * R**3
A_SPHERE = 4.0 * math.pi * R**2
V_SHELL = (4.0 / 3.0) * math.pi * (R**3 - (R - 1.5e-3) ** 3)
GAIN = 1.0 - math.exp(-180.0 * 1.5e-3)
P_THEORY = GAIN * A_SPHERE * SIG * (T_AMB**4 - T0**4)
P_CONV_MAX = 2.0 * 1e5 * (T_AMB - T0) * V_SPHERE

DXS = [2.0e-3, 1.5e-3, 1.0e-3, 5.0e-4]
CKPT = ["runs/park3_ax3r_2026-10-28/dx20scaled_ckpt_T879",
        "runs/park3_ax3r_2026-10-28/dx15scaled_ckpt_T879",
        "runs/park3_ax3r_2026-10-28/ckpt_T879",
        "runs/park3_ax3r_2026-10-28/dx05scaled_ckpt_T879"]
RUN = ["T879_dx20scaled", "T879_dx15scaled", "T879", "T879_dx05scaled"]
COL = ["#c0392b", "#e67e22", "#27ae60", "#2980b9"]


def fields(dx):
    d = np.load(sorted(glob.glob(os.path.join(ROOT, CKPT[DXS.index(dx)],
                                              "step_0*.npz")))[0])
    solid = np.asarray(d["solid"], float)
    rhos = np.asarray(d["rhos"], float)
    rs = np.asarray(d["TS_radiation_surface"], float)
    es = np.asarray(d["TS_exchangeSurface"], float)
    eh = np.asarray(d["TS_exchangeCoef"], float)
    nr, nz = solid.shape
    assert abs(0.300 / nz - dx) < 1e-12
    r = (np.arange(nr) + 0.5) * dx
    vol = np.broadcast_to(2 * np.pi * r[:, None] * dx * dx, (nr, nz)).copy()
    occ = rhos / rhos.max()
    sv = rs / dx
    rad = SIG * sv * (T_AMB**4 - T0**4)
    pw = rad * vol
    act = (solid > 0) & (rhos > 1e-9)
    band = (sv > 0) & act
    m = rhos * vol
    M = m[act].sum()
    P = (rad * vol)[act].sum()
    Pc = (eh * es * (T_AMB - T0) * vol)[act].sum()
    dT_loc = rad[band] / (CP * np.maximum(rhos[band], 1e-30))
    dT_body = P / (CP * M)
    mb = m[band]
    amp_mw = float((dT_loc / dT_body * mb).sum() / mb.sum())
    # power-weighted depth (analytic SDF) for panel (a)
    z = (np.arange(nz) + 0.5) * dx
    wgt = np.where(solid > 0, r[:, None], 0.0)
    z0 = float((wgt * z[None, :]).sum() / max(wgt.sum(), 1e-30))
    sdf = R - np.sqrt(r[:, None] ** 2 + (z[None, :] - z0) ** 2)
    depth = np.where(act, np.clip(sdf, 0.0, None), np.inf)
    return dict(v_band=float(vol[band].sum()), P=P, Pc=Pc, M=M, amp_mw=amp_mw,
                amp_max=float((dT_loc / dT_body).max()),
                occ_min=float(occ[band].min()), pw=pw, depth=depth, band=band,
                n_band=int(band.sum()), dT_body=dT_body,
                dT_band_mw=float((dT_loc * mb).sum() / mb.sum()))


def probe(run, name):
    p = os.path.join(ROOT, "runs/park3_ax3r_2026-10-28", run, name + ".csv")
    if not os.path.exists(p):
        return np.array([]), np.array([])
    out = []
    with open(p) as fh:
        for row in csv.reader(fh):
            if not row or row[0].strip().startswith("#"):
                continue
            try:
                out.append([float(x) for x in row])
            except ValueError:
                pass
    a = np.array(out)
    return a[:, 0], a[:, 1]


def main() -> int:
    F = {dx: fields(dx) for dx in DXS}
    fig, ax = plt.subplots(2, 2, figsize=(12.0, 8.6))

    # (a) power share vs depth
    a = ax[0, 0]
    dl = np.linspace(0, 1.5e-3, 200)
    a.plot(dl * 1e3, (1 - np.exp(-180 * dl)) / GAIN, "k--", lw=2,
           label="continuum (Beer-Lambert)")
    for dx, c in zip(DXS, COL):
        f = F[dx]
        tot = f["pw"][f["band"]].sum()
        xs = np.linspace(0, 1.5e-3, 120)
        ys = [f["pw"][f["band"] & (f["depth"] <= d)].sum() / tot for d in xs]
        a.step(xs * 1e3, ys, where="post", color=c, lw=1.6,
               label=f"dx={dx*1e3:.1f} mm ({f['n_band']} cells)")
    a.set_xlabel("depth below the surface  [mm]")
    a.set_ylabel("cumulative radiative power share")
    a.set_title("(a)  band deposition profile: total is exact, shape is O(dx)")
    a.legend(fontsize=8, loc="lower right")
    a.grid(alpha=0.3)

    # (b) shell volume / amplification
    b = ax[0, 1]
    xs = np.array(DXS) * 1e3
    b.plot(xs, [F[d]["v_band"] * 1e9 for d in DXS], "o-", color="#8e44ad",
           label="$V_{band}$ (cells receiving all 16 W)")
    b.axhline(V_SHELL * 1e9, color="k", ls="--", lw=1.4,
              label=f"true 1.5 mm shell = {V_SHELL*1e9:.0f} mm$^3$")
    b.set_xlabel("dx  [mm]")
    b.set_ylabel("volume  [mm$^3$]", color="#8e44ad")
    b.set_ylim(0, 6000)
    b2 = b.twinx()
    b2.plot(xs, [F[d]["amp_mw"] for d in DXS], "s-", color="#c0392b",
            label="mass-weighted shell heating amplification")
    b2.axhline(V_SPHERE / V_SHELL, color="#c0392b", ls=":", lw=1.4,
               label=f"converged = 1/0.314 = {V_SPHERE/V_SHELL:.2f}")
    b2.set_ylabel("local dT/dt $\\div$ body-average dT/dt", color="#c0392b")
    b2.set_ylim(0, 6)
    b.set_title("(b)  where the 16 W lands: coarse grids over-heat the shell")
    h1, l1 = b.get_legend_handles_labels()
    h2, l2 = b2.get_legend_handles_labels()
    b.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")
    b.grid(alpha=0.3)

    # (c) convective deficit
    c = ax[1, 0]
    defi = [100 * (F[d]["Pc"] / P_CONV_MAX - 1) for d in DXS]
    c.plot(xs, defi, "o-", color="#2980b9")
    for x, y in zip(xs, defi):
        c.annotate(f"{y:.1f}%", (x, y), textcoords="offset points",
                   xytext=(6, -12), fontsize=9)
    c.axhline(0, color="k", lw=1)
    c.set_xlabel("dx  [mm]")
    c.set_ylabel("convective power deficit  [%]")
    c.set_title("(c)  $h_{sav}\\propto occ^2$: occupancy counted twice "
                "$\\Rightarrow$ O(dx) dose deficit")
    c.grid(alpha=0.3)
    c.text(0.03, 0.08,
           f"convection is ~{P_CONV_MAX/P_THEORY:.0f}x radiation:\n"
           f"{P_CONV_MAX:.0f} W vs {P_THEORY:.1f} W",
           transform=c.transAxes, fontsize=9, color="#555")

    # (d) early-time temperature
    dd = ax[1, 1]
    for dx, run, cc in zip(DXS, RUN, COL):
        t, T = probe(run, "TS_center_point")
        m = t <= 45
        dd.plot(t[m], T[m], "o-", color=cc, ms=3, lw=1.4,
                label=f"dx={dx*1e3:.1f} mm centre")
        t2, T2 = probe(run, "TS_eq_surface_point")
        m2 = t2 <= 45
        if m2.sum():
            dd.plot(t2[m2], T2[m2], "s--", color=cc, ms=3, lw=1.1, alpha=0.75)
    dd.set_xlabel("t  [s]")
    dd.set_ylabel("solid temperature  [K]")
    dd.set_title("(d)  early heating: solid = centre, dashed = equator probe\n"
                 "(on dx >= 1.5 mm the probe lands in a PLIC sliver)")
    dd.legend(fontsize=8)
    dd.grid(alpha=0.3)

    fig.suptitle("Park 879 K ax pellet — is the grid effect numerical?",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = os.path.join(ROOT, "tests/docs/experiments/park3_grid_numerics.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=150)
    print("wrote", out)

    print(f"\n{'dx[mm]':>7} {'P_rad[W]':>9} {'P_conv[W]':>10} {'deficit%':>9} "
          f"{'V_band':>8} {'amp_mw':>7} {'amp_max':>8} {'occ_min':>8} "
          f"{'M[g]':>7}")
    for d in DXS:
        f = F[d]
        print(f"{d*1e3:7.1f} {f['P']:9.4f} {f['Pc']:10.2f} "
              f"{100*(f['Pc']/P_CONV_MAX-1):9.2f} {f['v_band']*1e9:8.0f} "
              f"{f['amp_mw']:7.3f} {f['amp_max']:8.1f} {f['occ_min']:8.3f} "
              f"{f['M']*1e3:7.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
