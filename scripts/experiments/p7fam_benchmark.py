# -*- coding: utf-8 -*-
"""Six-temperature P7 family: anchor extraction + OF/Park benchmarking + figures.
Reads sampling_axT<lvl>_ofgeom_h300_kt (T-family) and sampling_ax688_ofgeom_h300_ofalign_kt (688).
"""
import csv
import io
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(r"D:\yzs\lbm")
LEVELS = [633, 688, 736, 783, 831, 879]
END = {633: 1500.0, 688: 1200.0, 736: 800.0, 783: 600.0, 831: 600.0, 879: 500.0}
OUT = ROOT / "_tmp" / "ax688_acceptance"


def ser(S, name):
    rows = []
    with (S / f"{name}.csv").open() as fh:
        it = csv.reader(fh)
        next(it)
        next(it)
        for r in it:
            if r:
                rows.append([float(x) for x in r])
    return np.array(rows)


def first_cross(t, y, thr):
    idx = np.argmax(y <= thr)
    return float(t[idx]) if y[idx] <= thr else float("nan")


ref_lines = [l for l in (ROOT / "data/reference/park_macro_tga/anchors.csv")
             .read_text(encoding="utf-8").splitlines() if not l.startswith("#")]
ref = {}
for r in csv.DictReader(io.StringIO("\n".join(ref_lines))):
    ref[(int(r["level_K"]), r["source"])] = r

fam = {}
for lvl in LEVELS:
    d = ("sampling_ax688_ofgeom_h300_ofalign_kt" if lvl == 688
         else f"sampling_axT{lvl}_ofgeom_h300_kt")
    S = ROOT / d
    w = ser(S, "wood_S_global_integral")
    i1 = ser(S, "intermediate_S_global_integral")
    c = ser(S, "char_S_global_integral")
    tsc = ser(S, "TS_center_point")
    m0 = w[0, 1]
    ys = (w[:, 1] + i1[:, 1] + c[:, 1]) / m0
    fam[lvl] = {
        "te_Ys_090": first_cross(w[:, 0], ys, 0.90),
        "te_Ys_050": first_cross(w[:, 0], ys, 0.50),
        "te_wood_050": first_cross(w[:, 0], w[:, 1] / m0, 0.50),
        "te_wood_010": first_cross(w[:, 0], w[:, 1] / m0, 0.10),
        "char_end": float(c[-1, 1] / m0),
        "Ts_center_peak": float(tsc[:, 1].max()),
        "w": w, "ys": ys, "tsc": tsc,
    }


def fmt(x, w=8):
    return f"{x:>{w}.1f}" if x == x and x is not None else f"{'--':>{w}}"


print(f"{'lvl':>5} {'metric':>12} {'experiment':>11} {'of3d':>9} {'ofax':>9} {'LBM_p7':>9}  {'vs_of3d':>8}")
for lvl in LEVELS:
    a = fam[lvl]
    for name in ("te_Ys_090", "te_Ys_050", "te_wood_050", "te_wood_010"):
        val = a[name]
        e = ref.get((lvl, "experiment"), {}).get(name, "")
        o3 = ref.get((lvl, "of3d"), {}).get(name, "")
        oa = ref.get((lvl, "ofax"), {}).get(name, "")
        try:
            ratio = f"{val/float(o3):8.3f}"
        except (ValueError, TypeError, ZeroDivisionError):
            ratio = f"{'--':>8}"
        print(f"{lvl:>5} {name:>12} {fmt(float(e) if e else float('nan'))} "
              f"{fmt(float(o3) if o3 else float('nan'))} {fmt(float(oa) if oa else float('nan'))} "
              f"{fmt(val)}  {ratio}")
    o3_ce = ref.get((lvl, "of3d"), {}).get("char_m0_end", "")
    try:
        ce_ratio = f"{a['char_end']/float(o3_ce):8.3f}"
    except (ValueError, TypeError, ZeroDivisionError):
        ce_ratio = f"{'--':>8}"
    e_ce = ref.get((lvl, "experiment"), {}).get("char_m0_end", "")
    oa_ce = ref.get((lvl, "ofax"), {}).get("char_m0_end", "")
    print(f"{lvl:>5} {'char_end':>12} {fmt(float(e_ce) if e_ce else float('nan'), 11)} "
          f"{fmt(float(o3_ce) if o3_ce else float('nan'), 9)} "
          f"{fmt(float(oa_ce) if oa_ce else float('nan'), 9)} {fmt(a['char_end'], 9)}  {ce_ratio}")
    e_pk = ref.get((lvl, "experiment"), {}).get("Ts_center_peak_K", "")
    o3_pk = ref.get((lvl, "of3d"), {}).get("Ts_center_peak_K", "")
    oa_pk = ref.get((lvl, "ofax"), {}).get("Ts_center_peak_K", "")
    print(f"{lvl:>5} {'Tsc_peak':>12} {fmt(float(e_pk) if e_pk else float('nan'), 11)} "
          f"{fmt(float(o3_pk) if o3_pk else float('nan'), 9)} "
          f"{fmt(float(oa_pk) if oa_pk else float('nan'), 9)} {fmt(a['Ts_center_peak'], 9)}")
    print()

fig, axs = plt.subplots(2, 3, figsize=(16.5, 9.0))
for i, lvl in enumerate(LEVELS):
    ax = axs[i // 3][i % 3]
    a = fam[lvl]
    r_e = ref.get((lvl, "experiment"), {})
    r_o = ref.get((lvl, "of3d"), {})
    ax.plot(a["w"][:, 0], a["ys"], lw=1.8, color="#d62728", label="LBM p7fam Y_solid")
    for name, frac, mark in [("te_Ys_090", 0.90, "o"), ("te_Ys_050", 0.50, "s")]:
        try:
            t_e = float(r_e[name])
            ax.plot(t_e, frac, mark, color="#2ca02c", ms=7,
                    label="Park exp anchors" if name == "te_Ys_090" and i == 0 else None)
        except (ValueError, TypeError, KeyError):
            pass
        try:
            t_o = float(r_o[name])
            ax.plot(t_o, frac, mark, color="#1f77b4", ms=7, mfc="none",
                    label="OF of3d anchors" if name == "te_Ys_090" and i == 0 else None)
        except (ValueError, TypeError, KeyError):
            pass
    ax.axhline(0.5, color="gray", lw=0.5)
    ax.axhline(0.9, color="gray", lw=0.5)
    ax.set_title(f"furnace {lvl} K   (char_end {a['char_end']:.3f})", fontsize=9)
    ax.set_xlabel("t (s)")
    ax.set_ylabel("Y_solid = m/m0")
    ax.set_xlim(0, END[lvl])
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=6.5, loc="upper right")
    ax.grid(alpha=0.3)
fig.suptitle("P7 family six-furnace-temperature benchmark vs anchors.csv "
             "(p7fam caliber: darcy-high 6e10 + derived solid alpha + Eq.15 emissivity + 0.01 m/s inlet)\n"
             "green filled = Park experiment, blue open = OF of3d; circles = Y_solid 0.90, squares = 0.50",
             fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.92))
out1 = OUT / "p7fam_six_levels_ysolid.png"
fig.savefig(out1, dpi=150)
print("wrote", out1)

fig2, ax = plt.subplots(figsize=(11, 6))
cmap = plt.get_cmap("plasma")
for i, lvl in enumerate(LEVELS):
    a = fam[lvl]
    ax.plot(a["tsc"][:, 0], a["tsc"][:, 1], lw=1.6, color=cmap(i / 5),
            label=f"LBM {lvl} K (peak {a['Ts_center_peak']:.0f})")
    r_e = ref.get((lvl, "experiment"), {}).get("Ts_center_peak_K", "")
    if r_e:
        try:
            ax.plot(END[lvl] if lvl != 633 else 940, float(r_e), "x", color=cmap(i / 5), ms=9)
        except (ValueError, TypeError):
            pass
ax.axhline(688, color="gray", ls=":", lw=0.8)
ax.set_xlabel("t (s)")
ax.set_ylabel("TS center (K)")
ax.set_title("center solid temperature family (x = Park experiment center peak)")
ax.legend(fontsize=7.5, ncol=2)
ax.grid(alpha=0.3)
fig2.tight_layout()
out2 = OUT / "p7fam_center_family.png"
fig2.savefig(out2, dpi=150)
print("wrote", out2)

fig3, ax = plt.subplots(figsize=(8.5, 5.5))
lv = np.array(LEVELS, dtype=float)
for metric, lbl in [("te_Ys_090", "te Y_solid<=0.90"), ("te_Ys_050", "te Y_solid<=0.50")]:
    lbm = [fam[l][metric] for l in LEVELS]
    of3 = [float(ref[(l, "of3d")][metric]) if ref.get((l, "of3d"), {}).get(metric) else np.nan
           for l in LEVELS]
    exp = [float(ref[(l, "experiment")][metric]) if ref.get((l, "experiment"), {}).get(metric)
           else np.nan for l in LEVELS]
    ax.plot(lv, exp, "o--", color="#2ca02c", ms=6, label=f"Park exp {lbl}")
    ax.plot(lv, of3, "s--", color="#1f77b4", ms=6, mfc="none", label=f"OF of3d {lbl}")
    ax.plot(lv, lbm, "^-", color="#d62728", ms=7, label=f"LBM p7fam {lbl}")
ax.set_xlabel("furnace temperature (K)")
ax.set_ylabel("te (s)")
ax.set_yscale("log")
ax.set_title("conversion timeline vs furnace temperature")
ax.legend(fontsize=7.5)
ax.grid(alpha=0.3, which="both")
fig3.tight_layout()
out3 = OUT / "p7fam_te_vs_furnace.png"
fig3.savefig(out3, dpi=150)
print("wrote", out3)
