#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Figure: parameter-faithful Park macro-TGA ladder, LBM (a_s=180, gain 0.237) vs OF.

Six wall temperatures, conversion X(t)=1-wood(t)/wood(0).  Also draws the
radiation-deficit band: since the band source absorbs only the single-pass
fraction 1-exp(-a_s*L)=0.237 while OpenFOAM's heterogeneousP1 solves the full
radiative-transfer problem (inverse-solved effective fraction 0.51-0.63), the
LBM curves are shifted right by a nearly constant factor.

Usage:  python scripts/experiments/park3_faithful_ladder_fig.py
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# resolve relative run/reference paths from the repo root, not the script dir
os.chdir(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from park3_all_temps_te50 import TEMPS, _rows, te_lbm, te_of

ROOT = "runs/park3_ax3r_2026-10-29"
OF_DIR = "data/reference/park_macro_tga"
OUT = f"{ROOT}/figs/park3_faithful_ladder.png"


def curve_lbm(run):
    r = _rows(f"{ROOT}/{run}/wood_S_global_integral.csv")
    m0 = r[0][1]
    return [x[0] for x in r], [1.0 - x[1] / m0 for x in r]


def curve_of(T):
    r = _rows(f"{OF_DIR}/{T}/ofax/mass_yields.csv")
    m0 = r[0][2]
    return [x[0] for x in r], [1.0 - x[2] / m0 for x in r]


def main():
    os.makedirs(f"{ROOT}/figs", exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.6), sharey=True)
    fig.suptitle(
        "Park macro-TGA, R=12.7 mm wood sphere: parameter-faithful LBM vs OpenFOAM\n"
        r"LBM band radiation $1-e^{-a_s\lambda}=0.237$ (a_s=180, $\lambda$=1.5 mm)  vs  "
        r"OF heterogeneousP1 ($\epsilon_{\rm eff}$=0.51-0.63 inverse-solved)",
        fontsize=13,
    )

    for ax, T in zip(axes.ravel(), TEMPS):
        n = T[:-1]
        to, xo = curve_of(T)
        tl, xl = curve_lbm(f"T{n}")
        ax.plot(to, xo, "o-", ms=2.6, lw=1.5, color="#c0392b", label="OpenFOAM")
        ax.plot(tl, xl, "-", lw=1.8, color="#2c3e50", label="LBM (faithful)")

        o5, b5 = te_of(T, 0.50), te_lbm(f"T{n}", 0.50)
        o7, b7 = te_of(T, 0.75), te_lbm(f"T{n}", 0.75)
        for tg, oc, bc in ((0.50, o5, b5), (0.75, o7, b7)):
            if oc and bc:
                ax.axhline(tg, color="0.75", lw=0.7, ls=":")
                ax.plot([oc, bc], [tg, tg], color="0.45", lw=3.0, alpha=0.35,
                        solid_capstyle="butt")
        txt = []
        if o5 and b5:
            txt.append(f"$t_{{e50}}$: {o5:.0f} / {b5:.0f} s  = {b5/o5:.2f}x")
        if o7 and b7:
            txt.append(f"$t_{{e75}}$: {o7:.0f} / {b7:.0f} s  = {b7/o7:.2f}x")
        ax.text(0.97, 0.05, "\n".join(txt), transform=ax.transAxes,
                ha="right", va="bottom", fontsize=9.5,
                bbox=dict(fc="white", ec="0.7", alpha=0.9, boxstyle="round,pad=0.35"))

        ax.set_title(f"$T_{{\\rm wall}}$ = {n} K", fontsize=11.5)
        ax.set_xlim(left=0)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.25)
        ax.set_xlabel("t  [s]")
        if ax is axes.ravel()[0] or ax is axes.ravel()[3]:
            ax.set_ylabel("conversion  $X = 1-\\mathrm{wood}/\\mathrm{wood}_0$")

    axes[0, 0].legend(loc="upper left", frameon=False, fontsize=10)
    fig.text(0.5, 0.014,
             "grey bars = the te50 / te75 offset; the ratio stays 1.4-1.7 at every wall "
             "temperature, i.e. ONE uniformly under-delivered channel (band absorbs "
             "single-pass only), not a set of mismatched parameters",
             ha="center", fontsize=9.2, color="0.35")
    fig.tight_layout(rect=(0, 0.045, 1, 0.93))
    fig.savefig(OUT, dpi=150)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
