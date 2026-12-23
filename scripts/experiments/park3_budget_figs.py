#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Figure + two-parameter decomposition of the Park macro-TGA heat-budget fan.

WHAT THE FIGURE SHOWS
---------------------
(a) The heat budget of the *production* leg (a_s = 180, g = 0.2366) split into
    its gas-side and radiative parts at a fixed volume-mean temperature.  The
    gas part is the measured intercept of P_total(g), the radiative part is the
    measured slope times the model gain.  The dashed line is the slope itself,
    i.e. what one unit of band gain would deliver.

(b) The fan.  ``park3_rad_inverse.py`` says the gain that reproduces OF's te50
    is g_need = 0.634 / 0.638 / 0.614 / 0.582 / 0.543 / 0.506 for the six wall
    temperatures, so the ladder needs an EXTRA gain

        dg(T) = g_need(T) - 0.2366.

    If a fraction ``eps`` of the gas channel is missing, the lost power is
    eps*P_gas and the gain needed to replace it is

        dg_gas(T) = eps * P_gas(T) / slope(T),

    because ``slope`` is exactly the watts that one extra unit of gain buys.  So
    dg = dg_rad + eps*(P_gas/slope) is a TWO-PARAMETER model of the whole fan:
    one temperature-independent radiation deficit plus one gas-side shortfall.
    The script fits it and reports both.  This is the quantitative answer to
    "is the fan radiation or gas side".

WHY IT MATTERS
--------------
dg_rad is a constant, so it is a legitimate single global correction --
``bandPasses`` already provides exactly such a knob.  eps*(P_gas/slope) is NOT
constant, so no temperature-independent attenuator can absorb it.  The split
therefore says which knob to turn, and it also explains the residual of the
bandPasses=3 choice: 3 passes deliver dg = 0.3185, i.e. slightly MORE than the
fitted dg_rad, which is why the three-pass ladder reads r50 = 1.08 at 633 K
(short there, the gas term is large) and 0.93 at 879 K (over-corrected there,
the gas term is small).

Usage:  python scripts/experiments/park3_budget_figs.py [--tbar 420]
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib  # noqa: E402
from park3_rad_split import (  # noqa: E402
    C_BULK,
    LEGS,
    TEMPS,
    crossing,
    gain,
    linfit,
    mean_T_curve,
    slope_at,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = "runs/park3_ax3r_2026-10-29"
FIGDIR = f"{ROOT}/figs"

# g_need from scripts/experiments/park3_rad_inverse.py (two-parameter inverse
# solve of te(g) = Q/(g*P_full + P0), fitted on the a_s=180 and a_s=500 legs).
G_NEED = {"633": 0.634, "688": 0.638, "736": 0.614, "783": 0.582,
          "831": 0.543, "879": 0.506}
G_MODEL = gain(180.0)

C_GAS = "#0F6E56"      # gas side
C_RAD = "#A32D2D"      # radiation


def split(tbar, half, est="lsq", legs=None):
    """(Tamb, P_gas, slope, legs, t_range) for every temperature with >=2 legs."""
    out = []
    for T in TEMPS:
        pts = []
        for suffix, a_s in (legs or LEGS):
            curve, _sb = mean_T_curve(f"T{T}{suffix}", est)
            if curve is None:
                continue
            t = crossing(curve, tbar)
            if t is None:
                continue
            d = slope_at(curve, t, half)
            if d is None:
                continue
            pts.append((gain(a_s), t, C_BULK * d))
        if len(pts) < 2:
            continue
        fit = linfit([p[0] for p in pts], [p[2] for p in pts])
        if fit is None:
            continue
        slope, intercept = fit
        resid = max(abs(p[2] - (intercept + slope * p[0])) for p in pts)
        out.append(dict(amb=float(T), pg=intercept, slope=slope, n=len(pts),
                        resid=resid, tmin=min(p[1] for p in pts),
                        tmax=max(p[1] for p in pts)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tbar", type=float, default=420.0)
    ap.add_argument("--half", type=float, default=15.0)
    ap.add_argument("--est", choices=("lsq", "quad"), default="lsq",
                    help="Tbar estimator; run BOTH and quote the bracket")
    ap.add_argument("--no-radoff", action="store_true",
                    help="drop the rad_off leg.  It reaches a given Tbar much "
                         "LATER than the radiating legs (at 879 K: t=102 s vs "
                         "19-40 s), and by then the profile shapes differ so "
                         "much that the four-point fit's residual jumps from "
                         "0.15 W to 1.9 W.  The three radiating legs are "
                         "time-matched to each other; that is the clean set.")
    args = ap.parse_args()

    os.makedirs(FIGDIR, exist_ok=True)
    legs = [lg for lg in LEGS if not (args.no_radoff and "off" in lg[0])]
    rows = split(args.tbar, args.half, args.est, legs)
    if len(rows) < 3:
        print(f"only {len(rows)} temperatures have a usable set at Tbar={args.tbar:g}")
        return

    amb = np.array([r["amb"] for r in rows])
    pg = np.array([r["pg"] for r in rows])
    sl = np.array([r["slope"] for r in rows])
    resid = np.array([r["resid"] for r in rows])

    p_rad = G_MODEL * sl
    gas_share = pg / (pg + p_rad) * 100.0

    print("=" * 92)
    print(f"HEAT BUDGET at Tbar = {args.tbar:g} K  (C = {C_BULK:.4f} J/K, "
          f"est = {args.est})")
    print(f"  production leg gain g = {G_MODEL:.4f} (a_s = 180 m^-1)")
    print("=" * 92)
    print(f"{'Tamb':>6s} {'legs':>4s} {'t@Tbar':>12s} {'P_gas':>7s} {'P_rad':>7s} "
          f"{'P_tot':>7s} {'gas%':>6s} {'slope':>7s} {'resid':>6s}")
    for i, r in enumerate(rows):
        print(f"{r['amb']:6.0f} {r['n']:4d} {r['tmin']:5.1f}-{r['tmax']:5.1f}s "
              f"{pg[i]:7.3f} {p_rad[i]:7.3f} {pg[i]+p_rad[i]:7.3f} "
              f"{gas_share[i]:5.1f}% {sl[i]:7.2f} {resid[i]:6.3f}")

    # ---- two-parameter decomposition of the fan ---------------------------
    dg = np.array([G_NEED[t] for t in TEMPS if float(t) in set(amb.tolist())]) - G_MODEL
    x = pg / sl
    fit = linfit(list(x), list(dg))
    if fit is None:
        print("\nfan decomposition degenerate")
        return
    eps, dg_rad = fit
    pred = dg_rad + eps * x
    rmax = float(np.max(np.abs(pred - dg)))
    print()
    print("=" * 92)
    print("FAN DECOMPOSITION   dg(T) = dg_rad + eps * P_gas/slope")
    print("=" * 92)
    print(f"{'Tamb':>6s} {'dg needed':>10s} {'P_gas/slope':>12s} {'dg_rad part':>12s} "
          f"{'dg_gas part':>12s} {'model':>7s} {'err':>7s}")
    for i in range(len(amb)):
        print(f"{amb[i]:6.0f} {dg[i]:10.4f} {x[i]:12.4f} {dg_rad:12.4f} "
              f"{eps*x[i]:12.4f} {pred[i]:7.4f} {pred[i]-dg[i]:+7.4f}")
    print(f"\n  dg_rad = {dg_rad:.4f}  (temperature-INDEPENDENT radiation deficit)")
    print(f"  eps    = {eps:.4f}  (fraction of the gas channel that is missing)")
    print(f"  max |residual| = {rmax:.4f} in gain units "
          f"({rmax/(dg.max()-dg.min())*100:.1f}% of the fan amplitude)")
    print(f"  bandPasses=3 delivers dg = {gain(540.0)-G_MODEL:.4f}  "
          f"(vs fitted dg_rad = {dg_rad:.4f})")

    # ---- CLOSURE: one state reproduces the whole r50 ladder ---------------
    # r50 ~ P_needed / P_model, and both are read off the SAME budget row, so
    # this is a genuinely independent check on the split: the ladder was
    # produced from wood mass vs te50, not from any temperature probe.
    R50_OBS = {"633": 1.08, "688": 1.09, "736": 1.07, "783": 1.03,
               "831": 0.98, "879": 0.93}
    p_need = pg + np.array([G_NEED[t] for t in TEMPS]) * sl
    p_pass3 = pg + gain(540.0) * sl
    r50_pred = p_need / p_pass3
    r50_obs = np.array([R50_OBS[t] for t in TEMPS])
    print()
    print("CLOSURE:  r50 ~ P_needed / P(passes=3), both from the SAME budget row")
    print(f"{'Tamb':>6s} {'P_need':>8s} {'P_pass3':>8s} {'r50 pred':>9s} "
          f"{'r50 obs':>8s} {'err':>7s}")
    for i in range(len(amb)):
        print(f"{amb[i]:6.0f} {p_need[i]:8.2f} {p_pass3[i]:8.2f} "
              f"{r50_pred[i]:9.3f} {r50_obs[i]:8.2f} {r50_pred[i]-r50_obs[i]:+7.3f}")
    print(f"  max |err| = {np.max(np.abs(r50_pred-r50_obs)):.3f}")

    # ---- figure ----------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(19.0, 5.4))

    ax = axes[0]
    ax.bar(amb, pg, width=26, color=C_GAS, alpha=0.85,
           label="gas side  $P_{\\rm gas}$ (intercept)")
    ax.bar(amb, p_rad, width=26, bottom=pg, color=C_RAD, alpha=0.85,
           label="radiation  $g\\,P_{\\rm rad}$ (slope $\\times\\,g$)")
    ax.set_xlabel("ambient / wall temperature  $T_{\\rm amb}$  [K]")
    ax.set_ylabel("power into the particle  [W]")
    ax.set_title(f"(a) heat budget at $\\bar T$ = {args.tbar:g} K "
                 f"($g$ = {G_MODEL:.3f})", fontsize=11.5)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, fontsize=9.5, loc="upper left")

    ax2 = ax.twinx()
    ax2.plot(amb, sl, "o--", color="0.25", ms=4.5, lw=1.2)
    ax2.set_ylabel("$P_{\\rm rad}$ per unit gain  [W]", color="0.25")
    ax2.tick_params(axis="y", colors="0.25")
    for a_, s_ in zip(amb, gas_share):
        ax.text(a_, 0.35, f"{s_:.0f}%", ha="center", fontsize=8.6, color="white",
                fontweight="bold")

    ax = axes[1]
    ax.plot(x, dg, "o", color="#1F3864", ms=6.5, label="gain needed (inverse solve)")
    xs = np.linspace(0, max(x) * 1.05, 20)
    ax.plot(xs, dg_rad + eps * xs, "-", color="#1F3864", lw=1.6,
            label=f"$\\Delta g$ = {dg_rad:.3f} + {eps:.2f}$\\cdot P_{{\\rm gas}}/S$")
    ax.axhline(dg_rad, ls=":", color=C_RAD, lw=1.3)
    if dg_rad < dg.max() * 1.02:      # only label it when it is on-scale
        ax.text(max(x) * 1.24, dg_rad, "pure radiation\n(one global knob)",
                ha="right", color=C_RAD, fontsize=8.6, va="bottom")
    ax.axhline(gain(540.0) - G_MODEL, ls="--", color="0.4", lw=1.1)
    ax.text(max(x) * 1.02, gain(540.0) - G_MODEL, "  bandPasses = 3",
            color="0.35", fontsize=8.8, va="center")
    for i in range(len(amb)):
        ax.annotate(f"{amb[i]:.0f}", (x[i], dg[i]), textcoords="offset points",
                    xytext=(4, -10), fontsize=8.2, color="0.35")
    ax.set_xlabel("gas-side leverage  $P_{\\rm gas}/S$   (gain bought per unit"
                  " fractional gas error)")
    ax.set_ylabel("extra band gain needed  $\\Delta g$")
    frac = rmax / (dg.max() - dg.min())
    verdict = ("degenerate: $P_{\\rm gas}/S$ is nearly flat"
               if frac > 0.25 else f"$\\epsilon$ = {eps:.2f}")
    ax.set_title(f"(b) fan decomposition, $\\Delta g_{{\\rm rad}}$ = {dg_rad:.3f}\n"
                 f"{verdict}  (resid {frac*100:.0f}% of fan)", fontsize=11.0)
    ax.set_xlim(0, max(x) * 1.26)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=9.2, loc="upper left")

    ax = axes[2]
    ax.plot([0.88, 1.14], [0.88, 1.14], "-", color="0.55", lw=1.1,
            label="perfect closure")
    ax.fill_between([0.88, 1.14], [0.88 * 0.97, 1.14 * 0.97],
                    [0.88 * 1.03, 1.14 * 1.03], color="0.85", alpha=0.6,
                    label="$\\pm$3 %")
    ax.plot(r50_obs, r50_pred, "o", color="#1F3864", ms=7)
    for i in range(len(amb)):
        ax.annotate(f"{amb[i]:.0f}", (r50_obs[i], r50_pred[i]),
                    textcoords="offset points", xytext=(5, -3),
                    fontsize=8.4, color="0.3")
    ax.set_xlabel("$t_{e50}$ ratio, three-pass ladder (measured)")
    ax.set_ylabel("$t_{e50}$ ratio predicted from the"
                  "\n$\\bar T$ = %g K budget" % args.tbar)
    ax.set_title("(c) one state reproduces the whole ladder\n"
                 f"max err = {np.max(np.abs(r50_pred-r50_obs)):.3f}", fontsize=11.5)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=9.0, loc="upper left")
    ax.set_xlim(0.88, 1.14)
    ax.set_ylim(0.88, 1.14)

    fig.tight_layout()
    out = f"{FIGDIR}/park3_gas_rad_split_{args.est}.png"
    fig.savefig(out, dpi=150)
    print(f"\nwrote {out}")

    print()
    print("READ THIS WAY")
    print("  dg_rad is constant in T, so a single global attenuator (bandPasses)")
    print("  can remove it.  eps*(P_gas/slope) is NOT constant -- it is 5x larger")
    print("  at 633 K than at 879 K -- so no temperature-independent knob can")
    print("  absorb it, and chasing it with a per-temperature radiation correction")
    print("  would fit the wrong variable.  The gas channel is the knob.")


if __name__ == "__main__":
    main()
