#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Inverse analysis of the Park macro-TGA radiation budget: what absorbed fraction
does the LBM band model ACTUALLY need at each wall temperature?

WHY THIS SCRIPT EXISTS
----------------------
The forward comparison (park3_all_temps_te50.py) says the calibrated gain
g=0.528 gives te50 ratios 1.11 / 1.13 / 1.11 / 1.07 / 1.02 / 0.97 across
633..879 K -- i.e. it FANS OUT instead of collapsing.  Interpolating the ratio
linearly in g is unreliable because te is roughly Q/P_total, not linear.
This script solves the proper 2-parameter inverse problem instead:

    te(g) = Q / (g * P_full(T) + P0)                                    (*)

  Q   = effective energy that must be delivered before X=0.50   [J]
  P0  = net power channel that does NOT scale with the band gain [W]
        (in practice the resolved external gas-side heating)
  P_full(T) = sigma*A*(Tamb^4 - TS0^4)   -- opaque-body absorbed power  [W]

Two measured legs per temperature (g=0.237 and g=0.528) pin (Q, P0).  Then
(*) is inverted for the g that reproduces the OpenFOAM te50.  The resulting
g_need(T) is the quantity that decides between:

  * g_need flat in T   => one temperature-independent deficit (pure radiation
                          total); a single calibrated gain is legitimate.
  * g_need drifts in T => a second, temperature-dependent mechanism is missing
                          (external convection, gas heat capacity, ...) and NO
                          constant gain can fix the ladder.

If more legs are present (gain037 / gain0417) the fit is least-squares over all
of them, which also yields a consistency check on the (*) ansatz itself.

Usage:  python scripts/experiments/park3_rad_inverse.py
"""
import math
import os

ROOT = "runs/park3_ax3r_2026-10-29"
OF_DIR = "data/reference/park_macro_tga"

TEMPS = ["633K", "688K", "736K", "783K", "831K", "879K"]

R_PART = 0.0127                 # particle radius [m]
AREA = 4.0 * math.pi * R_PART**2
SIGMA = 5.670374419e-8
TS0 = 305.0
LAMBDA = 1.5e-3                 # bandThickness [m]

# legs: directory suffix -> bandAbsorption a_s [1/m]
LEGS = [
    ("", 180.0),
    ("_rad_gain037", 305.9),
    ("_rad_gain0417", 360.0),
    ("_rad_gain053", 500.0),
    # bandPasses=3 expressed as the equivalent single-pass coefficient:
    # 1-exp(-3*180*1.5e-3) == 1-exp(-540*1.5e-3) = 0.5551
    ("_rad_pass3", 540.0),
]


def gain_of(a_s):
    """Single-pass Beer-Lambert absorbed fraction of the band source."""
    return 1.0 - math.exp(-a_s * LAMBDA)


def _rows(path):
    if not os.path.exists(path):
        return None
    out = []
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            out.append([float(x) for x in line.split(",")])
        except ValueError:
            continue
    return out or None


def _interp(pts, tg):
    for i in range(1, len(pts)):
        t0, c0 = pts[i - 1]
        t1, c1 = pts[i]
        if (c0 - tg) * (c1 - tg) <= 0 and c1 != c0:
            return t0 + (tg - c0) / (c1 - c0) * (t1 - t0)
    return None


def te_of(t, tg):
    r = _rows(f"{OF_DIR}/{t}/ofax/mass_yields.csv")
    if r is None:
        return None
    m0 = r[0][2]
    return _interp([(x[0], 1.0 - x[2] / m0) for x in r], tg)


def te_lbm(run, tg):
    r = _rows(f"{ROOT}/{run}/wood_S_global_integral.csv")
    if r is None:
        return None
    m0 = r[0][1]
    return _interp([(x[0], 1.0 - x[1] / m0) for x in r], tg)


def p_full(tamb):
    return SIGMA * AREA * (tamb**4 - TS0**4)


def fit_QP(pairs):
    """Least-squares (Q, P0) for te = Q/(g*Pfull + P0).

    Linearise by using 1/te = (g*Pfull + P0)/Q:
        y = 1/te,  x = g*Pfull   =>  y = (x + P0)/Q   (slope 1/Q, intercept P0/Q)
    """
    xs = [g * pf for g, pf, _ in pairs]
    ys = [1.0 / te for _, _, te in pairs]
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return None
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    inter = my - slope * mx
    if slope <= 0:
        return None
    Q = 1.0 / slope
    P0 = inter * Q
    return Q, P0


def pred_te(Q, P0, g, pf):
    return Q / (g * pf + P0)


def main():
    print("=" * 100)
    print("INVERSE RADIATION BUDGET  --  te(g) = Q / (g*P_full + P0)")
    print(f"P_full(T) = sigma*A*(Tamb^4 - {TS0:.0f}^4),  A=4*pi*R^2={AREA:.6e} m^2")
    print("=" * 100)
    print(f"{'T_wall':>7s} {'P_full':>8s} | {'Q':>8s} {'P0':>7s} | "
          f"{'g_base':>7s} {'g_cal':>6s} | {'g_need':>7s} {'te@p0417':>9s} "
          f"{'r@p0417':>8s} | {'legs':>5s} {'resid':>7s}")
    print("-" * 100)

    g_need, r417 = [], []
    for T in TEMPS:
        n = T[:-1]
        tamb = float(n)
        pf = p_full(tamb)
        o50 = te_of(T, 0.50)
        pairs, used = [], []
        for suf, a_s in LEGS:
            te = te_lbm(f"T{n}{suf}", 0.50)
            if te:
                pairs.append((gain_of(a_s), pf, te))
                used.append((suf or "base", gain_of(a_s), te))
        if o50 is None or len(pairs) < 2:
            print(f"{T:>7s} {pf:8.2f} | insufficient data")
            continue
        fit = fit_QP(pairs)
        if fit is None:
            print(f"{T:>7s} {pf:8.2f} | degenerate fit")
            continue
        Q, P0 = fit
        gn = (Q / o50 - P0) / pf
        g_need.append(gn)

        # quality of the ansatz: residual of te at every measured leg
        resid = max(
            abs(pred_te(Q, P0, g, pf) - te) / te for g, _pf, te in pairs
        )

        # what would the physically-motivated two-pass gain deliver?
        g417 = gain_of(360.0)
        t417 = pred_te(Q, P0, g417, pf)
        r417.append(t417 / o50)

        print(f"{T:>7s} {pf:8.2f} | {Q:8.0f} {P0:7.2f} | "
              f"{gain_of(180.0):7.3f} {gain_of(500.0):6.3f} | "
              f"{gn:7.3f} {t417:9.1f} {t417/o50:8.2f} | "
              f"{len(used):5d} {resid*100:6.1f}%")

    print("-" * 100)
    scan_gain_sweep(g_need=g_need, r417=r417)


def scan_gain_sweep(gs=None, g_need=None, r417=None):
    """What ladder of te50 ratios can the band model ACTUALLY reach?

    The measured legs pin (Q, P0) per temperature, so te50(g) is known for any
    g.  Sweeping g and reporting the six ratios answers the only question that
    matters for the paper: 'with this model form, what is the best possible
    agreement?'  A minimax g is chosen on max|r-1|.
    """
    fits = {}
    for T in TEMPS:
        n = T[:-1]
        tamb = float(n)
        pf = p_full(tamb)
        o50 = te_of(T, 0.50)
        pairs = []
        for suf, a_s in LEGS:
            te = te_lbm(f"T{n}{suf}", 0.50)
            if te:
                pairs.append((gain_of(a_s), pf, te))
        if o50 is None or len(pairs) < 2:
            continue
        f = fit_QP(pairs)
        if f:
            fits[T] = (f[0], f[1], pf, o50)

    if len(fits) < 3:
        return

    g_need = g_need or []
    r417 = r417 or []
    gs = gs or [0.24, 0.30, 0.36, 0.417, 0.45, 0.48, 0.52, 0.56, 0.586, 0.62, 0.66]
    print()
    print("=" * 100)
    print("GAIN SWEEP  --  predicted te50/OF ratio at each wall temperature")
    print("=" * 100)
    hdr = "  gain   a_s |" + "".join(f"{T:>7s}" for T in fits) + " |  max|r-1|  spread"
    print(hdr)
    print("-" * len(hdr))
    best = None
    for g in gs:
        rs = []
        for T, (Q, P0, pf, o50) in fits.items():
            rs.append(pred_te(Q, P0, g, pf) / o50)
        m = max(abs(r - 1.0) for r in rs)
        sp = max(rs) / min(rs)
        star = ""
        if best is None or m < best[0]:
            best = (m, g, sp)
            star = "  <-- best so far"
        print(f"  {g:5.3f} {(-math.log(1-g)/LAMBDA):5.0f} |"
              + "".join(f"{r:7.2f}" for r in rs)
              + f" |  {m*100:6.1f}%   {sp:5.3f}x{star}")
    print("-" * len(hdr))
    if best:
        m, g, sp = best
        print(f"MINIMAX (band model, this ansatz): gain={g:.3f} (a_s={(-math.log(1-g)/LAMBDA):.0f}), "
              f"max|r-1|={m*100:.1f}%, spread={sp:.3f}x")
    print()
    if len(g_need) >= 2:
        mean_g = sum(g_need) / len(g_need)
        print(f"g_need: n={len(g_need)}  min={min(g_need):.3f}  max={max(g_need):.3f}  "
              f"mean={mean_g:.3f}  spread={max(g_need)/min(g_need):.2f}x")
        print(f"        drift (high-T mean - low-T mean) = "
              f"{sum(g_need[len(g_need)//2:])/(len(g_need)-len(g_need)//2) - sum(g_need[:len(g_need)//2])/(len(g_need)//2):+.3f}")
        print()
        print("  Physical anchors:")
        print(f"    one-pass border 1-exp(-a_s*L)      = {gain_of(180.0):.3f}   (a_s=180, L=1.5mm)")
        print(f"    two-pass border 1-exp(-2*a_s*L)    = {gain_of(360.0):.3f}   (= a_s 360 equivalent)")
        print(f"    mean of g_need (centroid)          = {mean_g:.3f}   (a_s {(-math.log(1-mean_g)/LAMBDA):.0f})")
        print("      ^ centroid != minimax: because te(g) is convex, the gain that")
        print("        minimises max|r-1| sits BELOW the centroid (see sweep above).")
        print()
        if len(r417) >= 2:
            s = max(r417) / min(r417)
            print(f"  PREDICTED te50 ratio at the TWO-PASS gain: "
                  f"min={min(r417):.2f} max={max(r417):.2f} spread={s:.3f}x")
            if s < 1.06:
                print("  => two-pass gain is FLAT across the ladder: the fan-out is a")
                print("     GAIN-AMPLITUDE effect (nonlinear te-vs-g response), not a")
                print("     missing temperature-dependent mechanism.  Remaining offset is")
                print("     a single uniform factor => one more cold-side power channel.")
            else:
                print("  => two-pass gain still fans out: a genuinely temperature-")
                print("     dependent mechanism is missing.")
    print()
    print("  NOTE: 'r@p0417' is a model prediction (fit to the measured legs), not a")
    print("  run.  It becomes measured data once T*_rad_gain0417 legs finish.")


if __name__ == "__main__":
    main()
