#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Split the Park macro-TGA heat budget into RADIATION and GAS-SIDE channels.

WHY THIS IS NEEDED
------------------
The forward ladder is fitted with

    te(g) = Q / (g*P_full + P0)                                            (*)

and (*) is EXACTLY determined by two legs, so (Q, P0) is NOT identifiable: the
fitted P0 = 7.6 W (633 K) .. 10.8 W (879 K) looked like "gas-side heating", but
the same fit produced a Q that DECREASES with temperature (8406 -> 4444 J), which
contradicts sensible heat growing with dT.  So P0 cannot be read as physics.

THIS SCRIPT BREAKS THE DEGENERACY BY MEASUREMENT, NOT BY ASSUMPTION
-------------------------------------------------------------------
Run one leg with radiation effectively OFF (``bandAbsorption = 1e-9``, gain
4.5e-12).  Then at any fixed mean temperature the energy balance is

    P_total(g, Tbar) = C_bulk * dTbar/dt = g*P_rad(Tbar) + P_gas(Tbar)

with C_bulk = rho_app*V*cp known from the config.  Three gains (0.237, 0.555, 0)
give three points on a straight line in g whose INTERCEPT is the measured gas
power and whose SLOPE is the radiative power per unit gain.  Nothing is fitted
to the transient-vs-OF comparison, so the result cannot inherit (*)'s degeneracy.

Tbar is reconstructed from three equatorial probes with a T = a + b*r^2 profile
(quasi-steady conduction, the exact steady shape for a uniform source in a
sphere), integrated analytically:

    Tbar = a + (3/5)*b*R^2

FOUR PRECAUTIONS, EACH EARNED FROM A MEASURED FAILURE MODE
----------------------------------------------------------
1. LOCAL QUADRATIC DERIVATIVE.  A +/-15 s central difference spans only 3-4
   samples at ``interval: 10.0``, and the high-temperature legs reach
   Tbar=380 K in 19 s -- i.e. the stencil covered a 100 K swing.  That is what
   made the 2-leg slope read 1.25x the blackbody value at 783 K.  We now fit a
   local quadratic in t and take its derivative at the centre.
2. TBAR SWEEP, NOT A SINGLE POINT.  The answer is only believable where it is
   stable in Tbar.  ``--tbar`` therefore takes a list and prints one block per
   value; a drifting intercept means the window, not the physics, is talking.
3. SPHERICITY AUDIT.  The fourth probe (``TS_surface``, the pole at y=0.162) is
   at the same distance from the centre as ``TS_eq_surface`` (0.0122 m).  On a
   spherically symmetric field the two must agree; the measured gap is the
   error of the whole r^2 reconstruction.  Measured: <1% up to 633 K, but
   -89 K (11%) at 879 K / t=79 s, where the exothermic M3 step lights off
   -- so high-temperature splits are quoted only below their ignition time.
4. THE SHELL, NOT TBAR, IS WHAT ABSORBS.  The source is
   ``P = gain*A*sigma*(Tamb^4 - T^4)`` with T the LOCAL shell temperature
   (app.py:2063/2582), and the shell is the outer ``bandThickness`` = 1.5 mm.
   The reference power is therefore also reported against T_surface.

Usage:  python scripts/experiments/park3_rad_split.py [--tbar 340,360,380]
        python scripts/experiments/park3_rad_split.py --tbar 380 --half 12
"""
from __future__ import annotations

import argparse
import math
import os

ROOT = "runs/park3_ax3r_2026-10-29"

R_PART = 0.0127
RHO_APP = 630.0
CP_SOLID = 1800.0
V_PART = 4.0 / 3.0 * math.pi * R_PART**3
C_BULK = RHO_APP * V_PART * CP_SOLID          # J/K, sensible only (no reaction)
AREA = 4.0 * math.pi * R_PART**2
SIGMA = 5.670374419e-8
TS0 = 305.0
LAMBDA = 1.5e-3

# probe radii [m]: TS_center at r=0, TS_eq_mid at 6.25 mm, TS_eq_surface at 12.2 mm.
# TS_surface is the pole (y=0.162 m) and is used ONLY for the sphericity audit --
# its radius from the particle centre is 0.012 m, not 0.0122 m, and it is not on
# the equator line, so it must not enter the r^2 fit.
PROBES = [("TS_center", 0.0), ("TS_eq_mid", 0.00625), ("TS_eq_surface", 0.0122)]

TEMPS = ["633", "688", "736", "783", "831", "879"]

# (dir suffix, bandAbsorption).  ``_rad_gain053`` (a_s=500, g=0.5273) exists for
# all six temperatures and must come BEFORE ``_rad_pass3`` (a_s=540, g=0.5551):
# on its own the pass3 leg leaves 688-783 K with only two legs, i.e. a fit with
# zero residual that cannot be falsified -- exactly the trap the rad_off leg was
# added to escape.
LEGS = [("", 180.0), ("_rad_gain053", 500.0), ("_rad_pass3", 540.0),
        ("_rad_off", 1.0e-9)]


def gain(a_s: float) -> float:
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


def _series(run: str, name: str):
    r = _rows(f"{ROOT}/{run}/{name}_point.csv")
    return None if r is None else [(x[0], x[1]) for x in r]


def _at(series, t):
    """Linear interpolation on a time series."""
    if not series:
        return None
    if t < series[0][0] or t > series[-1][0]:
        return None
    for i in range(1, len(series)):
        t0, v0 = series[i - 1]
        t1, v1 = series[i]
        if t0 <= t <= t1:
            if t1 == t0:
                return v0
            return v0 + (t - t0) / (t1 - t0) * (v1 - v0)
    return None


def _mean_T(series_by_probe, t, est="lsq"):
    """Volume-mean temperature from three equatorial probes.

    TWO ESTIMATORS, AND THEY DO NOT AGREE.  Both are defensible, which is the
    honest statement about this instrument:

    ``est="lsq"``  least squares on T = a + b*r^2 (2 parameters, 3 points, 1 dof
        left).  It refuses to extrapolate curvature.  On a shell-dominated
        profile -- at 879 K T_center is still 305 K while T_surf is 500 K -- a
        parabola cannot bend enough, so Tbar is reported too HIGH, and the bias
        grows with the gain.

    ``est="quad"`` exact interpolation with T = a + b*u + c*u^2, u = r^2,
        <T> = a + (3/5) b R^2 + (3/7) c R^4.  It reproduces all three probes, but
        the r^4 coefficient inferred from only three points over-extrapolates:
        the real profile is a flat core plus a thin shell, which is MORE extreme
        than any parabola, so this one can overshoot the other way.

    Measured consequence (Tbar = 420 K): the gas share comes out 63% -> 23% with
    ``lsq`` and 54% -> 48% with ``quad``; the two-parameter fan decomposition
    closes to 12% of the fan amplitude with ``lsq`` and fails at 50% with
    ``quad``.  So the SPLIT IS ESTIMATOR-LIMITED.  Quote the bracket, not a
    single number, and fix the diagnostic before believing either.

    Formula used by both: ``int r^2 u^k 4 pi r^2 dr / V = 3 R^(2k+2)/(2k+3)``.
    """
    pts = []
    for name, r in PROBES:
        v = _at(series_by_probe[name], t)
        if v is None:
            return None
        pts.append((r * r, v))
    R2 = R_PART * R_PART
    if est == "quad":
        (u0, T0), (u1, T1), (u2, T2) = pts
        if u1 <= u0 or u2 <= u1:
            return T0
        c = ((T2 - T0) / u2 - (T1 - T0) / u1) / (u2 - u1)
        b = (T1 - T0) / u1 - c * u1
        return T0 + 0.6 * b * R2 + (3.0 / 7.0) * c * R2 * R2
    xs = [u for u, _ in pts]
    ys = [T for _, T in pts]
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return my
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    return my - b * mx + 0.6 * b * R2


def mean_T_curve(run, est="lsq"):
    sb = {}
    for name, _ in PROBES:
        s = _series(run, name)
        if s is None:
            return None, None
        sb[name] = s
    tmax = min(s[-1][0] for s in sb.values())
    ts = [x[0] for x in sb[PROBES[0][0]] if x[0] <= tmax]
    curve = []
    for t in ts:
        v = _mean_T(sb, t, est)
        if v is not None:
            curve.append((t, v))
    return (curve or None), sb


def crossing(curve, target):
    for i in range(1, len(curve)):
        t0, v0 = curve[i - 1]
        t1, v1 = curve[i]
        if (v0 - target) * (v1 - target) <= 0 and v1 != v0:
            return t0 + (target - v0) / (v1 - v0) * (t1 - t0)
    return None


def slope_at(curve, t, half=15.0):
    """dTbar/dt from a LOCAL QUADRATIC fit over [t-half, t+half].

    A central difference over the same window was the earlier implementation and
    it is not enough: at ``interval: 10.0`` the window holds 3-4 samples, and on
    the fastest leg (879 K, gain 0.555, Tbar=380 K at t=19 s) those samples span
    a 100 K rise, so the secant is a chord across a strongly curved function.
    Weighted least squares on a parabola reproduces the tangent instead.
    """
    lo, hi = t - half, t + half
    pts = [(tt, vv) for tt, vv in curve if lo <= tt <= hi]
    if len(pts) >= 3:
        # local quadratic around the centre for conditioning
        xs = [tt - t for tt, _ in pts]
        ys = [vv for _, vv in pts]
        s = [sum(x**k for x in xs) for k in range(5)]
        r = [sum(y * x**k for x, y in zip(xs, ys)) for k in range(3)]
        # normal equations for a0 + a1*x + a2*x^2
        m = [[s[0], s[1], s[2]], [s[1], s[2], s[3]], [s[2], s[3], s[4]]]
        det = (
            m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
        )
        if abs(det) > 1e-12:
            def _det3(col):  # replace column `col` with r
                mm = [row[:] for row in m]
                for i in range(3):
                    mm[i][col] = r[i]
                return (
                    mm[0][0] * (mm[1][1] * mm[2][2] - mm[1][2] * mm[2][1])
                    - mm[0][1] * (mm[1][0] * mm[2][2] - mm[1][2] * mm[2][0])
                    + mm[0][2] * (mm[1][0] * mm[2][1] - mm[1][1] * mm[2][0])
                )
            return _det3(1) / det
    v_lo, v_hi = _at(curve, lo), _at(curve, hi)
    if v_lo is None or v_hi is None:
        return None
    return (v_hi - v_lo) / (hi - lo)


def sphericity_gap(sb, t):
    """T_pole - T_equator_surface: error bar of the r^2 reconstruction."""
    if sb is None:
        return None
    tp = _at(sb.get("TS_surface"), t) if sb.get("TS_surface") else None
    te = _at(sb.get("TS_eq_surface"), t)
    if tp is None or te is None:
        return None
    return tp - te


def linfit(xs, ys):
    n = len(xs)
    if n < 2:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return None
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    m = sxy / sxx
    return m, my - m * mx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tbar", type=str, default="340,360,380,400",
                    help="comma-separated mean solid temperatures [K] to split at")
    ap.add_argument("--half", type=float, default=15.0,
                    help="half-width of the local-quadratic dTbar/dt window [s]")
    ap.add_argument("--est", choices=("lsq", "quad"), default="lsq",
                    help="Tbar estimator: 'lsq' (parabola in r^2, refuses to "
                         "extrapolate curvature) or 'quad' (exact 3-point "
                         "quadratic). They disagree -- see the bracket in the "
                         "report before quoting either.")
    args = ap.parse_args()
    tbars = [float(x) for x in args.tbar.split(",") if x.strip()]

    print("=" * 104)
    print(f"HEAT-BUDGET SPLIT   C_bulk = {C_BULK:.4f} J/K   A = {AREA:.6e} m^2   "
          f"window = +/-{args.half:g} s (local quadratic)")
    print("P_total = C_bulk*dTbar/dt must be linear in the band gain g; "
          "intercept = P_gas, slope = P_rad per unit gain")
    print("=" * 104)

    all_rows = []
    for tbar in tbars:
        print(f"\n--- Tbar = {tbar:g} K ---")
        print(f"{'T_wall':>7s} {'gain':>7s} {'t@Tbar':>7s} {'dT/dt':>8s} "
              f"{'P_tot':>8s} {'Tsurf':>7s} {'pole-eq':>8s} "
              f"{'ref(Tbar)':>9s} {'ref(Tsurf)':>10s}")
        print("-" * 104)
        for T in TEMPS:
            amb = float(T)
            pts = []
            for suffix, a_s in LEGS:
                run = f"T{T}{suffix}"
                curve, sb = mean_T_curve(run, args.est)
                if curve is None:
                    continue
                t = crossing(curve, tbar)
                if t is None:
                    continue
                d = slope_at(curve, t, args.half)
                if d is None:
                    continue
                gap = sphericity_gap(sb, t)
                tsurf = _at(sb["TS_eq_surface"], t)
                pts.append(dict(g=gain(a_s), t=t, d=d, p=C_BULK * d,
                                tsurf=tsurf, gap=gap, leg=run))
            if len(pts) < 2:
                print(f"{T + 'K':>7s} {'--':>7s} insufficient legs ({len(pts)})")
                continue
            fit = linfit([p["g"] for p in pts], [p["p"] for p in pts])
            if fit is None:
                print(f"{T + 'K':>7s} degenerate")
                continue
            slope, intercept = fit
            ref_tb = SIGMA * AREA * (amb**4 - tbar**4)
            for p in pts:
                tsurf_ref = (SIGMA * AREA * (amb**4 - p["tsurf"]**4)
                             if p["tsurf"] else float("nan"))
                print(f"{T + 'K':>7s} {p['g']:7.4f} {p['t']:7.1f} {p['d']:8.3f} "
                      f"{p['p']:8.3f} {p['tsurf']:7.1f} "
                      f"{p['gap'] if p['gap'] is not None else float('nan'):8.2f} "
                      f"{ref_tb:9.2f} {tsurf_ref:10.2f}")
            resid = max(abs(p["p"] - (intercept + slope * p["g"])) for p in pts)
            print(f"{'':>7s} {'FIT':>7s} {'':>7s} {'':>8s} {intercept:8.3f} "
                  f"{'':>7s} {'':>8s} slope={slope:7.2f} "
                  f"maxresid={resid:5.2f} W  legs={len(pts)}")
            all_rows.append(dict(tbar=tbar, amb=amb, pg=intercept, pr=slope,
                                 ref=ref_tb, n=len(pts), resid=resid))
        print("-" * 104)

    if not all_rows:
        print("\nno complete set yet")
        return

    # ---- per-Tbar summary: is the intercept stable? ------------------------
    print()
    print("=" * 104)
    print("P_gas(Tamb) PER Tbar BLOCK  [W]  -- a value that drifts with Tbar is not")
    print("physics, it is window sensitivity.  'ref' = sigma*A*(Tamb^4-Tbar^4).")
    print("=" * 104)
    for tbar in tbars:
        rows = [r for r in all_rows if r["tbar"] == tbar]
        if not rows:
            continue
        print(f"\n  Tbar = {tbar:g} K")
        print(f"  {'T':>6s} {'P_gas':>8s} {'P_rad/g':>9s} {'ref':>8s} {'ratio':>7s} "
              f"{'legs':>5s} {'resid':>7s}")
        for r in rows:
            ratio = r["pr"] / r["ref"] if r["ref"] else float("nan")
            print(f"  {r['amb']:6.0f} {r['pg']:8.3f} {r['pr']:9.2f} {r['ref']:8.2f} "
                  f"{ratio:7.3f} {r['n']:5d} {r['resid']:7.2f}")
        lo = rows[0]
        hi = rows[-1]
        if lo["pg"] > 0 and hi["pg"] > 0 and hi["amb"] > lo["amb"]:
            # exponent against (Tamb - Tbar), the driving force of a fixed film
            a = (hi["amb"] - tbar) / (lo["amb"] - tbar)
            alpha = math.log(hi["pg"] / lo["pg"]) / math.log(a)
            print(f"  -> P_gas ~ (Tamb-Tbar)^{alpha:.2f}   [fixed-h film gives 1.00]")

    print()
    print("READ THIS WAY")
    print("  * P_gas is the intercept, so it is a MEASURED quantity now: the rad_off")
    print("    leg sits at g~0 and its own P_total equals P_gas to within the fit.")
    print("  * slope/ref near 1.00 means the band model recovers the blackbody power")
    print("    it is coded to inject; a ratio far from 1 means the Tbar/derivative")
    print("    reconstruction, not the radiation model, is distorting the split.")
    print("  * the fan in g_need is a RADIATION problem if P_gas comes out small and")
    print("    flat; it is partly GAS-SIDE if P_gas carries a large temperature trend.")


if __name__ == "__main__":
    main()
