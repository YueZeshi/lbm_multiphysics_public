#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Calibrate the EFFECTIVE solid heat capacity of the Park macro-TGA legs.

WHY
---
The heat-budget split (``park3_rad_split.py``) converts a measured dTbar/dt into
a power with C_bulk = rho_app*V*cp = 9.7300 J/K read straight out of the config
(rho=630, cp=1800, R=12.7 mm).  That is an ASSUMPTION, and it is the only
multiplicative factor left once the injected radiation power is known exactly:

    log:  area = 2.02682992e-2 m^2  (= 4*pi*R^2, no hidden factor)
          G    = 1 - exp(-a_s*lambda)                  (gain)
          P    = G * A * sigma * (Tamb^4 - T^4)        per cell, T = shell temp

so  slope(dP/dG) / [sigma*A*(Tamb^4-Tbar^4)] = 1 requires C_bulk to be right.
Measured ratio is 1.26-1.60 when Tbar is chosen where the r^2 reconstruction is
nearly unbiased (Tbar ~ 340 K, field close to uniform).  A ratio of 1/0.6 =
1.667 -- the factor (1-porosity) -- is the prime suspect: the model's solid
volumetric capacity is rho*Cp*(1-phi) (rhoCp in volPyrolysis.C:163-228), so if
the configured rho=630 is the INTRINSIC solid density the sensible capacity is
0.6x what rho_app*cp gives, and every power we computed is 1.667x too large.

METHOD (assumption-free)
------------------------
Two legs that differ ONLY in the band gain.  At the same physical time t, early
enough that both fields are still nearly uniform (so the 3-point r^2
reconstruction is unbiased and the same bias applies to both legs), the energy
balance difference is

    C_eff * d/dt [ Tbar_pass3(t) - Tbar_base(t) ] = P_inj_pass3 - P_inj_base
                                                   + (gas-side difference)

with P_inj known exactly from the logged G, A and the measured shell
temperature, and the gas-side difference second order (both legs are at almost
the same temperature, and the film flux depends on T_surf, which differs by a
few K).

    C_eff = dP_inj / d(DeltaTbar)/dt

The gas-side leakage bias is one-sided (the hotter leg leaks slightly more, so
C_eff comes out slightly HIGH), which is the conservative direction for the
0.6x hypothesis: a value near 5.8 J/K cannot be produced by leakage.

Usage:  python scripts/experiments/park3_cbulk_calibrate.py [--t 20 30 40]
"""
from __future__ import annotations

import argparse
import math
import os

ROOT = "runs/park3_ax3r_2026-10-29"

R_PART = 0.0127
RHO_APP = 630.0
CP_SOLID = 1800.0
POROSITY = 0.4
V_PART = 4.0 / 3.0 * math.pi * R_PART**3
C_NAIVE = RHO_APP * V_PART * CP_SOLID
C_IF_INTRINSIC = C_NAIVE * (1.0 - POROSITY)
AREA = 4.0 * math.pi * R_PART**2
SIGMA = 5.670374419e-8
LAMBDA = 1.5e-3

PROBES = [("TS_center", 0.0), ("TS_eq_mid", 0.00625), ("TS_eq_surface", 0.0122)]
PAIRS = [("", "_rad_pass3"), ("", "_rad_gain053"), ("_rad_gain053", "_rad_pass3")]
TEMPS = ["633", "688", "736", "783", "831", "879"]

# bandAbsorption of each leg suffix (the YAML value, NOT the gain)
A_S = {"": 180.0, "_rad_pass3": 540.0, "_rad_gain053": 500.0, "_rad_gain037": 305.9}

# probe radii [m] -- sanity guard against a silently mis-mapped gain
LAMBDA = 1.5e-3


def gain(a_s: float) -> float:
    return 1.0 - math.exp(-a_s * LAMBDA)


def _series(run, name):
    p = f"{ROOT}/{run}/{name}_point.csv"
    if not os.path.exists(p):
        return None
    out = []
    for line in open(p):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            out.append([float(x) for x in line.split(",")])
        except ValueError:
            continue
    return [(x[0], x[1]) for x in out] or None


def _mean_T(sb, t):
    """Volume mean from the equatorial r^2 reconstruction (see rad_split)."""
    pts = []
    for name, r in PROBES:
        s = sb.get(name)
        if s is None:
            return None
        v = None
        if s[0][0] <= t <= s[-1][0]:
            for i in range(1, len(s)):
                if s[i - 1][0] <= t <= s[i][0]:
                    t0, v0 = s[i - 1]
                    t1, v1 = s[i]
                    v = v0 if t1 == t0 else v0 + (t - t0) / (t1 - t0) * (v1 - v0)
                    break
        if v is None:
            return None
        pts.append((r, v))
    xs = [r * r for r, _ in pts]
    ys = [T for _, T in pts]
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return my
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    return my - b * mx + 0.6 * b * R_PART**2


def curve_of(run):
    sb = {n: _series(run, n) for n, _ in PROBES + [("TS_surface", 0.012)]}
    sb["TS_surface"] = _series(run, "TS_surface")
    if any(sb[n] is None for n, _ in PROBES):
        return None, None
    tmax = min(sb[n][-1][0] for n, _ in PROBES)
    out = []
    for t, _ in sb[PROBES[0][0]]:
        if t > tmax:
            break
        m = _mean_T(sb, t)
        if m is not None:
            out.append((t, m))
    return (out or None), sb


def _at(s, t):
    if not s or t < s[0][0] or t > s[-1][0]:
        return None
    for i in range(1, len(s)):
        if s[i - 1][0] <= t <= s[i][0]:
            t0, v0 = s[i - 1]
            t1, v1 = s[i]
            return v0 if t1 == t0 else v0 + (t - t0) / (t1 - t0) * (v1 - v0)
    return None


def deriv(curve, t, half):
    """Local-quadratic derivative (same estimator as park3_rad_split)."""
    pts = [(tt, vv) for tt, vv in curve if t - half <= tt <= t + half]
    if len(pts) >= 3:
        xs = [tt - t for tt, _ in pts]
        ys = [vv for _, vv in pts]
        s = [sum(x**k for x in xs) for k in range(5)]
        r = [sum(y * x**k for x, y in zip(xs, ys)) for k in range(3)]
        m = [[s[0], s[1], s[2]], [s[1], s[2], s[3]], [s[2], s[3], s[4]]]

        def det(mm):
            return (
                mm[0][0] * (mm[1][1] * mm[2][2] - mm[1][2] * mm[2][1])
                - mm[0][1] * (mm[1][0] * mm[2][2] - mm[1][2] * mm[2][0])
                + mm[0][2] * (mm[1][0] * mm[2][1] - mm[1][1] * mm[2][0])
            )

        D = det(m)
        if abs(D) > 1e-12:
            mm = [row[:] for row in m]
            for i in range(3):
                mm[i][1] = r[i]
            return det(mm) / D
    lo, hi = _at(curve, t - half), _at(curve, t + half)
    if lo is None or hi is None:
        return None
    return (hi - lo) / (2.0 * half)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t", type=float, nargs="+", default=[20.0, 30.0, 40.0, 50.0])
    ap.add_argument("--half", type=float, default=12.0)
    args = ap.parse_args()

    print("=" * 100)
    print("C_bulk CALIBRATION from dP_inj / d(Delta Tbar)/dt")
    print(f"  naive  rho_app*V*cp            = {C_NAIVE:.4f} J/K")
    print(f"  if rho is INTRINSIC, *（1-phi) = {C_IF_INTRINSIC:.4f} J/K  "
          f"(ratio naive/this = {1/(1-POROSITY):.3f})")
    print(f"  A = {AREA:.6e} m^2,  sigma*A = {SIGMA*AREA:.6e} W/K^4")
    print("=" * 100)

    for T in TEMPS:
        amb = float(T)
        curves, shells = {}, {}
        for suf in ("", "_rad_pass3", "_rad_gain053"):
            c, sb = curve_of(f"T{T}{suf}")
            if c is None:
                continue
            curves[suf] = c
            shells[suf] = sb
        if len(curves) < 2:
            continue
        print(f"\n--- {T} K ---")
        print(f"{'pair':>26s} {'t':>6s} {'Tbar_lo':>8s} {'Tshel':>7s} "
              f"{'dPinj':>8s} {'dTd':>9s} {'C_eff':>8s} {'C/9.73':>7s} {'C/5.84':>7s}")
        for a, b in PAIRS:
            if a not in curves or b not in curves:
                continue
            for t in args.t:
                ta, tb = _at(curves[a], t), _at(curves[b], t)
                if ta is None or tb is None:
                    continue
                da, db = deriv(curves[a], t, args.half), deriv(curves[b], t, args.half)
                if da is None or db is None:
                    continue
                ga = gain(A_S[a])
                gb = gain(A_S[b])
                ts_a = _at(shells[a]["TS_eq_surface"], t)
                ts_b = _at(shells[b]["TS_eq_surface"], t)
                if ts_a is None or ts_b is None:
                    continue
                p_a = ga * SIGMA * AREA * (amb**4 - ts_a**4)
                p_b = gb * SIGMA * AREA * (amb**4 - ts_b**4)
                dp = p_b - p_a
                dd = db - da
                if abs(dd) < 1e-6:
                    continue
                c_eff = dp / dd
                print(f"{a or 'base':>12s} -> {b:13s} {t:6.1f} {min(ta, tb):8.1f} "
                      f"{0.5*(ts_a+ts_b):7.1f} {dp:8.3f} {dd:9.4f} {c_eff:8.3f} "
                      f"{c_eff/C_NAIVE:7.3f} {c_eff/C_IF_INTRINSIC:7.3f}")
    print()
    print("READ THIS WAY")
    print("  C_eff / 9.73 near 1.00  -> the config reads rho as an APPARENT density")
    print("                              and C_bulk = rho_app*V*cp is right.")
    print("  C_eff / 5.84 near 1.00  -> rho is INTRINSIC and the model's solid")
    print("                              capacity carries a (1-phi) = 0.6 factor, so")
    print("                              every power in the split is 1.667x too big.")
    print("  Early times only: the gas-side leakage difference grows with the")
    print("  temperature gap between the legs, and it biases C_eff UP, so a small")
    print("  C_eff cannot be an artefact.  Watch whether C_eff drifts with t.")


if __name__ == "__main__":
    main()
