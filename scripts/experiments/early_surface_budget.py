#!/usr/bin/env python
"""Role: early-time (0-20 s) surface energy budget of the measured 879 K curve against the
blackbody limit, plus the "implied capacitive depth" that each measured segment demands.

Callers: docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md section 5.266; gate
tests/core/test_early_surface_budget.py; manual runs only.

What it answers: the measured surface rises 18.0 K/s over 0-5 s and 24.0 K/s over 5-10 s.
The absorbed-flux ceiling is eps*sigma*(T_wall^4 - T_s^4); dividing by the surface heat
capacity per unit area (cap_vol * dx) gives the slope a purely radiated skin would show.
No single (eps, cap) reproduces the measured sequence, and the capacity the curve IMPLIES
is non-monotone (0.87 -> 0.63 -> 1.39 mm of dense wet wood), which is the quantitative
argument for a time-varying surface energy partition (drying front, OI-63).
"""

from __future__ import annotations

import argparse
import sys

SIGMA = 5.670374419e-8
DENSE = 1050.0 * 2000.0 * 1.0e-3  # J/(m^2 K) per 1 mm of dense wet wood
CAPS = (
    ("ours porous cell (630*1800, dx 1 mm)", 630.0 * 1800.0 * 1.0e-3),
    ("dense wood skin (1050*2000, dx 1 mm)", DENSE),
    ("dry char skin (300*1054, dx 1 mm)", 300.0 * 1054.0 * 1.0e-3),
)
SEGMENTS = ((0.0, 5.0), (5.0, 10.0), (10.0, 20.0))


def no_teeth(msg):
    sys.stderr.write("NO TEETH: " + msg + "\n")
    raise SystemExit(2)


def read_measured(path):
    rows = []
    for line in open(path, encoding="utf-8", errors="replace").read().splitlines():
        if not line or line.lstrip().startswith("#"):
            continue
        parts = line.split(",")
        try:
            rows.append((float(parts[0]), float(parts[1])))
        except (ValueError, IndexError):
            continue
    if len(rows) < 6:
        no_teeth("measured curve has %d parsable rows" % len(rows))
    return rows


def at(rows, t):
    best = min(rows, key=lambda r: abs(r[0] - t))
    if abs(best[0] - t) > 1.0:
        no_teeth("no measured row within 1 s of %.1f" % t)
    return best[1]


def segment_slopes(rows):
    return [(at(rows, tb) - at(rows, ta)) / (tb - ta) for ta, tb in SEGMENTS]


def net_flux(rows, ta, tb, wall, eps):
    tm = 0.5 * (at(rows, ta) + at(rows, tb))
    return eps * SIGMA * (wall ** 4 - tm ** 4)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="data/reference/park_macro_tga/879K/experiment/temperature_park.csv")
    ap.add_argument("--twall", type=float, default=879.0)
    ap.add_argument("--eps", type=float, nargs="+", default=[1.0, 0.85])
    args = ap.parse_args(argv)
    rows = read_measured(args.exp)
    print("measured %s: %d rows, wall %.1f K, sigma %.6e W/(m^2 K^4)" % (args.exp, len(rows), args.twall, SIGMA))
    print()
    meas = segment_slopes(rows)
    print("%-44s %10s %10s %10s" % ("scenario", "0-5 K/s", "5-10 K/s", "10-20 K/s"))
    print("%-44s %10.1f %10.1f %10.1f" % ("MEASURED", meas[0], meas[1], meas[2]))
    for eps in args.eps:
        for name, cap in CAPS:
            if cap <= 0.0:
                no_teeth("non-positive capacity for %s" % name)
            vals = [net_flux(rows, ta, tb, args.twall, eps) / cap for ta, tb in SEGMENTS]
            print("%-44s %10.1f %10.1f %10.1f" % ("eps %.2f / %s" % (eps, name), vals[0], vals[1], vals[2]))
    print()
    print("implied capacitive depth from the measured curve [mm of dense wet wood]:")
    for eps in args.eps:
        vals = [net_flux(rows, ta, tb, args.twall, eps) / s / DENSE for (ta, tb), s in zip(SEGMENTS, meas)]
        print("  eps %.2f: %s" % (eps, "  ".join("%.2f" % v for v in vals)))
    print()
    print("reading rule: the measured curve ACCELERATES (18 -> 24 K/s). Every blackbody scenario")
    print("DECELERATES, because the flux falls as the surface heats. A ratio 5-10/0-5 above 1.0")
    print("cannot be produced by any (eps, cap) pair without a time-varying energy partition.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())