#!/usr/bin/env python3
"""Fit a dead-time + first-order response to the pellet-centre temperature history.

Role:
    Turns "the centre is 25 K cold in 40-90 s" into two numbers that can be
    compared across implementations: a dead time td (when the heat front reaches
    the centre) and a time constant tau (how fast the centre then follows).  A
    delay defect and a gain defect need different fixes, so the split has to be
    made before any knob is turned.  The tool also prints the model-free onset
    times and the normalised rise fraction, and projects what a single-parameter
    fix would do to the 150 s value (the conflict test: if fixing the mid-window
    value breaks the endpoint, no one-knob fix exists).

Callers:
    scripts/experiments/ref_band_table.py answers "is the window band
    attainable"; this tool answers "is our centre curve late, slow, or low".

Model:
    T(t) = T0 + (Tinf - T0) * (1 - exp(-(t - td) / tau))   for t >= td, else T0

    Tinf is PINNED to the furnace temperature by default (--tinf, 879 K for the
    879 K battery).  With Tinf free the fit is not identifiable on a 150 s
    window: tau and Tinf trade off and the optimum runs to the grid bounds
    (observed: td = 40 s, tau = 384 s, Tinf 1112-1493 K, i.e. above the wall).
    --free-tinf keeps that variant for inspection only.

CLI:
    python scripts/experiments/centre_response_fit.py --leg 3d=runs/<leg>/T879

Exit codes: 0 = fit printed, 2 = NO TEETH (a series shorter than 100 points).
"""
from __future__ import annotations

import argparse
import bisect
import csv
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
REF = os.path.join(ROOT, "data", "reference", "park_macro_tga")
MIN_POINTS = 100
TINF_DEFAULT = 879.0


def read_series(path, col):
    rows = list(csv.reader(open(path, encoding="utf-8", errors="replace")))
    hdr = None
    out = []
    for r in rows:
        if not r:
            continue
        if r[0].startswith("#"):
            if hdr is None and "time" in ",".join(r):
                txt = ",".join(r).lstrip("#").split("(")[0]
                hdr = [h.strip().split(" (")[0] for h in txt.split(",") if h.strip()]
            continue
        if hdr is None:
            try:
                float(r[0])
            except ValueError:
                hdr = [c.strip().split(" (")[0] for c in r if c.strip()]
                continue
            raise ValueError("%s: data before header" % path)
        try:
            out.append([float(x) for x in r[:len(hdr)]])
        except ValueError:
            continue
    if hdr is None or col not in hdr:
        raise KeyError("%s: column %r missing (has %r)" % (path, col, hdr))
    i = hdr.index(col)
    return [(r[0], r[i]) for r in out]


def at(s, t):
    xs = [p[0] for p in s]
    i = bisect.bisect_left(xs, t)
    if i <= 0:
        return s[0][1]
    if i >= len(s):
        return s[-1][1]
    (t0, v0), (t1, v1) = s[i - 1], s[i]
    return v0 + (v1 - v0) * (t - t0) / (t1 - t0) if t1 > t0 else v1


def resample(s, tmax=150.0):
    return [(float(t), at(s, float(t))) for t in range(0, int(tmax) + 1)]


def model(t, t0, tinf, td, tau):
    if t < td:
        return t0
    return t0 + (tinf - t0) * (1.0 - math.exp(-(t - td) / tau))


def fit(series, tinf=TINF_DEFAULT, tmax=150.0, free=False, td_max=70.0, tau_max=900.0):
    pts = [(t, v) for t, v in series if t <= tmax]
    t0 = pts[0][1]
    best = None
    td = 0.0
    while td <= td_max:
        tau = 5.0 if free else 10.0
        while tau <= tau_max:
            if free:
                # Tinf is linear in the model, so it is solved exactly per (td, tau).
                sb2 = sby = 0.0
                for t, v in pts:
                    b = 0.0 if t < td else 1.0 - math.exp(-(t - td) / tau)
                    y = v - t0 * (1.0 - b)
                    sb2 += b * b
                    sby += b * y
                ti = sby / sb2 if sb2 > 0.0 else t0
            else:
                ti = tinf
            sse = 0.0
            for t, v in pts:
                sse += (v - model(t, t0, ti, td, tau)) ** 2
            if best is None or sse < best[0]:
                best = (sse, td, tau, ti)
            tau *= 1.05 if free else 1.02
        td += 0.5
    sse, td, tau, ti = best
    return dict(sse=sse, rms=math.sqrt(sse / len(pts)), td=td, tau=tau, tinf=ti,
                t0=t0, n=len(pts))


def onset(series, dk):
    t0 = series[0][1]
    for t, v in series:
        if v >= t0 + dk:
            return t
    return float("nan")


def fraction(series, t, tend=150.0):
    v0 = series[0][1]
    ve = at(series, tend)
    return (at(series, t) - v0) / (ve - v0) if ve > v0 else float("nan")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", default="879K")
    ap.add_argument("--leg", action="append", default=None, help="LABEL=DIR")
    ap.add_argument("--t-max", type=float, default=150.0)
    ap.add_argument("--tinf", type=float, default=TINF_DEFAULT)
    ap.add_argument("--free-tinf", action="store_true")
    args = ap.parse_args(argv)

    ref = os.path.join(REF, args.level)
    sets = [("measured", resample(read_series(os.path.join(ref, "experiment", "temperature_park.csv"),
                                               "T_center_K"), args.t_max))]
    for tag in ("of3d", "ofax"):
        sets.append((tag, resample(read_series(os.path.join(ref, tag, "temperature_probes_1s.csv"),
                                               "Ts_solid_center_K"), args.t_max)))
    for spec in args.leg or []:
        lab, _, d = spec.partition("=")
        p = os.path.join(d, "TS_center_point.csv")
        if not os.path.exists(p):
            p = os.path.join(d, "T879", "TS_center_point.csv")
        sets.append((lab, resample(read_series(p, "TS_center"), args.t_max)))

    tag = "FREE Tinf (not identifiable)" if args.free_tinf else "Tinf pinned = %.2f K" % args.tinf
    print("centre response fit  T(t) = T0 + (Tinf - T0)(1 - exp(-(t-td)/tau))   [0..%g s]  %s"
          % (args.t_max, tag))
    print("%-9s %8s %8s %9s %9s %8s" % ("series", "td [s]", "tau [s]", "Tinf [K]", "rms [K]", "n"))
    rows = []
    for lab, s in sets:
        if len(s) < MIN_POINTS:
            print("NO TEETH: %s has %d points" % (lab, len(s)))
            return 2
        r = fit(s, args.tinf, args.t_max, args.free_tinf)
        rows.append((lab, s, r))
        print("%-9s %8.1f %8.1f %9.2f %9.2f %8d"
              % (lab, r["td"], r["tau"], r["tinf"], r["rms"], r["n"]))
    print()
    print("model-free onsets and normalised rise fraction")
    print("%-9s %8s %8s %8s %8s %8s" % ("series", "t(+3K)", "t(+20K)", "f@60", "f@90", "f@120"))
    for lab, s, _r in rows:
        print("%-9s %8.1f %8.1f %8.3f %8.3f %8.3f"
              % (lab, onset(s, 3.0), onset(s, 20.0),
                 fraction(s, 60.0, args.t_max), fraction(s, 90.0, args.t_max),
                 fraction(s, 120.0, args.t_max)))
    print()

    base = {lab: (s, r) for lab, s, r in rows}
    for lab, s, r in rows:
        if lab in ("measured", "of3d", "ofax") or "measured" not in base:
            continue
        m = base["measured"][1]
        print("%s vs measured: td %+0.1f s, tau x%0.2f" % (lab, r["td"] - m["td"], r["tau"] / m["tau"]))
    print()

    # Single-knob projections on our own leg: does fixing the mid-window value
    # break the 150 s value that E-P2 judges?
    ours = [x for x in rows if x[0] not in ("measured", "of3d", "ofax")]
    if ours and "measured" in base:
        lab, s, r = ours[0]
        m = base["measured"][1]
        o3 = base["of3d"][1]
        tend = args.t_max
        print("single-knob projection on %s  (T0 = %.2f K, Tinf = %.2f K, T@%g = %.2f K)"
              % (lab, r["t0"], r["tinf"], tend, at(s, tend)))
        for name, td, tau in (("shipping td -> measured td", m["td"], r["tau"]),
                              ("tau -> of3d tau", r["td"], o3["tau"]),
                              ("tau -> measured tau", r["td"], m["tau"])):
            v = model(tend, r["t0"], r["tinf"], td, tau)
            print("  %-24s td %5.1f tau %6.1f  =>  T@%g = %7.2f K (%+0.2f K)"
                  % (name, td, tau, tend, v, v - at(s, tend)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
