#!/usr/bin/env python3
"""Reference-solver band table: is a measured-surface E-P7 window band attainable at all?

Role:
    Reads the Park 879 K measurement (temperature_park.csv), the two shipped
    reference solvers (of3d / ofax temperature_probes_1s.csv) and any number of
    our own legs, resamples every history onto a 1 s grid, and prints window
    means of (series - measured) plus the reference-to-reference spread
    |of3d - ofax| in the same window.

    The point is a criterion audition: a window band of X K is only meaningful
    if the two reference implementations agree on the same window to better than
    X.  This tool measures that agreement.

Callers:
    scripts/experiments/shape_residual.py is the verdict instrument (E-P7 rows);
    this tool answers "could any solver in this class pass that row?".

CLI:
    python scripts/experiments/ref_band_table.py --leg 3d=runs/_t879wet21ea40kepsb07/T879

Exit codes: 0 = table printed, 1 = a series is too short, 2 = NO TEETH.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
REF = os.path.join(ROOT, "data", "reference", "park_macro_tga")
WINDOWS = [(0.0, 10.0), (10.0, 20.0), (20.0, 40.0), (40.0, 60.0),
           (60.0, 90.0), (90.0, 120.0), (120.0, 150.0)]
MIN_ROWS = 20


def read_probe(path):
    """Return (header, rows) from an LBM or OpenFOAM probe CSV.

    LBM probe files carry a leading # banner line; OpenFOAM ones carry a
    '# time_s, ...' header.  Both are handled by taking the first
    #-prefixed line that names 'time' as the header.
    """
    def clean(cells):
        return [c.strip().split(" (")[0] for c in cells if c.strip()]

    rows = list(csv.reader(open(path, encoding="utf-8", errors="replace")))
    hdr = None
    out = []
    for r in rows:
        if not r:
            continue
        if r[0].startswith("#"):
            if hdr is None and "time" in ",".join(r):
                hdr = clean(",".join(r).lstrip("#").split("(")[0].split(","))
            continue
        if hdr is None:
            try:
                float(r[0])
            except ValueError:
                hdr = clean(r)
                continue
            raise ValueError("%s: data before a header" % path)
        try:
            out.append([float(x) for x in r[:len(hdr)]])
        except ValueError:
            continue
    if hdr is None:
        raise ValueError("%s: no header found" % path)
    return hdr, out


def series(path, col):
    hdr, rows = read_probe(path)
    if col not in hdr:
        raise KeyError("%s has no column %r (has %r)" % (path, col, hdr))
    i = hdr.index(col)
    return [(r[0], r[i]) for r in rows]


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


def wm(s, lo, hi):
    v = [y for t, y in s if lo <= t <= hi]
    if not v:
        return float("nan")
    return sum(v) / len(v)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", default="879K")
    ap.add_argument("--leg", action="append", default=None,
                    help="LABEL=DIR (DIR holds TS_surface_point.csv / TS_center_point.csv"
                         "; 3D legs keep them under DIR/T879)")
    ap.add_argument("--band", type=float, default=10.0)
    args = ap.parse_args(argv)

    ref = os.path.join(REF, args.level)
    exp_s = resample(series(os.path.join(ref, "experiment", "temperature_park.csv"), "T_surface_K"))
    exp_c = resample(series(os.path.join(ref, "experiment", "temperature_park.csv"), "T_center_K"))
    if len(exp_s) < MIN_ROWS:
        print("NO TEETH: experiment series has %d rows" % len(exp_s))
        return 2

    refs = {}
    for tag in ("of3d", "ofax"):
        p = os.path.join(ref, tag, "temperature_probes_1s.csv")
        refs[tag] = (resample(series(p, "Ts_solid_surface_K")),
                     resample(series(p, "Ts_solid_center_K")))

    legs = {}
    for spec in args.leg or []:
        lab, _, d = spec.partition("=")
        if not d:
            raise SystemExit("--leg wants LABEL=DIR, got %r" % spec)
        cs, cc = os.path.join(d, "TS_surface_point.csv"), os.path.join(d, "TS_center_point.csv")
        if not os.path.exists(cs):
            alt_s, alt_c = os.path.join(d, "T879", "TS_surface_point.csv"), os.path.join(d, "T879", "TS_center_point.csv")
            if os.path.exists(alt_s):
                cs, cc = alt_s, alt_c
        legs[lab] = (resample(series(cs, "TS_surface")), resample(series(cc, "TS_center")))

    o3s, o3c = refs["of3d"]
    oas, oac = refs["ofax"]
    print("level %s   band +-%g K   window means of (series - measured), K" % (args.level, args.band))
    print("%9s | %9s %9s %9s | %9s %9s %9s" % ("window", "surf our", "surf of3d", "surf ofax",
                                               "cent our", "cent of3d", "cent ofax"))
    rows = []
    for lo, hi in WINDOWS:
        es, ec = wm(exp_s, lo, hi), wm(exp_c, lo, hi)
        a = wm(legs[next(iter(legs))][0], lo, hi) - es if legs else float("nan")
        d = wm(legs[next(iter(legs))][1], lo, hi) - ec if legs else float("nan")
        row = (lo, hi, a, wm(o3s, lo, hi) - es, wm(oas, lo, hi) - es,
               d, wm(o3c, lo, hi) - ec, wm(oac, lo, hi) - ec)
        rows.append(row)
        print("%4.0f-%3.0f | %+9.2f %+9.2f %+9.2f | %+9.2f %+9.2f %+9.2f" % row)
    print()
    print("%9s | %9s | %15s %15s" % ("window", "ref spread", "surf ours in env", "cent ours in env"))
    n_s = n_c = 0
    for lo, hi, a, b, c, d, e, f in rows:
        lo_s, hi_s = min(b, c), max(b, c)
        lo_c, hi_c = min(e, f), max(e, f)
        in_s = lo_s <= a <= hi_s
        in_c = lo_c <= d <= hi_c
        n_s += 0 if in_s else 1
        n_c += 0 if in_c else 1
        print("%4.0f-%3.0f | %9.2f | %15s %15s" % (lo, hi, abs(b - c),
                                                   "yes" if in_s else "NO", "yes" if in_c else "NO"))
    print()
    for idx, name in ((3, "surf of3d"), (4, "surf ofax"), (6, "cent of3d"), (7, "cent ofax")):
        print("flagged |%s| > %g K: %d/7" % (name, args.band, sum(1 for r in rows if abs(r[idx]) > args.band)))
    if legs:
        lab = next(iter(legs))
        print("flagged |%s surface| > %g K: %d/7" % (lab, args.band, sum(1 for r in rows if abs(r[2]) > args.band)))
        print("flagged |%s centre| > %g K: %d/7" % (lab, args.band, sum(1 for r in rows if abs(r[5]) > args.band)))
        print("outside the reference envelope: surface %d/7, centre %d/7" % (n_s, n_c))
    return 0


if __name__ == "__main__":
    sys.exit(main())
