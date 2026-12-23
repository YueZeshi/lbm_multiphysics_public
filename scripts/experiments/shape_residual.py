"""Shape residual: our temperature history against the measured TGA curve, window by window.

Role: the endpoint criteria (E-P1 surface at 150 s, E-P2 centre at 150 s) cannot say WHERE a leg
is wrong, and audit 5.231/5.233 reduced the remaining gap to the SHAPE of the temperature history
(late ignition early, too hot late). This tool prints the signed residual r(t) = ours - measured
for the surface and the centre over fixed windows of 0..150 s, so the shape defect becomes a
specification instead of a phrase.

Callers: operator decks after audit 5.233; tests/core/test_shape_residual.py pins the reader
semantics and the NO TEETH paths.

Teeth: an experiment curve with fewer than MIN_EXP_ROWS rows, or a leg with fewer than MIN_LEG_ROWS
samples inside 0..150 s, is NO TEETH (exit 2) -- an almost empty leg would otherwise look perfectly
flat and reported as a small residual.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

MIN_EXP_ROWS = 20
MIN_LEG_ROWS = 50
WINDOWS = ((0.0, 10.0), (10.0, 20.0), (20.0, 40.0), (40.0, 60.0),
           (60.0, 90.0), (90.0, 120.0), (120.0, 150.0))
EXP_DEFAULT = "data/reference/park_macro_tga/879K/experiment/temperature_park.csv"

LEGS = [
    ("3d", "runs/_t879dx10d125/T879"),
    ("ax", "runs/_r9axdt250"),
]


def min_rows(t_max):
    """Fewest samples a leg must carry inside 0..t_max to be judgeable.

    A full-history leg (t_max = 150 s) keeps the flat floor MIN_LEG_ROWS = 50. Shorter probe legs are
    legitimate (a 20 s arm samples 21 points at 1 s) as long as the density is still >= 1 sample per 2 s,
    so the floor is capped by t_max / 2 instead of rejecting them outright.
    """
    return min(MIN_LEG_ROWS, max(10, int(t_max / 2.0)))


def no_teeth(message):
    print("NO TEETH: %s" % message)
    raise SystemExit(2)


def read_pair(path):
    """Read the first two numeric columns of a sampler CSV (t and value).

    The sampler writes two header lines (a # banner, then "t (s),TS_surface (K)"), so the columns
    are read positionally: names carry spaces, parentheses and units and must not be matched.
    """
    path = Path(path)
    t, v = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or s[:1].isalpha():
            continue
        parts = [p.strip() for p in s.replace(";", ",").split(",")]
        if len(parts) < 2:
            continue
        try:
            t.append(float(parts[0]))
            v.append(float(parts[1]))
        except ValueError:
            continue
    return np.asarray(t, dtype=np.float64), np.asarray(v, dtype=np.float64)


def read_experiment(path):
    """Return (t, surface, centre) from the measured curve (header line starts with #)."""
    t, ts, tc = [], [], []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = [p.strip() for p in s.replace(";", ",").split(",")]
        if len(parts) < 3:
            continue
        t.append(float(parts[0]))
        ts.append(float(parts[1]))
        tc.append(float(parts[2]))
    if len(t) < MIN_EXP_ROWS:
        no_teeth("experiment curve %s yielded %d rows (need >= %d)"
                         % (path, len(t), MIN_EXP_ROWS))
    return (np.asarray(t), np.asarray(ts), np.asarray(tc))


def read_leg(leg_dir, t_max):
    """Return (t, surface, centre) for a leg inside [0, t_max], or raise NO TEETH."""
    leg = Path(leg_dir)
    t, ts = read_pair(leg / "TS_surface_point.csv")
    t_c, tc = read_pair(leg / "TS_center_point.csv")
    if t.size == 0 or t_c.size == 0:
        no_teeth("%s has an empty TS_surface_point.csv or TS_center_point.csv" % leg)
    n = min(t.size, ts.size, t_c.size, tc.size)
    t, ts, tc = t[:n], ts[:n], tc[:n]
    keep = (t >= 0.0) & (t <= t_max)
    t, ts, tc = t[keep], ts[keep], tc[keep]
    need = min_rows(t_max)
    if t.size < need:
        no_teeth("%s has %d sample(s) inside 0..%g s (need >= %d)"
                         % (leg, t.size, t_max, need))
    return t, ts, tc


def window_means(t, values, t_exp, exp_values, windows=WINDOWS):
    """Mean of (ours - measured) inside each window; NaN when a window has no samples."""
    ours = np.interp(t_exp, t, values)
    resid = ours - exp_values
    out = []
    for lo, hi in windows:
        m = (t_exp >= lo) & (t_exp < hi if hi < windows[-1][1] else t_exp <= hi)
        out.append(float(resid[m].mean()) if m.any() else float("nan"))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--exp", default=EXP_DEFAULT)
    ap.add_argument("--leg", action="append", default=None, help="LABEL=DIR to override the leg list")
    ap.add_argument("--t-max", type=float, default=150.0)
    ap.add_argument("--band", type=float, default=10.0, help="per-window band for E-P7")
    ap.add_argument("--dump", type=float, default=None,
                    help="also print the paired curve at this step [s] (e.g. 2)")
    args = ap.parse_args(argv)
    legs = LEGS if not args.leg else [tuple(x.split("=", 1)) for x in args.leg]

    t_exp, exp_s, exp_c = read_experiment(args.exp)
    keep = t_exp <= args.t_max
    t_exp, exp_s, exp_c = t_exp[keep], exp_s[keep], exp_c[keep]
    print("measured %s: %d rows inside 0..%g s" % (args.exp, t_exp.size, args.t_max))
    print("SIGN: d = ours - measured (positive => we are hotter)")
    print("")
    hdr = "%-5s %5s %8s %8s %10s %8s %8s" % ("leg", "t", "ours_S", "exp_S", "d_surface", "d_centre", "flag")
    print(hdr)
    print("-" * len(hdr))
    worst = []
    for label, path in legs:
        t, ts, tc = read_leg(path, args.t_max)
        ds = window_means(t, ts, t_exp, exp_s)
        dc = window_means(t, tc, t_exp, exp_c)
        for (lo, hi), a, b in zip(WINDOWS, ds, dc):
            flag = ""
            if np.isfinite(a) and abs(a) > args.band:
                flag = "SURFACE"
            if np.isfinite(b) and abs(b) > args.band:
                flag = (flag + "+CENTRE") if flag else "CENTRE"
            worst.append((label, lo, hi, a, b, flag))
            print("%-5s %2.0f-%3.0f %8s %8s %+10.2f %+8.2f %s" % (
                label, lo, hi, "-", "-", a, b, flag))
        rms_s = float(np.sqrt(np.nanmean((np.interp(t_exp, t, ts) - exp_s) ** 2)))
        rms_c = float(np.sqrt(np.nanmean((np.interp(t_exp, t, tc) - exp_c) ** 2)))
        print("%-5s %s rms_surface=%+.2f K rms_centre=%+.2f K" % (label, " " * 14, rms_s, rms_c))
        if args.dump:
            print("  paired curve, step %g s:" % args.dump)
            print("  %6s %9s %9s %9s" % ("t [s]", "measured", "ours", "d"))
            for tt in np.arange(0.0, args.t_max + 1.0e-9, args.dump):
                e = float(np.interp(tt, t_exp, exp_s))
                o = float(np.interp(tt, t, ts))
                print("  %6.1f %9.2f %9.2f %+9.2f" % (tt, e, o, o - e))
        print("")
    bad = [w for w in worst if w[5]]
    print("E-P7 (|window mean| <= %.0f K in every window): %d/%d windows flagged" % (
        args.band, len(bad), len(worst)))
    for label, lo, hi, a, b, flag in bad:
        print("  %-5s %2.0f-%3.0f  surface %+.2f  centre %+.2f  (%s)" % (label, lo, hi, a, b, flag))
    return 0


if __name__ == "__main__":
    sys.exit(main())
