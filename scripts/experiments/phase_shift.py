"""Phase (time-shift) diagnostic for a leg against the measured surface/centre curve.

Role:
    Report how much of the window residual r(t) = ours - measured is a pure phase lag:
    sweep a time advance sh, interpolate our curve at t_exp + sh, and print the sh that
    minimises the RMS residual plus the seven-window table at that sh.
Callers:
    scripts/experiments docs (audit 5.261, design 8.76.38); manual runs after a leg.
"""
from __future__ import annotations

import argparse
import io
import sys

import numpy as np

EXP_DEFAULT = "data/reference/park_macro_tga/879K/experiment/temperature_park.csv"
WINDOWS = ((0.0, 10.0), (10.0, 20.0), (20.0, 40.0), (40.0, 60.0),
           (60.0, 90.0), (90.0, 120.0), (120.0, 150.0))
BAND = 10.0
MIN_ROWS = 20
LEG_MAX = [1.0e9]


def no_teeth(message):
    print("NO TEETH: " + message)
    raise SystemExit(2)


def read_series(path):
    """Two-column sampler CSV: skip banner/header lines, keep numeric rows."""
    t = []
    v = []
    try:
        text = io.open(path, encoding="utf-8", errors="replace").read()
    except OSError:
        no_teeth("cannot read %s" % path)
    for line in text.splitlines():
        s = line.strip().lstrip("\ufeff")
        if not s or s.startswith("#"):
            continue
        parts = s.split(",")
        try:
            t0 = float(parts[0])
            v0 = float(parts[1])
        except (ValueError, IndexError):
            continue
        t.append(t0)
        v.append(v0)
    if len(t) < MIN_ROWS:
        no_teeth("%s has %d sample(s) (need >= %d)" % (path, len(t), MIN_ROWS))
    return np.array(t), np.array(v)


def read_exp(path):
    t = []
    s = []
    c = []
    try:
        text = io.open(path, encoding="utf-8", errors="replace").read()
    except OSError:
        no_teeth("cannot read %s" % path)
    for line in text.splitlines():
        row = line.strip().lstrip("\ufeff")
        if not row or row.startswith("#"):
            continue
        parts = row.split(",")
        try:
            t.append(float(parts[0]))
            s.append(float(parts[1]))
            c.append(float(parts[2]))
        except (ValueError, IndexError):
            continue
    if len(t) < MIN_ROWS:
        no_teeth("%s has %d measured row(s) (need >= %d)" % (path, len(t), MIN_ROWS))
    return np.array(t), np.array(s), np.array(c)


def window_mask(t_exp, shift, lo, hi):
    """Rows whose shifted query point exists in the leg and falls in the window."""
    q = t_exp + shift
    return (q >= t_exp[0] * 0.0) & (q >= 0.0) & (q <= LEG_MAX[0]) & (t_exp >= lo) & (
        t_exp < hi if hi < WINDOWS[-1][1] else t_exp <= hi)


def shifted_windows(t, v, t_exp, exp_v, shift):
    """Window means of interp(t_exp + shift) - exp_v over rows where the query exists."""
    q = t_exp + shift
    inside = (q >= t[0] - 1e-9) & (q <= t[-1] + 1e-9)
    ours = np.interp(np.clip(q, t[0], t[-1]), t, v)
    resid = ours - exp_v
    out = []
    for lo, hi in WINDOWS:
        m = inside & (t_exp >= lo) & (t_exp < hi if hi < WINDOWS[-1][1] else t_exp <= hi)
        out.append(float(resid[m].mean()) if m.any() else float("nan"))
    return out


def best_shift(t, v, t_exp, exp_v, lo=-30.0, hi=30.0, step=0.5):
    """Shift (s) applied to our query time that minimises the RMS over the overlapping rows."""
    best = None
    for sh in np.arange(lo, hi + 1e-9, step):
        q = t_exp + sh
        inside = (q >= t[0] - 1e-9) & (q <= t[-1] + 1e-9)
        if int(inside.sum()) < MIN_ROWS:
            continue
        r = np.interp(q[inside], t, v) - exp_v[inside]
        rms = float(np.sqrt((r ** 2).mean()))
        if best is None or rms < best[1]:
            best = (float(sh), rms)
    if best is None:
        no_teeth("no shift keeps >= %d overlapping rows" % MIN_ROWS)
    return best


def fmt(row):
    if row is None:
        return "(shift overruns the leg)"
    return " ".join("%+6.1f" % x for x in row)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--exp", default=EXP_DEFAULT)
    ap.add_argument("--leg", action="append", required=True, help="LABEL=DIR")
    ap.add_argument("--band", type=float, default=BAND)
    ap.add_argument("--t-max", type=float, default=150.0)
    args = ap.parse_args(argv)

    t_exp_all, exp_s_all, exp_c_all = read_exp(args.exp)
    keep = t_exp_all <= args.t_max
    if keep.sum() < MIN_ROWS:
        no_teeth("only %d measured row(s) inside 0..%g s" % (int(keep.sum()), args.t_max))
    t_exp, exp_s, exp_c = t_exp_all[keep], exp_s_all[keep], exp_c_all[keep]
    print("measured %s: %d rows inside %.0f..%.0f s (t_max %g); window band %.1f K"
          % (args.exp, t_exp.size, t_exp[0], t_exp[-1], args.t_max, args.band))
    print("SIGN: d = ours - measured at measured times; shift > 0 means our curve is advanced")
    print()
    print("%-14s %-4s %8s %8s   %s" % ("leg", "side", "shift", "rms", " ".join("%g-%g" % w for w in WINDOWS)))

    for item in args.leg:
        if "=" not in item:
            no_teeth("--leg wants LABEL=DIR, got %r" % item)
        label, leg = item.split("=", 1)
        ts, vs = read_series(leg + "/TS_surface_point.csv")
        tc, vc = read_series(leg + "/TS_center_point.csv")
        LEG_MAX[0] = float(min(ts[-1], tc[-1]))
        out_of_band = []
        for side, t, v, exp_v in (("surf", ts, vs, exp_s), ("cent", tc, vc, exp_c)):
            sh, rms = best_shift(t, v, t_exp, exp_v)
            row = shifted_windows(t, v, t_exp, exp_v, sh)
            print("%-14s %-4s %+8.1f %8.2f   %s" % (label, side, sh, rms, fmt(row)))
            if row is not None:
                n_bad = sum(1 for x in row if abs(x) > args.band)
                out_of_band.append("%s %d/%d" % (side, n_bad, len(row)))
        print("%-14s %-4s %-8s %8s   out of band: %s" % ("", "", "", "", "; ".join(out_of_band)))


if __name__ == "__main__":
    sys.exit(main())