"""ax688_ts_vs_exp.py - score LBM_ax 688 K macro-TGA legs against Park's
measured centre / surface temperature curves.

Reference
---------
data/reference/park_macro_tga/688K/experiment/temperature_park.csv
    # time_s, T_surface_K, T_center_K   (source 688K_temperature_park.dat)
    furnace set-point 683 K, simulation wall 688 K (see the folder README).

Why these particular metrics
----------------------------
Park 2010 (Combustion and Flame 157:481-494) names five *qualitative* features
of the measured curves; a leg is only "reproducing the experiment" if it gets
the sign and rough size of each of them right, so the score below is built from
exactly those five and from nothing else.  No tuning constant enters any of
them.

  F1 surface equilibrates near the furnace temperature
  F2 centre dwell (plateau) at 610-640 K - endothermic cellulose decomposition
  F3 centre OVERSHOOTS the surface by 10-70 K after the plateau (exotherm)
  F4 at 879 K the endo/exo peaks overlap; at 688 K F3 is clearest
  F5 the plateau coincides with the late part of the mass loss

F1/F3 are pure temperature-curve readings and are scored here.  F2 is scored as
a dwell time.  F5 needs the mass-loss curve and is deliberately left out (the
yields are a separate benchmark with its own anchors).

Usage
-----
    python scripts/experiments/ax688_ts_vs_exp.py \
        --exp data/reference/park_macro_tga/688K/experiment/temperature_park.csv \
        --run proposed=output_ax688_ts/proposed/ax_timeseries.csv \
        --run model3=output_ax688_ts/model3/ax_timeseries.csv \
        --out output_ax688_ts/score.json

Console output is intentionally ASCII-only: the Windows native console is GBK
and non-ASCII literals raise UnicodeEncodeError *after* the whole run has
finished (see CONTRIBUTING.md, "GBK print discipline").
"""
import argparse
import csv
import json
import os

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Furnace wall used by the simulation legs (K).  Park's own set-point for this
# level is 683 K; the OF/LBM convention for the 688 K level is 688 K.
T_WALL = 688.0


def load_exp(path):
    t, s, c = [], [], []
    with open(path, newline="", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            a, b, d = line.split(",")
            t.append(float(a))
            s.append(float(b))
            c.append(float(d))
    return t, s, c


def load_run(path):
    """LBM driver CSV: t,wood,intermediate,char,tar,syngas,TS_center,TS_surface,conversion,char_mf"""
    t, tc, ts, conv = [], [], [], []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            t.append(float(row["t"]))
            tc.append(float(row["TS_center"]))
            ts.append(float(row["TS_surface"]))
            conv.append(float(row["conversion"]))
    return t, tc, ts, conv


def interp(xs, ys, xq):
    """Linear interpolation; None outside the range (never extrapolate)."""
    if not xs:
        return None
    if xq <= xs[0]:
        return ys[0]
    if xq >= xs[-1]:
        return None
    lo, hi = 0, len(xs) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if xs[mid] <= xq:
            lo = mid
        else:
            hi = mid
    x0, x1 = xs[lo], xs[hi]
    y0, y1 = ys[lo], ys[hi]
    if x1 == x0:
        return y0
    return y0 + (y1 - y0) * (xq - x0) / (x1 - x0)


def rmse(pairs):
    """pairs: list of (model, experiment).  None entries are skipped."""
    v = [(a - b) ** 2 for a, b in pairs if a is not None]
    if not v:
        return None
    return (sum(v) / len(v)) ** 0.5


def bias(pairs):
    v = [a - b for a, b in pairs if a is not None]
    if not v:
        return None
    return sum(v) / len(v)


def dwell(t, y, lo, hi):
    """Total time (s) the curve spends inside [lo, hi]."""
    out = 0.0
    for i in range(1, len(t)):
        ym = 0.5 * (y[i] + y[i - 1])
        if lo <= ym <= hi:
            out += t[i] - t[i - 1]
    return out


def first_cross(t, y, level):
    for i in range(1, len(t)):
        if (y[i - 1] < level <= y[i]) or (y[i - 1] > level >= y[i]):
            if y[i] != y[i - 1]:
                return t[i - 1] + (level - y[i - 1]) * (t[i] - t[i - 1]) / (y[i] - y[i - 1])
    return None


def score(name, run_path, exp_t, exp_s, exp_c):
    t, tc, ts, conv = load_run(run_path)
    pc = [(interp(t, tc, x), e) for x, e in zip(exp_t, exp_c)]
    ps = [(interp(t, ts, x), e) for x, e in zip(exp_t, exp_s)]
    d = ts[-1] - tc[-1] if ts and tc else None

    # F3: signed gap surface-minus-centre; experiment wants it to go NEGATIVE.
    gap = [(a - b) for a, b in zip(ts, tc)] if ts else []
    gmin = min(gap) if gap else None
    gmin_t = t[gap.index(gmin)] if gap else None

    # F2: centre dwell in the 610-640 K band, and where the centre crosses 640 K.
    dwell_610_640 = dwell(t, tc, 610.0, 640.0)
    t_c_640 = first_cross(t, tc, 640.0)

    res = {
        "leg": name,
        "t_end_s": t[-1] if t else None,
        "rmse_center_K": rmse(pc),
        "bias_center_K": bias(pc),
        "rmse_surface_K": rmse(ps),
        "bias_surface_K": bias(ps),
        "TS_center_end_K": tc[-1] if tc else None,
        "TS_surface_end_K": ts[-1] if ts else None,
        "TS_center_max_K": max(tc) if tc else None,
        "TS_surface_max_K": max(ts) if ts else None,
        "end_gap_s_minus_c_K": d,
        "min_gap_s_minus_c_K": gmin,
        "min_gap_time_s": gmin_t,
        "center_dwell_610_640_s": dwell_610_640,
        "center_reaches_640K_s": t_c_640,
        "conversion_end": conv[-1] if conv else None,
    }
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default=os.path.join(
        REPO, "data", "reference", "park_macro_tga", "688K", "experiment", "temperature_park.csv"))
    ap.add_argument("--run", action="append", default=[],
                    help="NAME=PATH, repeatable")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    exp_t, exp_s, exp_c = load_exp(args.exp)
    print("experiment: %d points, t=%.0f..%.0f s" % (len(exp_t), exp_t[0], exp_t[-1]))
    print("  exp surface: start %.0f K, max %.0f K, end %.0f K" % (exp_s[0], max(exp_s), exp_s[-1]))
    print("  exp centre : start %.0f K, max %.0f K, end %.0f K" % (exp_c[0], max(exp_c), exp_c[-1]))
    g = [a - b for a, b in zip(exp_s, exp_c)]
    print("  exp min(surface-centre) = %.1f K at t=%.0f s   <- F3 target: NEGATIVE"
          % (min(g), exp_t[g.index(min(g))]))
    print()

    rows = []
    for spec in args.run:
        name, path = spec.split("=", 1)
        if not os.path.exists(path):
            print("  [skip] %s: %s not found" % (name, path))
            continue
        rows.append(score(name, path, exp_t, exp_s, exp_c))

    hdr = ("leg", "rmseC", "biasC", "rmseS", "biasS", "Tc_end", "Ts_end",
           "Tc_max", "minGap", "t_minGap", "dwell610_640", "conv")
    print("%-10s %7s %7s %7s %7s %7s %7s %7s %8s %8s %11s %6s" % hdr)
    for r in rows:
        def f(v, w=7, p=1):
            return ("%*.*f" % (w, p, v)) if isinstance(v, (int, float)) else (" " * (w - 3) + "n/a")
        print("%-10s %7s %7s %7s %7s %7s %7s %7s %8s %8s %11s %6s" % (
            r["leg"][:10], f(r["rmse_center_K"]), f(r["bias_center_K"]),
            f(r["rmse_surface_K"]), f(r["bias_surface_K"]),
            f(r["TS_center_end_K"]), f(r["TS_surface_end_K"]),
            f(r["TS_center_max_K"]), f(r["min_gap_s_minus_c_K"]),
            f(r["min_gap_time_s"]), f(r["center_dwell_610_640_s"]),
            f(r["conversion_end"], 6, 3)))

    print()
    print("F1 surface -> furnace (%.0f K): |Ts_end - %.0f| should be small" % (T_WALL, T_WALL))
    print("F3 centre overtakes surface: min(surface-centre) should be NEGATIVE (-10..-70 K)")
    print("F2 centre plateau 610-640 K: dwell should be tens of seconds, not ~0")

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump({"experiment": {"t": exp_t, "T_surface": exp_s, "T_center": exp_c},
                       "legs": rows}, fh, indent=2)
        print("\nwrote %s" % args.out)


if __name__ == "__main__":
    main()
