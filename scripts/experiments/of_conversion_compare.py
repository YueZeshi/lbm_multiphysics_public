"""Role: Compare the OpenFOAM reference's conversion history with our own, level by
       level -- i.e. ask whether two implementations of the SAME kinetics table
       convert the wood at the same rate and to the same extent.
Callers: written for  section 7.3
         (the amplitude gap may not be a kinetics gap).  Together with
         scripts/experiments/of_reference_f3.py (the reference side of the centre
         peak) and section 5.3 (our side), it shows the amplitude disagreement is
         not attributable to reaction extent or rate.

Why this exists: section 7.3 measures that at 736 K the experimental and OpenFOAM
surface peaks agree to 8.9 K while their centre peaks differ by 222.6 K, and that the
terminal conversions agree to 0.4 points.  That still leaves the obvious escape:
"maybe they convert at a different RATE, so the heat arrives at a different time."
This instrument closes it.  At 736 K the two model-3 implementations reach X = 0.5
within 0.4 s of each other and their X(t) curves agree to ~0.01 for the whole run --
so the entire 222 K centre-temperature disagreement sits downstream of the reaction
extent.

Our side is IMPORTED, not re-derived: `ax_exp_feature_score.lbm_conversion` owns the
definition `X = 1 - (wood + intermediate + char)/m0` (tar and syngas leave through the
outlet and are deliberately excluded), and `ax_exp_feature_score.at` does the
interpolation.  The OpenFOAM side is `X = 1 - m_total_m0` from that package's own
`mass_yields.csv`.

Reads every leg through `tscan_data.scan_state`, so the 98 %-of-endTime rule applies
and a short leg is tagged PARTIAL (never quotable).  ASCII output only (GBK console).
Exit codes: 0 = table printed, 2 = NO TEETH (nothing readable).
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import ax_exp_feature_score as fx  # noqa: E402  (owns our X(t) definition)
import tscan_data as td  # noqa: E402  (owns leg paths and the completeness rule)

SRC = ("of3d", "ofax")
DEFAULT_TIMES = (100, 200, 300, 400, 500, 600, 700, 800)


def rmse_bias_vs_exp(exp_t, exp_x, ts, xs):
    """`(rmse, bias, n)` of one curve against the experiment, on the EXPERIMENT's grid.

    Built the same way `ax_exp_feature_score.score()` builds the campaign's `rmseX`
    (compare only where the experiment has a sample, interpolating with `fx.at`), so
    the `ours` entry printed per level is a cross-check on §5.4's published numbers
    rather than a second definition of the same quantity.
    """
    n, se, sb = 0, 0.0, 0.0
    for tq, xq in zip(exp_t, exp_x):
        v = fx.at(ts, xs, tq)
        if v is None:
            continue
        d = v - xq
        se += d * d
        sb += d
        n += 1
    if n == 0:
        return None, None, 0
    return (se / n) ** 0.5, sb / n, n


def of_conversion(level, src):
    """(t, X) for one OpenFOAM source: `X = 1 - m_total_m0` from mass_yields.csv."""
    path = os.path.join(td.ROOT, "data", "reference", "park_macro_tga",
                        "%dK" % level, src, "mass_yields.csv")
    if not os.path.isfile(path):
        return [], []
    ts, xs = [], []
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            p = [c.strip() for c in s.split(",")]
            if not p or p[0] == "time_s" or len(p) < 6:
                continue
            try:
                ts.append(float(p[0]))
                xs.append(1.0 - float(p[5]))
            except ValueError:
                continue
    return ts, xs


def t_at(xs_list, ys_list, xq):
    """First time the series reaches `xq`, linearly interpolated; None if never."""
    for k in range(1, len(ys_list)):
        if ys_list[k] >= xq:
            t0, v0, t1, v1 = xs_list[k - 1], ys_list[k - 1], xs_list[k], ys_list[k]
            if v1 == v0:
                return t1
            return t0 + (t1 - t0) * (xq - v0) / (v1 - v0)
    return None


def fmt(v, width=7, prec=4):
    return "  n/a  " if v is None else ("%*.*f" % (width, prec, v))


def main(argv):
    levels = []
    schemes = ["m3"]
    times = list(DEFAULT_TIMES)
    k = 0
    while k < len(argv):
        a = argv[k]
        if a == "--levels" and k + 1 < len(argv):
            levels = [int(v) for v in argv[k + 1].split(",")]
            k += 2
        elif a == "--scheme" and k + 1 < len(argv):
            schemes = [v.strip() for v in argv[k + 1].split(",") if v.strip()]
            k += 2
        elif a == "--times" and k + 1 < len(argv):
            times = [float(v) for v in argv[k + 1].split(",")]
            k += 2
        else:
            print(__doc__.strip().splitlines()[8])
            return 2
    if not levels:
        # `td.LEVELS` is a list of (T, dir, run, end, hasexp) tuples, not dicts.
        levels = sorted(t[0] for t in td.LEVELS)

    read = 0
    for scheme in schemes:
        state = {int(r["T"]): r for r in td.scan_state(scheme)}
        for lv in levels:
            rec = state.get(lv)
            o3 = of_conversion(lv, "of3d")
            oa = of_conversion(lv, "ofax")
            if not o3[0] and not oa[0]:
                continue
            ref = o3 if o3[0] else oa
            ref_name = "of3d" if o3[0] else "ofax"
            print("=== %d K  %s vs our %s (same kinetics table) ===" % (lv, ref_name, scheme))
            print("    t[s]     %-6s  %-6s  %-6s   d(%s - ours)" % (ref_name, "ofax", "ours", ref_name))
            ours = None
            tag = ""
            if rec is not None:
                if not rec.get("ok", False):
                    tag = "  PARTIAL t=%s/%s -- not quotable" % (rec.get("t_end"), rec.get("end"))
                t_ours, x_ours = fx.lbm_conversion(str(rec["d"]))
                if t_ours and x_ours and rec.get("ok", False):
                    ours = (t_ours, x_ours)
                    read += 1
            for tq in times:
                if tq > ref[0][-1] + 1e-9:
                    break
                a = fx.at(ref[0], ref[1], tq) if ref[0] else None
                b = fx.at(oa[0], oa[1], tq) if oa[0] else None
                c = fx.at(ours[0], ours[1], tq) if ours else None
                d = (a - c) if (a is not None and c is not None) else None
                print("  %6.0f  %s  %s  %s   %s" % (
                    tq, fmt(a), fmt(b), fmt(c),
                    "  n/a  " if d is None else "%+7.4f" % d))
            print("  terminal X : %s  %s  %s%s" % (
                fmt(ref[1][-1] if ref[1] else None, 7, 5),
                fmt(oa[1][-1] if oa[1] else None, 7, 5),
                fmt(ours[1][-1] if ours else None, 7, 5), tag))
            t50_ref = t_at(ref[0], ref[1], 0.5)
            t50_our = t_at(ours[0], ours[1], 0.5) if ours else None
            print("  t at X=0.5 : %s  vs ours %s   (%s)" % (
                fmt(t50_ref, 7, 1), fmt(t50_our, 7, 1),
                "n/a" if (t50_ref is None or t50_our is None) else "%+.1f s" % (t50_our - t50_ref)))
            if ours:
                lo = max(ref[0][0], ours[0][0])
                hi = min(ref[0][-1], ours[0][-1])
                worst = None
                step = (hi - lo) / 200.0 if hi > lo else 0.0
                tq = lo
                while step > 0.0 and tq <= hi:
                    a = fx.at(ref[0], ref[1], tq)
                    c = fx.at(ours[0], ours[1], tq)
                    if a is not None and c is not None:
                        v = abs(a - c)
                        if worst is None or v > worst[0]:
                            worst = (v, tq)
                    tq += step
                if worst:
                    print("  max |dX| over the overlap: %.4f at %.0f s" % worst)
            te, xe = fx.exp_massdrop(lv)
            if te:
                parts = []
                for label, cur in (("of3d", o3), ("ofax", oa), ("ours", ours)):
                    if not cur or not cur[0]:
                        continue
                    r, b, n = rmse_bias_vs_exp(te, xe, cur[0], cur[1])
                    if r is not None:
                        parts.append("%s %.3f (%+.3f) n=%d" % (label, r, b, n))
                if parts:
                    print("  rmseX (biasX) vs experiment: " + " | ".join(parts))
            print()
    if read == 0:
        print("VERDICT: NO TEETH -- no complete leg was readable for %s" % ",".join(schemes))
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
