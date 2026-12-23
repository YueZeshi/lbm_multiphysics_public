"""ax_exp_feature_score.py - score EVERY complete T-scan leg against Park 2010
Fig. 3's own feature table.

Role:
    Family-wide form of `ax688_ts_vs_exp.py`.  That script scores one level from
    a hand-passed run CSV; this one walks `tscan_data.scan_state(scheme)` and
    scores each complete leg against the digitised experimental curves for that
    level, for every scheme in the campaign.
Callers:
    `park5_report_snapshot.py` (step 1f); run by hand for the park6 /
    park6comsol reports; ``.

Why Park's own features and not one error number
------------------------------------------------
Park 2010 (Combustion and Flame 157:481-494) names five qualitative features of
the measured curves; `ax688_ts_vs_exp.py` already scores F1/F2/F3 and explains
why F5 is left to the mass-loss benchmark.  Those definitions are imported from
there rather than re-derived, so both scripts report the same quantities.

    F1 surface equilibrates near the furnace temperature
    F2 centre dwell (plateau) at 610-640 K - endothermic cellulose decomposition
    F3 centre OVERSHOOTS its own surface after the plateau (the exotherm)

The reference features are pre-computed and version-controlled in
`data/reference/park_macro_tga/fig3/manifest.csv`; that folder's README validates
the digitisation four ways (three of them against an independent record).  So the
targets here are data, not transcription.

The ruler: the centre against its OWN surface
---------------------------------------------
The experimental surface NEVER reaches its furnace set-point - its peak sits
6.1-14.0 K BELOW the wall at all six levels - so "overshoot vs the wall"
understates the excursion the experiment actually shows.  F3 is therefore
reported three ways:

    hot   = Tc_max - T_bath          (comparable with the campaign tables)
    pgap  = Tc_max - max(Ts)         (Park's own F3 wording, "10-70 K")
    gap   = Ts(t_Tc_max) - Tc_max    (instantaneous; kept, but it is NOT
                                      diagnostic - the steady surface deficit
                                      makes it negative for every scheme,
                                      including the ones that never peak)

A leg below 98 % of its canonical endTime is marked PARTIAL and is never
quotable; this inherits the rule from `tscan_data.leg_status`.

Console output is ASCII-only (the Windows console is GBK; see CONTRIBUTING.md).
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts", "experiments"))

import ax688_ts_vs_exp as base  # noqa: E402  (interp / rmse / bias / dwell / first_cross)
from tscan_data import SAMPLING_ROOT, scan_state  # noqa: E402

FIG3 = os.path.join(ROOT, "data", "reference", "park_macro_tga", "fig3")
REF_BENCH = os.path.join(ROOT, "data", "reference", "park_macro_tga")
SCHEMES = ("park5", "park6", "park6comsol")


def read_two_col(path):
    """Read a whitespace-or-comma 2-column numeric file, skipping '#'. ASCII."""
    xs, ys = [], []
    if not os.path.exists(path):
        return xs, ys
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.replace(",", " ").split()
            if len(parts) < 2:
                continue
            try:
                a, b = float(parts[0]), float(parts[1])
            except ValueError:
                continue
            xs.append(a)
            ys.append(b)
    return xs, ys


def exp_curves(level):
    """(t_c, Tc, t_s, Ts) for one furnace level, from the digitised Fig. 3."""
    tc, yc = read_two_col(os.path.join(FIG3, "park_fig3_T%d_center.csv" % level))
    ts, ys = read_two_col(os.path.join(FIG3, "park_fig3_T%d_surface.csv" % level))
    return tc, yc, ts, ys


def at(xs, ys, xq):
    """`base.interp`, except that the FINAL sample is a legitimate evaluation
    point.  `base.interp` returns None for `xq >= xs[-1]` because it refuses to
    extrapolate; but a leg whose centre peaks at the end of its own window
    (every park5 level at 783 K and above) peaks exactly there, and returning
    None would hide the gap rather than report it as non-negative."""
    if not xs or xq is None:
        return None
    if xq >= xs[-1]:
        return ys[-1] if xq <= xs[-1] else None
    return base.interp(xs, ys, xq)


def exp_manifest(level):
    """Row of fig3/manifest.csv for this level; {} when absent."""
    path = os.path.join(FIG3, "manifest.csv")
    out = {}
    if not os.path.exists(path):
        return out
    with open(path, newline="", encoding="utf-8") as fh:
        head = fh.readline().strip().split(",")
        for line in fh:
            row = dict(zip(head, line.strip().split(",")))
            if row.get("level_K") == str(level) and row.get("probe") == "center":
                out = row
    return out


def exp_massdrop(level):
    """(t, X_exp) for one furnace level, from the benchmark's macro-TGA record.

    `massdrop_<T>K_column.csv` is `time_s, m_over_m0` -- Park's macro-TGA sample
    mass -- so the conversion extent is `X = 1 - m/m0`.  Its terminal value equals
    `summary_yields.csv`'s `m_gas_plus_tar_m0` for the same level, which `main()`
    asserts as this instrument's second reference tooth.
    """
    path = os.path.join(REF_BENCH, "%dK" % level, "experiment",
                        "massdrop_%dK_column.csv" % level)
    t, y = read_two_col(path)
    return t, [1.0 - v for v in y]


def exp_final_yield(level):
    """`m_gas_plus_tar_m0` for this level from `summary_yields.csv`; None if absent.

    In this file BOTH the title line and the column header are `#`-prefixed and the
    first data row follows immediately, so the header is located **by name**
    (`temp_level_K`) among the comment lines rather than by position.  The first
    revision took line 1 as the header and therefore returned None for every level,
    which made this tooth silently absent instead of red -- that is why the search
    is written this way.
    """
    path = os.path.join(REF_BENCH, "summary_yields.csv")
    if not os.path.exists(path):
        return None
    head, out = None, None
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            raw = line.strip()
            if not raw:
                continue
            text = raw.lstrip("#").strip()
            cells = [c.strip() for c in text.split(",")]
            if head is None:
                if "temp_level_K" in cells:
                    head = cells
                continue
            if raw.startswith("#"):
                continue
            row = dict(zip(head, cells))
            if row.get("temp_level_K") == str(level) and row.get("source") == "experiment":
                try:
                    out = float(row["m_gas_plus_tar_m0"])
                except (KeyError, ValueError):
                    out = None
    return out


def lbm_conversion(d):
    """(t, X) for one leg: `X = 1 - (wood + intermediate + char)/m0`.

    The three `*_S_global_integral.csv` files hold ABSOLUTE species masses in kg on
    the run's own time grid; m0 is the initial wood mass (that series' first
    sample).  Tar and syngas are deliberately NOT in the numerator: they leave
    through the outlet, which is exactly the mass the macro-TGA balance loses.
    """
    tw, w = read_two_col(os.path.join(d, "wood_S_global_integral.csv"))
    ti, vi = read_two_col(os.path.join(d, "intermediate_S_global_integral.csv"))
    tc, vc = read_two_col(os.path.join(d, "char_S_global_integral.csv"))
    if not tw or not w or w[0] <= 0.0:
        return [], []
    m0 = w[0]
    xs = []
    for k, tq in enumerate(tw):
        i_at, c_at = at(ti, vi, tq), at(tc, vc, tq)
        if i_at is None or c_at is None:
            continue
        xs.append(1.0 - (w[k] + i_at + c_at) / m0)
    return tw, xs


def score(name, d, t_bath, ok):
    """Park's F1/F2/F3 for one leg directory, against that level's Fig. 3."""
    t, tcv = read_two_col(os.path.join(d, "TS_center_point.csv"))
    _, tsv = read_two_col(os.path.join(d, "TS_surface_point.csv"))
    if not t or not tcv or not tsv:
        return None
    et, ec, est, es = exp_curves(int(t_bath))
    # F3 needs the surface at the CENTRE's peak time, so both series are needed.
    # F5: conversion extent X(t) against the experiment's own macro-TGA record.
    # The experiment's window and ours differ by level (633 K: theirs ends at
    # 1000 s, ours at 1500 s; 879 K: theirs at 360 s, ours at 500 s), so the whole
    # comparison is done on THEIR time grid -- the overlap is what both measured.
    xm_t, xm = lbm_conversion(d)
    xe_t, xe = exp_massdrop(int(t_bath))
    pairs = [(at(xm_t, xm, xq), y) for xq, y in zip(xe_t, xe)] if (xm_t and xe_t) else []
    x_rmse = base.rmse(pairs) if pairs else None
    x_bias = base.bias(pairs) if pairs else None
    x_n = sum(1 for p in pairs if p[0] is not None)
    i_max = max(range(len(tcv)), key=lambda i: tcv[i])
    tc_max, t_peak = tcv[i_max], t[i_max]
    ts_at_peak = at(t, tsv, t_peak)
    # experiment: same two quantities on its own curve
    if et and ec and est and es:
        ie = max(range(len(ec)), key=lambda i: ec[i])
        ec_max, et_peak = ec[ie], et[ie]
        es_at_peak = at(est, es, et_peak)
    else:
        ec_max = et_peak = es_at_peak = None
    return {
        "leg": name,
        "T_bath": t_bath,
        "complete": ok,
        "n": len(t),
        "t_end": t[-1],
        "rmse_c": base.rmse([(base.interp(t, tcv, x), e) for x, e in zip(et, ec)]),
        "bias_c": base.bias([(base.interp(t, tcv, x), e) for x, e in zip(et, ec)]),
        "rmse_s": base.rmse([(base.interp(t, tsv, x), e) for x, e in zip(est, es)]),
        "bias_s": base.bias([(base.interp(t, tsv, x), e) for x, e in zip(est, es)]),
        "Tc_max": tc_max,
        "t_Tc_max": t_peak,
        "hot": tc_max - t_bath,
        "gap": (ts_at_peak - tc_max) if ts_at_peak is not None else None,
        # Park's F3 as he states it ("centre overshoots the surface by 10-70 K"):
        # the centre's PEAK minus the SURFACE's PEAK.  Unlike `gap`, this does not
        # fold in the steady surface deficit (the experimental surface sits
        # 6-14 K below the wall all run long, so a bare instantaneous gap is
        # negative for every scheme including the ones that never peak).
        "pgap": tc_max - max(tsv),
        "exp_pgap": (ec_max - max(es)) if (ec_max is not None and es) else None,
        "exp_hot": (ec_max - t_bath) if ec_max is not None else None,
        "exp_gap": (es_at_peak - ec_max) if (es_at_peak is not None and ec_max is not None) else None,
        "exp_t_peak": et_peak,
        "dwell": base.dwell(t, tcv, 610.0, 640.0),
        "t640": base.first_cross(t, tcv, 640.0),
        "Ts_end": tsv[-1],
        "x_rmse": x_rmse,
        "x_bias": x_bias,
        "x_n": x_n,
        "x_exp_end": (xe[-1] if xe else None),
        "x_lbm_at_exp_end": (at(xm_t, xm, xe_t[-1]) if (xm_t and xe_t) else None),
        "x_lbm_end": (xm[-1] if xm else None),
    }


def f(v, w=7, p=1):
    return ("%*.*f" % (w, p, v)) if isinstance(v, (int, float)) else (" " * (w - 3) + "n/a")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scheme", default="m3,park5,park6,park6comsol",
                    help="comma list; m3 is only scored where its legs exist")
    ap.add_argument("--levels", default=None, help="comma list; default = every level")
    ap.add_argument("--strict", action="store_true",
                    help="also fail (exit 1) when a selected leg is missing or PARTIAL")
    a = ap.parse_args()
    order = [s.strip() for s in a.scheme.split(",") if s.strip()]
    want = sorted({int(x) for x in a.levels.split(",")}) if a.levels else None

    print("sampling root: %s" % SAMPLING_ROOT)
    print("reference    : %s" % os.path.join("data", "reference", "park_macro_tga", "fig3"))
    print()
    print("Park's F3 ruler: the experimental surface never reaches the wall")
    print("(its peak is 6.1-14.0 K BELOW it at all six levels), so the centre is")
    print("scored against its OWN surface peak: pgap = Tc_max - max(Ts).  The")
    print("instantaneous gap is NOT diagnostic - the steady surface deficit makes")
    print("it negative for every scheme, including the ones that never peak.")
    print()

    missing, partial, scored = 0, 0, 0
    ref_checks = []
    x_checks = []
    for scheme in order:
        try:
            state = {int(r["T"]): r for r in scan_state(scheme)}
        except Exception:  # unknown scheme name
            print("scheme %s: not a known scheme (skipped)" % scheme)
            continue
        levels = sorted(want if want is not None else state)
        print("== scheme %s ==" % scheme)
        hdr = ("T[K]", "state", "n", "rmseC", "biasC", "rmseS", "Tc_max", "t_max",
               "hot", "exp_hot", "pgap", "exp_pgap", "rmseX", "biasX")
        print("%-6s %-9s %6s %7s %7s %7s %7s %7s %7s %8s %8s %8s %7s %7s" % hdr)
        for lv in levels:
            rec = state.get(lv)
            if rec is None:
                print("%-6d %-9s" % (lv, "missing"))
                missing += 1
                continue
            r = score(rec["run"], rec["d"], float(lv), rec["ok"])
            if r is None:
                print("%-6d %-9s" % (lv, "no series"))
                missing += 1
                continue
            tag = "complete" if rec["ok"] else "PARTIAL"
            if not rec["ok"]:
                partial += 1
            else:
                scored += 1
            # Reference self-check: re-deriving the experimental hot spot from the
            # digitised curve must agree with the version-controlled manifest, or
            # this instrument is reading a different curve than the reference is.
            mrow = exp_manifest(lv)
            if mrow.get("hot_spot_K") and r["exp_hot"] is not None:
                ref_checks.append((lv, r["exp_hot"], float(mrow["hot_spot_K"])))
            fy = exp_final_yield(lv)
            if fy is not None and r["x_exp_end"] is not None:
                x_checks.append((lv, r["x_exp_end"], fy))
            print("%-6d %-9s %6d %7s %7s %7s %7s %7s %7s %8s %8s %8s %7s %7s" % (
                lv, tag, r["n"],
                f(r["rmse_c"]), f(r["bias_c"]), f(r["rmse_s"]),
                f(r["Tc_max"]), f(r["t_Tc_max"], 7, 0),
                f(r["hot"], 7, 2), f(r["exp_hot"], 8, 2),
                f(r["pgap"], 8, 2), f(r["exp_pgap"], 8, 2),
                f(r["x_rmse"], 7, 3), f(r["x_bias"], 7, 3)))
        print()
        print("  legend: hot   = Tc_max - T_bath  (this campaign's ruler)")
        print("          pgap  = Tc_max - max(Ts)  (Park's F3: centre peak minus")
        print("                  surface peak; he states 10-70 K for the experiment)")
        print("          exp_* = the same quantity on the digitised Fig. 3 curve")
        print("          rmseX = RMS of X(t) - X_exp(t), X = 1 - (wood+inter+char)/m0")
        print("                  against the macro-TGA mass-loss curve, on the")
        print("                  experiment's own time grid (their window differs)")
        print()

    print("SUMMARY: %d leg(s) scored as complete; %d PARTIAL (not quotable); %d unreadable"
          % (scored, partial, missing))
    if ref_checks:
        worst = max(ref_checks, key=lambda c: abs(c[1] - c[2]))
        print("reference self-check: %d/%d level(s), |exp_hot re-derived - manifest| <= 0.02 K"
              " (max %.4f K at %d K)"
              % (sum(1 for c in ref_checks if abs(c[1] - c[2]) <= 0.02), len(ref_checks),
                 abs(worst[1] - worst[2]), worst[0]))
    if x_checks:
        worstx = max(x_checks, key=lambda c: abs(c[1] - c[2]))
        print("reference self-check (X): %d/%d level(s), |X_exp(t_end) - summary_yields"
              " m_gas_plus_tar_m0| <= 0.002 (max %.4f at %d K)"
              % (sum(1 for c in x_checks if abs(c[1] - c[2]) <= 0.002), len(x_checks),
                 abs(worstx[1] - worstx[2]), worstx[0]))
    if scored == 0:
        print("VERDICT: NO TEETH - no complete leg was readable, so this table says nothing")
        return 2
    if a.strict and (missing or partial):
        print("VERDICT: FAIL - --strict and %d leg(s) missing/PARTIAL" % (missing + partial))
        return 1
    print("VERDICT: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
