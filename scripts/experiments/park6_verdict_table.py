"""Role: one table for the park6 / park6comsol verdict -- every scheme against every
furnace level, one row each, carrying exactly the quantities the verdict is decided
on.  Each column is taken from the instrument that OWNS it, never re-derived here,
so there is one definition per quantity in the repository:

  * `X_end` (ours) and `exp_X` (the experiment's terminal conversion), plus the
    conversion-curve `rmseX` / `biasX`
        -> `ax_exp_feature_score.score()` (F5)
  * `pgap` = centre peak minus the surface peak (Park's own F3 wording) and its
    experimental counterpart `exp_pgap`
        -> `ax_exp_feature_score.score()` (F3)
  * the excursion shape `RISES, PEAKS, DECAYS` vs `monotone` / `never above bath`,
    with `dt_max` and `fallback = dt_max - dt(end)`
        -> `park5_overheat_shape.classify()` and that module's own `FLAT` threshold

Why this exists: the campaign's verdict quantity is spread across four instruments,
and a hand-assembled summary table is one transcription slip away from being wrong
in the one place a reader trusts.  The `--levels` / `--scheme` selection and the
`NO TEETH` exit code follow the other campaign instruments.

Callers: `park5_report_snapshot.py` (step 1g);
`` section 7.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

import ax_exp_feature_score as fx  # noqa: E402
import park5_overheat_shape as ph  # noqa: E402
from tscan_data import SAMPLING_ROOT, scan_state  # noqa: E402

ALL_SCHEMES = ("park6", "park6comsol", "park5", "m3")


def f(v, w=8, p=2):
    """Fixed-width float, or n/a.  ASCII only: the Windows console is GBK."""
    return ("%*.*f" % (w, p, v)) if isinstance(v, (int, float)) else (" " * (w - 3) + "n/a")


def shape_of(level, scheme, t_bath):
    """(state, dt_max, fallback, shape) for one leg, by the shape instrument's rules."""
    stem = ph.STEMS.get(scheme)
    if stem is None:
        return "no stem", None, None, "n/a"
    d = ph.leg_dir(level, stem)
    if d is None:
        return "missing", None, None, "n/a"
    try:
        t, temp = ph.series(d / "TS_center_point.csv")
    except Exception:  # unreadable leg: report it, do not invent a verdict
        return "unreadable", None, None, "n/a"
    if not t:
        return "unreadable", None, None, "n/a"
    t_end = ph.ENDF[level]
    if t[-1] < 0.98 * t_end:
        return "PARTIAL t=%.0f/%.0f" % (t[-1], t_end), None, None, "not quotable"
    dt_max = max(temp) - t_bath
    fallback = dt_max - (temp[-1] - t_bath)
    return "complete", dt_max, fallback, ph.classify(dt_max, fallback)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scheme", default=",".join(ALL_SCHEMES),
                    help="comma list (default: %s)" % ",".join(ALL_SCHEMES))
    ap.add_argument("--levels", default=None, help="comma list; default = every level")
    ap.add_argument("--strict", action="store_true",
                    help="also fail (exit 1) when a selected leg is missing or PARTIAL")
    a = ap.parse_args()
    order = [s.strip() for s in a.scheme.split(",") if s.strip()]
    want = sorted({int(x) for x in a.levels.split(",")}) if a.levels else None

    print("sampling root: %s" % SAMPLING_ROOT)
    print()
    print("Verdict table: does any scheme reproduce the experimental exothermic peak,")
    print("and at what cost to the mass balance?  exp_X / exp_pgap are the reference's")
    print("own numbers (both self-check teeth fire at 0.0000).")
    print()
    hdr = ("scheme", "T[K]", "state", "X_end", "X@exp", "exp_X", "dX_run", "dX_same",
           "shape", "dt_max", "fallback", "pgap", "exp_pgap", "rmseX", "biasX", "rmseC")
    print("%-11s %5s %-15s %8s %8s %8s %8s %8s %-22s %8s %8s %8s %8s %8s %8s %8s" % hdr)

    missing, partial, complete = 0, 0, 0
    for scheme in order:
        try:
            state = {int(r["T"]): r for r in scan_state(scheme)}
        except Exception:  # unknown scheme name
            print("%-11s (not a known scheme -- skipped)" % scheme)
            continue
        levels = sorted(want if want is not None else state)
        for lv in levels:
            rec = state.get(lv)
            if rec is None:
                print("%-11s %5d %-15s" % (scheme, lv, "missing"))
                missing += 1
                continue
            st, dt_max, fallback, shape = shape_of(lv, scheme, float(lv))
            r = fx.score(rec["run"], rec["d"], float(lv), rec["ok"])
            if r is None:
                print("%-11s %5d %-15s" % (scheme, lv, "no series"))
                missing += 1
                continue
            if st == "complete":
                complete += 1
            else:
                partial += 1
            # TWO conventions, both printed, because the repository already contains
            # a published table under one of them.  The archived park5 report's
            # `X(park5) - X(exp)` column is dX_run: our terminal value at the end of
            # OUR window minus the experiment's terminal value at the end of THEIRS
            # (it reproduces that document's +0.034/+0.020/+0.046/+0.020/+0.010 at
            # 688..879 K and +0.074 at 633 K).  dX_same instead evaluates both sides
            # at the experiment's end, which is the only window both measured.  Do
            # not quote one while calling it the other.
            dx_run = (r["x_lbm_end"] - r["x_exp_end"]) if (
                r["x_lbm_end"] is not None and r["x_exp_end"] is not None) else None
            dx_same = (r["x_lbm_at_exp_end"] - r["x_exp_end"]) if (
                r["x_lbm_at_exp_end"] is not None and r["x_exp_end"] is not None) else None
            print("%-11s %5d %-15s %8s %8s %8s %8s %8s %-22s %8s %8s %8s %8s %8s %8s %8s" % (
                scheme, lv, ("complete" if st == "complete" else st),
                f(r["x_lbm_end"], 8, 4), f(r["x_lbm_at_exp_end"], 8, 4),
                f(r["x_exp_end"], 8, 4), f(dx_run, 8, 4), f(dx_same, 8, 4), shape,
                f(dt_max, 8, 2), f(fallback, 8, 2),
                f(r["pgap"], 8, 2), f(r["exp_pgap"], 8, 2),
                f(r["x_rmse"], 8, 3), f(r["x_bias"], 8, 3), f(r["rmse_c"], 8, 1)))
        print()

    print("  legend: X_end   = 1 - (wood+intermediate+char)/m0 at the end of OUR window")
    print("          X@exp   = ours at the end of the EXPERIMENT's window, and exp_X")
    print("                    theirs there.  The windows differ by level (633 K ends at")
    print("                    1000 s theirs / 1500 s ours; 879 K at 360 / 500).")
    print("          dX_run  = X_end - exp_X: the convention of the archived park5 report")
    print("          dX_same = X@exp - exp_X: both sides at the experiment's end")
    print("          shape   = 'RISES, PEAKS, DECAYS' iff dt_max > 0 and fallback >= 0.05 K")
    print("          dt_max  = Tc_max - T_bath (this campaign's ruler)")
    print("          pgap    = Tc_max - max(Ts) (Park's F3: centre peak minus surface peak)")
    print("          rmseX   = RMS of X(t) - X_exp(t), on the experiment's own time grid")
    print()
    print("SUMMARY: %d complete row(s); %d missing or PARTIAL; %d scheme(s) requested"
          % (complete, missing + partial, len(order)))
    if complete == 0:
        print("VERDICT: NO TEETH - no complete leg was readable, so this table says nothing")
        return 2
    if a.strict and (missing or partial):
        print("VERDICT: FAIL - --strict and %d leg(s) missing/PARTIAL" % (missing + partial))
        return 1
    print("VERDICT: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
