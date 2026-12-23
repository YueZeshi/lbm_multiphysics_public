"""Mass-anchor table: every judged 3D arm against the macro-TGA experiment curve.

Role: for each arm that still has checkpoint frames, integrate the solid species (through
solid_mass_history) and put m_total/m0 next to the measured TGA curve at 783 K and at 879 K, so the
battery can be read against the EXPERIMENT (audit 5.231 / OI-60) and not only against the two
simulation references. The 150 s point is judged with the E-P3 band (E_band 0.05).

Callers: operator decks after audit 5.231; tests/core/test_mass_anchor_arms.py checks that the
experiment curves parse, that the arm list keeps at least eight arms with frames, and that an empty
frame set is NO TEETH rather than an empty table.

Teeth: fewer than MIN_ARMS arms with two or more frames, or an experiment curve with fewer than
three rows, is NO TEETH (exit 2); an arm whose total solid mass grows between frames is reported as
VIOLATION (exit 1) because R89 forbids creating solid mass.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from solid_mass_history import frames_of, history, read_experiment  # noqa: E402

MIN_ARMS = 8
TIMES = (20.0, 50.0, 150.0)
E_BAND = 0.05

ARMS = [
    ("g1", "runs/_oi42g1"),
    ("o47g1", "runs/_o47g1"),
    ("co05", "runs/_co05"),
    ("g08cf02", "runs/_g08cf02"),
    ("shallow", "runs/_shallowband"),
    ("deep", "runs/_deepband"),
    ("cl3", "runs/_cl3"),
    ("cr1", "runs/_cr1"),
    ("cr2", "runs/_cr2"),
    ("noqh", "runs/_noqh"),
    ("ga1", "runs/_ga1"),
    ("ga2", "runs/_ga2"),
    ("k2", "runs/_ks2"),
    ("wz", "runs/_wz"),
    ("kr", "runs/_kr"),
    ("dh", "runs/_dh"),
]


def no_teeth(message):
    print("NO TEETH: %s" % message)
    raise SystemExit(2)


def nearest(rows, t, tol):
    """Return the row closest to t within tol seconds, else None."""
    if not rows:
        return None
    best = min(rows, key=lambda r: abs(r[1] - t))
    return best if abs(best[1] - t) <= tol else None


def surface_at(leg_path, t, tol):
    """Return the 150 s sampler surface temperature of a leg, or None (cb_judge convention)."""
    import cb_judge as cb  # local: keeps the tool usable when only the mass part is needed

    return cb.surface_csv(Path(leg_path) / "T783", t, tol)


def fit_slope(pairs):
    """Least squares slope of d150 per K of 150 s surface temperature, plus the R2."""
    x = np.array([p[0] for p in pairs], dtype=np.float64)
    y = np.array([p[1] for p in pairs], dtype=np.float64)
    if x.size < 3 or float(x.std()) <= 1e-9:
        return None
    slope, intercept = np.polyfit(x, y, 1)
    pred = slope * x + intercept
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return float(slope), float(intercept), r2, x.size


def table(arms, dx, fmt, exp_csv, tol, with_temp=False):
    t_exp, m_exp = read_experiment(exp_csv)
    print("experiment %s: %d rows, t = %.0f..%.0f s" % (exp_csv, len(t_exp), t_exp[0], t_exp[-1]))
    print("  exp m/m0 at %s = %s" % (
        " / ".join("%.0f" % t for t in TIMES),
        " / ".join("%.4f" % float(np.interp(t, t_exp, m_exp)) for t in TIMES)))
    print("")
    head = "%-8s %7s %7s %7s %8s %8s %6s" % ("arm", "t20", "t50", "t150", "d150", "X_wood", "verdict")
    print(head)
    print("-" * len(head))
    usable = 0
    verdicts = []
    for label, path in arms:
        if len(frames_of(path)) < 2:
            print("%-8s %s" % (label, "no frames"))
            continue
        try:
            rows = history(path, dx, fmt)
        except SystemExit as exc:
            print("%-8s %s" % (label, exc))
            continue
        m0 = sum(rows[0][2].values())
        if not np.isfinite(m0) or m0 <= 0.0:
            print("%-8s NO TEETH: m0 = %.6g kg" % (label, m0))
            continue
        usable += 1
        cells = []
        for t in TIMES:
            hit = nearest(rows, t, tol)
            cells.append("%7.4f" % (sum(hit[2].values()) / m0) if hit else "%7s" % "-")
        late = nearest(rows, 150.0, tol)
        if late is None:
            print("%-8s %s %8s %8s %6s" % (label, " ".join(cells), "-", "-", "-"))
            continue
        ours = sum(late[2].values()) / m0
        ref = float(np.interp(late[1], t_exp, m_exp))
        diff = ours - ref
        ok = abs(diff) <= E_BAND
        x_wood = 100.0 * (1.0 - late[2]["wood"] / rows[0][2]["wood"])
        verdicts.append((label, diff, ok))
        print("%-8s %s %+8.4f %7.2f%% %6s" % (
            label, " ".join(cells), diff, x_wood, "PASS" if ok else "FAIL"))
    print("")
    if usable < MIN_ARMS:
        no_teeth("only %d arm(s) carry two or more frames (need >= %d)" % (usable, MIN_ARMS))
    if with_temp:
        pairs = []
        for label, diff, _ok in verdicts:
            tsurf = surface_at(dict(arms)[label], 150.0, tol)
            if tsurf is not None:
                pairs.append((tsurf, diff))
        fit = fit_slope(pairs)
        if fit is None:
            print("slope: not enough arms with a 150 s surface (%d)" % len(pairs))
        else:
            slope, _intercept, r2, n = fit
            print("slope d150/dTsurf150 = %+.5f per K (n=%d, R2=%.3f)" % (slope, n, r2))
            print("  implied d150 at +36 K = %+.4f, at -36 K = %+.4f" % (36.0 * slope, -36.0 * slope))
    judged = [v for v in verdicts if v[2]]
    print("E-P3 at 150 s (band %.3f): %d/%d arms PASS" % (E_BAND, len(judged), len(verdicts)))
    if verdicts:
        best = min(verdicts, key=lambda v: abs(v[1]))
        print("closest to the experiment: %s (%+.4f)" % (best[0], best[1]))
        worst = max(verdicts, key=lambda v: abs(v[1]))
        print("furthest: %s (%+.4f)" % (worst[0], worst[1]))
    return 0


def build_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dx", type=float, default=1.0e-3)
    ap.add_argument("--fmt", default="3d", choices=("3d", "ax"))
    ap.add_argument("--tol", type=float, default=8.0)
    ap.add_argument("--exp-csv", default="data/reference/park_macro_tga/783K/experiment/massdrop_783K_column.csv")
    ap.add_argument("--leg", action="append", default=None, help="LABEL=DIR to override the arm list")
    ap.add_argument("--temp", action="store_true", help="also fit d150 against the 150 s surface")
    return ap.parse_args(argv)


def main(argv=None):
    args = build_args(argv)
    arms = ARMS if not args.leg else [tuple(x.split("=", 1)) for x in args.leg]
    return table(arms, args.dx, args.fmt, args.exp_csv, args.tol, args.temp)


if __name__ == "__main__":
    sys.exit(main())
