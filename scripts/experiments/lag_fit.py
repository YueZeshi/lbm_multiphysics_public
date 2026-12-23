"""Fit the approach to equilibrium of a probe history (audit 5.153.26 / O47-P6).

Role:
    A 150 s leg is a transient reading: the baseline surface is still climbing at 0.57 K/s at 150 s,
    so an arm with a longer thermal time constant reads low for that reason alone.  This fits
    T(t) = T_inf - A exp(-t / tau) over a window and prints the slope windows next to it, so a miss
    against a steady-state-style band can be told apart from a wrong mechanism.
Callers:
    Operator, after a leg reaches its end time.  Design: docs/design/acceptance_rescoping_2026-11-23.md;
    audit: docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md section 5.153.26.
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ref_shape_judge import center_csv, read_sampling  # noqa: E402


def no_teeth(message):
    print("NO TEETH: %s" % message)
    sys.exit(2)


def series(base, kind):
    name = "TS_surface_point.csv" if kind == "surface" else None
    if name:
        for cand in [base / name] + sorted(base.glob("*/" + name)):
            if cand.exists():
                return read_sampling(cand)
        return []
    return read_sampling(center_csv(base))


def slope(points):
    if len(points) < 3:
        return None
    t = np.array([p[0] for p in points])
    v = np.array([p[1] for p in points])
    return float(np.polyfit(t, v, 1)[0])


def fit_asymptote(t, v):
    """Least squares on the linear form after a grid over tau (robust enough for a monotone ramp)."""
    best = None
    for tau in np.linspace(5.0, 400.0, 500):
        x = np.exp(-t / tau)
        a = np.vstack([np.ones_like(x), -x]).T
        try:
            coef, *_ = np.linalg.lstsq(a, v, rcond=None)
        except np.linalg.LinAlgError:
            continue
        pred = a.dot(coef)
        resid = float(np.sum((v - pred) ** 2))
        if best is None or resid < best[0]:
            r2 = 1.0 - resid / float(np.sum((v - np.mean(v)) ** 2))
            best = (resid, float(coef[0]), float(coef[1]), float(tau), r2)
    return best


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--leg", required=True, help="LABEL=DIR (leg root or sampler subdirectory)")
    ap.add_argument("--what", default="surface", choices=["surface", "centre"])
    ap.add_argument("--window", default="50,150", help="fit window in seconds, e.g. 50,150")
    ap.add_argument("--bars", default="30", help="comma separated windows whose slope is printed")
    args = ap.parse_args(argv)

    label, raw = args.leg.split("=", 1)
    base = Path(raw)
    if not base.exists():
        no_teeth("leg directory missing: " + raw)
    rows = series(base, args.what)
    if len(rows) < 6:
        no_teeth("%s: %d samples under %s" % (label, len(rows), raw))
    t0, t1 = [float(x) for x in args.window.split(",")]
    win = [(t, v) for t, v in rows if t0 <= t <= t1]
    if len(win) < 6:
        no_teeth("%s: %d samples inside [%.0f, %.0f] s" % (label, len(win), t0, t1))
    print("leg %s  %s  t = %.2f .. %.2f s  last %.2f K" % (label, args.what, win[0][0], win[-1][0], win[-1][1]))
    span = float(args.bars)
    t_start = t0
    while t_start + span <= t1 + 1e-9:
        seg = [(t, v) for t, v in win if t_start <= t <= t_start + span]
        s = slope(seg)
        if s is not None:
            print("  slope %5.0f-%5.0f s : %+.3f K/s" % (t_start, t_start + span, s))
        t_start += span / 1.0 if span <= 30.0 else 20.0
    t = np.array([p[0] for p in win])
    v = np.array([p[1] for p in win])
    best = fit_asymptote(t, v)
    if best is None:
        no_teeth("%s: exponential fit failed" % label)
    _resid, t_inf, amp, tau, r2 = best
    print("  fit T(t) = %.1f - %.1f exp(-t/%.1f)   R2 = %.5f" % (t_inf, amp, tau, r2))
    print("  T_inf = %.1f K   tau = %.1f s   slope@last20 = %s" % (t_inf, tau, "n/a"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
