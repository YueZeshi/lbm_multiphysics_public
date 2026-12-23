#!/usr/bin/env python
"""Judge the pre-registered radiation-off twin (design section 8.8, R0-P1 / R0-P2).

Role:
    Reads the runner sampling of one 3D leg and one ax leg (same grid, same closure) and
    prints dTS_center(150 s), the 50-150 s centre heating rate of each leg, their relative
    gap, and the R0-P1 / R0-P2 / INCONCLUSIVE verdict exactly as design section 8.8 fixed
    them.  Deltas are always ax - 3D.  ``--baseline`` takes the radiation-ON pair so the
    radiation-off numbers can be read against the numbers they are supposed to explain.
Callers:
    Offline judgement only; nothing in src/ imports it.  Readings land in
    docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md.
"""

from __future__ import annotations

import argparse
import os
import sys


def no_teeth(message):
    """Exit 2 so a missing input cannot be read as a verdict (R59 / R87)."""
    print(message, file=sys.stderr)
    raise SystemExit(2)


def read_series(path):
    if not os.path.isfile(path):
        no_teeth("NO TEETH: %s does not exist" % path)
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or line.lower().startswith("t ("):
                continue
            parts = [p for p in line.replace(",", " ").split() if p]
            if len(parts) < 2:
                continue
            try:
                rows.append((float(parts[0]), float(parts[1])))
            except ValueError:
                continue
    if not rows:
        no_teeth("NO TEETH: %s has no numeric rows" % path)
    return rows


def at_time(rows, t_target, tol):
    best = min(rows, key=lambda r: abs(r[0] - t_target))
    if abs(best[0] - t_target) > tol:
        no_teeth("NO TEETH: no sample within %.2f s of %.2f (nearest %.3f)"
                         % (tol, t_target, best[0]))
    return best


def least_squares_rate(rows, t_lo, t_hi):
    pts = [(t, v) for t, v in rows if t_lo - 1e-9 <= t <= t_hi + 1e-9]
    if len(pts) < 5:
        no_teeth("NO TEETH: only %d samples in [%.0f, %.0f] s" % (len(pts), t_lo, t_hi))
    n = float(len(pts))
    mt = sum(p[0] for p in pts) / n
    mv = sum(p[1] for p in pts) / n
    num = sum((p[0] - mt) * (p[1] - mv) for p in pts)
    den = sum((p[0] - mt) ** 2 for p in pts)
    if den <= 0.0:
        no_teeth("NO TEETH: degenerate time axis in [%.0f, %.0f] s" % (t_lo, t_hi))
    return num / den


def load_leg(path, t_target, tol, t_lo, t_hi):
    wood = read_series(os.path.join(path, "wood_S_global_integral.csv"))
    centre = read_series(os.path.join(path, "TS_center_point.csv"))
    if abs(wood[0][0]) > 1.0e-9:
        no_teeth("NO TEETH: %s does not start at t=0 (starts %.3f)" % (path, wood[0][0]))
    w0 = wood[0][1]
    if w0 <= 0.0:
        no_teeth("NO TEETH: %s has wood_S(0) = 0" % path)
    t_end, w_end = at_time(wood, t_target, tol)
    t_c, centre_end = at_time(centre, t_target, tol)
    return {"t": t_end, "t_center": t_c, "x": 100.0 * (1.0 - w_end / w0),
            "center": centre_end, "rate": least_squares_rate(centre, t_lo, t_hi)}


def judge(pair3d, pairax, t_target, tol, t_lo, t_hi):
    d3 = load_leg(pair3d, t_target, tol, t_lo, t_hi)
    ax = load_leg(pairax, t_target, tol, t_lo, t_hi)
    d_ts = ax["center"] - d3["center"]
    d_x = ax["x"] - d3["x"]
    rate = 0.5 * (d3["rate"] + ax["rate"])
    d_rate = ax["rate"] - d3["rate"]
    rel = 100.0 * abs(d_rate) / rate if rate > 0.0 else float("inf")
    return d3, ax, d_ts, d_x, d_rate, rel


def verdicts(d_ts, rel, k_p1, pct_p1, k_p2, pct_p2):
    p1 = abs(d_ts) <= k_p1 and rel <= pct_p1
    p2 = abs(d_ts) >= k_p2 or rel >= pct_p2
    return p1, p2


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--leg3d", required=True, metavar="DIR", help="radiation-off 3D sampling dir")
    ap.add_argument("--legax", required=True, metavar="DIR", help="radiation-off ax sampling dir")
    ap.add_argument("--baseline", default=None, metavar="DIR3D,DIRAX",
                    help="radiation-ON pair, printed for reference only")
    ap.add_argument("--time", type=float, default=150.0)
    ap.add_argument("--tol", type=float, default=0.6)
    ap.add_argument("--rate-window", default="50,150", help="t_lo,t_hi for the centre rate [s]")
    ap.add_argument("--p1-k", type=float, default=0.8, help="R0-P1 dTS_center band [K]")
    ap.add_argument("--p1-pct", type=float, default=0.6, help="R0-P1 relative rate band [%%]")
    ap.add_argument("--p2-k", type=float, default=2.5, help="R0-P2 dTS_center band [K]")
    ap.add_argument("--p2-pct", type=float, default=1.3, help="R0-P2 relative rate band [%%]")
    args = ap.parse_args(argv)

    t_lo, t_hi = [float(v) for v in args.rate_window.split(",")]
    rows = [("radiation off", args.leg3d, args.legax)]
    if args.baseline:
        if "," not in args.baseline:
            raise SystemExit("--baseline wants DIR3D,DIRAX, got %r" % args.baseline)
        b3, bax = args.baseline.split(",", 1)
        rows.insert(0, ("radiation on (baseline)", b3, bax))

    print("| arm | X 3D [%] | X ax [%] | dX [pp] | TS_c 3D [K] | TS_c ax [K] | dTS_c [K] | rate 3D [K/s] | rate ax [K/s] | d(rate)/rate [%] |")
    print("|" + "---|" * 10)
    for tag, p3, pax in rows:
        d3, ax, d_ts, d_x, d_rate, rel = judge(p3, pax, args.time, args.tol, t_lo, t_hi)
        print("| %s | %.3f | %.3f | %+0.3f | %.3f | %.3f | %+0.3f | %.4f | %.4f | %.3f |"
              % (tag, d3["x"], ax["x"], d_x, d3["center"], ax["center"], d_ts,
                 d3["rate"], ax["rate"], rel))
        if tag.startswith("radiation off"):
            p1, p2 = verdicts(d_ts, rel, args.p1_k, args.p1_pct, args.p2_k, args.p2_pct)
            print("")
            print("R0-P1 abs(dTS_center) <= %.2f K and d(rate)/rate <= %.2f %% : %s (%.3f K, %.3f %%)"
                  % (args.p1_k, args.p1_pct, "PASS" if p1 else "FAIL", abs(d_ts), rel))
            print("R0-P2 abs(dTS_center) >= %.2f K or  d(rate)/rate >= %.2f %% : %s (%.3f K, %.3f %%)"
                  % (args.p2_k, args.p2_pct, "TRIGGERED" if p2 else "not triggered", abs(d_ts), rel))
            print("VERDICT: %s"
                  % ("R0-P1 (deposition depth explains >= half)" if p1 else
                     "R0-P2 (residual is conduction / bookkeeping)" if p2 else "INCONCLUSIVE"))
            return 0 if p1 else (1 if p2 else 2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
