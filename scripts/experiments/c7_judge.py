#!/usr/bin/env python
"""Judge the pre-registered C7/C7b acceptance points from sampling CSVs.

Role:
    Reads, per leg, the runner's 1 s sampling (``wood_S_global_integral.csv``,
    ``TS_center_point.csv``, ``char_S_global_integral.csv``), picks the sample nearest the
    pre-registered time and prints the cross-format table plus the C7-T / C7-X / C7b verdicts
    exactly as design section 8.7 fixed them.  Deltas are always ax - 3D at the same grid.
Callers:
    Offline judgement only; nothing in src/ imports it.  Readings land in
    docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md (section 5.110 and later).
"""

from __future__ import annotations

import argparse
import os
import sys


def read_series(path):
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
        raise SystemExit("NO TEETH: %s has no numeric rows" % path)
    return rows


def at_time(rows, t_target, tol):
    best = min(rows, key=lambda r: abs(r[0] - t_target))
    if abs(best[0] - t_target) > tol:
        raise SystemExit("NO TEETH: no sample within %.2f s of %.2f (nearest %.3f)"
                         % (tol, t_target, best[0]))
    return best


def load_leg(path, t_target, tol):
    wood = read_series(os.path.join(path, "wood_S_global_integral.csv"))
    centre = read_series(os.path.join(path, "TS_center_point.csv"))
    t0 = wood[0][0]
    if abs(t0 - 0.0) > 1.0e-9:
        raise SystemExit("NO TEETH: %s does not start at t=0 (starts %.3f)" % (path, t0))
    w0 = wood[0][1]
    if w0 <= 0.0:
        raise SystemExit("NO TEETH: %s has wood_S(0) = 0" % path)
    tw, w_end = at_time(wood, t_target, tol)
    tc, t_center = at_time(centre, t_target, tol)
    char_path = os.path.join(path, "char_S_global_integral.csv")
    char = at_time(read_series(char_path), t_target, tol)[1] if os.path.exists(char_path) else float("nan")
    return {"t": tw, "t_center": tc, "x": 100.0 * (1.0 - w_end / w0),
            "center": t_center, "char": char,
            "_wood": wood, "_centre": centre, "_w0": w0}


def history(legs, times, tol):
    """Cross-format deltas versus time, so a failing C7 can be read as a history."""
    grids = sorted({dx for _, dx in legs})
    print("")
    print("history: dTS_center [K] / dX [pp], ax - 3D")
    head = "| t [s] |"
    for dx in grids:
        head += " dTS(%.2f) | dX(%.2f) |" % (dx, dx)
    print(head)
    print("|" + "---|" * (1 + 2 * len(grids)))
    for t in times:
        row = "| %.1f |" % t
        for dx in grids:
            if ("ax", dx) not in legs or ("3d", dx) not in legs:
                row += " - | - |"
                continue
            ax, d3 = legs[("ax", dx)][1], legs[("3d", dx)][1]
            try:
                tsa = at_time(ax["_centre"], t, tol)[1]
                ts3 = at_time(d3["_centre"], t, tol)[1]
                wa = at_time(ax["_wood"], t, tol)[1]
                w3 = at_time(d3["_wood"], t, tol)[1]
            except SystemExit:
                row += " - | - |"
                continue
            dts = tsa - ts3
            dxx = 100.0 * ((1.0 - wa / ax["_w0"]) - (1.0 - w3 / d3["_w0"]))
            row += " %+0.3f | %+0.3f |" % (dts, dxx)
        print(row)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--leg", action="append", required=True,
                    metavar="LABEL=DIR:dx_mm", help="repeatable; DIR holds the sampling CSVs")
    ap.add_argument("--time", type=float, default=150.0)
    ap.add_argument("--tol", type=float, default=0.6)
    ap.add_argument("--c7-k", type=float, default=2.0, help="C7-T tolerance [K]")
    ap.add_argument("--c7-pp", type=float, default=1.5, help="C7-X tolerance [pp]")
    ap.add_argument("--c7b-slack", type=float, default=0.5, help="C7b slack vs the 1.0 mm deltas")
    ap.add_argument("--history", default=None, help="comma separated times: print the cross-format history")
    args = ap.parse_args(argv)

    legs = {}
    for spec in args.leg:
        if "=" not in spec:
            raise SystemExit("leg must be LABEL=DIR:dx_mm, got %r" % spec)
        label, rest = spec.split("=", 1)
        if ":" not in rest:
            raise SystemExit("leg must be LABEL=DIR:dx_mm, got %r" % spec)
        path, dx = rest.rsplit(":", 1)
        fmt = "ax" if "ax" in label.lower() else "3d"
        legs[(fmt, float(dx))] = (label, load_leg(path, args.time, args.tol))

    print("| leg | grid [mm] | t [s] | X [%] | TS_center [K] | char_S |")
    print("|---|---|---|---|---|---|")
    for (fmt, dx), (label, d) in sorted(legs.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        print("| %s | %.2f | %.2f | %.3f | %.3f | %.4e |"
              % (fmt, dx, d["t"], d["x"], d["center"], d["char"]))

    grids = sorted({dx for _, dx in legs})
    deltas = {}
    for dx in grids:
        if ("ax", dx) not in legs or ("3d", dx) not in legs:
            print("grid %.2f mm: only one format present -> no delta" % dx)
            continue
        ax = legs[("ax", dx)][1]
        d3 = legs[("3d", dx)][1]
        deltas[dx] = (ax["center"] - d3["center"], ax["x"] - d3["x"])
        print("grid %.2f mm: dTS_center = %+0.3f K, dX = %+0.3f pp" % (dx, deltas[dx][0], deltas[dx][1]))

    if not deltas:
        raise SystemExit("NO TEETH: no grid has both formats")
    fine = min(deltas)
    coarse = max(deltas)
    if fine == coarse:
        raise SystemExit("NO TEETH: C7 needs two grids (got only %.2f mm)" % fine)

    dts, dxx = deltas[fine]
    base = deltas[coarse] if coarse != fine else None
    c7t = abs(dts) <= args.c7_k
    c7x = abs(dxx) <= args.c7_pp
    c7 = c7t and c7x
    print("")
    print("C7-T  abs(dTS_center(%.2f)) = %.3f K  <= %.1f K : %s"
          % (fine, abs(dts), args.c7_k, "PASS" if c7t else "FAIL"))
    print("C7-X  abs(dX(%.2f))        = %.3f pp <= %.1f pp: %s"
          % (fine, abs(dxx), args.c7_pp, "PASS" if c7x else "FAIL"))
    print("C7    %s" % ("PASS" if c7 else "FAIL"))
    if base is not None:
        c7b_t = abs(dts) <= abs(base[0]) + args.c7b_slack
        c7b_x = abs(dxx) <= abs(base[1]) + args.c7b_slack
        print("C7b-T abs(dTS_center(%.2f)) <= %.3f + %.1f : %s"
              % (fine, abs(base[0]), args.c7b_slack, "PASS" if c7b_t else "FAIL"))
        print("C7b-X abs(dX(%.2f))        <= %.3f + %.1f : %s"
              % (fine, abs(base[1]), args.c7b_slack, "PASS" if c7b_x else "FAIL"))
        print("C7b   %s" % ("PASS" if (c7b_t and c7b_x) else "FAIL"))
    if args.history:
        times = [float(s) for s in args.history.split(",") if s.strip()]
        history(legs, times, args.tol)
    return 0 if c7 else 1


if __name__ == "__main__":
    sys.exit(main())
