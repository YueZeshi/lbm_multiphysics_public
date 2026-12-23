"""Role:
    Measure the RECORD-ONLY C-B2m criterion: the worst surface-temperature deficit in
    the mid-run window (100-140 s by default), when it happens, and whether our curve
    falls after 100 s at all.
Callers:
    operator (scripts/experiments/cb_mid_deficit.py --leg GA1=runs/_ga1 ...); the
    acceptance decks append one table of it.

Why: audit 5.181 / design 8.61 -- the registered C-B1/C-B2 thresholds sample 20/50/150 s,
but after fixing surface_phase's masked-index bug the worst late deficit turned out to
sit at 118-119 s on 9 of 11 arms (GA-1: -49.82 K mid-run versus -12.26 K at 150 s).
The reference surface also overshoots (753.26 K at 119 s) and relaxes 9.5 K by 127 s
while ours never falls. Judging only the registered instants lets a 50 K phase defect
read as a 12 K closure gap, so this table rides next to every verdict without changing
one: C-B2m is recorded, never judged.

Conventions (audit 5.181): d = ours - reference (positive => we are hotter). Input is
the sampled T783/TS_surface_point.csv history (north-pole probe, depth 1.2 mm), the same
series surface_phase reads, so the two tables are directly comparable.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from surface_phase import REF, read_leg, read_ref

FALL_EPS = 0.05  # K per sample; below this a decrease is numerical, not physical


def arm(label, directory, reft, refv, lo, hi):
    path = Path(directory) / "T783" / "TS_surface_point.csv"
    if not path.is_file():
        return None
    t, v = read_leg(path)
    m = (t >= reft[0]) & (t <= reft[-1])
    tt, vv = t[m], v[m]
    if tt.size < 2:
        return None
    dd = vv - np.interp(tt, reft, refv)
    sel = (tt >= lo) & (tt <= hi)
    if not sel.any():
        return {"label": label, "missing": "no samples in [%g, %g] s" % (lo, hi)}
    i = int(np.argmin(dd[sel]))
    after = tt >= 100.0
    falls_ours = int((np.diff(vv[after]) < -FALL_EPS).sum())
    ref_sel = (reft >= lo) & (reft <= hi)
    rt, rv = reft[ref_sel], refv[ref_sel]
    t_peak = float(rt[int(np.argmax(rv))])
    peak = float(rv.max())
    tail = rt >= t_peak
    trough = float(rv[tail].min()) if tail.any() else float("nan")
    return {
        "label": label,
        "d20": float(np.interp(20.0, tt, dd)),
        "d50": float(np.interp(50.0, tt, dd)),
        "d150": float(np.interp(150.0, tt, dd)) if tt[-1] >= 150.0 else None,
        "d_max": float(dd[sel][i]),
        "t_max": float(tt[sel][i]),
        "falls_ours": falls_ours,
        "ref_peak": peak,
        "ref_peak_t": t_peak,
        "ref_relax": peak - trough,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--leg", action="append", default=[], metavar="LABEL=DIR")
    ap.add_argument("--ref", default=str(REF))
    ap.add_argument("--window", default="100,140", help="LO,HI seconds (default 100,140)")
    args = ap.parse_args(argv)
    if not args.leg:
        ap.error("--leg is required")
    lo, hi = (float(x) for x in args.window.split(","))
    reft, refv = read_ref(Path(args.ref))
    if reft.size < 100:
        print("NO TEETH: reference has only %d rows" % reft.size)
        return 2
    rows = []
    for spec in args.leg:
        if "=" not in spec:
            ap.error("--leg wants LABEL=DIR, got %r" % spec)
        label, directory = spec.split("=", 1)
        rec = arm(label, directory, reft, refv, lo, hi)
        if rec is None:
            print("MISSING %s -> %s" % (label, directory))
            continue
        if "missing" in rec:
            print("SKIP %s (%s)" % (label, rec["missing"]))
            continue
        rows.append(rec)
    if not rows:
        print("NO TEETH: no leg readable")
        return 2
    print("SIGN: d = ours - reference (positive => we are hotter)")
    print("C-B2m is RECORD-ONLY (design 8.61); window = [%g, %g] s, fall threshold %.2f K"
          % (lo, hi, FALL_EPS))
    print("")
    print("%-10s %8s %8s %8s %9s %8s %10s %8s %9s"
          % ("arm", "d20", "d50", "d150", "d_max", "t_max", "falls_ours", "ref_pk", "ref_rlx"))
    for r in rows:
        d150 = "n/a" if r["d150"] is None else "%8.2f" % r["d150"]
        print("%-10s %8.2f %8.2f %s %9.2f %8.1f %10d %8.2f %9.2f"
              % (r["label"], r["d20"], r["d50"], d150, r["d_max"], r["t_max"],
                 r["falls_ours"], r["ref_peak"], r["ref_relax"]))
    print("")
    print("ref_pk/ref_rlx = reference local maximum in the window and the relaxation that"
          " follows it (ours present only when falls_ours > 0)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
