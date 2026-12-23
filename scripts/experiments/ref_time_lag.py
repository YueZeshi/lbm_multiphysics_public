"""Role: measure the PHASE lag between an arm's surface temperature history and
the OpenFOAM reference, so a deficit can be attributed to timing rather than to
missing energy. A 12 K shortfall at 150 s and a 19 s delay are the same curve
read two ways, and only one of them is fixed by adding heat.

Callers: docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md section 5.183 and
the C-B2 aftermath entries; the C-B2m instrument (cb_mid_deficit.py) reads the
same 1 s sampling CSVs.

Inputs: --arm LABEL=DIR/T783 (a sampling directory holding TS_surface_point.csv)
and the reference CSV (1 s grid, column 6 = Ts_solid_surface_K). Prints, per arm:
the lag that minimises the RMS over --window, the RMS at zero lag, and the time
at which the reference itself passes the arm's --at value.
Exits 1 with NO TEETH when a CSV is missing, shorter than 100 samples, or when
the reference column does not parse.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

REF = "data/reference/park_macro_tga/783K/of3d/temperature_probes_1s.csv"


def read_series(path, value_col):
    t, v = [], []
    with open(path, "r", encoding="utf-8", newline="") as fh:
        for row in csv.reader(fh):
            if not row or row[0].lstrip().startswith("#"):
                continue
            try:
                tt = float(row[0])
                vv = float(row[value_col])
            except (ValueError, IndexError):
                continue
            if np.isfinite(tt) and np.isfinite(vv):
                t.append(tt)
                v.append(vv)
    if len(t) < 100:
        sys.exit("NO TEETH: %d usable samples in %s" % (len(t), path))
    return np.array(t), np.array(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True,
                    help="LABEL=DIR/T783")
    ap.add_argument("--ref", default=REF)
    ap.add_argument("--ref-col", type=int, default=6)
    ap.add_argument("--window", default="5,150")
    ap.add_argument("--lag-range", default="-30,30")
    ap.add_argument("--at", type=float, default=150.0)
    a = ap.parse_args()
    if not Path(a.ref).is_file():
        sys.exit("NO TEETH: reference %s missing" % a.ref)
    rt, rv = read_series(a.ref, a.ref_col)
    lo, hi = [float(x) for x in a.window.split(",")]
    l0, l1 = [float(x) for x in a.lag_range.split(",")]
    print("reference %s col=%d  t=[%.0f, %.0f]  window=[%.0f, %.0f] s"
          % (Path(a.ref).name, a.ref_col, rt[0], rt[-1], lo, hi))
    print("lag > 0 means the arm reaches a given temperature LATER than the reference")
    print("")
    print("%-6s %8s %8s %8s %9s %9s %9s"
          % ("arm", "lag_s", "rms_dT", "rms0", "at150", "ref_t", "d_at"))
    for spec in a.arm:
        label, _, d = spec.partition("=")
        path = Path(d) / "TS_surface_point.csv"
        if not path.is_file():
            print("%-6s MISSING %s" % (label, path))
            continue
        at, av = read_series(path, 1)
        mask = (at >= lo) & (at <= hi)
        tt, vv = at[mask], av[mask]
        best = None
        for lag in np.arange(l0, l1 + 1e-9, 1.0):
            ref_at = np.interp(tt - lag, rt, rv, left=np.nan, right=np.nan)
            ok = np.isfinite(ref_at)
            if ok.sum() < 50:
                continue
            rms = float(np.sqrt(np.mean((vv[ok] - ref_at[ok]) ** 2)))
            if best is None or rms < best[1]:
                best = (float(lag), rms)
        if best is None:
            print("%-6s NO OVERLAP" % label)
            continue
        zero = np.interp(tt, rt, rv, left=np.nan, right=np.nan)
        ok0 = np.isfinite(zero)
        rms0 = float(np.sqrt(np.mean((vv[ok0] - zero[ok0]) ** 2)))
        i150 = int(np.argmin(np.abs(at - a.at)))
        ours = float(av[i150])
        order = np.argsort(rv)
        ref_t = float(np.interp(ours, rv[order], rt[order]))
        print("%-6s %8.1f %8.2f %8.2f %9.2f %9.1f %9.2f"
              % (label, best[0], best[1], rms0, ours, ref_t, a.at - ref_t))
    print("")
    print("d_at = our time of --at  minus  the reference time holding the same value;")
    print("a positive d_at means the arm is late by that many seconds at that level.")


if __name__ == "__main__":
    main()
