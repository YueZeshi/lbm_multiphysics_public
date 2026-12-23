"""Role: put the reference solid-gas interface gap next to ours, at the three reference
probe radii, over the whole run.

Callers: docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md (5.153.19), design
acceptance_rescoping_2026-11-23.md (8.19/8.24). Run before quoting any "the reference keeps
a 15 K gap, we keep 2 K" claim.

Why it exists: the reference ships Ts and Tg at r = 0 / 6.25 / 12.2 mm every second.
gas_gap_profile.py answers the same question for our legs but in volume shells, so the two
numbers are not directly comparable. This reads both sides at the *same* three points, and
prints the gap the reference maintains, which is what an interface-conductance arm has to
reproduce.
"""

import argparse
import csv
import io
import sys
from pathlib import Path

import numpy as np
from ref_energy_like_for_like import probes as point_probes
from ref_shape_judge import find_frame

V_REF = 250.0
V_SCALE = 2050.0
REF = Path("data/reference/park_macro_tga/783K/of3d")


def no_teeth(message):
    print("NO TEETH: %s" % message)
    sys.exit(2)


def read_ref(path):
    rows = []
    for row in csv.reader(io.open(path, encoding="utf-8")):
        if not row or row[0].startswith("#"):
            continue
        try:
            vals = [float(x) for x in row]
        except ValueError:
            continue
        if len(vals) >= 7:
            rows.append(vals)
    if not rows:
        no_teeth("reference probe csv parsed empty")
    return rows


def ours(leg, t, tol, centre_z, fmt="3d"):
    if fmt != "3d":
        return None
    try:
        path, stamp = find_frame(Path(leg), t, 0.0025, tol)
    except SystemExit:
        return None
    with np.load(path) as d:
        sol = np.asarray(d["solid"], float)
        ts = V_REF + V_SCALE * np.asarray(d["TS_S"], float)
        tf = V_REF + V_SCALE * np.asarray(d["TF_S"], float)
    dx = 1.0e-3
    k = int(round(centre_z / dx - 0.5))
    k = max(0, min(k, sol.shape[2] - 1))
    out = []
    for fn in (ts, tf):
        out.append(point_probes(sol, fn, k, dx))
    return stamp, out[0], out[1]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--leg", action="append", default=[], help="LABEL=DIR, repeatable")
    ap.add_argument("--ref", default=str(REF))
    ap.add_argument("--times", default="5,10,20,50,100,150")
    ap.add_argument("--tol", type=float, default=0.8)
    ap.add_argument("--centre-z", type=float, default=0.150)
    args = ap.parse_args(argv)

    ref = read_ref(str(Path(args.ref) / "temperature_probes_1s.csv"))
    times = [float(x) for x in args.times.split(",")]
    legs = []
    for item in args.leg:
        label, _, path = item.partition("=")
        legs.append((label, path))

    print("## Ts [K] and solid-gas gap [K] at r = 0 / 6.25 / 12.2 mm")
    print("| t [s] | ref Ts | ref gap | " + " | ".join(["%s Ts" % l for l, _ in legs]) + " | " + " | ".join(["%s gap" % l for l, _ in legs]) + " |")
    for t in times:
        best = min(ref, key=lambda v: abs(v[0] - t))
        if abs(best[0] - t) > args.tol:
            print("| %3.0f | - | - | - |" % t)
            continue
        tsr = [best[4], best[5], best[6]]
        tgr = [best[1], best[2], best[3]]
        gapr = [tsr[i] - tgr[i] for i in range(3)]
        cells = ["%.1f/%.1f/%.1f" % tuple(tsr), "%+.1f/%+.1f/%+.1f" % tuple(gapr)]
        tso_cells = []
        for _label, path in legs:
            got = ours(path, t, args.tol, args.centre_z)
            if got is None:
                tso_cells.append("-")
                cells.append("-")
                continue
            _stamp, tso, tfo = got
            gaps = [tso[i] - tfo[i] for i in range(3)]
            tso_cells.append("%.1f/%.1f/%.1f" % tuple(tso))
            cells.append("%+.1f/%+.1f/%+.1f" % tuple(gaps))
        row = [cells[0], cells[1]] + tso_cells + cells[2:]
        print("| %3.0f | %s |" % (t, " | ".join(row)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
