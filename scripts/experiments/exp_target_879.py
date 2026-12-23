"""Role: Compare the 879 K chain against the *experiment* instead of only against the simulation.

Callers: operator, docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md sec. 5.229.

Why this exists: every 879 K verdict so far (C-B1/C-B2/C-B3, S-P1, R9) is measured against the of3d /
ofax reference simulations. Those are themselves simulations. This tool puts the measured Park
macro-TGA curve on the same rows as of3d, ofax and our two legs, so a verdict can say which of the
three is hot or cold with respect to the furnace experiment.

Teeth: the experiment CSV, both reference probe series and both yields files must parse with at least
50 numeric rows each, and each reference must have a reading at t = 150 s within 1.5 s; otherwise
NO TEETH and exit 2. A silent empty table is the failure mode this guards against.

Usage::

    .venv/Scripts/python.exe scripts/experiments/exp_target_879.py [--times 5,20,50,120,150]

ASCII output only (GBK console).
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ref_shape_judge as rsj  # noqa: E402
import sp_judge as spj  # noqa: E402

REF = Path("data/reference/park_macro_tga/879K")
COL_SURF = 6
COL_CENT = 4
T_TOL = 1.5
MIN_ROWS = 50
LEGS = (("ax_1p0", "runs/_r9axdt250", 1.0e-3), ("3d_1p0", "runs/_t879dx10d125", 1.0e-3))


def no_teeth(msg):
    print("NO TEETH: %s" % msg)
    sys.exit(2)


def _fmt2(v):
    return "       -" if v is None else "%8.2f" % v


def _fmt4(v):
    return "       -" if v is None else "%8.4f" % v


def series(tag):
    path = REF / tag / "temperature_probes_1s.csv"
    rows_s = rsj.read_ref(path, COL_SURF)
    rows_c = rsj.read_ref(path, COL_CENT)
    if len(rows_s) < MIN_ROWS or len(rows_c) < MIN_ROWS:
        no_teeth("%s probe series has %d/%d rows (< %d)" % (tag, len(rows_s), len(rows_c), MIN_ROWS))
    return rows_s, rows_c


def peak(rows, tmax=360.0):
    best = None
    for t, v in rows:
        if t <= tmax and (best is None or v > best[1]):
            best = (t, v)
    return best


def yields_last_change(tag):
    path = REF / tag / "mass_yields.csv"
    rows = []
    for row in csv.reader(path.open(encoding="utf-8")):
        if not row or row[0].startswith("#"):
            continue
        try:
            rows.append((float(row[0]), float(row[5])))
        except (ValueError, IndexError):
            continue
    if len(rows) < 10:
        no_teeth("%s mass_yields has %d rows" % (tag, len(rows)))
    final = rows[-1][1]
    last = rows[0][0]
    for t, v in rows:
        if abs(v - final) > 1e-9:
            last = t
    return rows[0][0], rows[-1][0], final, last


def main(argv=None):
    ap = argparse.ArgumentParser(description="879 K: experiment vs of3d vs ofax vs our legs")
    ap.add_argument("--times", default="5,20,50,120,150,200")
    args = ap.parse_args(argv)
    times = [float(x) for x in args.times.split(",")]

    exp_s, exp_c = (rsj.read_ref(REF / "experiment" / "temperature_park.csv", 1),
                    rsj.read_ref(REF / "experiment" / "temperature_park.csv", 2))
    if len(exp_s) < MIN_ROWS:
        no_teeth("experiment series has %d rows" % len(exp_s))
    r3_s, r3_c = series("of3d")
    ra_s, ra_c = series("ofax")
    for tag, rows in (("of3d", r3_s), ("ofax", ra_s)):
        if rsj.at_time(rows, 150.0, T_TOL) is None:
            no_teeth("%s has no reading at 150 s within %g s" % (tag, T_TOL))

    print("reference tree: %s (furnace 879 K, Park macro-TGA)" % REF)
    print("probe columns: Ts_solid_surface=%d, Ts_solid_center=%d; experiment = measured curve\n"
          % (COL_SURF, COL_CENT))

    for tag, rows in (("experiment", exp_s), ("of3d", r3_s), ("ofax", ra_s)):
        t, v = peak(rows)
        print("surface peak (0..360 s): %-10s %8.3f K at %6.1f s" % (tag, v, t))
    t, v = peak(exp_c)
    print("center  peak (0..360 s): experiment %8.3f K at %6.1f s" % (v, t))
    print("")

    legs = {}
    for label, run_dir, dx in LEGS:
        legs[label] = {}
        for t in times:
            try:
                legs[label][t] = spj.read_row(label, run_dir, dx, t)
            except SystemExit:
                legs[label][t] = None

    hdr = ("  %6s | %8s %8s | %8s %8s | %8s %8s | %8s %8s"
           % ("t [s]", "exp_Ts", "exp_Tc", "of3d_Ts", "of3d_Tc", "ofax_Ts", "ofax_Tc",
              "ours3d_Ts", "ours3d_Tc"))
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for t in times:
        e_s = rsj.at_time(exp_s, t, T_TOL)
        e_c = rsj.at_time(exp_c, t, T_TOL)
        a_s = rsj.at_time(r3_s, t, T_TOL)
        a_c = rsj.at_time(r3_c, t, T_TOL)
        b_s = rsj.at_time(ra_s, t, T_TOL)
        b_c = rsj.at_time(ra_c, t, T_TOL)
        row = legs.get("3d_1p0", {}).get(t)
        o_s = row["TS_surface"] if row else None
        o_c = row["TS_center"] if row else None
        print("  %6.0f | %s %s | %s %s | %s %s | %s %s"
              % (t, _fmt2(e_s), _fmt2(e_c), _fmt2(a_s), _fmt2(a_c), _fmt2(b_s), _fmt2(b_c),
                 _fmt2(o_s), _fmt2(o_c)))

    print("\n  d vs experiment (K, surface / center):")
    for tag, rows_s, rows_c in (("of3d", r3_s, r3_c), ("ofax", ra_s, ra_c)):
        parts = []
        for t in times:
            e_s = rsj.at_time(exp_s, t, T_TOL)
            a_s = rsj.at_time(rows_s, t, T_TOL)
            e_c = rsj.at_time(exp_c, t, T_TOL)
            a_c = rsj.at_time(rows_c, t, T_TOL)
            if None in (e_s, a_s, e_c, a_c):
                continue
            parts.append("t=%3.0f %+6.1f %+6.1f" % (t, a_s - e_s, a_c - e_c))
        print("    %-5s %s" % (tag, " | ".join(parts)))
    parts = []
    for t in times:
        row = legs.get("3d_1p0", {}).get(t)
        e_s = rsj.at_time(exp_s, t, T_TOL)
        e_c = rsj.at_time(exp_c, t, T_TOL)
        if row is None or e_s is None or e_c is None:
            continue
        parts.append("t=%3.0f %+6.1f %+6.1f" % (t, row["TS_surface"] - e_s, row["TS_center"] - e_c))
    print("    %-5s %s" % ("ours", " | ".join(parts)))

    print("\n  mass (m_total / m0), experiment is the macro-TGA column:")
    print("  %6s | %8s | %8s %8s" % ("t [s]", "exp", "of3d", "ofax"))
    exp_m = rsj.read_ref(REF / "experiment" / "massdrop_879K_column.csv", 1)
    m3 = {}
    ma = {}
    for tag, store in (("of3d", m3), ("ofax", ma)):
        path = REF / tag / "mass_yields.csv"
        for row in csv.reader(path.open(encoding="utf-8")):
            if not row or row[0].startswith("#"):
                continue
            try:
                store[float(row[0])] = float(row[5])
            except (ValueError, IndexError):
                continue
    for t in times:
        e = rsj.at_time(exp_m, t, 6.0)
        a = rsj.at_time(list(m3.items()), t, T_TOL) if m3 else None
        b = rsj.at_time(list(ma.items()), t, T_TOL) if ma else None
        print("  %6.0f | %s | %s %s" % (t, _fmt4(e), _fmt4(a), _fmt4(b)))

    print("")
    for tag in ("of3d", "ofax"):
        t0, t1, final, last = yields_last_change(tag)
        print("%s yields: first %g s, last %g s, final m/m0 %.6f, last change at %g s"
              % (tag, t0, t1, final, last))
        if t1 - last > 20.0:
            print("  NOTE: %s is frozen for the last %g s (%.1f %% of the run) -- post-%g s readings"
                  " are not a solution" % (tag, t1 - last, 100.0 * (t1 - last) / t1, last))
    print("")
    return 0


if __name__ == "__main__":
    sys.exit(main())
