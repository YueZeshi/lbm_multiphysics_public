#!/usr/bin/env python
"""Compare a simulation leg against the Park macro-TGA reference (experiment + OpenFOAM).

Role:
    Side-by-side reference track for one or more run directories.  Prints, per leg and
    per requested time, the sampled solid surface / centre temperature and the total
    solid mass fraction next to the Park macro-TGA experiment and the upstream
    porousGasificationFoam (OpenFOAM v2606) run for the same furnace level.
Callers:
    docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md (section 5.97), the acceptance
    re-scoping design note, and any hand check of a 3D/ax leg against the reference.
    No production code calls it.

Reference tables: data/reference/park_macro_tga_of_v2606/{exp,of_ax}_level<K>.csv.
Mass fraction is built from the sampling integrals wood + intermediate + char, so it
is comparable to the reference m_over_m0 (which also sums the three solid species).
"""

from __future__ import annotations

import argparse
import csv
import io
import os
import sys

REF_DIR = os.path.join("data", "reference", "park_macro_tga_of_v2606")
SPECIES = ("wood", "intermediate", "char")


def _read_two_col(path):
    """Read a sampling CSV: first column time, second column value."""
    rows = []
    with io.open(path, encoding="utf-8") as handle:
        lines = [line for line in handle if not line.startswith("#")]
    reader = csv.reader(lines)
    for row in reader:
        if len(row) < 2:
            continue
        try:
            rows.append((float(row[0]), float(row[1])))
        except ValueError:
            continue
    return rows


def _pick(rows, t):
    return min(rows, key=lambda item: abs(item[0] - t))


def _reference(level):
    exp_path = os.path.join(REF_DIR, "exp_level%d.csv" % level)
    of_path = os.path.join(REF_DIR, "of_ax_level%d.csv" % level)
    for path in (exp_path, of_path):
        if not os.path.isfile(path):
            raise SystemExit("NO TEETH: reference table missing: %s" % path)
    exp = []
    with io.open(exp_path, encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                exp.append((float(row["time_s"]), row["m_over_m0"], row["T_center_K"], row["T_surface_K"]))
            except (TypeError, ValueError):
                continue
    of = []
    with io.open(of_path, encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                of.append((float(row["time_s"]), row["m_total_m0"], row["T_solid_center_K"], row["T_solid_surface_K"]))
            except (TypeError, ValueError):
                continue
    return exp, of


def _leg_series(directory):
    series = {}
    names = {
        "surface": "TS_surface_point.csv",
        "center": "TS_center_point.csv",
    }
    for key, name in names.items():
        path = os.path.join(directory, name)
        if not os.path.isfile(path):
            raise SystemExit("NO TEETH: %s has no %s" % (directory, name))
        series[key] = _read_two_col(path)
    masses = {}
    for name in SPECIES:
        path = os.path.join(directory, "%s_S_global_integral.csv" % name)
        if not os.path.isfile(path):
            raise SystemExit("NO TEETH: %s has no %s_S_global_integral.csv" % (directory, name))
        masses[name] = _read_two_col(path)
    series["mass"] = masses
    return series


def _mass_fraction(masses, t):
    total = 0.0
    initial = 0.0
    for rows in masses.values():
        total += _pick(rows, t)[1]
        initial += rows[0][1]
    if initial <= 0.0:
        return float("nan")
    return total / initial


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--leg", action="append", required=True,
                        help="LABEL=DIR (repeatable); DIR holds the sampling CSVs")
    parser.add_argument("--level", type=int, required=True,
                        help="furnace level in K, one of 633 688 736 783 831 879")
    parser.add_argument("--times", default="5,10,20,50,100,150",
                        help="comma separated sample times [s]")
    args = parser.parse_args(argv)

    exp, of = _reference(args.level)
    if not exp or not of:
        raise SystemExit("NO TEETH: reference tables for %d K are empty" % args.level)
    times = [float(item) for item in args.times.split(",") if item.strip()]

    legs = []
    for spec in args.leg:
        if "=" not in spec:
            raise SystemExit("NO TEETH: --leg expects LABEL=DIR, got %r" % spec)
        label, directory = spec.split("=", 1)
        series = _leg_series(directory)
        legs.append((label, series))

    print("level %d K: columns are Ts_surface [K], Ts_center [K], m/m0" % args.level)
    header = "  t[s] | REF exp sur/cent/m | REF of sur/cent/m"
    for label, _ in legs:
        header += " | %s sur/cent/m" % label
    print(header)
    for t in times:
        e = _pick(exp, t)
        o = _pick(of, t)
        line = "  %5.1f | %6s %6s %s | %6s %6s %s" % (
            t, (e[3] or "-")[:6], (e[2] or "-")[:6], e[1],
            o[3][:6], o[2][:6], o[1][:6])
        for _, series in legs:
            surf = _pick(series["surface"], t)[1]
            cent = _pick(series["center"], t)[1]
            frac = _mass_fraction(series["mass"], t)
            line += " | %6.1f %6.1f %.4f" % (surf, cent, frac)
        print(line)
    print("NOTE: surface probes are nearest-cell-centre reads; the reference surface is")
    print("      a 50-cell average, so treat gaps below ~10 K as caliper noise.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
