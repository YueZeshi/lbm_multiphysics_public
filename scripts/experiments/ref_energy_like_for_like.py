"""Role: compare our stored solid enthalpy with the Park 2010 reference using the *same*
three-probe parabola estimator that produced the reference numbers, and quantify that
estimator's bias on our own fields where the true capacity-weighted mean is known.

Callers: docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md (5.153.18), docs/design/
acceptance_rescoping_2026-11-23.md (8.24). Numbers land in the audit table; run it before
quoting any bulk-temperature or stored-energy comparison against data/reference/.

Why it exists: the reference ships three probes (r = 0, 6.25, 12.2 mm) and no field, so the
bulk temperature has to be reconstructed by fitting a parabola through those probes and
integrating r^2. That estimator is exact for parabolic profiles only. Run on our own fields,
where the capacity-weighted mean is known from the saved frames, it reads +42 K high on the
rim-hot 150 s profile. The same bias therefore inflates the reference, so the two sides must
be compared through the estimator, never through "our true mean vs their estimated mean".
"""

import argparse
import csv
import glob
import io
import os
import re
import sys

import numpy as np

V_REF = 250.0
V_SCALE = 2050.0
CENTRE = (0.0265, 0.0265, 0.150)
PROBE_RADII_MM = (0.0, 6.25, 12.2)
RADIUS_MM = 12.7
CP = 1800.0
REF = os.path.join("data", "reference", "park_macro_tga", "783K", "of3d")


def no_teeth(message):
    print("NO TEETH: %s" % message)
    raise SystemExit(2)


def est_mean(ts3, radius_mm=RADIUS_MM, radii=PROBE_RADII_MM):
    """Parabola through the probes, then the r^2 - weighted mean out to radius_mm."""
    coef = np.polyfit(list(radii), list(ts3), 2)
    r = np.linspace(0.0, radius_mm, 4001)
    w = 3.0 * r ** 2 / radius_mm ** 3
    return float(np.trapezoid(np.polyval(coef, r) * w, r))


def pick(directory, time, tol):
    best = None
    for path in glob.glob(os.path.join(directory, "step_*.npz")):
        m = re.search(r"step_(\d+)\.npz$", path)
        if not m:
            continue
        stamp = int(m.group(1)) * 2.5e-3
        if best is None or abs(stamp - time) < abs(best[0] - time):
            best = (stamp, path)
    if best is None or abs(best[0] - time) > tol:
        return None
    return best


def probes(sol, ts, k, dx):
    nx, ny, _ = sol.shape
    xs = (np.arange(nx) + 0.5) * dx
    ys = (np.arange(ny) + 0.5) * dx
    out = []
    for rmm in PROBE_RADII_MM:
        if rmm == 0.0:
            i = int(round(CENTRE[0] / dx - 0.5))
            j = int(round(CENTRE[1] / dx - 0.5))
            out.append(float(ts[i, j, k]))
            continue
        want = rmm * 1e-3
        best = None
        for i in range(nx):
            for j in range(ny):
                if sol[i, j, k] <= 0.0:
                    continue
                dist = np.hypot(xs[i] - CENTRE[0], ys[j] - CENTRE[1])
                if best is None or abs(dist - want) < best[0]:
                    best = (abs(dist - want), ts[i, j, k])
        out.append(float(best[1]))
    return out


def field_row(path, dx, time, tol):
    with np.load(path) as d:
        sol = np.asarray(d["solid"], float)
        ts = V_REF + V_SCALE * np.asarray(d["TS_S"], float)
        rhos = np.asarray(d["rhos"], float)
    k = int(round(CENTRE[2] / dx - 0.5))
    p3 = probes(sol, ts, k, dx)
    mask = sol > 0.0
    w = rhos[mask] * dx ** 3
    mass = float(w.sum())
    true_mean = float((ts[mask] * w).sum() / mass)
    return p3, est_mean(p3), true_mean, mass


def read_probes(path):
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
    return rows


def read_mass(path):
    out = {}
    for row in csv.reader(io.open(path, encoding="utf-8")):
        if not row or row[0].startswith("#"):
            continue
        try:
            out[round(float(row[0]))] = float(row[1])
        except (ValueError, IndexError):
            continue
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--leg", action="append", required=True, help="LABEL=DIR[:DX]")
    ap.add_argument("--times", default="20,50,100,150")
    ap.add_argument("--tol", type=float, default=0.8)
    ap.add_argument("--ref", default=REF)
    args = ap.parse_args(argv)

    times = [float(x) for x in args.times.split(",")]
    probe_csv = os.path.join(args.ref, "temperature_probes_1s.csv")
    mass_csv = os.path.join(args.ref, "mass_yields.csv")
    for path in (probe_csv, mass_csv):
        if not os.path.exists(path):
            no_teeth("missing reference file %s" % path)
    probes_ref = read_probes(probe_csv)
    mass_ref = read_mass(mass_csv)
    if not probes_ref or not mass_ref:
        no_teeth("reference csvs parsed empty")

    ours = {}
    print("| leg | t [s] | probes Ts 0/6.25/12.2 mm | T_est [K] | T_true [K] | bias [K] | m_s [kg] |")
    for item in args.leg:
        label, _, spec = item.partition("=")
        if ":" in spec:
            directory, _, dst = spec.partition(":")
            dx = float(dst)
        else:
            directory, dx = spec, 1.0e-3
        for t in times:
            got = pick(directory, t, args.tol)
            if got is None:
                continue
            stamp, path = got
            p3, te, tt, mass = field_row(path, dx, stamp, args.tol)
            print("| %s | %6.1f | %.1f/%.1f/%.1f | %7.2f | %7.2f | %+6.2f | %.6e |"
                  % (label, stamp, p3[0], p3[1], p3[2], te, tt, te - tt, mass))
            ours.setdefault(round(t / 1.0), []).append((label, stamp, te, mass))

    print("")
    print("| t [s] | ref probes | ref T_est | ref m_s | ref E [J] | our leg | our T_est | our E [J] | ref/our |")
    for t in times:
        key = round(t / 1.0)
        best = min(probes_ref, key=lambda v: abs(v[0] - t))
        if abs(best[0] - t) > args.tol:
            print("| %3.0f | - | - | - | - | - | - | - | - |" % t)
            continue
        p3r = [best[4], best[5], best[6]]
        ter = est_mean(p3r)
        mr = mass_ref.get(int(round(best[0])), float("nan"))
        er = CP * mr * (ter - 305.0)
        for label, stamp, te, mass in ours.get(key, []):
            eo = CP * mass * (te - 305.0)
            print("| %3.0f | %.1f/%.1f/%.1f | %7.2f | %.6e | %8.1f | %s | %7.2f | %8.1f | %.3f |"
                  % (t, p3r[0], p3r[1], p3r[2], ter, mr, er, label, te, eo, er / eo))
    return 0


if __name__ == "__main__":
    sys.exit(main())
