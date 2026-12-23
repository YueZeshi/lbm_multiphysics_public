"""Surface temperature at an equatorial annulus under three estimators.

Role:
    Prints eq_point (nearest solid cell to r = 12.2 mm in the equatorial plane, the
    design 8.24.1 analogue of the OpenFOAM probe), eq_bin (the same annulus averaged
    with 0 <= depth < 0.75 mm and rhos weights) and pole_csv (the TS_surface_point
    sampling point, which sits on the z-axis pole at depth 0.200 mm) for one leg at
    the requested times.  The three differ by up to 23.6 K on a theta-asymmetric
    field, so a surface reading without its estimator is ambiguous (audit 5.153.41).

Callers:
    operator (acceptance work, audit 5.153); imported by nothing.
"""
import csv
import io
import sys
from pathlib import Path

import numpy as np

V_REF, V_SCALE = 250.0, 2050.0
CENTRE = (0.0265, 0.0265, 0.150)
RADIUS = 0.0127


def find_frame(ck, t, dt):
    step = int(round(t / dt))
    p = Path(ck) / ("step_%07d.npz" % step)
    if not p.exists():
        return None, step
    return p, step


def eq_point(sol, ts, k, dx):
    nx, ny, _ = sol.shape
    xs = (np.arange(nx) + 0.5) * dx
    ys = (np.arange(ny) + 0.5) * dx
    want = 0.0122
    best = None
    for i in range(nx):
        for j in range(ny):
            if sol[i, j, k] <= 0.0:
                continue
            dist = np.hypot(xs[i] - CENTRE[0], ys[j] - CENTRE[1])
            if best is None or abs(dist - want) < best[0]:
                best = (abs(dist - want), ts[i, j, k], dist)
    return best[1], best[2]


def main(argv):
    ck, dx, dt = argv[1], float(argv[2]), float(argv[3])
    times = [float(v) for v in argv[4:]]
    csvp = Path(ck).parent / "T783" / "TS_surface_point.csv"
    rows = {}
    if csvp.exists():
        for row in csv.reader(io.open(csvp, encoding="utf-8")):
            try:
                rows[round(float(row[0]), 6)] = float(row[1])
            except (ValueError, IndexError):
                continue
    print("leg %s  csv=%s" % (ck, csvp if csvp.exists() else "MISSING"))
    print("%6s %10s %10s %10s" % ("t", "eq_point", "eq_bin", "pole_csv"))
    for t in times:
        path, step = find_frame(ck, t, dt)
        if path is None:
            print("%6.1f %10s %10s %10.2f" % (t, "no-frame", "no-frame", rows.get(round(t, 6), float("nan"))))
            continue
        with np.load(path) as d:
            sol = np.asarray(d["solid"], dtype=float)
            ts = V_REF + V_SCALE * np.asarray(d["TS_S"], dtype=float)
            rhos = np.asarray(d["rhos"], dtype=float)
        nx, ny, nz = sol.shape
        xs = (np.arange(nx) + 0.5) * dx
        ys = (np.arange(ny) + 0.5) * dx
        zs = (np.arange(nz) + 0.5) * dx
        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
        r = np.sqrt((gx - CENTRE[0]) ** 2 + (gy - CENTRE[1]) ** 2 + (gz - CENTRE[2]) ** 2)
        depth = RADIUS - r
        k = int(round(CENTRE[2] / dx - 0.5))
        pt, dist = eq_point(sol, ts, k, dx)
        m = (sol > 0) & (depth >= 0.0) & (depth < 0.75e-3) & (np.abs(gz - CENTRE[2]) <= 1.5 * dx)
        w = rhos[m]
        b = float((ts[m] * w).sum() / w.sum()) if m.any() else float("nan")
        print("%6.1f %10.2f %10.2f %10.2f" % (t, pt, b, rows.get(round(t, 6), float("nan"))))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
