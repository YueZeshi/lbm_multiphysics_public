"""Gas-solid temperature gap by radial shell (the OI-47 observable).

Role:
    Reads checkpoint frames and reports, per radial shell, the solid-weighted mean of
    Ts and Tg and their gap. The reference keeps a 12-16 K gap at r=6.25 mm (audit 5.147.8)
    while our legs sit at 1-2 K, so this is the quantity that OI-47 and design 8.19 turn on.
Callers:
    scripts/experiments/o47_judge.py, and the operator. Design: docs/design/acceptance_rescoping_2026-11-23.md
    section 8.19; audit: docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md section 5.147.8.
"""
import argparse
import glob
import os
import sys

import numpy as np

V_REF = 250.0
V_SCALE = 2050.0


def no_teeth(msg):
    print("NO TEETH: " + msg)
    sys.exit(2)


def frames(directory):
    return sorted(p for p in glob.glob(os.path.join(directory, "step_*.npz"))
                  if not p.endswith(".tmp.npz"))


def pick(directory, time, tol):
    best = None
    for path in frames(directory):
        with np.load(path) as d:
            t = float(d["t"])
        if best is None or abs(t - time) < abs(best[0] - time):
            best = (t, path)
    if best is None:
        return None
    if abs(best[0] - time) > tol:
        return None
    return best


def shell_table(path, fmt, dx, dt, centre, radii, radius_max):
    with np.load(path) as d:
        sol = np.asarray(d["solid"], float)
        ts = V_REF + V_SCALE * np.asarray(d["TS_S"], float)
        tf = V_REF + V_SCALE * np.asarray(d["TF_S"], float)
    if fmt == "ax":
        nr, nz = sol.shape
        r = (np.arange(nr) + 0.5) * dx
        z = centre[1]
        rr, zz = np.meshgrid(r, (np.arange(nz) + 0.5) * dx, indexing="ij")
        dist = np.sqrt(rr ** 2 + (zz - z) ** 2)
        vol = 2.0 * np.pi * rr * dx * dx
    else:
        nx, ny, nz = sol.shape
        xs = (np.arange(nx) + 0.5) * dx
        ys = (np.arange(ny) + 0.5) * dx
        zs = (np.arange(nz) + 0.5) * dx
        gx, gy, gz = np.meshgrid(xs - centre[0], ys - centre[1], zs - centre[2], indexing="ij")
        dist = np.sqrt(gx ** 2 + gy ** 2 + gz ** 2)
        vol = np.full(sol.shape, dx ** 3)
    mask = (sol > 1e-6) & (dist <= radius_max)
    out = []
    edges = list(radii) + [radius_max]
    for lo, hi in zip(edges, edges[1:]):
        sel = mask & (dist >= lo) & (dist < hi)
        n = int(sel.sum())
        if n == 0:
            out.append((lo, hi, 0, 0.0, 0.0, 0.0, 0.0))
            continue
        w = vol[sel]
        ts_m = float((ts[sel] * w).sum() / w.sum())
        tf_m = float((tf[sel] * w).sum() / w.sum())
        out.append((lo, hi, n, float(vol[sel].sum()), ts_m, tf_m, ts_m - tf_m))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--leg", action="append", required=True,
                    help="LABEL=DIR:3d|ax:DX:DT[:CENTRE_X,CENTRE_Y,CENTRE_Z]")
    ap.add_argument("--time", type=float, default=150.0)
    ap.add_argument("--tol", type=float, default=1.0)
    ap.add_argument("--radius", type=float, default=0.0127)
    ap.add_argument("--radii", default="0,0.004,0.008,0.0127")
    args = ap.parse_args(argv)
    radii = [float(x) for x in args.radii.split(",")]

    for item in args.leg:
        label, _, spec = item.partition("=")
        parts = spec.rsplit(":", 4)
        if len(parts) < 4:
            no_teeth("--leg wants LABEL=DIR:3d|ax:DX:DT[:CENTRE]")
        directory, fmt = parts[0], parts[1]
        dx, dt = float(parts[2]), float(parts[3])
        centre = (0.0265, 0.0265, 0.150)
        if len(parts) == 5:
            centre = tuple(float(v) for v in parts[4].split(","))
        got = pick(directory, args.time, args.tol)
        if got is None:
            no_teeth("no frame within %.1f s of %.1f s in %s" % (args.tol, args.time, directory))
        t, path = got
        print("LEG %s  %s  frame %s  t=%.3f s" % (label, directory, os.path.basename(path), t))
        print("  %-16s %8s %12s %10s %10s %9s" % ("shell [mm]", "cells", "volume [m3]", "Ts [K]", "Tg [K]", "Ts-Tg"))
        rows = shell_table(path, fmt, dx, dt, centre, radii, args.radius)
        for lo, hi, n, vol, ts_m, tf_m, gap in rows:
            print("  %6.1f-%-7.1f %8d %12.4e %10.3f %10.3f %+9.3f"
                  % (1e3 * lo, 1e3 * hi, n, vol, ts_m, tf_m, gap))
    return 0


if __name__ == "__main__":
    sys.exit(main())
