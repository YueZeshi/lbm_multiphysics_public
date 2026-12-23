"""Quantify how much the surface reading depends on the estimator, at a fixed frame.

Role: diagnostic tool (no verdicts).  Given one checkpoint frame it reports every
defensible way of answering "what is the particle surface temperature at t", and the
spread between them.  On a 1 mm grid the reference depth (0.5 mm, of3d meta.json) does
not coincide with any cell centre: it sits *inside* the pole column (first solid cell at
depth 0.2 mm) and *outside* the equator column (first solid cell at depth 0.7 mm), so the
0.5 mm value is interpolated on one meridian and extrapolated on another.

Estimators (same field, so the spread is pure definition):

  csv    TS_surface_point.csv written by the run sampler (nearest cell, int(round))
  point  equator row, nearest solid cell to r = 0.0122 m (design 8.24.1 primary)
  bin    mean solid TS over depth 0.40-0.60 mm, depth = R - |x - c| (R = 0.0127)
  eqcol  equator: linear extrapolation of the two nearest solid cells to 0.5 mm
  pole+  upper pole (z > cz): linear interpolation of the two nearest solid cells
  pole-  lower pole (z < cz): same

C-B3 uses surface minus centre, so with --centre-read/--ref-cent the tool also
reports the gradient each estimator implies and the worst |gradient error| over
the set - the quantity that decides whether C-B3's 30 K band is straddled.

Callers: human/agent forensics only; cited by audit 5.153.32 and design 8.27.
"""
import argparse
from pathlib import Path

import numpy as np

T_REF = 250.0
T_SCALE = 2050.0


def load_frame(path):
    d = np.load(path)
    ts = T_REF + T_SCALE * np.asarray(d["TS_S"], float)
    solid = np.asarray(d["solid"], float)
    return ts, solid


def csv_value(base, t, tol):
    p = Path(base) / "TS_surface_point.csv"
    if not p.exists():
        return None
    best = None
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("t"):
            continue
        parts = line.split(",")
        try:
            tt = float(parts[0])
        except ValueError:
            continue
        if abs(tt - t) <= tol and (best is None or abs(tt - t) < abs(best[0] - t)):
            best = (tt, float(parts[1]))
    return None if best is None else best[1]


def point_value(ts, solid, dx, cx, cy, cz, r_probe, ztol, dt, t):
    nx, ny, nz = ts.shape
    del dt, t
    iy = int(round(cy / dx - 0.5))
    best = None
    for iz in range(nz):
        zc = (iz + 0.5) * dx
        if abs(zc - cz) > ztol * dx:
            continue
        for i in range(nx):
            if solid[i, iy, iz] <= 1e-6:
                continue
            dist = abs((i + 0.5) * dx - cx)
            if best is None or abs(dist - r_probe) < abs(best[0] - r_probe):
                best = (dist, ts[i, iy, iz], i, iz)
    return best


def bin_value(ts, solid, dx, cx, cy, cz, radius, lo, hi):
    nx, ny, nz = ts.shape
    vals = []
    for iz in range(nz):
        for j in range(ny):
            for i in range(nx):
                if solid[i, j, iz] <= 1e-6:
                    continue
                d = radius - np.sqrt(((i + 0.5) * dx - cx) ** 2
                                     + ((j + 0.5) * dx - cy) ** 2
                                     + ((iz + 0.5) * dx - cz) ** 2)
                if lo <= d <= hi:
                    vals.append(ts[i, j, iz])
    return (float(np.mean(vals)), len(vals)) if vals else (None, 0)


def nearest_two(pairs, target):
    pairs = sorted([p for p in pairs if p[0] >= 0.0])
    if len(pairs) < 2:
        return None, None
    a, b = pairs[0], pairs[1]
    grad = (b[1] - a[1]) / (b[0] - a[0])
    return a[1] + grad * (target - a[0]), grad


def pole_column(ts, solid, dx, cx, cy, cz, radius, sign, target):
    nx, ny, nz = ts.shape
    ix, iy = int(round(cx / dx - 0.5)), int(round(cy / dx - 0.5))
    pairs = []
    for iz in range(nz):
        zc = (iz + 0.5) * dx
        if sign > 0 and zc < cz:
            continue
        if sign < 0 and zc >= cz:
            continue
        if solid[ix, iy, iz] <= 1e-6:
            continue
        pairs.append((radius - abs(zc - cz), ts[ix, iy, iz]))
    return nearest_two(pairs, target)


def equator_column(ts, solid, dx, cx, cy, cz, radius, sign, target):
    nx, ny, nz = ts.shape
    iy = int(round(cy / dx - 0.5))
    iz = int(round(cz / dx - 0.5))
    pairs = []
    for i in range(nx):
        xc = (i + 0.5) * dx
        if sign > 0 and xc < cx:
            continue
        if sign < 0 and xc >= cx:
            continue
        if solid[i, iy, iz] <= 1e-6:
            continue
        pairs.append((radius - abs(xc - cx), ts[i, iy, iz]))
    return nearest_two(pairs, target)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--leg", required=True, help="label=dir:fmt:dx:dt (label only)")
    ap.add_argument("--npz", required=True)
    ap.add_argument("--time", type=float, required=True, help="physical time of the frame")
    ap.add_argument("--sampling", default=None, help="dir holding TS_surface_point.csv")
    ap.add_argument("--radius", type=float, default=0.0127)
    ap.add_argument("--probe-r", type=float, default=0.0122)
    ap.add_argument("--centre", type=float, nargs=3, default=[0.0265, 0.0265, 0.150])
    ap.add_argument("--dx", type=float, default=1.0e-3)
    ap.add_argument("--target", type=float, default=5.0e-4)
    ap.add_argument("--ref", type=float, default=None, help="reference Ts at this time [K]")
    ap.add_argument("--surface-k", type=float, default=20.0, help="C-B1 surface band [K]")
    ap.add_argument("--centre-read", type=float, default=None,
                    help="our centre temperature at the same time [K] (TM_center CSV)")
    ap.add_argument("--ref-cent", type=float, default=None, help="reference centre temperature [K]")
    ap.add_argument("--gradient-k", type=float, default=30.0, help="C-B3 gradient band [K]")
    ap.add_argument("--tol", type=float, default=0.8)
    args = ap.parse_args(argv)

    ts, solid = load_frame(args.npz)
    cx, cy, cz = args.centre
    print("leg %s  frame %s  t=%.2f s  radius %.4f m  target depth %.2f mm"
          % (args.leg, Path(args.npz).name, args.time, args.radius, args.target * 1e3))
    rows = []
    c = csv_value(args.sampling, args.time, args.tol) if args.sampling else None
    rows.append(("csv   ", c, "sampler nearest cell"))
    p = point_value(ts, solid, args.dx, cx, cy, cz, args.probe_r, 0.6, 0.0, 0.0)
    rows.append(("point ", None if p is None else p[1],
                 "equator nearest to r=%.4f (cell i=%s)" % (args.probe_r, None if p is None else p[2])))
    b, n = bin_value(ts, solid, args.dx, cx, cy, cz, args.radius,
                     args.target - 1e-4, args.target + 1e-4)
    rows.append(("bin   ", b, "depth %.2f-%.2f mm, n=%d" % ((args.target - 1e-4) * 1e3,
                                                            (args.target + 1e-4) * 1e3, n)))
    e, eg = equator_column(ts, solid, args.dx, cx, cy, cz, args.radius, +1, args.target)
    rows.append(("eqcol ", e, "" if eg is None else "equator extrap, grad %.1f K/mm" % (eg * 1e-3)))
    hp, hg = pole_column(ts, solid, args.dx, cx, cy, cz, args.radius, +1, args.target)
    rows.append(("pole+ ", hp, "" if hg is None else "upper pole interp, grad %.1f K/mm" % (hg * 1e-3)))
    lp, lg = pole_column(ts, solid, args.dx, cx, cy, cz, args.radius, -1, args.target)
    rows.append(("pole- ", lp, "" if lg is None else "lower pole interp, grad %.1f K/mm" % (lg * 1e-3)))

    vals = [r[1] for r in rows if r[1] is not None]
    for name, v, note in rows:
        if v is None:
            print("  %s %8s  %s" % (name, "-", note))
        elif args.ref is not None:
            print("  %s %8.2f K  (ref %+.2f)  %s" % (name, v, v - args.ref, note))
        else:
            print("  %s %8.2f K  %s" % (name, v, note))
    if len(vals) >= 2:
        print("  spread: %.2f K  [min %.2f, max %.2f] over %d estimators"
              % (max(vals) - min(vals), min(vals), max(vals), len(vals)))
        if args.ref is not None:
            devs = [abs(v - args.ref) for v in vals]
            verdict = ("PASS" if max(devs) <= args.surface_k
                       else "FAIL" if min(devs) > args.surface_k else "INCONCLUSIVE")
            print("  |dev| range: %.2f .. %.2f K  band %.1f K  => %s"
                  % (min(devs), max(devs), args.surface_k, verdict))
    if args.centre_read is not None and args.ref_cent is not None and args.ref is not None:
        ref_grad = args.ref - args.ref_cent
        grads = [(name, v - args.centre_read) for name, v, _n in rows if v is not None]
        print("  gradient (= surface - centre %.2f K; reference gradient %.2f K):"
              % (args.centre_read, ref_grad))
        for name, g in grads:
            print("    %s %8.2f K  (d %+.2f)" % (name, g, g - ref_grad))
        if grads:
            dmax = max(abs(g - ref_grad) for _n, g in grads)
            verdict = ("PASS" if dmax <= args.gradient_k else
                       "FAIL" if min(abs(g - ref_grad) for _n, g in grads) > args.gradient_k
                       else "INCONCLUSIVE")
            print("  |d gradient| max %.2f K over %d estimators  band %.1f K  => %s"
                  % (dmax, len(grads), args.gradient_k, verdict))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
