"""Role: azimuth-resolved surface temperature of one 3D leg at a fixed depth band.

Callers: operator CLI (acceptance reviews); reads the same `solid` / `TS_S` fields and
the same nearest-cell probe rule as `ref_energy_like_for_like.probes`, so the reported
azimuthal spread can be compared with the single-azimuth reading that `cb_judge`
takes as its primary surface convention (design 8.24.1).

Why: our domain is a square prism (53 x 53 x 300 mm) while the reference is an
axisymmetric O-grid cylinder, so a single-azimuth probe is not a like-for-like
measure of "the surface temperature" unless the azimuthal spread is small.
"""
import argparse
from pathlib import Path

import numpy as np

V_REF = 250.0
V_SCALE = 2050.0


def load_frame(path):
    with np.load(path) as d:
        sol = np.asarray(d["solid"], dtype=np.float64)
        ts = V_REF + V_SCALE * np.asarray(d["TS_S"], dtype=np.float64)
    return sol, ts


def nearest_cell(sol, ts, k, dx, centre, want):
    nx, ny, _ = sol.shape
    xs = (np.arange(nx) + 0.5) * dx
    ys = (np.arange(ny) + 0.5) * dx
    best = None
    for i in range(nx):
        for j in range(ny):
            if sol[i, j, k] <= 0.0:
                continue
            dist = np.hypot(xs[i] - centre[0], ys[j] - centre[1])
            if best is None or abs(dist - want) < best[0]:
                best = (abs(dist - want), float(ts[i, j, k]), i, j, dist)
    return best


def azimuth_profile(sol, ts, dx, centre, radius, depth, half, naz):
    nx, ny, nz = sol.shape
    xs = (np.arange(nx) + 0.5) * dx - centre[0]
    ys = (np.arange(ny) + 0.5) * dx - centre[1]
    zs = (np.arange(nz) + 0.5) * dx - centre[2]
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    R = np.sqrt(X * X + Y * Y + Z * Z)
    dep = radius - R
    sel = (sol > 0.0) & (dep >= depth - half) & (dep <= depth + half)
    if not sel.any():
        return None
    ang = np.degrees(np.arctan2(Y, X)) % 360.0
    sector = np.minimum((ang / (360.0 / naz)).astype(int), naz - 1)
    w = sel.astype(np.float64)
    out = []
    for s in range(naz):
        m = sel & (sector == s)
        if not m.any():
            out.append((s, 0, float("nan")))
            continue
        out.append((s, int(m.sum()), float((ts[m] * w[m]).sum() / w[m].sum())))
    tot = float((ts[sel] * w[sel]).sum() / w[sel].sum())
    vals = [v for (_s, n, v) in out if n > 0]
    return dict(all=tot, cells=int(sel.sum()), sectors=out,
                lo=min(vals), hi=max(vals), spread=max(vals) - min(vals))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--leg", action="append", required=True, help="LABEL=DIR (DIR holds ckpt frames)")
    ap.add_argument("--frame", default="step_0020000.npz", help="frame file name or step_XXXXXXX.npz")
    ap.add_argument("--dx", type=float, default=1.0e-3)
    ap.add_argument("--radius", type=float, default=0.0127)
    ap.add_argument("--centre", type=float, nargs=3, default=[0.0265, 0.0265, 0.150])
    ap.add_argument("--depth", type=float, default=5.0e-4)
    ap.add_argument("--half", type=float, default=1.0e-4)
    ap.add_argument("--naz", type=int, default=12)
    args = ap.parse_args(argv)

    print("depth band %.2f +/- %.2f mm, %d sectors, dx %.2f mm"
          % (args.depth * 1e3, args.half * 1e3, args.naz, args.dx * 1e3))
    for item in args.leg:
        label, d = item.split("=", 1)
        p = Path(d) / args.frame
        if not p.exists():
            cand = sorted((Path(d) / "ckpt").glob("step_*.npz"))
            if not cand:
                print("%s: no frame" % label)
                continue
            p = cand[-1]
        sol, ts = load_frame(p)
        nx, ny, _nz = sol.shape
        k = int(round(args.centre[2] / args.dx - 0.5))
        best = nearest_cell(sol, ts, k, args.dx, args.centre, args.radius - args.depth)
        prof = azimuth_profile(sol, ts, args.dx, args.centre, args.radius, args.depth, args.half, args.naz)
        if prof is None:
            print("%s: empty band" % label)
            continue
        print()
        print("%s  frame=%s  grid=%dx%dx%d" % (label, p.name, nx, ny, sol.shape[2]))
        print("  band mean (all azimuths) %.2f K over %d cells" % (prof["all"], prof["cells"]))
        print("  sector means: " + "  ".join("%d:%.1f(%d)" % (s, v, n) for (s, n, v) in prof["sectors"]))
        print("  spread: min %.2f max %.2f  range %.2f K" % (prof["lo"], prof["hi"], prof["spread"]))
        if best is not None:
            _err, tval, i, j, dist = best
            ang = np.degrees(np.arctan2((j + 0.5) * args.dx - args.centre[1],
                                        (i + 0.5) * args.dx - args.centre[0])) % 360.0
            print("  raster probe: cell (%d,%d) r=%.3f mm  T=%.2f K  azimuth=%.1f deg  d(band)=%+.2f K"
                  % (i, j, dist * 1e3, tval, ang, tval - prof["all"]))


if __name__ == "__main__":
    main()