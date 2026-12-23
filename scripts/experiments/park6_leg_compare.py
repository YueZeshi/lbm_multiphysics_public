"""Same-depth ax-vs-3D comparison of the park6 twins (gas and solid temperature).

The two legs are different geometries, so a cell-by-cell or plane-average comparison is
meaningless (L19: the 3D box has four hot walls, the ax leg one tube wall).  The only
fair cut is by distance from the particle CENTRE, which both legs share -- the particle
is the same physical sphere (R = 12.7 mm) in both.

Usage:
    python scripts/experiments/park6_leg_compare.py --t 25 [--t3d DIR] [--tax DIR]
"""

import argparse
import glob
import os

import numpy as np

DX = 0.001
V_REF = 250.0
V_SCALE = 2050.0
R_PART = 0.0127
BINS = [(0.0, 12.7), (12.7, 13.5), (13.5, 15.0), (15.0, 17.0), (17.0, 20.0), (20.0, 27.0)]


def pick(root, t):
    files = sorted(glob.glob(os.path.join(root, "ckpt", "*.npz")) +
                   glob.glob(os.path.join(root, "*.npz")))
    best = None
    for f in files:
        d = np.load(f, allow_pickle=False)
        tt = float(np.asarray(d["t"], dtype=np.float64).ravel()[0])
        if best is None or abs(tt - t) < abs(best[0] - t):
            best = (tt, f)
    if best is None:
        raise SystemExit("no checkpoints under %s" % root)
    return best[0], best[1]


def fields(path):
    d = np.load(path, allow_pickle=False)
    Tf = V_REF + np.asarray(d["TF_S"], dtype=np.float64) * V_SCALE
    Ts = V_REF + np.asarray(d["TS_S"], dtype=np.float64) * V_SCALE
    solid = np.asarray(d["solid"], dtype=np.float64)
    wood = np.asarray(d["specie_wood_S"], dtype=np.float64)
    return Tf, Ts, solid, wood


def distance(shape):
    if len(shape) == 3:
        nx, ny, nz = shape
        x = (np.arange(nx) + 0.5) * DX
        y = (np.arange(ny) + 0.5) * DX
        z = (np.arange(nz) + 0.5) * DX
        zc = 0.5 * (DX * (nz - 1))
        X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
        return np.sqrt((X - X.mean()) ** 2 + (Y - Y.mean()) ** 2 + (Z - zc) ** 2)
    nr, nz = shape
    r = (np.arange(nr) + 0.5) * DX
    z = (np.arange(nz) + 0.5) * DX
    zc = 0.5 * (DX * (nz - 1))
    return np.sqrt(r[:, None] ** 2 + (z[None, :] - zc) ** 2)


def leg(root, t):
    tt, path = pick(root, t)
    Tf, Ts, solid, wood = fields(path)
    D = distance(Tf.shape)
    gas = solid <= 0.0
    part = solid > 0.0
    return dict(t=tt, D=D, Tf=Tf, Ts=Ts, solid=solid, wood=wood, gas=gas, part=part,
                path=path)


def stats(a, b):
    print("%8s | %-28s | %-28s | %s" % ("r[mm]", "3D  Tf mean / n", "ax  Tf mean / n", "dTf"))
    for lo, hi in BINS:
        m3 = a["gas"] & (a["D"] >= lo * 1e-3) & (a["D"] < hi * 1e-3)
        ma = b["gas"] & (b["D"] >= lo * 1e-3) & (b["D"] < hi * 1e-3)
        if m3.sum() == 0 or ma.sum() == 0:
            continue
        t3 = float(a["Tf"][m3].mean())
        ta = float(b["Tf"][ma].mean())
        print("%6.1f-%-4.1f | %12.3f / %8d      | %12.3f / %8d      | %+8.3f" %
              (lo, hi, t3, int(m3.sum()), ta, int(ma.sum()), t3 - ta))
    print("")
    for nm, key in (("Ts particle", "Ts"),):
        v3 = a[key][a["part"]]
        va = b[key][b["part"]]
        print("%-14s 3D mean %8.3f  p10 %8.3f  p90 %8.3f | ax mean %8.3f  p10 %8.3f  p90 %8.3f"
              % (nm, v3.mean(), np.percentile(v3, 10), np.percentile(v3, 90),
                 va.mean(), np.percentile(va, 10), np.percentile(va, 90)))
    w3 = float(a["wood"][a["part"]].sum())
    wa = float(b["wood"][b["part"]].sum())
    print("%-14s 3D %8.4f | ax %8.4f" % ("sum wood_S", w3, wa))
    print("")
    print("t_3d=%.2f s  t_ax=%.2f s" % (a["t"], b["t"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t", type=float, default=25.0)
    ap.add_argument("--t3d", default="runs/park6_six/T783_3d150")
    ap.add_argument("--tax", default="runs/_axprobe/T783_ax150ck")
    args = ap.parse_args()
    a = leg(args.t3d, args.t)
    b = leg(args.tax, args.t)
    stats(a, b)


if __name__ == "__main__":
    main()
