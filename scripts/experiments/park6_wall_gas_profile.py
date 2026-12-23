"""Gas temperature as a function of distance to the nearest heated wall, ax vs 3D park6 legs.

Role: the ax-vs-3D gap is already +8.8 K at the particle side of the wall-to-particle gas column at
t = 25 s (audit 5.16 item 5), i.e. before chemistry.  This probe bins *gas* cells (solid < 0.05) by
distance to the nearest wall instead of distance to the particle centre, so the shape of the column
(wall-adjacent value, where the two legs cross, how fast the difference grows away from the wall) is
read off directly.  Volume weighted (3D dx^3, ax ring 2*pi*r*dx*dz, R23).
Callers: manual, after both legs have dumped a checkpoint at the same time (README 8.109).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from park6_shell_profile import temperature

SOLID_FLOOR = 0.05
EDGES = np.arange(0.0, 0.0141, 0.001)


def wall_distance(fmt, shape, dx, z_band):
    """Distance from each cell centre to the nearest wall, and the mask of the axial band to keep.

    3D park6 is a box with four side walls (left/right/down/up) and flow through forward/back, so the
    nearest wall is the closer of the two x faces and the two y faces.  ax has one cylindrical wall at
    r = NR*dx (R29: cell centres sit at (i+0.5)*dx, the wall is the outer face).
    """
    if fmt == "3d":
        nx, ny, nz = shape
        x = (np.arange(nx) + 0.5) * dx
        y = (np.arange(ny) + 0.5) * dx
        dw = np.minimum(np.minimum(x, nx * dx - x)[:, None], np.minimum(y, ny * dx - y)[None, :])
        z = (np.arange(nz) + 0.5) * dx
        band = (z >= z_band[0] * nz * dx) & (z <= z_band[1] * nz * dx)
        return dw[:, :, None], band[None, None, :]
    ni, nj = shape
    r = (np.arange(ni) + 0.5) * dx
    dw = (ni * dx - r)[:, None]
    z = (np.arange(nj) + 0.5) * dx
    band = (z >= z_band[0] * nj * dx) & (z <= z_band[1] * nj * dx)
    return dw, band[None, :]


def volume(fmt, shape, dx):
    if fmt == "3d":
        return np.full(shape, dx ** 3)
    r = (np.arange(shape[0]) + 0.5) * dx
    return np.broadcast_to((2.0 * np.pi * r * dx * dx)[:, None], shape)


def load(path, fmt, dx, z_band=(0.35, 0.65)):
    """(distance to wall, gas temperature, volume) for the gas cells inside the axial band."""
    with np.load(path) as d:
        tg = temperature(np.asarray(d["TF_S"], dtype=np.float64))
        solid = np.asarray(d["solid"], dtype=np.float64)
    dw, band = wall_distance(fmt, tg.shape, dx, z_band)
    keep = (solid < SOLID_FLOOR) & band
    vol = np.broadcast_to(volume(fmt, tg.shape, dx), tg.shape)
    return np.broadcast_to(dw, tg.shape)[keep], tg[keep], vol[keep]


def profile(ax_rows, td_rows, edges=EDGES):
    """Volume-weighted gas temperature per wall-distance bin; NaN (and n = 0) when a leg misses the bin."""
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        row = []
        for dist, tg, vol in (ax_rows, td_rows):
            m = (dist >= lo) & (dist < hi)
            row.append((int(m.sum()),
                        float((tg[m] * vol[m]).sum() / vol[m].sum()) if np.any(m) else float("nan")))
        out.append((lo, row[0][0], row[0][1], row[1][0], row[1][1]))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ax-ckpt", default="runs/_axprobe/T783_ax150_eqdepth/ckpt")
    ap.add_argument("--td-ckpt", default="runs/park6_six/T783_3d150/ckpt")
    ap.add_argument("--dt", type=float, default=0.0025)
    ap.add_argument("--dx", type=float, default=1.0e-3)
    ap.add_argument("--t", type=float, default=150.0)
    ap.add_argument("--z-band", type=float, nargs=2, default=[0.35, 0.65])
    args = ap.parse_args(argv)

    frames = []
    for root in (args.ax_ckpt, args.td_ckpt):
        hit = None
        for path in sorted(Path(root).glob("step_*.npz"), reverse=True):
            with np.load(path) as d:
                if "tLattice" not in d.files:
                    continue
                if abs(float(np.asarray(d["tLattice"]).ravel()[0]) * args.dt - args.t) < 1.0e-6:
                    hit = path
                    break
        if hit is None:
            raise SystemExit("NO TEETH: %s has no checkpoint at t = %.3f s" % (root, args.t))
        frames.append(hit)

    a = load(frames[0], "ax", args.dx, tuple(args.z_band))
    d3 = load(frames[1], "3d", args.dx, tuple(args.z_band))
    if a[0].size == 0 or d3[0].size == 0:
        raise SystemExit("NO TEETH: one leg has no gas cell in the axial band")
    print("t = %.1f s, dx = %.4f mm, z band = %.2f-%.2f of the domain" % (args.t, args.dx * 1e3, args.z_band[0], args.z_band[1]))
    print("gas cells in band: ax %d, 3D %d" % (a[0].size, d3[0].size))
    print("")
    print("distance to nearest wall |   ax n |     Tg_ax |    3D n |     Tg_3D |    dTg")
    for lo, na, ta, n3, t3 in profile(a, d3):
        hi = lo + 0.001
        if np.isnan(ta) or np.isnan(t3):
            print("%2d-%2d mm           | %6d | %9s | %6d | %9s | %6s"
                  % (int(round(lo * 1e3)), int(round(hi * 1e3)), na, "--", n3, "--", "--"))
        else:
            print("%2d-%2d mm           | %6d | %9.2f | %6d | %9.2f | %+6.2f"
                  % (int(round(lo * 1e3)), int(round(hi * 1e3)), na, ta, n3, t3, t3 - ta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
