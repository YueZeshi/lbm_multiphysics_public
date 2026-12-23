"""Role: split the solid-temperature mean into particle and container-wall shares.

Callers: none (standalone diagnostic); referenced by
    docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md section 5.113. Reads checkpoint
    frames only; never mutates a leg.

The domain-wide solid mean also contains the enclosure solid that the park6 3D case fills
outside the wood particle (1.5 % of the solid volume at 1.0 mm, 1.4 % at 0.80 mm). That
sliver is 70 K hotter than the bed, so the all-cell mean is not the particle mean. This tool
reports all / particle / wall separately, volume weighted.

The sphere centre is absolute (--centre X Y Z). An earlier revision derived it from the
domain top face and put it one radius too low, which made the particle look like 36 % of the
solid; the corrected centre is geometry.wood_particle.center = [0.0265, 0.0265, 0.150] and
the particle carries 98.5 % of the solid volume.
"""
import argparse
import os
import sys

import numpy as np

VREF, VSCALE = 250.0, 2050.0
CENTRE_DEFAULT = (0.0265, 0.0265, 0.150)
RADIUS_DEFAULT = 0.0127


def frame(directory, want_t=None, tol=0.6):
    """Return the latest frame, or the one nearest want_t inside tol seconds."""
    best = None
    for name in sorted(os.listdir(directory)):
        if not name.endswith(".npz") or name.endswith(".tmp.npz"):
            continue
        step = int(name.split("_")[1].split(".")[0])
        if best is None or step > best[0]:
            best = (step, name)
    if best is None:
        return None
    path = os.path.join(directory, best[1])
    if want_t is None:
        return path
    cand = None
    for name in sorted(os.listdir(directory)):
        if not name.endswith(".npz") or name.endswith(".tmp.npz"):
            continue
        p = os.path.join(directory, name)
        t = float(np.asarray(np.load(p)["t"]).ravel()[0])
        if cand is None or abs(t - want_t) < abs(cand[0] - want_t):
            cand = (t, p)
    if cand is None or abs(cand[0] - want_t) > tol:
        return None
    return cand[1]


def geometry(shape, fmt, dx, centre):
    """Return (radial distance from the particle centre, cell volume) on the frame grid."""
    cx, cy, cz = centre
    if fmt == "3d":
        nx, ny, nz = shape
        xs = (np.arange(nx) + 0.5) * dx
        ys = (np.arange(ny) + 0.5) * dx
        zs = (np.arange(nz) + 0.5) * dx
        grid_x, grid_y, grid_z = np.meshgrid(xs, ys, zs, indexing="ij")
        r = np.sqrt((grid_x - cx) ** 2 + (grid_y - cy) ** 2 + (grid_z - cz) ** 2)
        return r, np.full(shape, dx ** 3)
    nr, nz = shape
    rr = (np.arange(nr) + 0.5) * dx
    zs = (np.arange(nz) + 0.5) * dx
    grid_z = np.broadcast_to(zs[None, :], (nr, nz))
    r = np.sqrt(rr[:, None] ** 2 + (grid_z - cz) ** 2)
    vol = (2.0 * np.pi * rr * dx * dx)[:, None] * np.ones((1, nz))
    return r, vol


def leg_stats(label, directory, fmt, dx, radius, centre, want_t, tol):
    path = frame(directory, want_t, tol)
    if path is None:
        print("NO TEETH: no frame for %s within %.1f s of %s" % (label, tol, want_t))
        return None
    data = np.load(path)
    solid = np.asarray(data["solid"], dtype=float)
    temp = VREF + VSCALE * np.asarray(data["TS_S"], dtype=float)
    t = float(np.asarray(data["t"]).ravel()[0])
    r, vol = geometry(solid.shape, fmt, dx, centre)
    live = solid > 1e-6
    if not live.any():
        print("NO TEETH: %s has no solid cell" % label)
        return None
    weight = solid * vol
    total = float(weight[live].sum())
    rows = {"all": live, "particle": live & (r <= radius), "wall": live & (r > radius)}
    out = {"label": label, "t": t, "cells": int(live.sum()), "volume": total}
    print("%-6s t=%9.4f s cells=%6d V_all=%.4e m3" % (label, t, out["cells"], total))
    for name, sel in rows.items():
        if not sel.any():
            print("   %-8s n=0" % name)
            continue
        w = weight[sel]
        mean = float((temp[sel] * w).sum() / w.sum())
        out[name] = (float(w.sum()), float(w.sum() / total), mean)
        print("   %-8s n=%6d V=%.4e share=%.4f Ts=%8.4f K  Tmin=%8.2f  Tmax=%8.2f"
              % (name, int(sel.sum()), float(w.sum()), float(w.sum() / total), mean,
                 float(temp[sel].min()), float(temp[sel].max())))
    return out


def parse_leg(text):
    label, rest = text.split("=", 1)
    parts = rest.split(":")
    if len(parts) != 3:
        raise SystemExit("bad --leg %r, want LABEL=DIR:FMT:DX" % text)
    directory, fmt, dx = parts
    if fmt not in ("3d", "ax"):
        raise SystemExit("bad --leg %r: FMT must be 3d or ax" % text)
    return label, directory, fmt, float(dx)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--leg", action="append", required=True, metavar="LABEL=DIR:FMT:DX")
    ap.add_argument("--time", type=float, default=None, help="target physical time")
    ap.add_argument("--tol", type=float, default=0.6, help="frame tolerance in seconds")
    ap.add_argument("--radius", type=float, default=RADIUS_DEFAULT,
                    help="particle radius [m] (default: the park6 wood_particle radius)")
    ap.add_argument("--centre", type=float, nargs=3, default=list(CENTRE_DEFAULT),
                    metavar=("X", "Y", "Z"),
                    help="absolute sphere centre [m] (default: geometry.wood_particle.center)")
    args = ap.parse_args(argv)
    stats = []
    for spec in args.leg:
        label, directory, fmt, dx = parse_leg(spec)
        if not os.path.isdir(directory):
            print("NO TEETH: %s is not a directory" % directory)
            return 2
        item = leg_stats(label, directory, fmt, dx, args.radius, tuple(args.centre),
                         args.time, args.tol)
        if item is None:
            return 2
        stats.append(item)
    if len(stats) == 2 and "particle" in stats[0] and "particle" in stats[1]:
        for name in ("particle", "wall", "all"):
            first, second = stats[0].get(name), stats[1].get(name)
            if first is None or second is None:
                continue
            print("DELTA %-8s %s - %s = %+8.4f K"
                  % (name, stats[1]["label"], stats[0]["label"], second[2] - first[2]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
