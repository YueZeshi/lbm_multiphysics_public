"""Track how the ax-vs-3D park6 gap is born in time and in depth, before chemistry can act.

Role: for every checkpoint frame shared by an ax leg and a 3D leg, bin solid cells by distance to the
particle centre and print dTs / dTg per bin, so a gap that is already +14 K at t=25 s (X = 0) cannot be
blamed on ignition amplifying a sub-K seed (audit 5.16, replaces the 'ignition amplification' reading of
audit 5.14). Bin means are volume weighted (3D cell volume dx^3, ax ring volume 2*pi*r*dx*dz, R23), which
the earlier park6_shell_profile.py report did not do.
Callers: manual, after both legs have dumped checkpoints at the same set of times (README 8.108).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from park6_shell_profile import temperature

EDGES = np.arange(0.0, 0.0141, 0.001)
GAS_EDGES = np.arange(0.013, 0.0281, 0.001)
SOLID_FLOOR = 0.05


def load_3d(path, dx, centre):
    with np.load(path) as d:
        ts = temperature(np.asarray(d["TS_S"], dtype=np.float64))
        tf = temperature(np.asarray(d["TF_S"], dtype=np.float64))
        solid = np.asarray(d["solid"], dtype=np.float64)
        wood = np.asarray(d["specie_wood_S"], dtype=np.float64) if "specie_wood_S" in d.files else None
    nx, ny, nz = ts.shape
    x = (np.arange(nx) + 0.5) * dx
    y = (np.arange(ny) + 0.5) * dx
    z = (np.arange(nz) + 0.5) * dx
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    dist = np.sqrt((X - centre[0]) ** 2 + (Y - centre[1]) ** 2 + (Z - centre[2]) ** 2)
    keep = solid >= SOLID_FLOOR
    vol = np.full(ts.shape, dx ** 3)
    return dist[keep], ts[keep], tf[keep], vol[keep], None if wood is None else wood[keep]


def load_ax(path, dx, centre_z):
    with np.load(path) as d:
        ts = temperature(np.asarray(d["TS_S"], dtype=np.float64))
        tf = temperature(np.asarray(d["TF_S"], dtype=np.float64))
        solid = np.asarray(d["solid"], dtype=np.float64)
        wood = np.asarray(d["specie_wood_S"], dtype=np.float64) if "specie_wood_S" in d.files else None
    ni, nj = ts.shape
    r = (np.arange(ni) + 0.5) * dx
    z = (np.arange(nj) + 0.5) * dx
    R, Z = np.meshgrid(r, z, indexing="ij")
    dist = np.sqrt(R ** 2 + (Z - centre_z) ** 2)
    keep = solid >= SOLID_FLOOR
    vol = (2.0 * np.pi * R * dx * dx)
    return dist[keep], ts[keep], tf[keep], vol[keep], None if wood is None else wood[keep]


def load_gas(path, fmt, dx, centre):
    """Gas cells only (solid < SOLID_FLOOR) -- the annulus around the particle.

    The shell gap is already visible at t = 25 s, i.e. before chemistry, so the question is whether it
    is born inside the particle or in the gas around it.  This loader answers that by keeping the cells
    the particle does not occupy.
    """
    with np.load(path) as d:
        tf = temperature(np.asarray(d["TF_S"], dtype=np.float64))
        solid = np.asarray(d["solid"], dtype=np.float64)
    if fmt == "3d":
        nx, ny, nz = tf.shape
        x = (np.arange(nx) + 0.5) * dx
        y = (np.arange(ny) + 0.5) * dx
        z = (np.arange(nz) + 0.5) * dx
        dist = np.sqrt((x[:, None, None] - centre[0]) ** 2 + (y[None, :, None] - centre[1]) ** 2
                    + (z[None, None, :] - centre[2]) ** 2)
        vol = np.full(tf.shape, dx ** 3)
    else:
        ni, nj = tf.shape
        r = (np.arange(ni) + 0.5) * dx
        z = (np.arange(nj) + 0.5) * dx
        dist = np.sqrt(r[:, None] ** 2 + (z[None, :] - centre) ** 2)
        vol = np.broadcast_to((2.0 * np.pi * r * dx * dx)[:, None], tf.shape)
    keep = solid < SOLID_FLOOR
    return dist[keep], tf[keep], vol[keep]


def outside_profile(ax_rows, td_rows, edges=GAS_EDGES):
    """Volume-weighted gas temperature per annulus bin; NaN when a leg has no cell in the bin."""
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        row = []
        for dist, tg, vol in (ax_rows, td_rows):
            m = (dist >= lo) & (dist < hi)
            row.append(float((tg[m] * vol[m]).sum() / vol[m].sum()) if np.any(m) else float("nan"))
        out.append((lo, row[0], row[1]))
    return out


def bin_means(dist, ts, tf, vol, edges=EDGES):
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (dist >= lo) & (dist < hi)
        if not np.any(m):
            out.append((lo, 0, float("nan"), float("nan"), float("nan"), 0.0))
            continue
        w = vol[m]
        out.append((lo, int(m.sum()), float((ts[m] * w).sum() / w.sum()),
                    float((tf[m] * w).sum() / w.sum()), float(w.sum()), float(ts[m].mean())))
    return out


def conversion(dist, wood, vol, m0):
    if wood is None:
        return float("nan")
    return 100.0 * (1.0 - float((wood * vol).sum()) / m0)


def load_speed(path, fmt, dx, centre=None, centre_z=None):
    with np.load(path) as d:
        v = np.asarray(d["v"], dtype=np.float64)
        solid = np.asarray(d["solid"], dtype=np.float64)
    speed = np.sqrt(v[..., 0] ** 2 + v[..., 1] ** 2 + v[..., 2] ** 2)
    keep = solid >= SOLID_FLOOR
    return speed[keep], _volume(fmt, solid.shape, dx)[keep]


def _volume(fmt, shape, dx):
    if fmt == "3d":
        return np.full(shape, dx ** 3)
    r = (np.arange(shape[0]) + 0.5) * dx
    return np.broadcast_to((2.0 * np.pi * r * dx * dx)[:, None], shape)


def mean_speed(path, fmt, dx):
    speed, vol = load_speed(path, fmt, dx)
    if vol.size == 0:
        return float("nan")
    return float((speed * vol).sum() / vol.sum())


def frame_times(root, dt):
    out = []
    for path in sorted(Path(root).glob("step_*.npz")):
        with np.load(path) as d:
            if "tLattice" not in d.files:
                continue
            out.append((float(np.asarray(d["tLattice"]).ravel()[0]) * dt, path))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ax-ckpt", default="runs/_axprobe/T783_ax150_eqdepth/ckpt")
    ap.add_argument("--td-ckpt", default="runs/park6_six/T783_3d150/ckpt")
    ap.add_argument("--dt", type=float, default=0.0025)
    ap.add_argument("--dx", type=float, default=1.0e-3)
    ap.add_argument("--centre", type=float, nargs=3, default=[0.0265, 0.0265, 0.150])
    ap.add_argument("--centre-z", type=float, default=0.150)
    args = ap.parse_args(argv)

    ax_frames = dict(frame_times(args.ax_ckpt, args.dt))
    td_frames = dict(frame_times(args.td_ckpt, args.dt))
    times = sorted(set(ax_frames) & set(td_frames))
    if not times:
        raise SystemExit("NO TEETH: the two legs share no checkpoint time")
    print("shared frames: t = " + ", ".join("%.1f" % t for t in times))

    gaps_ts = []
    gaps_tg = []
    xs = []
    m0 = None
    for t in times:
        a = load_ax(ax_frames[t], args.dx, args.centre_z)
        d3 = load_3d(td_frames[t], args.dx, args.centre)
        if m0 is None:
            if a[4] is None:
                raise SystemExit("NO TEETH: the ax leg carries no specie_wood_S to normalise the conversion")
            m0 = float((a[4] * a[3]).sum())
        ba = bin_means(*a[:4])
        b3 = bin_means(*d3[:4])
        xs.append(conversion(a[0], a[4], a[3], m0))
        gaps_ts.append([b3[i][2] - ba[i][2] for i in range(len(ba))])
        gaps_tg.append([b3[i][3] - ba[i][3] for i in range(len(ba))])

    print("m0 (ax, t=first frame) = %.10e kg" % m0)
    speeds = []
    for t in times:
        sa = mean_speed(ax_frames[t], "ax", args.dx)
        sd = mean_speed(td_frames[t], "3d", args.dx)
        speeds.append((sa, sd))
    print("pore speed |v| (solid >= 0.05, volume weighted) at each frame:")
    print("  ax  " + "  ".join("%.4e" % sa for sa, _ in speeds))
    print("  3D  " + "  ".join("%.4e" % sd for _, sd in speeds))
    print("  ratio " + "  ".join("   --   " if sa <= 0.0 else "%8.3f" % (sd / sa) for sa, sd in speeds))
    print("X_ax [%] at each frame: " + "  ".join("%.3f" % x for x in xs))
    gas = [[load_gas(ax_frames[t], "ax", args.dx, args.centre[2]),
            load_gas(td_frames[t], "3d", args.dx, args.centre)] for t in times]
    print("")
    print("gas outside the particle (solid < 0.05): Tg ax / Tg 3D / dTg [K], volume weighted")
    for k, t in enumerate(times):
        rows = outside_profile(gas[k][0], gas[k][1])
        print("  t = %.1f s" % t)
        for lo, a, d in rows:
            if np.isnan(a) or np.isnan(d):
                print("    %2d-%2d mm        --          --          --" % (int(round(lo * 1000)), int(round((lo + 0.001) * 1000))))
            else:
                print("    %2d-%2d mm  %9.2f  %10.2f  %+10.2f" % (int(round(lo * 1000)), int(round((lo + 0.001) * 1000)), a, d, d - a))
    for name, mat in (("dTs", gaps_ts), ("dTg", gaps_tg)):
        print("")
        print(name + " (3D - ax, K), volume weighted; columns = t [s]")
        print("  bin [mm]  " + "  ".join("%7.1f" % t for t in times))
        for j, lo in enumerate(EDGES[:-1]):
            row = "  %2d-%2d     " % (int(round(lo * 1000)), int(round((lo + 0.001) * 1000)))
            row += "  ".join("%+7.2f" % mat[k][j] if not np.isnan(mat[k][j]) else "     --" for k in range(len(times)))
            print(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
