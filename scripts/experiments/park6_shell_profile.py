"""Compare the solid and gas temperature profiles of the ax and 3D park6 legs at one depth.

Role: read one checkpoint from each format and bin the shell by distance to the particle centre,
so the +17.5 K same-mesh gap (audit 5.5) can be attributed to the solid profile or to the
solid-gas gap; the radial profiles of the two formats live on different grids, and only the
distance-to-centre binning makes them comparable.
Callers: manual, after an ax and a 3D leg have both dumped a checkpoint at the same t
(README 8.94, audit 7 item 1).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

TRANGE = (250.0, 2300.0)  # park6 thermalPropertiesFluid.normalize.Trange: T = v_ref + S * v_scale


def find_frame(root, t, dt):
    frames = sorted(Path(root).glob("step_*.npz"))
    if not frames:
        raise SystemExit(f"no checkpoint under {root}")
    hit = None
    for path in frames:
        with np.load(path) as d:
            if "tLattice" not in d.files:
                continue
            tl = float(np.asarray(d["tLattice"]).ravel()[0])
        if abs(tl * dt - t) < 1e-6:
            hit = path
    if hit is None:
        raise SystemExit(f"no frame at t={t} s under {root} (dt={dt})")
    return hit


def temperature(s):
    return TRANGE[0] + s * (TRANGE[1] - TRANGE[0])


def bin_profile(dist, ts, tf, edges):
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (dist >= lo) & (dist < hi)
        if not np.any(m):
            out.append((lo, 0, float("nan"), float("nan"), float("nan")))
            continue
        out.append((lo, int(m.sum()), float(ts[m].mean()), float(tf[m].mean()),
                    float((ts[m] - tf[m]).mean())))
    return out


def profile_3d(path, dx, centre):
    with np.load(path) as d:
        ts = temperature(np.asarray(d["TS_S"], dtype=np.float64))
        tf = temperature(np.asarray(d["TF_S"], dtype=np.float64))
        solid = np.asarray(d["solid"], dtype=np.float64)
    nx, ny, nz = ts.shape
    x = (np.arange(nx) + 0.5) * dx
    y = (np.arange(ny) + 0.5) * dx
    z = (np.arange(nz) + 0.5) * dx
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    dist = np.sqrt((X - centre[0]) ** 2 + (Y - centre[1]) ** 2 + (Z - centre[2]) ** 2)
    keep = solid >= 0.05
    return dist[keep], ts[keep], tf[keep], solid[keep]


def profile_ax(path, dx, centre_z):
    with np.load(path) as d:
        ts = temperature(np.asarray(d["TS_S"], dtype=np.float64))
        tf = temperature(np.asarray(d["TF_S"], dtype=np.float64))
        solid = np.asarray(d["solid"], dtype=np.float64)
    ni, nj = ts.shape
    r = (np.arange(ni) + 0.5) * dx
    z = (np.arange(nj) + 0.5) * dx
    R, Z = np.meshgrid(r, z, indexing="ij")
    dist = np.sqrt(R ** 2 + (Z - centre_z) ** 2)
    keep = solid >= 0.05
    return dist[keep], ts[keep], tf[keep], solid[keep]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ax-dir", default="runs/_axprobe/T783_ax150_eqdepth_dx0p80_ck/ckpt")
    ap.add_argument("--td-dir", default="runs/_mesh_open/T783_3d150_dx0p80c/ckpt")
    ap.add_argument("--ax-dt", type=float, default=0.0025)
    ap.add_argument("--td-dt", type=float, default=0.0025)
    ap.add_argument("--dx", type=float, default=8.0e-4)
    ap.add_argument("--t", type=float, default=150.0)
    ap.add_argument("--centre-z", type=float, default=0.150)
    ap.add_argument("--centre", type=float, nargs=3, default=[0.0265, 0.0265, 0.150])
    ap.add_argument("--also-dir", default=None,
                    help="a second leg of the SAME format, to read the mesh sensitivity of one "
                         "format instead of the ax/3D gap (the --ax-dir leg is the baseline)")
    ap.add_argument("--also-dx", type=float, default=None, help="cell size of --also-dir [m]")
    ap.add_argument("--also-format", choices=("ax", "3d"), default=None)
    ap.add_argument("--also-label", default="also")
    args = ap.parse_args(argv)
    if args.also_dir and (args.also_dx is None or args.also_format is None):
        raise SystemExit("--also-dir needs --also-dx and --also-format")

    a = profile_ax(find_frame(args.ax_dir, args.t, args.ax_dt), args.dx, args.centre_z)
    b = profile_3d(find_frame(args.td_dir, args.t, args.td_dt), args.dx, args.centre)
    edges = np.arange(0.0, 0.0141, 0.001)
    pa = bin_profile(*a[:3], edges)
    pb = bin_profile(*b[:3], edges)
    if args.also_dir:
        if args.also_format == "ax":
            c = profile_ax(find_frame(args.also_dir, args.t, args.ax_dt), args.also_dx,
                           args.centre_z)
        else:
            c = profile_3d(find_frame(args.also_dir, args.t, args.td_dt), args.also_dx,
                           args.centre)
        pc = bin_profile(*c[:3], edges)
        print("t = %.1f s, same-format mesh sensitivity: baseline %s (dx=%.4e) vs %s "
              "(dx=%.4e), cells %d vs %d"
              % (args.t, "ax" if args.also_format == "ax" else "3D", args.dx,
                 args.also_label, args.also_dx,
                 a[0].size if args.also_format == "ax" else b[0].size, c[0].size))
        print("")
        print("| r [mm] | Ts_base | Ts_%s | dTs | Tg_base | Tg_%s | dTg | gap_base | gap_%s |"
              % (args.also_label, args.also_label, args.also_label))
        print("|---|---|---|---|---|---|---|---|---|")
        base = pa if args.also_format == "ax" else pb
        for row_a, row_c in zip(base, pc):
            lo = row_a[0]
            if row_a[1] == 0 or row_c[1] == 0:
                print("| %.0f-%.0f | - | - | - | - | - | - | - | - |"
                      % (lo * 1e3, (lo + 1e-3) * 1e3))
                continue
            print("| %.0f-%.0f | %.2f | %.2f | %+.2f | %.2f | %.2f | %+.2f | %+.2f | %+.2f |"
                  % (lo * 1e3, (lo + 1e-3) * 1e3, row_a[2], row_c[2], row_c[2] - row_a[2],
                     row_a[3], row_c[3], row_c[3] - row_a[3], row_a[4], row_c[4]))
        return 0
    print("t = %.1f s, dx = %.4e m, bins = distance to the particle centre" % (args.t, args.dx))
    print("cells: ax %d, 3D %d (solid >= 0.05)" % (a[0].size, b[0].size))
    print("")
    print("| r [mm] | n_ax | Ts_ax | Ts_3D | dTs | Tg_ax | Tg_3D | dTg | gap_ax | gap_3D |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for row_a, row_b in zip(pa, pb):
        lo = row_a[0]
        if row_a[1] == 0 or row_b[1] == 0:
            print("| %.0f–%.0f | %d | – | – | – | – | – | – | – | – |"
                  % (lo * 1e3, (lo + 1e-3) * 1e3, row_a[1]))
            continue
        print("| %.0f–%.0f | %d | %.2f | %.2f | %+.2f | %.2f | %.2f | %+.2f | %+.2f | %+.2f |"
              % (lo * 1e3, (lo + 1e-3) * 1e3, row_a[1], row_a[2], row_b[2], row_b[2] - row_a[2],
                 row_a[3], row_b[3], row_b[3] - row_a[3], row_a[4], row_b[4]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
