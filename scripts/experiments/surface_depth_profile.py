"""Read the solid temperature profile as a function of depth below the particle surface.

Role: turn checkpoint frames of the ax and 3D park6 legs into a depth-binned solid
temperature profile, so a surface temperature can be compared between meshes and between
formats at the SAME physical depth. The configured sampling points (e.g. ax TS_surface at
[0.0, 0.1615], i.e. 1.0 mm below the surface) are fixed physical locations but are read with
linear interpolation, and a 1.0 mm mesh interpolates across a steep curved profile while a
0.5 mm mesh reads a cell centre; the resulting bias is not a physics difference (audit 5.86).
Callers: manual, after a leg has checkpointed; D1/D2 verdicts in
docs/design/acceptance_rescoping_2026-11-23.md section 6/7 read it for the same-depth numbers.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

TRANGE = (250.0, 2300.0)  # park6 normalize.Trange: T = v_ref + S * v_scale


def temperature(s):
    return TRANGE[0] + s * (TRANGE[1] - TRANGE[0])


def find_frame(root, t, dt, tol):
    """Return the frame closest to t, accepting either the run dir or its ckpt dir.

    audit 5.230: callers naturally pass the run directory (`runs/_t879dx10d125`) while the
    frames live one level down in `ckpt/`, and the pre-5.230 version globbed only the path it
    was handed -- so the run directory died with "no checkpoint under ..." even though 150 s
    was sitting there. Both layouts are now searched, and every failure names both paths plus
    the number of frames that actually carried `tLattice`, so a silent empty search cannot be
    mistaken for a missing leg.
    """
    root = Path(root)
    candidates = [root, root / "ckpt"]
    frames = []
    for cand in candidates:
        if cand.is_dir():
            frames.extend(sorted(cand.glob("step_*.npz")))
    if not frames:
        raise SystemExit("no checkpoint under %s or %s" % (candidates[0], candidates[1]))
    stamped = 0
    best = None
    for path in frames:
        with np.load(path) as d:
            if "tLattice" not in d.files:
                continue
            tl = float(np.asarray(d["tLattice"]).ravel()[0])
        stamped += 1
        stamp = tl * dt
        if abs(stamp - t) <= tol and (best is None or abs(stamp - t) < abs(best[0] - t)):
            best = (stamp, path)
    if best is None:
        raise SystemExit("no frame within %g s of t=%g s under %s (dt=%g): %d frame(s), %d with tLattice"
                         % (tol, t, candidates[0], dt, len(frames), stamped))
    return best[1], best[0]


def load_frame(path, fmt, dx, centre, centre_z):
    with np.load(path) as d:
        ts = temperature(np.asarray(d["TS_S"], dtype=np.float64))
        solid = np.asarray(d["solid"], dtype=np.float64)
    if fmt == "ax":
        ni, nj = ts.shape
        r = (np.arange(ni) + 0.5) * dx
        z = (np.arange(nj) + 0.5) * dx
        R, Z = np.meshgrid(r, z, indexing="ij")
        dist = np.sqrt(R ** 2 + (Z - centre_z) ** 2)
        weight = np.broadcast_to(r[:, None], ts.shape).copy()
    else:
        nx, ny, nz = ts.shape
        x = (np.arange(nx) + 0.5) * dx
        y = (np.arange(ny) + 0.5) * dx
        z = (np.arange(nz) + 0.5) * dx
        X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
        dist = np.sqrt((X - centre[0]) ** 2 + (Y - centre[1]) ** 2 + (Z - centre[2]) ** 2)
        weight = np.ones_like(ts)
    keep = solid > 0.0
    return dist[keep], ts[keep], weight[keep]


def bin_profile(depth, ts, weight, edges):
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (depth >= lo) & (depth < hi)
        n = int(m.sum())
        if n == 0:
            rows.append((lo, 0, float("nan"), 0.0))
            continue
        w = weight[m]
        rows.append((lo, n, float(np.average(ts[m], weights=w)), float(w.sum())))
    return rows


def interp_at(rows, depths):
    """Linear interpolation of the binned profile at the requested depths.

    audit 5.180: `bin_profile` keys every bin by its LOWER EDGE, so the value of the bin
    [lo, lo + width) physically sits at `lo + width / 2`.  Using the lower edge as the
    abscissa (the pre-5.180 behaviour) read every requested depth one half-bin too deep:
    with the 0.5 mm bins of `cb_judge` that was a 6.7 K cold bias at t = 50 s on a profile
    whose local slope is ~13 K/mm.  Bins come from `np.arange`, so the uniform half-step
    below is exact.
    """
    good = [(lo, val) for lo, n, val, _ in rows if n > 0]
    if len(good) < 2:
        return []
    centres = np.array([lo for lo, _ in good])
    centres = centres + 0.5 * float(np.median(np.diff(centres)))
    values = np.array([val for _, val in good])
    out = []
    for dep in depths:
        if dep < centres[0] or dep > centres[-1]:
            out.append((dep, float("nan")))
        else:
            out.append((dep, float(np.interp(dep, centres, values))))
    return out


def parse_leg(text):
    parts = text.split(":")
    if len(parts) != 4:
        raise SystemExit("--leg wants LABEL=DIR:FMT:DX:DT, got %r" % text)
    label, path = parts[0].split("=", 1)
    return {"label": label, "dir": Path(path), "fmt": parts[1],
            "dx": float(parts[2]), "dt": float(parts[3])}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--leg", action="append", required=True,
                    help="LABEL=DIR:FMT:DX:DT, repeatable (FMT = ax | 3d)")
    ap.add_argument("--time", type=float, default=150.0)
    ap.add_argument("--tol", type=float, default=0.6, help="frame time tolerance [s]")
    ap.add_argument("--bin", type=float, default=2.5e-4, help="depth bin width [m]")
    ap.add_argument("--depth-max", type=float, default=3.0e-3)
    ap.add_argument("--depths", type=float, nargs="+", default=[2.5e-4, 5.0e-4, 1.0e-3, 1.5e-3])
    ap.add_argument("--radius", type=float, default=0.0127,
                    help="particle radius [m]; park6 uses 0.0127, the old 0.0125 shifted every depth by 0.2 mm")
    ap.add_argument("--centre", type=float, nargs=3, default=[0.0265, 0.0265, 0.150])
    ap.add_argument("--centre-z", type=float, default=0.150)
    args = ap.parse_args(argv)

    legs = [parse_leg(t) for t in args.leg]
    edges = np.arange(0.0, args.depth_max + 0.5 * args.bin, args.bin)
    profiles = []
    for leg in legs:
        path, stamp = find_frame(leg["dir"], args.time, leg["dt"], args.tol)
        dist, ts, weight = load_frame(path, leg["fmt"], leg["dx"], args.centre, args.centre_z)
        depth = args.radius - dist
        inside = depth >= 0.0
        if not np.any(inside):
            raise SystemExit("NO TEETH: leg %s has no solid cell inside r <= R" % leg["label"])
        rows = bin_profile(depth[inside], ts[inside], weight[inside], edges)
        profiles.append((leg, rows, stamp, int(inside.sum())))
        print("leg %-8s fmt=%s dx=%.4e frame=%s t=%.4f s cells=%d"
              % (leg["label"], leg["fmt"], leg["dx"], path.name, stamp, int(inside.sum())))
    print("")
    head = "| depth [mm] | " + " | ".join("n_%s" % p[0]["label"] for p in profiles) + " | "
    head += " | ".join("Ts_%s [K]" % p[0]["label"] for p in profiles) + " | "
    head += " | ".join("dTs_%s [K]" % p[0]["label"] for p in profiles[1:]) + " |"
    print(head)
    print("|" + "---|" * (head.count("|") - 1))
    base = profiles[0][1]
    for i, (lo, _n, _v, _w) in enumerate(base):
        cells = " | ".join(str(p[1][i][1]) for p in profiles)
        vals = " | ".join("-" if p[1][i][1] == 0 else "%.2f" % p[1][i][2] for p in profiles)
        diffs = " | ".join("-" if (p[1][i][1] == 0 or base[i][1] == 0)
                           else "%+.2f" % (p[1][i][2] - base[i][2]) for p in profiles[1:])
        print("| %.2f-%.2f | %s | %s | %s |" % (lo * 1e3, (lo + args.bin) * 1e3, cells, vals, diffs))
    print("")
    print("interpolated at fixed depth (bin-centre linear):")
    table = {p[0]["label"]: interp_at(p[1], args.depths) for p in profiles}
    for dep in args.depths:
        vals = []
        for p in profiles:
            hit = [v for d, v in table[p[0]["label"]] if abs(d - dep) < 1e-12]
            vals.append("nan" if not hit or np.isnan(hit[0]) else "%.2f" % hit[0])
        print("  depth %.2f mm: %s" % (dep * 1e3, "  ".join(vals)))
    print("")
    print("T at the probe point of the config (depth 1.0 mm): see the CSV, not this script.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
