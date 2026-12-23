"""Role: depth-binned radiative dose vs the temperature profile for a cross-format pair.

Callers: scripts/experiments/ (judgment instruments); no src/ imports beyond the workspace path
    helper; run by hand for acceptance audits.

Why: P-T8/P-T9 closed the solid ENERGY book, so the residual cross-format surface offset (13.1 K at
879 K, P-T6) had to be either delivery or conduction.  This tool bins the *deposited* band power
per unit solid volume by depth inside the particle and puts the temperature profile beside it, so
"each format is hottest where it puts its radiation" becomes a number instead of a hypothesis.

Book: per-cell power = eps(T) * sigma * (TS_radiation_surface/dx) * (Tamb^4 - T^4) * V, which is
exactly the source term of src/LBM/LBM_ax/_step_sources.py:1646-1652 and its 3-D twin; eps(T)
follows the emissivityUdf of the legs ("1 - 0.3*clip((T-600)/300)").  Depth = |x-centre| - R, so
NEGATIVE depth is inside the particle (audit 5.278 errata).

Output: one row per depth band with P[W], P per unit solid volume [MW/m3], V_solid and Tbar for both
legs, then the inside totals and the dT/dP regression.

Usage:
    python scripts/experiments/band_dose_profile.py \
        --leg ax=runs/_r9axwet21ea40kepsb07/step_0024000.npz:ax \
        --leg 3d=runs/_t879wallgrad/ckpt/step_0024000.npz:3d --tamb 879
"""
import argparse
import os
import sys

import numpy as np

V_REF, V_SCALE = 250.0, 2050.0
SIGMA = 5.670374419e-8
SURFACE_DEPTH_ERRATA = "depth = |x-centre| - R; negative is inside (audit 5.278)"


def physical(field):
    return V_REF + V_SCALE * np.asarray(field, dtype=np.float64)


def eps_udf(T):
    return 1.0 - 0.3 * np.clip((T - 600.0) / 300.0, 0.0, 1.0)


def cell_volumes(fmt, shape, dx):
    if fmt == "ax":
        nr = shape[0]
        r = (np.arange(nr) + 0.5) * dx
        return (2.0 * np.pi * r * dx * dx)[:, None] * np.ones(shape)
    return np.full(shape, dx ** 3)


def depth_field(fmt, shape, dx, centre, radius):
    if fmt == "ax":
        nr, nz = shape
        r = (np.arange(nr) + 0.5) * dx
        z = (np.arange(nz) + 0.5) * dx
        return np.sqrt(r[:, None] ** 2 + (z[None, :] - centre[2]) ** 2) - radius
    nx, ny, nz = shape
    x = (np.arange(nx) + 0.5) * dx
    y = (np.arange(ny) + 0.5) * dx
    z = (np.arange(nz) + 0.5) * dx
    gx, gy, gz = np.meshgrid(x, y, z, indexing="ij")
    return np.sqrt((gx - centre[0]) ** 2 + (gy - centre[1]) ** 2 + (gz - centre[2]) ** 2) - radius


def load(path, fmt, dx, centre, radius, tamb):
    with np.load(path) as d:
        s = np.asarray(d["solid"], dtype=np.float64)
        ts = physical(d["TS_S"])
        rad = np.asarray(d["TS_radiation_surface"], dtype=np.float64)
    vol = cell_volumes(fmt, s.shape, dx)
    depth = depth_field(fmt, s.shape, dx, centre, radius)
    eps = eps_udf(ts)
    dose = eps * SIGMA * (rad / dx) * (tamb ** 4 - ts ** 4)
    return {
        "s": s, "ts": ts, "vol": vol, "depth": depth,
        "p": dose * vol, "vs": s * vol,
    }


def band_table(legs, edges_mm):
    rows = []
    for i in range(len(edges_mm) - 1):
        lo, hi = edges_mm[i] * 1e-3, edges_mm[i + 1] * 1e-3
        row = {"band": (edges_mm[i], edges_mm[i + 1]), "legs": []}
        for leg in legs:
            m = (leg["depth"] >= lo) & (leg["depth"] < hi)
            p = float(leg["p"][m].sum())
            vs = float(leg["vs"][m].sum())
            solid_cells = m & (leg["s"] > 0)
            t = float(leg["ts"][solid_cells].mean()) if np.any(solid_cells) else float("nan")
            row["legs"].append({"p": p, "dens": p / vs / 1e6 if vs > 0 else float("nan"),
                                "vs": vs, "t": t})
        rows.append(row)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--leg", action="append", required=True,
                    metavar="TAG=PATH:FORMAT", help="e.g. ax=runs/X/step_0024000.npz:ax")
    ap.add_argument("--tamb", type=float, default=879.0)
    ap.add_argument("--dx", type=float, default=1.0e-3)
    ap.add_argument("--centre", type=float, nargs=3, default=[0.0265, 0.0265, 0.150])
    ap.add_argument("--radius", type=float, default=0.0127)
    ap.add_argument("--edges", type=float, nargs="+",
                    default=[-2.0, -1.5, -1.0, -0.75, -0.5, -0.25, 0.0])
    a = ap.parse_args(argv)

    legs = []
    for spec in a.leg:
        tag, rest = spec.split("=", 1)
        path, fmt = rest.rsplit(":", 1)
        if not os.path.isfile(path):
            print(f"missing frame: {path}", file=sys.stderr)
            return 2
        legs.append(dict(load(path, fmt, a.dx, a.centre, a.radius, a.tamb), tag=tag, fmt=fmt))

    print("depth band [mm]        " + "".join(
        f"| {lg['tag']}: P[W]  P/Vs[MW/m3]  Vs[m3]     T[K]   " for lg in legs))
    rows = band_table(legs, a.edges)
    for row in rows:
        line = f"{row['band'][0]:+6.2f} .. {row['band'][1]:+6.2f}  "
        for c in row["legs"]:
            line += f"| {c['p']:+8.3f} {c['dens']:12.1f} {c['vs']:10.3e} {c['t']:8.2f}  "
        print(line)

    print()
    inside = []
    for lg in legs:
        m = lg["depth"] < 0.0
        p_in = float(lg["p"][m].sum())
        vs_in = float(lg["vs"][m].sum())
        p_all = float(lg["p"].sum())
        inside.append({"p_in": p_in, "vs_in": vs_in, "p_all": p_all, "tag": lg["tag"]})
        print(f"{lg['tag']}: P_rad inside {p_in:+.3f} W of {p_all:+.3f} W "
              f"({100.0 * p_in / p_all if p_all else float('nan'):.1f} %); "
              f"P/Vs inside {p_in / vs_in / 1e6 if vs_in else float('nan'):.1f} MW/m3; "
              f"Vs {vs_in:.4e} m3")

    if len(legs) == 2:
        dp = np.array([r["legs"][0]["p"] - r["legs"][1]["p"] for r in rows])
        dt = np.array([r["legs"][0]["t"] - r["legs"][1]["t"] for r in rows])
        ok = np.isfinite(dt) & (np.abs(dp) > 1e-9)
        print()
        if ok.sum() >= 2:
            slope, icept = np.polyfit(dp[ok], dt[ok], 1)
            resid = dt[ok] - (slope * dp[ok] + icept)
            print(f"dT vs dP (leg0 - leg1): slope {slope:+.2f} K/W  intercept {icept:+.2f} K  "
                  f"max |resid| {np.abs(resid).max():.2f} K over {int(ok.sum())} bands")
            print("  (dT > 0 means leg0 is hotter; dP > 0 means leg0 puts more power in that band)")
        else:
            print("dT vs dP: not enough bands with distinct power")
    return 0


if __name__ == "__main__":
    sys.exit(main())
