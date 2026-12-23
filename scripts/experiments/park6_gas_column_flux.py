"""Where the wall enthalpy goes: axial enthalpy flux through horizontal planes, and the annulus speed.

Role: audit 5.17 shows the ax-vs-3D gas column is identical at the wall (both 783.00 K) and diverges
toward the particle (+17 K at t = 25 s, before chemistry), i.e. the same wall heat input is split
differently between "into the particle" and "carried up the column".  This probe measures the second
half: the axial flux proxy Phi(z) = sum rho * T_gas * u_z * dA over the gas cells crossing a horizontal
plane (constant cp assumed, so only 3D/ax ratios are meaningful), plus the mean axial speed in the
annulus between the particle and the wall.
Callers: manual, after both legs have dumped a checkpoint at the same time (README 8.110).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from park6_shell_profile import temperature

SOLID_FLOOR = 0.05


AXIAL_COMPONENT = {"3d": 2, "ax": 1}  # 3D stores (u, v, w); ax stores (u_r, u_z, 0) (_slbm.py:152)


def load(path, fmt, dx, centre):
    """(T_gas [K], rho, u_z, solid, radius from the particle axis, z [m], area, tLattice)."""
    with np.load(path) as d:
        tg = temperature(np.asarray(d["TF_S"], dtype=np.float64))
        rho = np.asarray(d["rho"], dtype=np.float64)
        uz = np.asarray(d["v"], dtype=np.float64)[..., AXIAL_COMPONENT[fmt]]
        solid = np.asarray(d["solid"], dtype=np.float64)
        tl = float(np.asarray(d["tLattice"]).ravel()[0])
    if fmt == "3d":
        nx, ny, nz = tg.shape
        x = (np.arange(nx) + 0.5) * dx
        y = (np.arange(ny) + 0.5) * dx
        rad = np.sqrt((x[:, None] - centre[0]) ** 2 + (y[None, :] - centre[1]) ** 2)[:, :, None]
        z = (np.arange(nz) + 0.5) * dx
        area = np.full(tg.shape, dx * dx)
    else:
        nr, nz = tg.shape
        r = (np.arange(nr) + 0.5) * dx
        rad = r[:, None]
        z = (np.arange(nz) + 0.5) * dx
        area = (2.0 * np.pi * r * dx)[:, None]
    return tg, rho, uz, solid, np.broadcast_to(rad, tg.shape), z, np.broadcast_to(area, tg.shape), tl


def plane_flux(fields, z_plane):
    """Axial enthalpy-flux proxy through the cell layer nearest to z_plane (gas cells only).

    The layer is picked by index, not by a half-cell window: z = (k + 0.5) * dx makes
    |z - z_plane| == 0.5 * dx fall on the wrong side of the comparison for the two neighbours of any
    round plane (0.0495 m - 0.05 m = 5.000000000000004e-4 > 5e-4), which silently returned 0.
    """
    tg, rho, uz, solid, rad, z, area, _ = fields
    k = int(round(z_plane / (z[1] - z[0]) - 0.5))
    k = min(max(k, 0), z.size - 1)
    band = np.zeros(z.shape, dtype=bool)
    band[k] = True
    keep = band[None, None, :] if tg.ndim == 3 else band[None, :]
    m = (solid < SOLID_FLOOR) & keep
    return float((rho * tg * uz * area)[m].sum()), k, float(z[k])


def annulus_speed(fields, r_lo, r_hi, z_lo, z_hi):
    """Mean axial speed and temperature of the gas in the annulus [r_lo, r_hi], z in [z_lo, z_hi]."""
    tg, rho, uz, solid, rad, z, area, _ = fields
    zsel = (z >= z_lo) & (z <= z_hi)
    keep = zsel[None, None, :] if tg.ndim == 3 else zsel[None, :]
    m = (solid < SOLID_FLOOR) & keep & (rad >= r_lo) & (rad <= r_hi)
    if not np.any(m):
        return float("nan"), float("nan"), 0
    w = area[m]
    return float((uz[m] * w).sum() / w.sum()), float((tg[m] * w).sum() / w.sum()), int(m.sum())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ax-ckpt", default="runs/_axprobe/T783_ax150_eqdepth/ckpt")
    ap.add_argument("--td-ckpt", default="runs/park6_six/T783_3d150/ckpt")
    ap.add_argument("--dt", type=float, default=0.0025)
    ap.add_argument("--dx", type=float, default=1.0e-3)
    ap.add_argument("--t", type=float, default=25.0)
    ap.add_argument("--centre", type=float, nargs=3, default=[0.0265, 0.0265, 0.150])
    ap.add_argument("--planes", type=float, nargs="+", default=[0.05, 0.15, 0.25])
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

    legs = [
        ("ax", load(frames[0], "ax", args.dx, args.centre)),
        ("3d", load(frames[1], "3d", args.dx, args.centre)),
    ]
    print("t = %.1f s, dx = %.4f mm" % (args.t, args.dx * 1e3))
    print("")
    print("axial enthalpy-flux proxy  Phi = sum rho*Tg*uz*dA  [K*m^3/s]")
    print("plane [m] " + "  ".join("%12.3f" % zp for zp in args.planes))
    phi = {}
    for name, f in legs:
        rows = [plane_flux(f, zp) for zp in args.planes]
        vals = [r[0] for r in rows]
        phi[name] = vals
        print("%-9s " % name + "  ".join("%12.4e" % v for v in vals)
              + "   (k = " + ",".join(str(r[1]) for r in rows) + ")")
    print("cell layers actually used [m]: " + "  ".join("%12.4f" % r[2] for r in rows))
    print("%-9s " % "3D/ax" + "  ".join(
        "%12.3f" % (b / a) if a != 0.0 else "%12s" % "--" for a, b in zip(phi["ax"], phi["3d"])))
    print("")
    for lo, hi in ((0.0140, 0.0170), (0.0170, 0.0200), (0.0200, 0.0250)):
        row = []
        for name, f in legs:
            u, tg, n = annulus_speed(f, lo, hi, 0.05, 0.25)
            row.append((u, tg, n))
        print("annulus %2d-%2d mm from the axis: uz ax %+9.4e (%d cells, Tg %.1f) | uz 3D %+9.4e (%d cells, Tg %.1f)"
              % (int(lo * 1e3), int(hi * 1e3), row[0][0], row[0][2], row[0][1], row[1][0], row[1][2], row[1][1]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
