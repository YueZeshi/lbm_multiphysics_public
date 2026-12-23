"""Gas-side temperature next to the particle at 20 s, per furnace clearance.

Role:
    Read the 20 s checkpoint frame of the GAP arms and print the gas temperature
    in radial shells around the particle (equatorial band only), so the gas-side
    clearance sensitivity can be compared with the solid-side one (3.33 K for
    14.3 -> 39.8 mm, audit 5.168).

Callers:
    docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md section 5.173,
    docs/design/acceptance_rescoping_2026-11-23.md section 8.52.
"""

import argparse
import pathlib

import numpy as np


def frame_near(leg, t, dt, tol=1.0):
    ck = pathlib.Path(leg) / "ckpt"
    best = None
    for p in sorted(ck.glob("step_*.npz")):
        stem = p.stem
        if not stem[len("step_"):].isdigit():
            continue
        tt = int(stem[len("step_"):]) * dt
        if best is None or abs(tt - t) < abs(best[0] - t):
            best = (tt, p)
    if best is None or abs(best[0] - t) > tol:
        return None, None
    return best[0], best[1]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--leg", action="append", required=True,
                    help="LABEL=DIR:DX:DT:CLEARANCE_MM[:CX,CY,CZ], repeatable")
    ap.add_argument("--time", type=float, default=20.0)
    ap.add_argument("--centre", type=float, nargs=3, default=[0.0265, 0.0265, 0.150],
                    help="default sphere centre; a global flag applies to EVERY leg, so pass "
                         "the per-leg CX,CY,CZ field when the arms sit at different centres")
    ap.add_argument("--radius", type=float, default=0.0127)
    ap.add_argument("--v-ref", type=float, default=250.0)
    ap.add_argument("--v-scale", type=float, default=2050.0)
    ap.add_argument("--eq-band", type=float, default=2.0e-3,
                    help="half-height of the equatorial slab used for the point read")
    args = ap.parse_args(argv)

    shells = [(12.7, 13.5), (13.5, 15.0), (15.0, 18.0), (18.0, 25.0), (25.0, 45.0)]
    print("t = %.1f s, equatorial slab +-%.1f mm, gas temperature (K)"
          % (args.time, args.eq_band * 1e3))
    print("  %-6s %-6s %-9s %-9s %s" % ("leg", "clear", "Tg@12.2", "Tg_solid",
                                        " ".join("%.1f-%.1f mm" % s for s in shells)))
    for item in args.leg:
        label, rest = item.split("=", 1)
        parts = rest.split(":")
        leg, dx, dt, clear = parts[0], float(parts[1]), float(parts[2]), float(parts[3])
        if len(parts) >= 5:
            centre = [float(x) for x in parts[4].split(",")]
            if len(centre) != 3:
                raise SystemExit("--leg centre field must be CX,CY,CZ")
        else:
            centre = list(args.centre)
        tt, path = frame_near(leg, args.time, dt)
        if path is None:
            print("  %-6s %-6.1f MISSING (no frame near %.1f s)" % (label, clear, args.time))
            continue
        with np.load(path) as z:
            raw = np.asarray(z["TF_S"], dtype=np.float64)
            solid = np.asarray(z["solid"], dtype=np.float64)
        tg = args.v_ref + raw * args.v_scale
        nx, ny, nz = tg.shape
        cx, cy, cz = centre
        gx = (np.arange(nx) + 0.5) * dx - cx
        gy = (np.arange(ny) + 0.5) * dx - cy
        gz = (np.arange(nz) + 0.5) * dx - cz
        r = np.sqrt(gx[None, :, None] ** 2 + gy[:, None, None] ** 2
                    + gz[None, None, :] ** 2)
        slab = (np.abs(gz)[None, None, :] <= args.eq_band) & (solid == 0.0)
        # point read: nearest cell to r = 12.2 mm on the equatorial slab
        target = args.radius - 0.5e-3
        mask = slab & (np.abs(r - target) <= 0.5 * dx)
        vals = tg[mask]
        tg_pt = float(np.mean(vals)) if vals.size else float("nan")
        shell_txt = []
        for lo, hi in shells:
            m = slab & (r >= lo * 1e-3) & (r < hi * 1e-3)
            if np.any(m):
                w = r[m]
                shell_txt.append("%.1f" % float(np.sum(tg[m] * w) / np.sum(w)))
            else:
                shell_txt.append("-")
        print("  %-6s %-6.1f %-9.1f %-9s %s" % (label, clear, tg_pt, "-",
                                                 " ".join(shell_txt)))
        print("       frame %s at t = %.3f s (%d cells, dx %.1f mm, centre "
              "%.4f,%.4f,%.4f)"
              % (path.name, tt, nx * ny * nz, dx * 1e3, cx, cy, cz))


if __name__ == "__main__":
    main()
