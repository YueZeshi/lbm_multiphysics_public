"""Print the solid mass and capacity book of one leg, per depth band, at two times.

Role:
    Prices the capacity-book arms (design 8.33/8.44) from the frames themselves:
    for each depth band it prints the solid-volume-weighted density, cp-weighted
    volumetric heat capacity and temperature at the first and last frame of a leg.
    The ratio rho(t=0)/rho(t) is the factor by which the instantaneous book gets
    lighter over burnout, i.e. the factor `thermalPropertiesSolid.capacityReference`
    freezes out of the update -- the measured reason CR1 moves the skin COLDER
    (audit 5.160: skin band 5.534x lighter at 150 s, matching C_inst/C_ref=0.1805
    from depth_mass_book.py to 0.1 %).
Callers:
    operator (acceptance work, audit 5.160 / design 8.44); imported by nothing.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

V_REF, V_SCALE = 250.0, 2050.0
CENTRE = (0.0265, 0.0265, 0.150)
RADIUS = 0.0127


def no_teeth(msg):
    print("NO TEETH: %s" % msg)
    sys.exit(2)


def load(path):
    with np.load(path) as d:
        return {k: np.asarray(d[k], dtype=np.float64) for k in ("solid", "rhos", "TS_S")}


def depth_field(solid, dx):
    nx, ny, nz = solid.shape
    ax = (np.arange(nx) + 0.5) * dx - CENTRE[0]
    ay = (np.arange(ny) + 0.5) * dx - CENTRE[1]
    az = (np.arange(nz) + 0.5) * dx - CENTRE[2]
    r = np.sqrt(ax[:, None, None] ** 2 + ay[None, :, None] ** 2 + az[None, None, :] ** 2)
    return RADIUS - r


def band_stats(f, depth, lo, hi):
    m = (f["solid"] > 0.0) & (depth >= lo) & (depth < hi)
    if not m.any():
        return None
    w = f["solid"][m]
    rho = float((f["rhos"][m] * w).sum() / w.sum())
    t = float((V_REF + V_SCALE * f["TS_S"][m]) @ (w / w.sum()))
    return dict(n=int(m.sum()), rho=rho, T=t)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--leg", action="append", required=True,
                    help="LABEL=DIR:dx of a finished 3D leg (dx in metres), repeatable")
    ap.add_argument("--bands-mm", nargs="+", type=float,
                    default=[0.0, 1.0, 3.0, 6.0, 12.7],
                    help="band edges as depth below the surface [mm]")
    args = ap.parse_args(argv)
    edges = [b * 1e-3 for b in args.bands_mm]
    print("%-8s %-11s %5s %9s %9s %8s %9s"
          % ("leg", "band [mm]", "cells", "rho t0", "rho tend", "ratio", "T tend"))
    for spec in args.leg:
        if "=" not in spec or ":" not in spec:
            no_teeth("bad --leg %r; want LABEL=DIR:dx" % spec)
        label, rest = spec.split("=", 1)
        d, dx = rest.rsplit(":", 1)
        dx = float(dx)
        frames = sorted(Path(d).glob("ckpt/step_*.npz"))
        if len(frames) < 2:
            no_teeth("%s: %d frames under %s/ckpt" % (label, len(frames), d))
        f0, f1 = load(frames[0]), load(frames[-1])
        depth = depth_field(f0["solid"], dx)
        for lo, hi in zip(edges[:-1], edges[1:]):
            a = band_stats(f0, depth, lo, hi)
            b = band_stats(f1, depth, lo, hi)
            if a is None or b is None:
                continue
            print("%-8s %4.2f-%-5.2f %5d %9.2f %9.2f %8.3f %9.3f"
                  % (label, lo * 1e3, hi * 1e3, a["n"], a["rho"], b["rho"],
                     a["rho"] / b["rho"], b["T"]))
        print("%-8s frames %s -> %s" % (label, frames[0].name, frames[-1].name))
    return 0


if __name__ == "__main__":
    sys.exit(main())
