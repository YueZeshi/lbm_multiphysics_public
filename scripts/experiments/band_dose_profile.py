"""Role: Analytic depth histogram of the band-radiation dose for one or more band arms.

Callers: offline analysis only -- scripts/experiments (acceptance work on the park6
pellet).  No solver state is touched.

Why: the band arm's protocol is (band_thickness, absorption_coeff, passes); the
optically equivalent single-pass absorptance is 1-exp(-a_s*band) and the composite
gain is 1-(1-single)**passes.  Two arms can therefore have an IDENTICAL gain and
differ only in WHERE the power lands (audit 5.159, design 8.42).  This script prints
that landing distribution so a depth arm is priced before a 150 s GPU leg.

Usage:
    python scripts/experiments/band_dose_profile.py --arm g1:1.5e-3:180:40 \\
        --arm cl2:0.5e-3:540:40
"""
from __future__ import annotations

import argparse

import numpy as np

from LBM.GEO.sdf import band_cell_integrals_3d


def depth_histogram(fr, depth, edges):
    tot = float(fr.sum())
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (depth >= a) & (depth < b)
        out.append((float(a), float(b), float(fr[m].sum()) / tot if tot > 0 else 0.0))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shape", default="53,53,300", help="grid nx,ny,nz")
    ap.add_argument("--dx", type=float, default=1.0e-3, help="cell size [m]")
    ap.add_argument("--centre", default="0.0265,0.0265,0.150", help="sphere centre [m]")
    ap.add_argument("--radius", type=float, default=0.0127, help="sphere radius [m]")
    ap.add_argument("--sub", type=int, default=4, help="midpoint subdivisions per direction")
    ap.add_argument("--arm", action="append", required=True,
                    help="label:band_thickness:absorption_coeff:passes (repeatable)")
    ap.add_argument("--edges-mm", default="0,0.25,0.5,0.75,1.0,1.25,1.5",
                    help="depth bin edges [mm]")
    args = ap.parse_args(argv)

    nx, ny, nz = (int(v) for v in args.shape.split(","))
    cen = tuple(float(v) for v in args.centre.split(","))
    edges = [float(v) for v in args.edges_mm.split(",")]
    dx, radius = args.dx, args.radius

    ax = (np.arange(nx) + 0.5) * dx - cen[0]
    ay = (np.arange(ny) + 0.5) * dx - cen[1]
    az = (np.arange(nz) + 0.5) * dx - cen[2]
    rr = np.sqrt(ax[:, None, None] ** 2 + ay[None, :, None] ** 2 + az[None, None, :] ** 2)
    depth = (radius - rr) * 1.0e3
    area4 = 4.0 * np.pi * radius * radius

    print("sphere R %.4f m, 4*pi*R^2 %.6e m^2, grid %dx%dx%d at dx %.1f mm"
          % (radius, area4, nx, ny, nz, dx * 1e3))
    for spec in args.arm:
        parts = spec.split(":")
        if len(parts) != 4:
            raise SystemExit("--arm needs label:band:coeff:passes, got %r" % spec)
        label, band, coeff, passes = parts[0], float(parts[1]), float(parts[2]), float(parts[3])
        fr, _fill = band_cell_integrals_3d((nx, ny, nz), dx, cen, radius, coeff, band, sub=args.sub)
        single = float(fr.sum()) / area4
        gain = 1.0 - (1.0 - single) ** passes
        tot = float(fr.sum())
        mean_depth = float((fr * depth).sum() / tot)
        print("")
        print("%s: band %.2f mm a_s %.0f passes %.0f | single-pass %.4f composite gain %.5f"
              % (label, band * 1e3, coeff, passes, single, gain))
        print("  cells touched %d, mean deposition depth %.3f mm"
              % (int((fr > 0.0).sum()), mean_depth))
        for a, b, share in depth_histogram(fr, depth, edges):
            print("    %5.2f-%-5.2f mm  %6.3f" % (a, b, share))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
