"""How much of the analytic band book depends on the grid? (static test, no run)

Role: diagnostic tool.  The park6 783 K family is judged on two grids (1.0 mm and
0.8 mm) and C7 asks whether the centre temperature agrees to 2 K.  Deposition is one
of the few quantities that can be resolution-dependent by construction, so this tool
integrates the same analytic band (a_s, band thickness, passes) on several grids and
reports (a) the total absorbed fraction against the exact Beer-Lambert shell value,
and (b) the depth distribution of the dose, which is what feeds the surface skin.

(a) does NOT reach the solver as a power: the consumer normalises the integral
(app.py: w = w_int / w_int.sum(), then sv = gain * area_eff * w / vol), so the absorbed
TOTAL is gain*area_eff by construction and only the SHAPE of the dose can move with the
grid.  (a) therefore measures quadrature quality (sub), and (b) is what a grid study can
actually feel.  Read both before blaming deposition for a C7 delta.

Callers: C7 forensics; cited by audit 5.153.33.
"""
import argparse

import numpy as np

from LBM.GEO.sdf import band_cell_integrals_3d

# Bin edges on the CELL-CENTRE depth (r = (i+0.5)*dx, depth = R - r).  Cells whose centre
# sits outside the sphere but whose volume reaches into the band carry real dose; they are
# reported as a separate "centre<0" bucket so the rows sum to 100 % and this table is never
# subtracted against audit 5.134 frame-based column (that one masks by the real solid field
# and bins on its own edges).
DEPTH_EDGES_MM = (0.0, 0.5, 1.0, 1.5, 3.0, 6.0)


def shell_reference(radius, a_s, band):
    """Exact volume integral of a_s*exp(-a_s*d) over the spherical shell [m^3].

    band_cell_integrals_3d integrates a_s*exp(-a_s*d) over VOLUME, so the reference is
    4*pi*a_s*int_0^band (R-d)^2 exp(-a_s*d) dd -- the (R-d)^2 term is 7 % at
    band/R = 0.118 and must not be dropped when the two grids are compared.
    """
    R, a, b = radius, a_s, band
    ea = np.exp(-a * b)

    def antideriv(d):
        return (R * R * (1.0 - np.exp(-a * d)) / a
                - 2.0 * R * (1.0 - np.exp(-a * d) * (1.0 + a * d)) / a ** 2
                + (2.0 - np.exp(-a * d) * (a * a * d * d + 2.0 * a * d + 2.0)) / a ** 3)
    del ea
    return 4.0 * np.pi * a * antideriv(b)


def one_grid(dx, box, centre, radius, a_s, band, sub, depth_from="centre"):
    n = int(round(box / dx))
    shape = (n, n, n)
    c = (centre, centre, 0.5 * box)
    integ, fill = band_cell_integrals_3d(shape, dx, c, radius, a_s, band, sub=sub)
    tot = float(integ.sum())
    ref = shell_reference(radius, a_s, band)
    idx = np.arange(n)
    off = 0.5 if depth_from == "centre" else 0.0
    xs = (idx + off) * dx - c[0]
    ys = (idx + off) * dx - c[1]
    zs = (idx + off) * dx - c[2]
    rho = np.sqrt(xs[:, None, None] ** 2 + ys[None, :, None] ** 2 + zs[None, None, :] ** 2)
    depth_mm = (radius - rho) * 1e3
    shares = []
    off = float(integ[depth_mm < 0.0].sum()) / tot * 100.0 if tot > 0 else 0.0
    shares.append(off)
    prev = None
    for hi in DEPTH_EDGES_MM[1:]:
        lo = 0.0 if prev is None else prev
        m = (integ > 0.0) & (depth_mm >= lo) & (depth_mm < hi)
        share = float(integ[m].sum()) / tot * 100.0 if tot > 0 else 0.0
        shares.append(share)
        prev = hi
    return n, tot, ref, shares, int((integ > 0.0).sum())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--box", type=float, default=0.053)
    ap.add_argument("--radius", type=float, default=0.0127)
    ap.add_argument("--a-s", type=float, default=180.0)
    ap.add_argument("--band", type=float, default=1.5e-3)
    ap.add_argument("--sub", type=int, action="append", default=None,
                    help="midpoint subdivisions (repeatable; default 4)")
    ap.add_argument("--dx", type=float, action="append", default=None)
    ap.add_argument("--depth-from", choices=("centre", "corner"), default="centre",
                    help="which point of the cell defines its depth bin (corner reproduces\n"
                         "audit 5.134 analytic column; centre is the physical choice)")
    args = ap.parse_args(argv)
    dxs = args.dx or [1.0e-3, 0.8e-3, 0.66e-3]
    subs = args.sub or [4]

    ref = shell_reference(args.radius, args.a_s, args.band)
    print("analytic band: a_s=%.1f 1/m  band=%.2f mm  R=%.4f m" % (args.a_s, args.band * 1e3, args.radius))
    print("exact shell integral = %.6e m^3  (a_s*exp(-a_s*d) over the band volume)" % ref)
    exact = []
    band_mm = args.band * 1e3
    tot_ref = shell_reference(args.radius, args.a_s, args.band)
    prev = 0.0
    for hi in DEPTH_EDGES_MM[1:]:
        lo = prev
        prev = hi
        hi_c = min(hi, band_mm)
        if hi_c <= lo:
            exact.append(0.0)
            continue
        # exact VOLUME share between depths lo and hi (no cell binning at all)
        def _a(d):
            R, a = args.radius, args.a_s
            return (R * R * (1.0 - np.exp(-a * d)) / a
                    - 2.0 * R * (1.0 - np.exp(-a * d) * (1.0 + a * d)) / a ** 2
                    + (2.0 - np.exp(-a * d) * (a * a * d * d + 2.0 * a * d + 2.0)) / a ** 3)
        exact.append(4.0 * np.pi * args.a_s * (_a(hi_c / 1e3) - _a(lo / 1e3)) / tot_ref * 100.0)
    header = "  ".join(["centre<0 "] + ["%4.1f-%4.1f mm" % (DEPTH_EDGES_MM[i], DEPTH_EDGES_MM[i + 1])
                                      for i in range(len(DEPTH_EDGES_MM) - 1)])
    print("  %-6s %-4s %6s %14s %8s   %s"
          % ("dx[mm]", "sub", "cells", "sum [m^3]", "err [%]", header))
    by_dx = {}
    for dx in dxs:
        for sub in subs:
            n, tot, _r, shares, ncells = one_grid(dx, args.box, 0.0265, args.radius, args.a_s,
                                                  args.band, sub, args.depth_from)
            err = (tot - ref) / ref * 100.0
            by_dx.setdefault((dx, sub), tot)
            print("  %-6.3f %-4d %6d %14.6e %+8.3f   %s"
                  % (dx * 1e3, sub, n, tot, err, "  ".join("%8.2f %%" % s for s in shares)))
            print("         cells receiving dose: %d" % ncells)
    shares_by = {}
    for dx in dxs:
        for sub in subs:
            _n, _t, _r, shares, _c = one_grid(dx, args.box, 0.0265, args.radius, args.a_s,
                                              args.band, sub, args.depth_from)
            shares_by[(dx, sub)] = shares
    if len(subs) > 1:
        lo, hi = min(subs), max(subs)
        for dx in dxs:
            if (dx, lo) not in shares_by or (dx, hi) not in shares_by:
                continue
            d = [b - a for a, b in zip(shares_by[(dx, lo)], shares_by[(dx, hi)])]
            print("  shape change dx=%.3f mm sub %d -> %d: %s  (max |d| %.2f pp)"
                  % (dx * 1e3, lo, hi, "  ".join("%+6.2f pp" % v for v in d),
                     max(abs(v) for v in d)))
    print("  exact (volume, no cell binning)                  %s"
          % "  ".join("%8.2f %%" % s for s in [0.0] + exact))
    keys = sorted(by_dx)
    for i in range(1, len(keys)):
        k0, k1 = keys[i - 1], keys[i]
        if k0[1] == k1[1] and abs(k0[0] - k1[0]) > 0:
            rel = (by_dx[k1] - by_dx[k0]) / by_dx[k0] * 100.0
            print("  absorbed-energy change %.3f -> %.3f mm (sub %d): %+.3f %%"
                  % (k0[0] * 1e3, k1[0] * 1e3, k0[1], rel))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
