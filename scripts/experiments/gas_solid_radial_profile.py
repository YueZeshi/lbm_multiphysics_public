"""Print gas and solid temperature in radial shells, plus the local gas-solid gap.

Role:
    Measures the spatial structure that the CL-2 falsifier points at (design
    8.42.5): for each radial shell around the particle centre it prints the
    volume-weighted gas temperature, the solid-volume-weighted solid temperature
    and their gap, so the exchange term h*SAV*(T_g - T_s) can be priced shell by
    shell instead of only at the two configured point probes. At 20 s the surface
    gap is +30.9 K against the reference's +5.3 K (audit 5.153.38), and the open
    question is whether that comes from the gas bath (our box gives 13.8 mm of
    clearance to an 879 K wall where the reference cylinder gives 40 mm) or from
    the exchange itself -- this script separates the two by showing where the gas
    is already hot.
Callers:
    operator (acceptance work, design 8.30/8.31 EX-2); imported by nothing.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

V_REF, V_SCALE = 250.0, 2050.0
CENTRE = (0.0265, 0.0265, 0.150)


def temperature(s):
    return V_REF + np.asarray(s, dtype=np.float64) * V_SCALE


def load(path, dx):
    with np.load(path, allow_pickle=False) as d:
        ts = temperature(d["TS_S"])
        tf = temperature(d["TF_S"])
        solid = np.asarray(d["solid"], dtype=np.float64)
        coef = np.asarray(d["TS_exchangeCoef"], dtype=np.float64)
        surf = np.asarray(d["TS_exchangeSurface"], dtype=np.float64)
        rhos = np.asarray(d["rhos"], dtype=np.float64)
        stamp = float(np.asarray(d["tLattice"]).ravel()[0])
    return ts, tf, solid, coef, surf, rhos, stamp


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--leg", action="append", required=True, help="LABEL=DIR (DIR holds ckpt/step_*.npz)")
    ap.add_argument("--dx", type=float, default=1e-3)
    ap.add_argument("--dt", type=float, default=2.5e-3)
    ap.add_argument("--centre", type=float, nargs=3, default=list(CENTRE))
    ap.add_argument("--edges-mm", type=float, nargs="+",
                    default=[0.0, 2.0, 4.0, 6.25, 8.0, 10.0, 11.7, 12.2, 12.7, 14.0, 16.0, 20.0, 26.5])
    args = ap.parse_args(argv)

    edges = np.array(args.edges_mm) * 1e-3
    for spec in args.leg:
        if "=" not in spec:
            raise SystemExit("--leg wants LABEL=DIR, got %r" % spec)
        label, path = spec.split("=", 1)
        frames = sorted((Path(path) / "ckpt").glob("step_*.npz"))
        if not frames:
            raise SystemExit("NO TEETH: no frames under %s/ckpt" % path)
        print("")
        print("leg %s" % label)
        print("| r band [mm] | t [s] | n_bulk | T_gas_bulk [K] | n_solid | T_solid [K] | T_gas_int [K] "
              "| gap_int [K] | solid_frac | P_exch [W] |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for frame in frames:
            ts, tf, solid, coef, surf, rhos, stamp = load(frame, args.dx)
            t = stamp * args.dt
            nx, ny, nz = ts.shape
            x = (np.arange(nx) + 0.5) * args.dx
            y = (np.arange(ny) + 0.5) * args.dx
            z = (np.arange(nz) + 0.5) * args.dx
            X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
            r = np.sqrt((X - args.centre[0]) ** 2 + (Y - args.centre[1]) ** 2 + (Z - args.centre[2]) ** 2)
            gas = solid <= 1e-6
            sol = solid > 1e-6
            for lo, hi in zip(edges[:-1], edges[1:]):
                m = (r >= lo) & (r < hi)
                ng = int((m & gas).sum())
                ns = int((m & sol).sum())
                tg = float(tf[m & gas].mean()) if ng else float("nan")
                tsl = float(np.average(ts[m & sol], weights=solid[m & sol])) if ns else float("nan")
                tgi = float(tf[m & sol].mean()) if ns else float("nan")
                gap = tgi - tsl if ns else float("nan")
                # The kernel (src/LBM/LBM3D/_evolution.py:637-653) applies
                # coef*surf*(Tf-Ts) on cells with 0 < solid < 1 and rhos > tol; it does
                # NOT scale by the local solid fraction, because exchangeSurface is an
                # interfacial area density of the bed, not of the remaining solid.
                # Using the checkpoint fields reproduces solid_power_parts.py exactly;
                # multiplying by solid under-counts by the local burn-out factor.
                kern = m & (solid > 0) & (solid < 1) & (rhos > 1e-12)
                p_ex = float((coef[kern] * surf[kern] * (tf[kern] - ts[kern])).sum()) * args.dx ** 3
                sfrac = float(np.average(solid[m & sol])) if ns else float("nan")
                print("| %.2f-%.2f | %.1f | %d | %.2f | %d | %.2f | %.2f | %s | %s | %+.3f |"
                      % (lo * 1e3, hi * 1e3, t, ng, tg, ns, tsl, tgi,
                         "nan" if np.isnan(gap) else "%+.2f" % gap,
                         "nan" if np.isnan(sfrac) else "%.4f" % sfrac, p_ex))
    return 0


if __name__ == "__main__":
    sys.exit(main())
