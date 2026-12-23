"""Role: integrate a solid-phase source term over checkpoint frames and compare it with stored
enthalpy, so a closure can be priced without any host-side channel model.
Callers: docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md 5.76.10; ad-hoc pricing of the
temperature vs faceFlux solid conduction closures.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np

CP_SOLID = 1800.0      # J/(kg K), park6 wood
RHO_MATRIX = 1050.0    # kg/m^3; the bed density is rhos = solid*RHO_MATRIX


def frames(leg):
    return sorted(glob.glob(os.path.join(leg, "step_*.npz")))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--leg", action="append", required=True, metavar="NAME=DIR")
    ap.add_argument("--dx", type=float, default=1e-3)
    ap.add_argument("--dt", type=float, default=2.5e-3)
    ap.add_argument("--cap", type=float, default=630.0 * 1800.0,
                    help="volumetric heat capacity J/(m3 K) of the solid material")
    ap.add_argument("--v-ref", type=float, default=250.0)
    ap.add_argument("--v-scale", type=float, default=2050.0)
    ap.add_argument("--arch", choices=("3d", "ax"), default="3d",
                    help="cell geometry: 3d uses dx**3, ax uses the ring volume 2*pi*r*dr*dz")
    ap.add_argument("--dr", type=float, default=1e-3)
    ap.add_argument("--dz", type=float, default=1e-3)
    ap.add_argument("--t-min", type=float, default=None)
    ap.add_argument("--t-max", type=float, default=None)
    args = ap.parse_args(argv)

    vol = args.dx ** 3
    rc = 0
    for spec in args.leg:
        if "=" not in spec:
            raise SystemExit("--leg expects NAME=DIR, got %r" % spec)
        name, leg = spec.split("=", 1)
        files = frames(leg)
        rows = []
        for path in files:
            z = np.load(path)
            if "TS_S" not in z.files or "solid" not in z.files:
                continue
            t = float(z["t"])
            if args.t_min is not None and t < args.t_min:
                continue
            if args.t_max is not None and t > args.t_max:
                continue
            solid = z["solid"]
            # cp*rhos (the operator's `cap_raw`), not cap*solid: rhos already is
            # solid*RHO_MATRIX, so the old form understated both columns by 1/solid
            # (= 1.667 on park6).  The ratio stored/P_src was unaffected (audit 5.145).
            rho_s = z["rhos"] if "rhos" in z.files else RHO_MATRIX * solid
            cap_s = CP_SOLID * rho_s
            temp = args.v_ref + args.v_scale * z["TS_S"]
            if args.arch == "ax":
                nr = solid.shape[0]
                rr = (np.arange(nr, dtype=float) + 0.5) * args.dr
                volw = (2.0 * np.pi * rr * args.dr * args.dz)[:, None]
                mass = float((cap_s * (temp - 305.0) * volw).sum())
                src = 0.0
                if "TS_dS" in z.files:
                    src = float((z["TS_dS"] * cap_s * volw).sum()) * args.v_scale / args.dt
            else:
                mass = float((cap_s * (temp - 305.0)).sum()) * vol
                src = 0.0
                if "TS_dS" in z.files:
                    src = float((z["TS_dS"] * cap_s).sum()) * vol * args.v_scale / args.dt
            stored = mass
            rows.append((t, stored, src))
        if len(rows) < 2:
            print("NO TEETH %s: %d usable frames in %s" % (name, len(rows), leg))
            rc = max(rc, 2)
            continue
        print("== %s (%d frames, %s..%s)" % (name, len(rows), files[0], files[-1]))
        for t, stored, src in rows:
            print("   t=%8.3f  stored=%10.3f J  P_src=%+9.3f W" % (t, stored, src))
        integ = 0.0
        for i in range(len(rows) - 1):
            span = rows[i + 1][0] - rows[i][0]
            integ += 0.5 * (rows[i][2] + rows[i + 1][2]) * span
        d_e = rows[-1][1] - rows[0][1]
        span = rows[-1][0] - rows[0][0]
        rate = rows[-1][1] - rows[-2][1]
        rate_span = rows[-1][0] - rows[-2][0]
        print("   window %.3f..%.3f s (%.3f s)" % (rows[0][0], rows[-1][0], span))
        print("   integral P_src dt = %10.3f J (mean %+8.3f W)" % (integ, integ / span))
        print("   stored dE         = %10.3f J (last-interval rate %.3f W)" % (d_e, rate / rate_span))
        if abs(integ) < 1e-9:
            print("   NOTE dS is zero in every frame (consumed by the faceFlux adapter) ->"
                  " deficit not computable; compare the last-interval rate with booked")
            continue
        deficit = d_e - integ
        print("   deficit           = %10.3f J (%.1f %%)  => %+8.3f W"
              % (deficit, 100.0 * deficit / d_e, deficit / span))
    return rc


if __name__ == "__main__":
    sys.exit(main())
