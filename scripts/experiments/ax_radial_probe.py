#!/usr/bin/env python
"""Role: matched-depth radial probe of an axisymmetric 3D checkpoint frame (gas and solid),
optionally compared against the OpenFOAM reference probe series at the same instant.

Callers: docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md section 5.225;
docs/design/acceptance_rescoping_2026-11-23.md section 8.76.17.

Why it exists: surface/centre point probes hide the fact that the gas and the solid can be
off in opposite directions. The reference reports gas at r = 0 / 6.25 / 12.2 mm on the equator
(data/reference/park_macro_tga/<T>K/of3d/temperature_probes_1s.csv, columns
t, T_gas_center, T_gas_mid, T_gas_surface, Ts_center, Ts_mid, Ts_surface), so the same three
depths must be read from our frame before blaming either phase.

Conventions: ax frame shape is (NR, NZ), r = (j + 0.5) * dx, stored scalars are 250 + 2050 * S.
The equator slab is z_index +-1 unless --slab 0.
"""

from __future__ import annotations

import argparse
import csv
import sys

import numpy as np

T0 = 250.0
SC = 2050.0


def read_ref_row(path, t_target):
    """Return (gas0, gas6.25, gas12.2, sol0, sol6.25, sol12.2, t) at the closest time."""
    best = None
    with open(path, encoding="utf-8") as f:
        for row in csv.reader(f):
            if not row or row[0].startswith("#"):
                continue
            try:
                vals = [float(x) for x in row[:7]]
            except ValueError:
                continue
            if len(vals) < 7:
                continue
            if best is None or abs(vals[0] - t_target) < abs(best[0] - t_target):
                best = vals
    if best is None:
        raise SystemExit(f"NO TEETH: no numeric row in {path}")
    if abs(best[0] - t_target) > 1.01:
        raise SystemExit(
            f"reference row at t={best[0]:.3f} s is too far from t={t_target:.3f} s"
        )
    return best[1], best[2], best[3], best[4], best[5], best[6], best[0]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("frame", help="ax checkpoint .npz")
    ap.add_argument("--dx", type=float, default=1.0e-3)
    ap.add_argument("--z-centre", type=float, default=0.15, help="sphere centre z [m]")
    ap.add_argument("--radii", type=float, nargs="+", default=[0.0, 6.25e-3, 12.2e-3])
    ap.add_argument("--slab", type=int, default=1, help="+-z cells averaged (default 1)")
    ap.add_argument("--ref", default="", help="reference temperature_probes_1s.csv")
    ap.add_argument("--ref-time", type=float, default=150.0)
    args = ap.parse_args(argv)

    with np.load(args.frame, allow_pickle=False) as f:
        ts = T0 + SC * np.asarray(f["TS_S"], dtype=np.float64)
        tf = T0 + SC * np.asarray(f["TF_S"], dtype=np.float64)
    if ts.ndim != 2:
        raise SystemExit(f"expected an axisymmetric (NR, NZ) frame, got {ts.shape}")
    nz = ts.shape[1]
    zc = round(args.z_centre / args.dx)
    if not 0 <= zc < nz:
        raise SystemExit(f"z centre index {zc} outside [0, {nz})")
    lo = max(0, zc - args.slab)
    hi = min(nz, zc + args.slab + 1)

    ref = None
    if args.ref:
        ref = read_ref_row(args.ref, args.ref_time)
        print(f"reference t = {ref[6]:.3f} s  ({args.ref})")

    print(
        f"== {args.frame}   z slab [{lo}, {hi})  r = (j + 0.5) * {args.dx:.4g} m"
    )
    for rt in args.radii:
        j = max(0, min(round(rt / args.dx - 0.5), ts.shape[0] - 1))
        g = float(tf[j, lo:hi].mean())
        s = float(ts[j, lo:hi].mean())
        line = (
            f"   r = {rt * 1e3:6.2f} mm  (idx {j:2d}, r = {(j + 0.5) * args.dx * 1e3:6.2f} mm)"
            f"   gas {g:8.2f}   solid {s:8.2f}"
        )
        if ref is not None:
            depth = round(rt * 1e3)
            if depth in (0, 6, 12):
                k = {0: 0, 6: 1, 12: 2}[depth]
                rg = ref[k]
                rs = ref[3 + k]
                line += (
                    f" | ref gas {rg:8.2f} (d {g - rg:+7.2f})"
                    f"  solid {rs:8.2f} (d {s - rs:+7.2f})"
                )
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
