"""ax_expansion_drive_census.py -- where the Darcy-capacity throttle can even reach.

WHY THIS EXISTS (a retraction, not a confirmation)
--------------------------------------------------
The thermal-expansion arm of the volume-source projection drove `u_max` to 0.285 LU on
`park_macro_ax_m3_688_asphere_dry_ofgeom_h300_ofalign_kt_ab1` (report section 12).  The
diagnosis written there was "the pore cannot carry a demanded divergence, so the projection
pushes it all into velocity, and the fix is to scale the demand by the local Darcy capacity".
The capacity knob was built (`basic.pyroVolumeProjectionMobility`), and the SAME leg with the
knob armed read `u_max` 0.28533 against 0.28537 without -- a 1.4e-5 relative change.

This instrument is the reason: it reads the leg's own checkpoint and answers two questions
that the arm-level log cannot.

1. What fraction of the domain carries ANY Darcy resistance?  (Measured on this family:
   281 of 16 200 cells = 1.7 % -- the particle; the carrier-gas annulus has coefDarcy = 0.)
2. Where does the fastest cell sit, and what is the capacity there?  (Measured: `u_max` lives
   on a cell with `coefDarcy == 0` and `solid == 0`, i.e. free gas, where the capacity factor
   is exactly 1 by construction.)

So the throttle is inert on this leg's maximum velocity, and the "the pore over-drives the
velocity" account of the 0.285 is REFUTED for this leg -- it is a bulk flow through the
un-resisted carrier gas, which no per-cell drag capacity can attenuate.

Both numbers must be read from a checkpoint of the leg in question, because they are
properties of the GEOMETRY (where the porous zones are) rather than of the knob.

Usage
-----
    PYTHONPATH=src python scripts/experiments/ax_expansion_drive_census.py <checkpoint.npz>

Pure numpy: it reads the `.npz` a run left behind and never constructs a solver, so it can
run next to a live leg without touching the Taichi compile cache.

ASCII output only (AGENTS: a judgement console must be GBK-encodable).
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

VELOCITY_LIMIT_LU = 0.3   # src/LBM/util/constant.py, shared with the ax flow collision


def capacity(coef_darcy, solid, nu_lu):
    """The solver's own one-step Darcy capacity, 1/(1 + beta/2), beta = eps*nu_lu*coefDarcy."""
    eps = np.maximum(1.0 - solid, 1e-12)
    beta = eps * nu_lu * coef_darcy
    return 1.0 / (1.0 + 0.5 * beta), beta


def census(npz_path, nu_lu=None):
    z = np.load(npz_path)
    for key in ("coefDarcy", "solid", "v"):
        if key not in z.files:
            raise SystemExit(f"{npz_path}: no '{key}' in this checkpoint "
                             f"(files: {sorted(z.files)})")
    cd = np.asarray(z["coefDarcy"], dtype=np.float64)
    so = np.asarray(z["solid"], dtype=np.float64)
    v = np.asarray(z["v"], dtype=np.float64)
    speed = np.hypot(v[..., 0], v[..., 1])
    if nu_lu is None:
        # beta needs the lattice viscosity; without it only the zero-drag census is decidable
        nu_lu = float("nan")
    cap, beta = capacity(cd, so, nu_lu)
    beta_max = float(np.nanmax(beta)) if np.isfinite(nu_lu) else float("nan")
    k = np.unravel_index(int(np.argmax(speed)), speed.shape)
    out = {
        "shape": cd.shape,
        "cells": int(cd.size),
        "drag_cells": int((cd > 0).sum()),
        "drag_fraction": float((cd > 0).mean()),
        "umax": float(speed[k]),
        "umax_cell": (int(k[0]), int(k[1])),
        "umax_coef_darcy": float(cd[k]),
        "umax_solid": float(so[k]),
        "umax_capacity": float(cap[k]) if np.isfinite(nu_lu) else float("nan"),
        "capacity_min": float(np.nanmin(cap)) if np.isfinite(nu_lu) else float("nan"),
        "beta_max": beta_max,
        "cells_capacity_below_99": int(np.sum(cap < 0.99)) if np.isfinite(nu_lu) else -1,
        "top20_capacities": sorted({round(float(cap[i, j]), 6)
                                    for i, j in zip(*np.unravel_index(
                                        np.argsort(speed.ravel())[::-1][:20], speed.shape))}),
    }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--nu-lu", type=float, default=None,
                    help="lattice viscosity; without it the capacity column is undecidable "
                         "and only the zero-drag census is reported")
    args = ap.parse_args()
    p = pathlib.Path(args.checkpoint)
    if not p.exists():
        cands = sorted(pathlib.Path(".").glob(f"**/{p.name}"))
        if not cands:
            raise SystemExit(f"no such checkpoint: {p}")
        p = cands[0]
        print(f"[census] resolved to {p}")
    r = census(p, nu_lu=args.nu_lu)
    print(f"[census] {p}")
    print(f"  grid {r['shape']}  cells {r['cells']}")
    print(f"  cells carrying ANY Darcy resistance = {r['drag_cells']} "
          f"({100.0 * r['drag_fraction']:.2f} %)")
    print(f"  u_max = {r['umax']:.5f} LU at (i,j) = {r['umax_cell']}")
    print(f"    coefDarcy there = {r['umax_coef_darcy']:.3e}   solid = {r['umax_solid']:.4f}")
    if r["drag_cells"] and args.nu_lu is not None:
        print(f"    capacity there = {r['umax_capacity']:.6f}")
        print(f"  beta over the grid: max {r['beta_max']:.4f}; "
              f"capacity min {r['capacity_min']:.6f}, "
              f"{r['cells_capacity_below_99']} cells below 0.99")
        print(f"  capacities of the 20 fastest cells: {r['top20_capacities']}")
    verdict = (
        "the throttle CANNOT touch this leg's u_max (the fastest cells sit where the capacity "
        "is 1); an amplitude problem here is not a local-drag problem"
        if all(c == 1.0 for c in r["top20_capacities"]) and args.nu_lu is not None
        else "the fastest cells do sit in the throttled region; the knob can move this reading"
    )
    print(f"  VERDICT: {verdict}")
    print(f"  (velocity limiter for scale: VELOCITY_LIMIT = {VELOCITY_LIMIT_LU} LU)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
