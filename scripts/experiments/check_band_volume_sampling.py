"""Is the 3-D band book's depth profile grid dependent? (prototype check, no solver)

Role:
    Offline (no solver, no JIT) probe of the continuous band book's depth profile on
    a 3-D analytic sphere at three meshes, against the analytic Beer-Lambert share.
    It also carries a PROTOTYPE sub-cell volume integral (``sub**3`` midpoint
    trilinear samples per cell) that was written during defect-10 triage and NOT
    shipped: measured under the same occupancy convention it moves the profile away
    from the analytic shell at coarse ``dx`` instead of towards it.
Callers:
    one-off evidence for ``docs/devlog/2026-11/2026-11-04.md`` (defect 10 triage);
    the paper-facing table is
    ``tests/docs/experiments/park6_3d_2026-11-01/band_volume_sampling.csv``.

Measured quantity: the share of the band power deposited in the outermost 1.25 mm
when ``lambda = 1.5 mm`` (the analytic Beer-Lambert share is 86.75 %).  The shipped
book samples the SDF at CELL CENTRES; the prototype integrates over the cell.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from LBM.GEO.sdf import continuous_band_weights, sphere_sdf_3d

ROOT = Path(__file__).resolve().parents[2]
RADIUS = 12.7e-3
ABS_COEFF = 180.0
BAND = 1.5e-3
BOX = 0.053
Z_LEN = 0.300
Z_CENTRE = 0.150
OUTER = 1.25e-3


def analytic_outer_share(radius: float = RADIUS, a_s: float = ABS_COEFF,
                         band: float = BAND, outer: float = OUTER) -> float:
    """Share of the absorbed power inside ``outer`` of the surface (fine 1-D integral)."""
    r = np.linspace(radius - band, radius, 200001)
    depth = radius - r
    integrand = a_s * np.exp(-a_s * depth) * 4.0 * np.pi * r * r
    total = float(np.trapezoid(integrand, r))
    mask = depth <= outer
    part = float(np.trapezoid(np.where(mask, integrand, 0.0), r))
    return part / total if total > 0.0 else 0.0


def _lerp_axis(field: np.ndarray, axis: int, t: float) -> np.ndarray:
    out = np.empty_like(field)
    head = [slice(None)] * field.ndim
    tail = [slice(None)] * field.ndim
    head[axis] = slice(0, -1)
    tail[axis] = slice(1, None)
    out[tuple(head)] = (1.0 - t) * field[tuple(head)] + t * field[tuple(tail)]
    last = [slice(None)] * field.ndim
    last[axis] = slice(-1, None)
    out[tuple(last)] = field[tuple(last)]
    return out


def subcell_weights(sdf: np.ndarray, solid: np.ndarray, dx: float, sub: int):
    """PROTOTYPE ``sub**3`` midpoint volume integral of ``a_s exp(-a_s d)``."""
    inside = solid
    idx = np.nonzero(inside)
    box = tuple(slice(max(0, int(v.min()) - 1), min(n, int(v.max()) + 2))
                for v, n in zip(idx, inside.shape))
    sdf_l = sdf[box]
    acc = np.zeros_like(sdf_l)
    fill = np.zeros_like(sdf_l)
    k = (np.arange(sub) + 0.5) / sub
    for tu in k:
        sx = _lerp_axis(sdf_l, 0, float(tu))
        for tv in k:
            sy = _lerp_axis(sx, 1, float(tv))
            for tw in k:
                d = _lerp_axis(sy, 2, float(tw))
                ok = d >= 0.0
                acc += np.where(ok & (d <= BAND), ABS_COEFF * np.exp(-ABS_COEFF * np.clip(d, 0.0, None)), 0.0)
                fill += ok
    fill = fill / float(sub ** 3)
    occ = inside[box].astype(float)
    active = fill > 1.0e-3
    w = np.zeros_like(sdf_l)
    w[active] = acc[active] * (occ[active] / fill[active])
    out = np.zeros_like(sdf)
    out[box] = w
    total = float(out.sum())
    return (out / total if total > 0.0 else out), float(1.0 - np.exp(-ABS_COEFF * BAND))


def measure(dx: float, sampling: int) -> dict:
    nx = max(4, int(round(BOX / dx)))
    nz = max(8, int(round(Z_LEN / dx)))
    sdf = sphere_sdf_3d(nx, nx, nz, dx, RADIUS, (0.5 * BOX, 0.5 * BOX, Z_CENTRE))
    solid = sdf > 0.0
    if sampling <= 1:
        w, gain = continuous_band_weights(
            sdf, solid, dx, ABS_COEFF, BAND,
            solid_fraction=np.where(solid, 1.0, 0.0), support="shell")
        weight = "cell-centred (shipped)"
    else:
        w, gain = subcell_weights(sdf, solid, dx, sampling)
        weight = f"subcell-{sampling} (prototype)"
    depth = np.where(solid, sdf, 0.0)
    outer = solid & (depth <= OUTER)
    cells = int((w > 0.0).sum())
    share = float(w[outer].sum())
    mean_depth = float((w * np.clip(depth, 0.0, None)).sum() * 1e3)
    return {
        "dx_mm": dx * 1e3,
        "sampling": sampling,
        "weight": weight,
        "gain": gain,
        "cells": cells,
        "outer_share_pct": 100.0 * share,
        "mean_depth_mm": mean_depth,
        "solid_volume_mm3": float(solid.sum()) * (dx * 1e3) ** 3,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dx-mm", nargs="+", type=float, default=[2.0, 1.0, 0.6625])
    ap.add_argument("--sampling", nargs="+", type=int, default=[1, 4])
    ap.add_argument("--csv", type=Path, default=None)
    args = ap.parse_args()
    target = 100.0 * analytic_outer_share()
    rows = [measure(dx_mm * 1e-3, sampling)
            for dx_mm in args.dx_mm for sampling in args.sampling]
    print(f"analytic outer share (0-1.25 mm, lambda=1.5 mm) = {target:.2f} %")
    print("| dx [mm] | weights | cells | outer 0-1.25 mm [%] | mean deposit depth [mm] |")
    print("|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['dx_mm']:.4g} | {r['weight']} | {r['cells']} | "
              f"{r['outer_share_pct']:.2f} | {r['mean_depth_mm']:.3f} |")
    if args.csv is not None:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
