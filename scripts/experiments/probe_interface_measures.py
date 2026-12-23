"""Audit the cut-cell interface measures (PLIC) of one archive against the analytic sphere.

Role:
    Read-only probe.  Prints, for a park6 leg archive, the solid-fraction inventory and
    centroid, the interface-area inventory carried by the PLIC fields, and the radial
    distribution of that area -- so the 3D PLIC book can be compared with the ax one and
    with the analytic sphere (V = 4/3 pi R^3, A = 4 pi R^2, centre at the declared point).

Callers:
    manual; the numbers go into the experiment README / audit doc.  Not a gate.

Why it exists:
    The 68 mm-box verdict refuted the wall-gap model, so the residual has to be an
    intrinsic caliper difference.  Two candidates remain: the scalar lattice (D3Q7 vs
    D2Q5) and the cut-cell interface book.  This probe measures the second one.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def _sphere(radius_m: float) -> tuple[float, float]:
    return 4.0 / 3.0 * np.pi * radius_m**3, 4.0 * np.pi * radius_m**2


def _shell_share(dist: np.ndarray, area: np.ndarray, radius: float, bands: int) -> list[float]:
    edges = np.linspace(0.0, radius, bands + 1)
    total = float(area.sum())
    out = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=False):
        mask = (dist >= lo) & (dist < hi + (1e-12 if hi == radius else 0.0))
        out.append(float(area[mask].sum()) / total if total > 0 else 0.0)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive", required=True, type=Path)
    ap.add_argument("--dx", type=float, required=True, help="metres")
    ap.add_argument("--radius", type=float, required=True, help="sphere radius, metres")
    ap.add_argument("--axisym", action="store_true", help="ax archive: (nr, nz) half-plane")
    ap.add_argument("--centre", default="", help="comma list; default = occupancy centroid")
    ap.add_argument("--bands", type=int, default=6)
    args = ap.parse_args(argv)

    data = np.load(args.archive)
    if "solid" not in data.files:
        print(f"NO TEETH: {args.archive} has no 'solid'", file=sys.stderr)
        return 2
    solid = np.asarray(data["solid"], dtype=np.float64)
    dx = args.dx

    if args.axisym:
        nr, nz = solid.shape
        r = (np.arange(nr) + 0.5) * dx
        z = (np.arange(nz) + 0.5) * dx
        w = 2.0 * np.pi * r[:, None] * dx * dx
        vol = float((solid * w).sum())
        zc = float((solid * w * z[None, :]).sum()) / vol if vol else float("nan")
        centre = np.array([0.0, zc])
        dist = np.sqrt(r[:, None] ** 2 + (z[None, :] - zc) ** 2)
    else:
        nx, ny, nz = solid.shape
        vol_cell = dx**3
        vol = float(solid.sum() * vol_cell)
        if args.centre:
            centre = np.array([float(v) for v in args.centre.split(",")])
        else:
            idx = np.argwhere(solid > 0)
            wts = solid[tuple(idx.T)]
            centre = ((idx + 0.5) * dx * wts[:, None]).sum(axis=0) / wts.sum()
        xs = (np.arange(nx) + 0.5) * dx - centre[0]
        ys = (np.arange(ny) + 0.5) * dx - centre[1]
        zs = (np.arange(nz) + 0.5) * dx - centre[2]
        dist = np.sqrt(xs[:, None, None] ** 2 + ys[None, :, None] ** 2 + zs[None, None, :] ** 2)

    v_an, a_an = _sphere(args.radius)
    print(f"## interface measures — {args.archive}")
    print(f"caliper: {'axisym' if args.axisym else '3D'}  dx={dx * 1e3:.3f} mm  R={args.radius * 1e3:.3f} mm")
    print(f"centroid: {np.array2string(centre * 1e3, precision=3)} mm")
    print()
    print("| quantity | value | analytic | ratio |")
    print("|---|---|---|---|")
    print(f"| solid volume [mm3] | {vol * 1e9:.3f} | {v_an * 1e9:.3f} | {vol / v_an:.5f} |")
    for name in ("TS_radiation_surface", "TS_exchangeSurface", "TS_fluid_radiation_surface"):
        if name not in data.files:
            continue
        field = np.asarray(data[name], dtype=np.float64)
        # The PLIC contract is  sum(S/V * V_cell) == A_total  with S/V stored as a
        # dimensionless S/V*dx, so A = sum(field) * dx^2 * (dim-appropriate weight).
        if args.axisym:
            r = (np.arange(field.shape[0]) + 0.5) * dx
            w = 2.0 * np.pi * r[:, None] * dx * dx
            area = float((field * w).sum()) * dx
        else:
            area = float(field.sum()) * dx**2
        print(f"| {name} integral [mm2] | {area * 1e6:.6f} | {a_an * 1e6:.6f} | {area / a_an:.5f} |")
    print()
    field_name = "TS_radiation_surface" if "TS_radiation_surface" in data.files else None
    if field_name:
        field = np.asarray(data[field_name], dtype=np.float64)
        shares = _shell_share(dist, field, args.radius, args.bands)
        print(f"| r band [mm] | {field_name} share |")
        print("|---|---|")
        edges = np.linspace(0.0, args.radius, args.bands + 1)
        for lo, hi, share in zip(edges[:-1], edges[1:], shares, strict=False):
            print(f"| {lo * 1e3:.1f}-{hi * 1e3:.1f} | {share:.4f} |")
        print()
        print("NOTE: for a sphere every band should carry (R^2-r^2) weight for a shell")
        print("      average, so a flat share means the area sits on one shell only.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
