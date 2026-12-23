"""Contact area a mesh resolves for one sphere, per format and dx (synthetic).

Role: park6_interface_area.py measures the contact area on legs that exist; this
rebuilds it from the analytic occupancy at any dx, so the 3D/ax ratio can be
followed past the handful of meshes a leg was run on.  The occupancy comes from
src/LBM/GEO/_volume_fraction.py, the same routine the loader uses, so the areas
are comparable with the archived leg readings.
The contact predicate only needs the cut/full/empty class of each cell, not the
exact occupancy value: --fast grades the class geometrically (provably full /
provably empty / cut) instead of evaluating the box-sphere integral, which is
what makes the 0.3 mm rungs affordable.  Exact and fast areas must agree on the
meshes both can reach -- the gate in tests/core/test_park6_contact_area_ladder.py
pins that.
Callers: audit 5.32, README 8.128, tests/core/test_park6_contact_area_ladder.py.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from park6_interface_area import contact_area, solid_volume

from LBM.GEO._volume_fraction import (
    axisymmetric_sphere_occupancy,
    cartesian_sphere_occupancy,
)

RADIUS = 0.0127
PAD = 2.0
DXS = (1.0e-3, 0.9e-3, 0.8e-3, 0.7e-3, 0.66e-3, 0.6e-3, 0.5e-3)
CUT = 0.5  # any value in (0, 1): the contact predicate only reads the class


def _grid(dx, radius):
    n = int(np.ceil((2.0 * radius + 2.0 * PAD * dx) / dx))
    centre = 0.5 * n * dx
    return n, (centre, centre, centre)


def synthetic_3d(dx, radius=RADIUS, fast=False):
    n, centre = _grid(dx, radius)
    if not fast:
        return cartesian_sphere_occupancy((n, n, n), dx, centre, radius), dx
    low = np.arange(n, dtype=np.float64) * dx - centre[0]
    high = low + dx
    reach = np.maximum(np.abs(low), np.abs(high))
    far = np.sqrt(reach[:, None, None] ** 2 + reach[None, :, None] ** 2
                  + reach[None, None, :] ** 2)
    axis = np.where(np.sign(low) == np.sign(high), np.minimum(np.abs(low), np.abs(high)), 0.0)
    near = np.sqrt(axis[:, None, None] ** 2 + axis[None, :, None] ** 2
                  + axis[None, None, :] ** 2)
    alpha = np.where(near >= radius, 0.0, CUT)
    alpha[far <= radius] = 1.0
    return alpha, dx


def synthetic_ax(dx, radius=RADIUS):
    nr = int(np.ceil((radius + PAD * dx) / dx))
    nz = int(np.ceil((2.0 * radius + 2.0 * PAD * dx) / dx))
    zc = 0.5 * nz * dx
    return axisymmetric_sphere_occupancy(nr, nz, dx, zc, radius), dx


def row(label, dx, solid, fmt, radius=RADIUS):
    area = contact_area(solid, dx, fmt)
    vol = solid_volume(solid, dx, fmt)
    exact = 4.0 / 3.0 * np.pi * radius ** 3
    sphere_area = 4.0 * np.pi * radius ** 2
    return dict(label=label, dx=dx, area=area, vsolid=vol,
                area_ref=area / sphere_area, vol_err=vol / exact - 1.0,
                per_volume=area / vol if vol > 0.0 else float("nan"))


def ladder(dxs=DXS, radius=RADIUS, fast=False):
    out = []
    for dx in dxs:
        a3, d3 = synthetic_3d(dx, radius, fast=fast)
        ax, dax = synthetic_ax(dx, radius)
        out.append((row("3d", d3, a3, "3d", radius), row("ax", dax, ax, "ax", radius)))
    return out


def format_table(pairs, fast=False):
    lines = []
    if fast:
        lines.append("%-5s %7s %12s %10s" % ("fmt", "dx[mm]", "contact[m2]", "A/A_sph"))
    else:
        lines.append("%-5s %7s %12s %10s %12s %9s %10s"
                     % ("fmt", "dx[mm]", "contact[m2]", "A/A_sph", "V_solid[m3]",
                        "dV/V[%]", "A/V[1/m]"))
    for pair in pairs:
        for r in pair:
            if fast:
                lines.append("%-5s %7.3f %12.4e %10.4f"
                             % (r["label"], r["dx"] * 1e3, r["area"], r["area_ref"]))
            else:
                lines.append("%-5s %7.3f %12.4e %10.4f %12.4e %9.3f %10.4e"
                             % (r["label"], r["dx"] * 1e3, r["area"], r["area_ref"],
                                r["vsolid"], 100.0 * r["vol_err"], r["per_volume"]))
    lines.append("")
    lines.append("%-7s %14s %14s" % ("dx[mm]", "A3d/Aax", "A/A_sph (3d, ax)"))
    for three, ax in pairs:
        lines.append("%-7.3f %14.4f %9.4f %9.4f"
                     % (three["dx"] * 1e3, three["area"] / ax["area"],
                        three["area_ref"], ax["area_ref"]))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dx", type=float, action="append", default=[],
                    help="dx in metres; repeatable (default: 1.0 .. 0.5 mm)")
    ap.add_argument("--fast", action="store_true",
                    help="grade cut/full/empty instead of the box-sphere integral"
                         " (area only, no volume check)")
    args = ap.parse_args(argv)
    dxs = tuple(args.dx) if args.dx else DXS
    pairs = ladder(dxs, fast=args.fast)
    print(format_table(pairs, fast=args.fast))
    if not args.fast:
        for three, ax in pairs:
            for r in (three, ax):
                if abs(r["vol_err"]) > 1e-6:
                    print("NO TEETH: %s at dx=%.2f mm integrates V to %+.2e of the sphere"
                          % (r["label"], r["dx"] * 1e3, r["vol_err"]))
                    return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
