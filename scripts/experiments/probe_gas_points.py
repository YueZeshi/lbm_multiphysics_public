"""Gas temperature at MATCHED POINTS around the particle, both calipers.

Role:
    Sample the gas field (``TF_S``, normalised) at points defined by their offset
    from the particle surface, on two axes: radial (equator, outward toward the
    wall) and axial (rear pole, downstream). Report both sides side by side.

Callers:
    operator (evidence for the 3D-vs-ax heat-path decomposition, section 8.59)

Why points and not a shell:
    A radial shell is NOT geometrically comparable between the calipers: the ax
    band 12.9-17.7 mm sits in the annulus between the particle and a 25.5 mm tube,
    while the same spherical shell in a 53 mm box also covers upstream/downstream
    gas. The first version of this tool compared those shells and reported a 193 K
    difference that means nothing. Offsets from the SURFACE are comparable.

Exit codes:
    0 read and compared; 2 NO TEETH (missing file/field, point outside the domain,
    absurd temperature outside the declared band).
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

TRANGE = (250.0, 2300.0)


def _no_teeth(msg: str) -> int:
    print(f"NO TEETH: {msg}", file=sys.stderr)
    return 2


def _field(npz: str, name: str) -> np.ndarray:
    with np.load(npz) as d:
        if name not in d:
            raise KeyError(f"{npz}: no field {name!r}")
        return np.asarray(d[name], dtype=np.float64)


def _t(field: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return lo + field * (hi - lo)


def _surface_radius_ax(solid: np.ndarray, dx: float) -> float:
    """Particle radius from the solid mask, ignoring wall rows.

    The axisymmetric ``solid`` field also marks the tube wall, so a plain
    ``max(r where solid)`` returns the wall radius. The porous particle sits at the
    bulk fraction (0.6); wall cells are solid = 1 and are excluded here.
    """
    nr = solid.shape[0]
    r = (np.arange(nr) + 0.5) * dx
    part = (solid > 0.3) & (solid < 0.9)
    hit = r[part.any(axis=1)]
    if hit.size == 0:
        raise ValueError("no porous (0.3 < solid < 0.9) cell found on the axisymmetric side")
    return float(hit.max())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ax", required=True)
    ap.add_argument("--three-d", required=True, dest="three_d")
    ap.add_argument("--dx", type=float, default=1e-3)
    ap.add_argument("--offsets", default="1,2,5,10", help="mm from the surface")
    ap.add_argument("--field", default="TF_S")
    args = ap.parse_args(argv)

    lo, hi = TRANGE
    try:
        s3 = _field(args.three_d, args.field)
        sol3 = _field(args.three_d, "solid")
        sa = _field(args.ax, args.field)
        sola = _field(args.ax, "solid")
    except (KeyError, FileNotFoundError) as exc:
        return _no_teeth(str(exc))

    if s3.ndim != 3 or sa.ndim != 2:
        return _no_teeth(f"unexpected ranks: 3D {s3.ndim}, ax {sa.ndim}")

    t3 = _t(s3, lo, hi)
    ta = _t(sa, lo, hi)

    # 3D: sphere centre = occupancy centroid of the solid mask
    idx = np.argwhere(sol3 > 0.5)
    if idx.size == 0:
        return _no_teeth("3D has no solid cell")
    cx, cy, cz = (float(v) for v in idx.mean(axis=0))
    i, j, k = np.indices(s3.shape)
    dist = np.sqrt((i - cx) ** 2 + (j - cy) ** 2 + (k - cz) ** 2) * args.dx
    r3 = float(dist[sol3 > 0.5].max())

    # ax: surface radius from the solid mask; sphere centre on the axis at mid-height
    try:
        ra = _surface_radius_ax(sola, args.dx)
    except ValueError as exc:
        return _no_teeth(str(exc))
    nz = sa.shape[1]
    zc = 0.5 * nz * args.dx

    offsets = [float(v) * 1e-3 for v in args.offsets.split(",") if v.strip()]
    print("| offset [mm] | 3D radial [K] | ax radial [K] | 3D axial [K] | ax axial [K] |")
    print("|---|---|---|---|---|")
    for off in offsets:
        # radial: equator, from the centre outward along +x (3D) / +r (ax)
        x3 = cx + (r3 + off) / args.dx
        xa = (ra + off) / args.dx - 0.5
        # axial: rear pole, downstream along +z
        z3 = cz + (r3 + off) / args.dx
        za = (zc + ra + off) / args.dx - 0.5
        vals = []
        for side, field, rr, zz in (
            ("3D-rad", t3, x3, cz),
            ("ax-rad", ta, xa, cz / args.dx - 0.5),
            ("3D-ax", t3, cx, z3),
            ("ax-ax", ta, None, za),
        ):
            if rr is None:
                r_i = 0
            else:
                r_i = int(round(rr))
            z_i = int(round(zz))
            if field.ndim == 3:
                if not (0 <= r_i < field.shape[0] and 0 <= z_i < field.shape[2]):
                    return _no_teeth(f"{side}: point outside the domain")
                vals.append(float(field[r_i, int(round(cy)), z_i]))
            else:
                if not (0 <= r_i < field.shape[0] and 0 <= z_i < field.shape[1]):
                    return _no_teeth(f"{side}: point outside the domain")
                vals.append(float(field[r_i, z_i]))
        print(
            f"| {off*1e3:.1f} | {vals[0]:.1f} | {vals[1]:.1f} | {vals[2]:.1f} | {vals[3]:.1f} |"
        )
        for v in vals:
            if not (lo - 1.0 <= v <= hi + 1.0):
                return _no_teeth(f"temperature {v:.1f} K outside the declared band")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
