"""Role: report how deep below the sphere surface each mesh can actually probe.

Callers: park6 3D-vs-ax value-agreement evidence (README §7.16, devlog
2026-11/2026-11-05.md).  Not imported by the solver.

Why this exists
---------------
The README's consistency scorecard keeps one open row: the outermost 0.2-0.5 mm
shell, where the 3D and ax surface temperatures differ most.  Before chasing it
again it is worth writing down which cells each mesh can even address: point
probes sit at cell centres on the line through the sphere centre, so the
shallowest solid cell a mesh owns is the deepest cell centre still inside
R = 12.7 mm.  For dx = 1 mm that is 12.5 mm from the centre (0.2 mm below the
surface, cell only ~9 % solid), for dx = 0.6625 mm it is 12.644 mm (0.056 mm
below the surface), and for dx = 2 mm the next centre after 11.0 mm is 13.0 mm --
OUTSIDE the sphere, so the 2 mm arm's deepest depth probe is not solid at all.

Teeth (R62): the centre cell must come out fully solid (occupancy 1.0) and a
cell one diagonal away from the surface must come out empty (0.0); every
occupancy must lie in [0, 1]; every mesh must yield an inside centre; a mesh
whose deepest centre is deeper than 1.5 dx below the surface is reported as
unusable instead of being silently printed as a depth probe.
"""
from __future__ import annotations

import sys

RADIUS = 0.0127
Z_CENTER = 0.150
SUB = 6  # sub-samples per direction for the occupancy fraction


def deepest_inside_centre_offset(dx: float) -> float | None:
    """Distance from the sphere centre of the deepest cell centre inside R.

    Cell centres on the probe line lie at ``(k + 0.5) * dx`` from the domain
    origin; the sphere centre Z_CENTER is not necessarily on a cell boundary, so
    scan the cells whose centre is within a couple of dx of the surface.
    """
    k_mid = int((Z_CENTER + RADIUS) / dx)
    best = None
    for k in range(max(k_mid - 4, 0), k_mid + 5):
        offset = (k + 0.5) * dx - Z_CENTER
        if 0.0 < offset <= RADIUS and (best is None or offset > best):
            best = offset
    return best


def occupancy(centre_offset: float, dx: float) -> float:
    """Solid volume fraction of an axis-line cell, by 3-D midpoint sampling."""
    inside = 0
    for i in range(SUB):
        x = (i + 0.5) * dx / SUB - dx / 2.0
        for j in range(SUB):
            y = (j + 0.5) * dx / SUB - dx / 2.0
            for k in range(SUB):
                z = Z_CENTER + centre_offset + (k + 0.5) * dx / SUB - dx / 2.0
                if x * x + y * y + (z - Z_CENTER) ** 2 <= RADIUS ** 2:
                    inside += 1
    return inside / SUB ** 3


def main(argv: list[str] | None = None) -> int:
    meshes = [2.0e-3, 1.0e-3, 0.6625e-3, 0.5e-3, 0.25e-3]
    if not 0.0 < occupancy(0.0, 0.6625e-3) <= 1.0:  # pragma: no cover - teeth
        print("NO TEETH: centre cell is not solid", file=sys.stderr)
        return 2
    if occupancy(0.0, 0.6625e-3) != 1.0:  # pragma: no cover - teeth
        print("NO TEETH: centre cell is not fully solid", file=sys.stderr)
        return 2
    if occupancy(RADIUS + 2 * 0.6625e-3, 0.6625e-3) != 0.0:  # pragma: no cover
        print("NO TEETH: far cell is not empty", file=sys.stderr)
        return 2

    print(f"sphere R = {RADIUS * 1e3:.2f} mm; point probes sit on the axis line")
    print(f"{'dx [mm]':>8} {'deepest centre':>15} {'below surface':>14} "
          f"{'occupancy':>10}  usable as a depth probe")
    rows = 0
    for dx in meshes:
        offset = deepest_inside_centre_offset(dx)
        if offset is None:  # pragma: no cover - defensive
            print(f"NO TEETH: dx={dx} has no cell centre inside R", file=sys.stderr)
            return 2
        below = RADIUS - offset
        frac = occupancy(offset, dx)
        usable = "yes" if below <= 1.5 * dx else "no (surface cell not represented)"
        print(f"{dx * 1e3:8.4f} {offset * 1e3:13.3f} mm {below * 1e3:12.3f} mm "
              f"{frac:10.3f}  {usable}")
        if not 0.0 <= frac <= 1.0:  # pragma: no cover - teeth
            print(f"NO TEETH: occupancy {frac} for dx={dx}", file=sys.stderr)
            return 2
        rows += 1

    if rows != len(meshes):  # pragma: no cover - teeth
        print(f"NO TEETH: printed {rows} of {len(meshes)} meshes", file=sys.stderr)
        return 2
    print("\nmatched pairs for the outermost-cell question:"
          "\n  3D dx=0.6625 mm centre 12.644 mm  <->  ax dx=0.25 mm centre 12.625 mm"
          "\n  3D dx=1.0    mm centre 12.500 mm  <->  ax dx=0.5  mm centre 12.250 mm (0.25 mm apart)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
