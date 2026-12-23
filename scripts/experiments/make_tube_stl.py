"""Write a hollow-cylinder (tube wall) STL so a 3D box can be turned into a round tube.

The 3D parity case is currently a 53x53 mm square box whose four side faces are
the hot walls (L19).  A tube geometry needs the cells outside r > R_in to be
solid, i.e. a *shell*, not a filled cylinder -- and the shipped primitives are
all solid.  This generator emits an ASCII STL of the shell (inner surface, outer
surface, two annular end caps) in metres, axis z, centred at (cx, cy, 0), so it
can be referenced by ``geometry.<zone>.type: stl``.

Usage:
    python scripts/experiments/make_tube_stl.py --r-in 0.0265 --r-out 0.0285 \
        --length 0.3 --cx 0.0265 --cy 0.0265 --out configs/_tube/tube_wall.stl
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path


def _facet(vertices: list[tuple[float, float, float]]) -> str:
    (x0, y0, z0), (x1, y1, z1), (x2, y2, z2) = vertices
    ux, uy, uz = x1 - x0, y1 - y0, z1 - z0
    vx, vy, vz = x2 - x0, y2 - y0, z2 - z0
    nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
    norm = (nx * nx + ny * ny + nz * nz) ** 0.5 or 1.0
    lines = [f"  facet normal {nx / norm:.9e} {ny / norm:.9e} {nz / norm:.9e}", "    outer loop"]
    lines += [f"      vertex {x:.9e} {y:.9e} {z:.9e}" for x, y, z in vertices]
    lines += ["    endloop", "  endfacet"]
    return "\n".join(lines)


def build_stl(r_in: float, r_out: float, length: float, cx: float, cy: float, segments: int) -> str:
    if not (0.0 < r_in < r_out):
        raise SystemExit(f"NO TEETH: need 0 < r_in < r_out, got {r_in} / {r_out}")
    if length <= 0.0:
        raise SystemExit("NO TEETH: length must be positive")
    z0, z1 = 0.0, length
    out = ["solid tube_wall"]
    for k in range(segments):
        a0 = 2.0 * math.pi * k / segments
        a1 = 2.0 * math.pi * (k + 1) / segments
        c0, s0, c1, s1 = math.cos(a0), math.sin(a0), math.cos(a1), math.sin(a1)
        # outer surface
        p0 = (cx + r_out * c0, cy + r_out * s0, z0)
        p1 = (cx + r_out * c1, cy + r_out * s1, z0)
        p2 = (cx + r_out * c1, cy + r_out * s1, z1)
        p3 = (cx + r_out * c0, cy + r_out * s0, z1)
        out.append(_facet([p0, p1, p2]))
        out.append(_facet([p0, p2, p3]))
        # inner surface (reversed winding)
        q0 = (cx + r_in * c0, cy + r_in * s0, z0)
        q1 = (cx + r_in * c1, cy + r_in * s1, z0)
        q2 = (cx + r_in * c1, cy + r_in * s1, z1)
        q3 = (cx + r_in * c0, cy + r_in * s0, z1)
        out.append(_facet([q0, q2, q1]))
        out.append(_facet([q0, q3, q2]))
        # end caps (annuli)
        out.append(_facet([p0, q0, q1]))
        out.append(_facet([p0, q1, p1]))
        top_p0 = (p0[0], p0[1], z1)
        top_p1 = (p1[0], p1[1], z1)
        top_q0 = (q0[0], q0[1], z1)
        top_q1 = (q1[0], q1[1], z1)
        out.append(_facet([top_p0, top_q1, top_q0]))
        out.append(_facet([top_p0, top_p1, top_q1]))
    out.append("endsolid tube_wall")
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--r-in", type=float, default=0.0265)
    ap.add_argument("--r-out", type=float, default=0.0285)
    ap.add_argument("--length", type=float, default=0.3)
    ap.add_argument("--cx", type=float, default=0.0265)
    ap.add_argument("--cy", type=float, default=0.0265)
    ap.add_argument("--segments", type=int, default=180)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        build_stl(args.r_in, args.r_out, args.length, args.cx, args.cy, args.segments),
        encoding="utf-8",
        newline="\n",
    )
    facets = 8 * args.segments
    print(f"wrote {out} ({facets} facets, r_in={args.r_in} r_out={args.r_out} L={args.length})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
