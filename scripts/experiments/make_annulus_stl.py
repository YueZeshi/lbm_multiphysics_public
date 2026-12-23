"""make_annulus_stl.py -- generate the nozzle-flange annulus the jet case needs.

Why this file exists
--------------------
The case has a 1 mm-radius jet nozzle feeding a 15 mm-radius tube, so on the z=0
face only r <= 1 mm is an inlet and r in (1, 15] mm must be SOLID flange.  This
solver cannot express that with any of its options:

  * the velocity BC is a SINGLE value per face -- ``set_v_BC_value(face, v)`` and
    ``set_v_BCs_value(vs)`` take 4 face values, there is no per-cell or UDF
    velocity inlet (ax has UDFs for emissivity(T) and Darcy(X, eps) only);
  * geometry primitives are sphere / cylinder(=circle) / cone / box(=rectangle)
    -- an annulus is a boolean DIFFERENCE and the loader does no booleans.

What IS available is ``geometry.<zone>.type: stl`` with an explicit ``path``
(``app.py:757-761``), so the flange can be supplied as a mesh.  This script
writes that mesh.

Axis convention (established from the existing ax configs, not assumed)
----------------------------------------------------------------------
ax arrays are ``(nr, nz)`` with ``r_field[i] = (i+0.5)*dx``, and existing ax
configs place an on-axis sphere with a 2D ``center: [0, 0.15]`` that becomes
``translate = [0, 0.15, 0]``.  So for ax: **x = r, y = z**, and the unused
third axis is the azimuthal one.  The annulus axis is therefore **y**.

Output is ASCII STL in METRES, so the config uses ``scale: [1, 1, 1]`` and states
the physical size directly -- no unit-mesh convention to match.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

# this file lives at <repo>/scripts/experiments/ -> three levels up, not two
ROOT = Path(__file__).resolve().parent.parent.parent


def _tri(n, a, b, c) -> str:
    return (f"  facet normal {n[0]:.6e} {n[1]:.6e} {n[2]:.6e}\n"
            "    outer loop\n"
            f"      vertex {a[0]:.6e} {a[1]:.6e} {a[2]:.6e}\n"
            f"      vertex {b[0]:.6e} {b[1]:.6e} {b[2]:.6e}\n"
            f"      vertex {c[0]:.6e} {c[1]:.6e} {c[2]:.6e}\n"
            "    endloop\n"
            "  endfacet\n")


def annulus_stl(inner_r: float, outer_r: float, height: float,
                segments: int = 96) -> str:
    """A washer: axis along **y**, centred on y=0, revolved about the y axis.

    Triangulated as four bands: outer wall, inner wall, top annulus, bottom
    annulus.  ``segments`` controls the polygonal approximation of the circles;
    96 keeps the facet sag on the 1 mm bore well under a 0.25 mm cell
    (sag = R*(1-cos(pi/N)) = 1e-3*(1-cos(1.875deg)) = 5.4e-7 m).
    """
    if not (0.0 < inner_r < outer_r) or height <= 0.0:
        raise ValueError("need 0 < inner_r < outer_r and height > 0")
    y0, y1 = -height / 2.0, height / 2.0
    out = ["solid annulus\n"]
    for k in range(segments):
        t0 = 2.0 * math.pi * k / segments
        t1 = 2.0 * math.pi * (k + 1) / segments
        c0, s0 = math.cos(t0), math.sin(t0)
        c1, s1 = math.cos(t1), math.sin(t1)
        # x-z plane at radius R; y is the axis
        io0 = (inner_r * c0, y0, inner_r * s0)
        io1 = (inner_r * c1, y0, inner_r * s1)
        it0 = (inner_r * c0, y1, inner_r * s0)
        it1 = (inner_r * c1, y1, inner_r * s1)
        oo0 = (outer_r * c0, y0, outer_r * s0)
        oo1 = (outer_r * c1, y0, outer_r * s1)
        ot0 = (outer_r * c0, y1, outer_r * s0)
        ot1 = (outer_r * c1, y1, outer_r * s1)
        # outer wall (outward normal)
        no = ((c0 + c1) / 2.0, 0.0, (s0 + s1) / 2.0)
        out.append(_tri(no, oo0, oo1, ot1))
        out.append(_tri(no, oo0, ot1, ot0))
        # inner wall (inward normal)
        ni = (-(c0 + c1) / 2.0, 0.0, -(s0 + s1) / 2.0)
        out.append(_tri(ni, io0, it1, io1))
        out.append(_tri(ni, io0, it0, it1))
        # top annulus (+y)
        out.append(_tri((0.0, 1.0, 0.0), it0, ot0, ot1))
        out.append(_tri((0.0, 1.0, 0.0), it0, ot1, it1))
        # bottom annulus (-y)
        out.append(_tri((0.0, -1.0, 0.0), io0, oo1, oo0))
        out.append(_tri((0.0, -1.0, 0.0), io0, io1, oo1))
    out.append("endsolid annulus\n")
    return "".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inner-mm", type=float, default=1.0,
                    help="nozzle bore radius (default 1.0 mm)")
    ap.add_argument("--outer-mm", type=float, default=15.0,
                    help="tube radius = flange outer radius (default 15.0 mm)")
    ap.add_argument("--height-mm", type=float, default=2.5,
                    help="flange thickness; 2.5 mm = 10 cells at DX=0.25 mm")
    ap.add_argument("--segments", type=int, default=96)
    ap.add_argument("--out", default=str(ROOT / "src/LBM/GEO/stl_repo/annulus.stl"))
    args = ap.parse_args()

    inner, outer = args.inner_mm * 1e-3, args.outer_mm * 1e-3
    height = args.height_mm * 1e-3
    text = annulus_stl(inner, outer, height, args.segments)
    Path(args.out).write_text(text, encoding="ascii")
    n_facets = text.count("facet normal")
    print(f"wrote {args.out}")
    print(f"  inner R = {args.inner_mm} mm   outer R = {args.outer_mm} mm"
          f"   height = {args.height_mm} mm   segments = {args.segments}")
    print(f"  facets = {n_facets}   axis = y (= z in ax; see the module docstring)")
    print(f"  config: type: stl, path: {args.out}, scale: [1,1,1],"
          f" translate: [0, {height/2:.6f}, 0]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
