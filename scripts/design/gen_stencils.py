# -*- coding: utf-8 -*-
"""Generate precise SVG schematics for LBM discrete velocity sets.

Geometry follows the project's actual lattice definitions:
  D2Q9  : LBM2D/_initialize.py  e9/w9   (cs2 = 1/3)
  D3Q19 : LBM3D/_initialize.py  e19/w19 (cs2 = 1/3)
  D2Q5  : LBM2D/_initialize.py  e5/w5   (cs2 = 1/3)
  D3Q7  : LBM3D/_initialize.py  e7/w7   (cs2 = 1/4)

Colours are the LBM Console design tokens (frontend/web/src/styles/index.css),
so the dark and light variants stay in sync with the console theme.

Output: `docs/design/velocity-sets/<set>-<theme>[-with-legend].svg`
— single-line SVG (single-quoted attributes) so the markup can be pasted
straight into a component or a design tool.  Re-running the script reproduces
the committed assets byte for byte; the run prints md5 + size per file so any
drift is visible.

    python scripts/design/gen_stencils.py
    python scripts/design/gen_stencils.py --out /tmp/check       # dry run
"""

import argparse
import hashlib
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "docs" / "design" / "velocity-sets"

# ── palettes (project tokens, frontend/web/src/styles/index.css) ──────────
DARK = {
    "guide": "#2E3470",  # 晶格辅助线
    "shell1": "#5865F2",  # --primary
    "shell2": "#00B0F4",  # --data-cyan
    "node1": "#5865F2",
    "node2": "#00B0F4",
    "center": "#FFFFFF",
    "ring": "#38419B",
    "unused": "#3A4080",
    "excl": "#5A62A8",
}
LIGHT = {
    "guide": "#DCE0F0",
    "shell1": "#4B56E8",  # --primary (light)
    "shell2": "#0891B2",  # --data-cyan (light)
    "node1": "#4B56E8",
    "node2": "#0891B2",
    "center": "#1A1D3A",  # --ink (light) — must differ from shell1 so the
    # q=0 legend swatch stays distinguishable
    "ring": "#B7BBF6",
    "unused": "#C8CDE6",
    "excl": "#9AA0C4",
}

BOX = (240, 281)  # canvas svg viewBox (diagram only)
BOX_FULL = (240, 364)  # standalone asset viewBox (diagram + legend)
SWATCH_X = 206  # legend swatch x inside the full viewBox
SWATCH_Y = (288, 316, 344)
SWATCH_S = 9


def arrow(cx, cy, tx, ty, gap=12.0, head=12.0, hw=4.2):
    """Return path data for a shaft + solid arrowhead pointing at (tx,ty)."""
    dx, dy = tx - cx, ty - cy
    L = math.hypot(dx, dy)
    ux, uy = dx / L, dy / L
    sx, sy = cx + ux * gap, cy + uy * gap
    bx, by = tx - ux * head, ty - uy * head
    px, py = -uy, ux
    a1 = (bx + px * hw, by + py * hw)
    a2 = (bx - px * hw, by - py * hw)
    return ("M{:.1f} {:.1f}L{:.1f} {:.1f}M{:.1f} {:.1f}L{:.1f} {:.1f}L{:.1f} {:.1f}Z").format(
        sx, sy, bx, by, a1[0], a1[1], tx, ty, a2[0], a2[1]
    )


def ci(x, y, r):
    return "<circle cx='{:.1f}' cy='{:.1f}' r='{}'/>".format(x, y, r)


def path(d, **kw):
    return "<path d='{}'{}/>".format(d, "".join(" {}='{}'".format(k, v) for k, v in kw.items()))


def group(children, **kw):
    return "<g{}>{}</g>".format(
        "".join(" {}='{}'".format(k, v) for k, v in kw.items()), "".join(children)
    )


def wrap(parts, box=None):
    w, h = box or BOX
    return (
        "<svg width='{}' height='{}' viewBox='0 0 {} {}' fill='none' "
        "xmlns='http://www.w3.org/2000/svg'>{}</svg>".format(w, h, w, h, "".join(parts))
    )


def swatches(pal, n):
    """Legend swatches drawn inside the SVG so no extra nodes are needed."""
    out = []
    for i in range(n):
        col = pal["center"] if i == 0 else (pal["shell1"] if i == 1 else pal["shell2"])
        y = SWATCH_Y[i]
        out.append(
            "<rect x='{}' y='{}' width='{}' height='{}' rx='2' fill='{}'/>".format(
                SWATCH_X, y, SWATCH_S, SWATCH_S, col
            )
        )
    return out


def center_mark(pal, cx, cy):
    return [
        ci(cx, cy, 5.4).replace("/>", " fill='{}'/>".format(pal["center"])),
        "<circle cx='{:.1f}' cy='{:.1f}' r='8.6' stroke='{}' stroke-width='1.2'/>".format(
            cx, cy, pal["ring"]
        ),
    ]


# ══════════════════════════════════════════════════════════════════════
# 2D stencils
# ══════════════════════════════════════════════════════════════════════
CX_2D, CY_2D, S_2D = 120.0, 140.0, 90.0


def grid_2d():
    """3x3 lattice guide lines, slightly overshooting the outer sites."""
    xs = [CX_2D - S_2D, CX_2D, CX_2D + S_2D]
    ys = [CY_2D - S_2D, CY_2D, CY_2D + S_2D]
    d = []
    for x in xs:
        d.append("M{:.0f} {:.0f}L{:.0f} {:.0f}".format(x, ys[0] - 6, x, ys[2] + 6))
    for y in ys:
        d.append("M{:.0f} {:.0f}L{:.0f} {:.0f}".format(xs[0] - 6, y, xs[2] + 6, y))
    return path("".join(d))


# q index -> (dx, dy, shell)   shell 1 = higher weight, shell 2 = lower weight
D2Q9 = [
    (1, 1, 0, 1),
    (2, 0, 1, 1),
    (3, -1, 0, 1),
    (4, 0, -1, 1),
    (5, 1, 1, 2),
    (6, -1, 1, 2),
    (7, -1, -1, 2),
    (8, 1, -1, 2),
]
D2Q5 = [(1, 1, 0, 1), (2, 0, 1, 1), (3, -1, 0, 1), (4, 0, -1, 1)]


def build_2d(vecs, pal, hollow_diag=False):
    pts = {}
    for q, dx, dy, shell in vecs:
        pts[q] = (CX_2D + dx * S_2D, CY_2D - dy * S_2D, shell)

    parts = [grid_2d()]

    if hollow_diag:
        # mark the 4 unused diagonal sites of the 3x3 neighbourhood
        hol = []
        for sx in (-1, 1):
            for sy in (-1, 1):
                hol.append(ci(CX_2D + sx * S_2D, CY_2D - sy * S_2D, 3.0))
        parts.append(
            group(hol, stroke=pal["unused"], **{"stroke-width": "1.2", "stroke-dasharray": "2 2"})
        )

    for shell, w, hw in ((2, "1.6", "3.8"), (1, "1.8", "4.2")):
        ds = [
            arrow(CX_2D, CY_2D, x, y, head=11 if shell == 2 else 12, hw=float(hw))
            for q, x, y, sh in [(q, p[0], p[1], p[2]) for q, p in pts.items()]
            if sh == shell
        ]
        if ds:
            parts.append(
                group(
                    [path(d) for d in ds],
                    stroke=pal["shell%d" % shell],
                    fill=pal["shell%d" % shell],
                    **{"stroke-width": w, "stroke-linecap": "round"},
                )
            )

    for shell in (1, 2):
        circ = [ci(p[0], p[1], 3.4) for q, p in pts.items() if p[2] == shell]
        if circ:
            parts.append(group(circ, fill=pal["node%d" % shell]))

    parts += center_mark(pal, CX_2D, CY_2D)
    return parts


# ══════════════════════════════════════════════════════════════════════
# 3D stencils — one shared oblique projection for both figures so they read
# as the same viewing setup.  The matrix was picked by numeric search
# (search_projection.py) to maximise the minimum screen angle between the 18
# D3Q19 directions (13.8 deg) and their minimum tip separation (23 px),
# while keeping the arrow length ratio below 2.6.
# ══════════════════════════════════════════════════════════════════════
MX = (1.0000, 0.0000)  # e_x
MY = (-0.6688, 0.6022)  # e_y
MZ = (-0.2847, -1.0625)  # e_z

CX_3D, CY_3D = 120.0, 140.0
FIT = 196.0  # size the D3Q19 stencil must fit into


def unit(v):
    return (MX[0] * v[0] + MY[0] * v[1] + MZ[0] * v[2], MX[1] * v[0] + MY[1] * v[1] + MZ[1] * v[2])


D3Q19 = [
    (1, (1, 0, 0), 1),
    (2, (-1, 0, 0), 1),
    (3, (0, 1, 0), 1),
    (4, (0, -1, 0), 1),
    (5, (0, 0, 1), 1),
    (6, (0, 0, -1), 1),
    (7, (1, 1, 0), 2),
    (8, (-1, 1, 0), 2),
    (9, (1, -1, 0), 2),
    (10, (-1, -1, 0), 2),
    (11, (1, 0, 1), 2),
    (12, (-1, 0, 1), 2),
    (13, (1, 0, -1), 2),
    (14, (-1, 0, -1), 2),
    (15, (0, 1, 1), 2),
    (16, (0, -1, 1), 2),
    (17, (0, 1, -1), 2),
    (18, (0, -1, -1), 2),
]
D3Q7 = [
    (1, (1, 0, 0), 1),
    (2, (-1, 0, 0), 1),
    (3, (0, 1, 0), 1),
    (4, (0, -1, 0), 1),
    (5, (0, 0, 1), 1),
    (6, (0, 0, -1), 1),
]

_CORNERS = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]


def _fit_scale():
    pts = [unit(v) for _, v, _ in D3Q19] + [unit(c) for c in _CORNERS]
    span = max(max(p[i] for p in pts) - min(p[i] for p in pts) for i in (0, 1))
    return FIT / span


K19 = _fit_scale()
K7 = K19 * 1.45  # fewer nodes -> draw the octahedron a little larger


def proj(v, k=1.0):
    ux, uy = unit(v)
    return (CX_3D + k * ux, CY_3D + k * uy)


def cube_edges(k=1.0):
    """12 edges of the 3x3x3 outer cube (corners at (+-1,+-1,+-1))."""
    corners = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    d = []
    for a in corners:
        for b in corners:
            if sum(1 for i in range(3) if a[i] != b[i]) == 1 and a < b:
                pa, pb = proj(a, k), proj(b, k)
                d.append("M{:.1f} {:.1f}L{:.1f} {:.1f}".format(pa[0], pa[1], pb[0], pb[1]))
    return path("".join(d))


def octa_edges(k=1.0):
    """12 edges joining the 6 face centres (the D3Q7 stencil hull)."""
    nodes = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    d = []
    for a in nodes:
        for b in nodes:
            if a < b and sum(abs(a[i]) * abs(b[i]) for i in range(3)) == 0:
                pa, pb = proj(a, k), proj(b, k)
                d.append("M{:.1f} {:.1f}L{:.1f} {:.1f}".format(pa[0], pa[1], pb[0], pb[1]))
    return path("".join(d))


def build_3d(vecs, pal, k, guides, excluded=False):
    parts = [guides(k)] if guides else []
    pts = {q: (proj(v, k), sh) for q, v, sh in vecs}

    if excluded:
        ce = []
        for c in [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]:
            p = proj(c, k)
            ce.append(ci(p[0], p[1], 2.4))
        parts.append(
            group(ce, stroke=pal["excl"], **{"stroke-width": "1.1", "stroke-dasharray": "2 2"})
        )

    for shell, w, hw in ((2, "1.6", "3.8"), (1, "1.8", "4.2")):
        ds = [
            arrow(CX_3D, CY_3D, p[0], p[1], gap=11, head=10.5, hw=float(hw))
            for q, (p, sh) in pts.items()
            if sh == shell
        ]
        if ds:
            parts.append(
                group(
                    [path(d) for d in ds],
                    stroke=pal["shell%d" % shell],
                    fill=pal["shell%d" % shell],
                    **{"stroke-width": w, "stroke-linecap": "round"},
                )
            )

    for shell in (1, 2):
        circ = [ci(p[0], p[1], 3.4) for q, (p, sh) in pts.items() if sh == shell]
        if circ:
            parts.append(group(circ, fill=pal["node%d" % shell]))

    parts += center_mark(pal, CX_3D, CY_3D)
    return parts


# ══════════════════════════════════════════════════════════════════════
def build_all():
    out = {}
    for name, pal in (("dark", DARK), ("light", LIGHT)):
        figs = {
            "d2q9": build_2d(D2Q9, pal),
            "d3q19": build_3d(D3Q19, pal, K19, cube_edges, excluded=True),
            "d2q5": build_2d(D2Q5, pal, hollow_diag=True),
            "d3q7": build_3d(D3Q7, pal, K7, octa_edges),
        }
        n_rows = {"d2q9": 3, "d3q19": 3, "d2q5": 2, "d3q7": 2}
        for key, parts in figs.items():
            out["{}-{}".format(key, name)] = wrap(parts)
            out["{}-{}-with-legend".format(key, name)] = wrap(
                swatches(pal, n_rows[key]) + parts, BOX_FULL
            )
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate discrete velocity-set SVGs.")
    ap.add_argument(
        "--out",
        default=str(DEFAULT_OUT),
        help="output directory (default: docs/design/velocity-sets)",
    )
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    svgs = build_all()
    for name, body in sorted(svgs.items()):
        (out_dir / (name + ".svg")).write_text(body, encoding="utf-8")

    # ── geometry self-check ───────────────────────────────────────────
    import itertools

    for label, vecs, k in (("D3Q19", D3Q19, K19), ("D3Q7", D3Q7, K7)):
        tips = [proj(v, k) for _, v, _ in vecs]
        lens = [math.hypot(t[0] - CX_3D, t[1] - CY_3D) for t in tips]
        sep = min(
            math.hypot(tips[a][0] - tips[b][0], tips[a][1] - tips[b][1])
            for a, b in itertools.combinations(range(len(tips)), 2)
        )
        print(
            "{}: k={:.2f} arrows {:.1f}..{:.1f} px, min tip sep {:.1f} px".format(
                label, k, min(lens), max(lens), sep
            )
        )
    for label, vecs in (("D2Q9", D2Q9), ("D2Q5", D2Q5)):
        print("{}: 3x3 lattice, node spacing 90 px".format(label))

    print("out:", out_dir)
    for name in sorted(svgs):
        p = out_dir / (name + ".svg")
        print(
            "  {}  {:>6} B  {}".format(
                hashlib.md5(p.read_bytes()).hexdigest()[:10], p.stat().st_size, p.name
            )
        )
    print("files:", len(svgs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
