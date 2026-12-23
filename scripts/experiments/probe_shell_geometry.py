"""Compare the radial discretisation of the two calipers' spheres (read-only, no solver).

Why: the interface TOTALS are bit-identical (README 8.40), yet the 3D cut-cell shell
carries 41 % more area per unit solid volume than the ax ring. This tool asks the next
question: do the two calipers distribute the same total volume over radius the same way?
A sphere that is "blockier" will show larger shell-by-shell errors even when the sum is
exact, and that is what a cut-cell surface does to the near-surface conduction path.

Usage (from the repo root):
    python _tmp/probe_shell_geom.py --3d runs/park6_long/T879_3d300 --ax runs/park6_long/T879_ax300
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def _load(tree: Path) -> tuple[np.ndarray, np.ndarray, float, float]:
    files = sorted(tree.rglob("step_*.npz"))
    if not files:
        raise SystemExit(f"NO TEETH: no step_*.npz under {tree}")
    with np.load(files[0]) as f:
        solid = np.asarray(f["solid"], dtype=float)
        dx = float(f["dx"]) if "dx" in f else 1e-3
        radius = float(f["sphere_radius"]) if "sphere_radius" in f else 12.7e-3
    return solid, None, dx, radius


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--three-d", dest="three_d", required=True, type=Path)
    ap.add_argument("--ax", required=True, type=Path)
    ap.add_argument("--bin-mm", type=float, default=1.0)
    args = ap.parse_args(argv)

    solid3, _, dx3, r3 = _load(args.three_d)
    solida, _, dxa, ra = _load(args.ax)
    if abs(dx3 - dxa) > 1e-12:
        print(f"NOTE: dx differs ({dx3} vs {dxa}); bins are in mm, fine.")

    nz, ny, nx = solid3.shape
    z = (np.arange(nz) + 0.5) * dx3
    y = (np.arange(ny) + 0.5) * dx3
    x = (np.arange(nx) + 0.5) * dx3
    zz, yy, xx = np.meshgrid(z, y, x, indexing="ij")
    cz, cy, cx = 0.5 * nz * dx3, 0.5 * ny * dx3, 0.5 * nx * dx3
    rr3 = np.sqrt((zz - cz) ** 2 + (yy - cy) ** 2 + (xx - cx) ** 2)
    vol3 = solid3.sum() * dx3**3

    nr, nz2 = solida.shape
    ra_ax = (np.arange(nr) + 0.5) * dxa
    zax = (np.arange(nz2) + 0.5) * dxa
    # spherical radius from the sphere CENTRE, not the cylindrical radius from the axis:
    # a ring at r = 0.5 mm spans points up to R away from the centre, so binning by the
    # cylindrical radius would compare different geometric quantities (caught by a 1802 %
    # error at the axis in the first version of this tool).
    zc = 0.5 * nz2 * dxa
    rr_a = np.sqrt(ra_ax[:, None] ** 2 + (zax[None, :] - zc) ** 2)
    cell_vol_a = np.broadcast_to(2.0 * np.pi * ra_ax[:, None] * dxa * dxa, solida.shape)
    vola = float((solida * cell_vol_a).sum())

    edges = np.arange(0.0, r3 * 1000.0 + args.bin_mm, args.bin_mm)
    print(f"3D solid volume {vol3*1e9:.3f} mm^3   ax {vola*1e9:.3f} mm^3")
    print("| bin [mm] | V3D [mm^3] | V_ax [mm^3] | V_an [mm^3] | err3D | err_ax |")
    print("|---|---|---|---|---|---|")
    for lo, hi in zip(edges, edges[1:], strict=False):
        m3 = (rr3 >= lo / 1000.0) & (rr3 < hi / 1000.0)
        v3 = float(solid3[m3].sum() * dx3**3) * 1e9
        maxx = (rr_a >= lo / 1000.0) & (rr_a < hi / 1000.0)
        va = float((solida[maxx] * cell_vol_a[maxx]).sum()) * 1e9
        # analytic shell volume, clamped at the sphere radius and scaled by the bulk solid
        # fraction 0.6; clamping matters for the last bin, which the sphere only half fills.
        hi_c = min(hi / 1000.0, r3)
        lo_c = min(lo / 1000.0, r3)
        van = 4.0 / 3.0 * np.pi * (hi_c**3 - lo_c**3) * 0.6 * 1e9
        e3 = (v3 / van - 1.0) * 100.0 if van > 0 else float("nan")
        ea = (va / van - 1.0) * 100.0 if van > 0 else float("nan")
        print(f"| {lo:.0f}-{hi:.0f} | {v3:.2f} | {va:.2f} | {van:.2f} | {e3:+.1f} % | {ea:+.1f} % |")

    print(f"\nanalytic total (r<={r3*1000:.1f} mm, 0.6 bulk): "
          f"{4/3*np.pi*r3**3*0.6*1e9:.3f} mm^3")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
