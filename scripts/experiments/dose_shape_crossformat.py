"""Band-dose depth profile per leg, and the axisymmetric/3-D comparison.

Role:
    Recompute the continuous Beer-Lambert band weights the solver applies
    (``band_cell_integrals`` for axisymmetric 2-D, ``band_cell_integrals_3d``
    for 3-D, ``bandSdfMode: analytic``) from a checkpoint and report how the
    absorbed power is distributed with depth below the pellet surface. The
    point is to separate a *cross-format* dose-landing difference from a
    *time* drift of the landing depth as the shrinking core burns off, both of
    which are candidates for the C7 (ax - 3D at the same grid) residual.
Callers:
    Manual use in the park6 3-D acceptance campaign, e.g.
    ``python scripts/experiments/dose_shape_crossformat.py --ax runs/_fv783axdx08c/ckpt/step_0060000.npz
    --3d runs/_an783dx08c/ckpt/step_0060000.npz --dx 8e-4``; audit
    ``docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md`` 5.153.35 quotes its
    output. ``--selfcheck`` reproduces the direct sub-point share of a bare
    sphere (39.20 % inside 0.5 mm), which is the yardstick the leg shares are
    read against.
"""

from __future__ import annotations

import argparse
import sys
from itertools import pairwise
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from LBM.GEO.sdf import band_cell_integrals, band_cell_integrals_3d

BINS_MM = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 6.0)


def _profile(depth_m: np.ndarray, weight: np.ndarray, tag: str) -> np.ndarray:
    """Print and return the depth-bin power shares [%] for one leg."""
    total = float(weight.sum())
    if total <= 0.0:
        raise SystemExit(f"{tag}: no cell carries band power; nothing to report")
    shares = []
    for lo, hi in pairwise(BINS_MM):
        m = (depth_m >= lo * 1e-3) & (depth_m < hi * 1e-3)
        shares.append(100.0 * float(weight[m].sum()) / total)
    cum05 = 100.0 * float(weight[depth_m < 0.5e-3].sum()) / total
    cum10 = 100.0 * float(weight[depth_m < 1.0e-3].sum()) / total
    mean_mm = float((depth_m * weight).sum()) / total * 1e3
    print(
        f"{tag:20s} cells={int((weight > 0).sum()):6d} mean_depth={mean_mm:.3f} mm "
        f"cum<=0.5mm={cum05:5.2f} % cum<=1.0mm={cum10:5.2f} %"
    )
    print("   bins % " + " ".join(
        f"{BINS_MM[i]}-{BINS_MM[i + 1]}:{v:5.2f}" for i, v in enumerate(shares)
    ))
    return np.asarray(shares)


def _occupancy(npz: Path, key: str) -> np.ndarray:
    """Read the solid occupancy field (solid fraction, 0..1) from a checkpoint."""
    with np.load(npz) as data:
        if key not in data.files:
            raise SystemExit(f"{npz}: no {key!r} field (keys: {sorted(data.files)[:8]} ...)")
        return np.asarray(data[key], dtype=np.float64)


def _ax_weights(s: np.ndarray, dx: float, radius: float, abs_coeff: float,
                band: float, sub: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Replicate the axisymmetric analytic book (``band_cell_integrals``, sub=8)."""
    solid = s > 0.0
    nr, nz = s.shape
    r_m = (np.arange(nr) + 0.5) * dx
    z_m = (np.arange(nz) + 0.5) * dx
    wgt = np.where(solid, r_m[:, None], 0.0)
    z0 = float((wgt * z_m[None, :]).sum() / max(wgt.sum(), 1e-30))
    integ, fill = band_cell_integrals(
        (nr, nz), dx, radius, z0, abs_coeff, band, sub=sub
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(
            fill > 1e-12,
            np.clip(s, 0.0, None) * integ / np.where(fill > 1e-12, fill, 1.0),
            0.0,
        )
    w = np.where(solid, w, 0.0)
    rho = np.sqrt(r_m[:, None] ** 2 + (z_m[None, :] - z0) ** 2)
    return np.clip(radius - rho, 0.0, None), w, z0


def _cube_weights(s: np.ndarray, dx: float, radius: float, abs_coeff: float,
                  band: float, sub: int) -> tuple[np.ndarray, np.ndarray, tuple]:
    """Replicate the 3-D analytic book (``band_cell_integrals_3d``, sub=bandSdfSub)."""
    solid = s > 0.0
    wgt = s * dx ** 3
    total = float(wgt.sum())
    if total <= 0.0:
        raise SystemExit("3-D leg: empty occupancy field, sphere centre undefined")
    idx = np.indices(s.shape, dtype=np.float64)
    centre = tuple(
        float((wgt * (idx[axis] + 0.5) * dx).sum() / total) for axis in range(3)
    )
    integ, fill = band_cell_integrals_3d(
        s.shape, dx, centre, radius, abs_coeff, band, sub=sub
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(
            fill > 1e-12,
            np.clip(s, 0.0, None) * integ / np.where(fill > 1e-12, fill, 1.0),
            0.0,
        )
    w = np.where(solid, w, 0.0)
    axes = [(np.arange(s.shape[a]) + 0.5) * dx - centre[a] for a in range(3)]
    rho = np.sqrt(
        axes[0][:, None, None] ** 2 + axes[1][None, :, None] ** 2 + axes[2][None, None, :] ** 2
    )
    return np.clip(radius - rho, 0.0, None), w, centre


def _selfcheck(radius: float, abs_coeff: float, band: float, dx: float, sub: int) -> None:
    """Bare-sphere yardstick: direct sub-point share vs cell-centre binning."""
    n = int(np.ceil(2.0 * radius / dx)) + 1
    off = (np.arange(sub) + 0.5) / sub
    half = 0.5 * n * dx
    axis = ((np.arange(n)[:, None] + off[None, :]) * dx - half).ravel()
    gx, gy, gz = np.meshgrid(axis, axis, axis, indexing="ij")
    rho = np.sqrt(gx ** 2 + gy ** 2 + gz ** 2)
    depth = radius - rho
    inside = (depth >= 0.0) & (depth <= band)
    w = np.where(inside, abs_coeff * np.exp(-abs_coeff * np.clip(depth, 0.0, None)), 0.0)
    direct = 100.0 * float(w[depth < 0.5e-3].sum()) / float(w.sum())
    cell = w.reshape(n, sub, n, sub, n, sub).sum(axis=(1, 3, 5))
    centres = (np.arange(n) + 0.5) * dx - half
    cx, cy, cz = np.meshgrid(centres, centres, centres, indexing="ij")
    cell_depth = np.clip(radius - np.sqrt(cx ** 2 + cy ** 2 + cz ** 2), 0.0, None)
    binned = 100.0 * float(cell[cell_depth < 0.5e-3].sum()) / float(cell.sum())
    print(
        f"selfcheck dx={dx * 1e3:.2f} mm sub={sub}: direct share <=0.5 mm = {direct:5.2f} %",
        f"cell-centre binned = {binned:5.2f} % (binning moves the number by "
        f"{binned - direct:+.2f} pp, so leg shares are read against the binned yardstick)",
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ax", type=Path, help="axisymmetric checkpoint (.npz)")
    ap.add_argument("--3d", dest="cube", type=Path, help="LBM3D checkpoint (.npz)")
    ap.add_argument("--dx", type=float, required=True, help="grid spacing [m]")
    ap.add_argument("--radius", type=float, default=0.0127, help="pellet radius [m]")
    ap.add_argument("--abs-coeff", type=float, default=180.0, help="absorption [1/m]")
    ap.add_argument("--band", type=float, default=1.5e-3, help="band thickness [m]")
    ap.add_argument("--ax-sub", type=int, default=8, help="ax subdivisions (app: 8)")
    ap.add_argument("--cube-sub", type=int, default=4, help="3-D subdivisions (bandSdfSub)")
    ap.add_argument("--field", default="solid", help="occupancy key in the checkpoint")
    ap.add_argument("--selfcheck", action="store_true", help="also print the bare-sphere yardstick")
    args = ap.parse_args(argv)
    if not args.ax and not args.cube:
        raise SystemExit("give --ax and/or --3d (a leg at a given grid spacing)")

    ax_bins = cube_bins = None
    if args.ax:
        s = _occupancy(args.ax, args.field)
        depth, w, z0 = _ax_weights(s, args.dx, args.radius, args.abs_coeff, args.band, args.ax_sub)
        r_m = (np.arange(s.shape[0]) + 0.5) * args.dx
        dvol = 2.0 * np.pi * r_m[:, None] * args.dx * args.dx
        print(
            f"[{args.ax}] shape={s.shape} z0={z0:.6f} m "
            f"solid_vol={float((s * dvol).sum()):.4e} m^3"
        )
        ax_bins = _profile(depth, w, "ax")
    if args.cube:
        s = _occupancy(args.cube, args.field)
        depth, w, centre = _cube_weights(s, args.dx, args.radius, args.abs_coeff, args.band, args.cube_sub)
        print(f"[{args.cube}] shape={s.shape} centre={tuple(round(v, 6) for v in centre)} solid_vol={float((s * args.dx ** 3).sum()):.4e} m^3")
        cube_bins = _profile(depth, w, "3d")
    if ax_bins is not None and cube_bins is not None:
        print("ax - 3d per-bin deltas [pp]: " + " ".join(
            f"{BINS_MM[i]}-{BINS_MM[i + 1]}:{d:+6.2f}" for i, d in enumerate(ax_bins - cube_bins)
        ))
    if args.selfcheck:
        _selfcheck(args.radius, args.abs_coeff, args.band, args.dx, args.cube_sub)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
