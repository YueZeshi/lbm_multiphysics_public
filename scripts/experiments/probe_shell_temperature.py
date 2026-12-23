"""Role: an equal-depth, volume-weighted OUTER-SHELL temperature for both calibers.

Callers: the parity audit (README §8.49); quoted by `docs/audit/lbm3d_vs_lbm_ax_*`.

Why: the published `TS_surface_point` probe is a SINGLE cell (L18: dT/dDX ~ -110 K/m, and the
point can fall on different depths in the two grids). A fairer "surface" is the mass-weighted
mean of the outermost solid band, which both calibers define the same way.

Inputs are checkpoints (``*.npz``) so nothing has to be re-run: ``TS`` (normalised), ``solid``
(bulk solid fraction), and ``dx`` from the file itself. ``T = lo + S * (hi - lo)`` with the
declared ``normalize.Trange`` (both park6 twins declare 250-2300 K, verified in the configs).

Exit codes: 0 compared, 2 NO TEETH (missing file/field, empty shell, same-shaped archives).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def _load(path: Path, key: str) -> np.ndarray:
    data = np.load(path)
    if key not in data:
        print(f"NO TEETH: {path}: no field {key!r}", file=sys.stderr)
        raise SystemExit(2)
    return np.asarray(data[key], dtype=np.float64)


def _radius_3d(solid: np.ndarray, dx: float) -> tuple[np.ndarray, float, float]:
    nx, ny, nz = solid.shape
    idx = np.argwhere(solid > 0)
    if idx.size == 0:
        print("NO TEETH: 3D archive has no solid cell", file=sys.stderr)
        raise SystemExit(2)
    cx, cy, cz = (idx.mean(axis=0) + 0.5) * dx
    x = (np.arange(nx) + 0.5) * dx - cx
    y = (np.arange(ny) + 0.5) * dx - cy
    z = (np.arange(nz) + 0.5) * dx - cz
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    return np.sqrt(X**2 + Y**2 + Z**2), dx**3, cz


def _radius_ax(solid: np.ndarray, dx: float) -> tuple[np.ndarray, np.ndarray, float]:
    nr, nz = solid.shape
    idx = np.argwhere(solid > 0)
    if idx.size == 0:
        print("NO TEETH: ax archive has no solid cell", file=sys.stderr)
        raise SystemExit(2)
    # The ax archive is (nr, nz) with cell-centred radii r = (i + 0.5) dx (AGENTS R29).
    cz = (idx[:, 1].mean() + 0.5) * dx
    r = (np.arange(nr) + 0.5) * dx
    z = (np.arange(nz) + 0.5) * dx - cz
    R, Z = np.meshgrid(r, z, indexing="ij")
    weight = 2.0 * np.pi * R * dx * dx
    return np.sqrt(R**2 + Z**2), weight, cz


def _shell_mean(
    ts: np.ndarray, solid: np.ndarray, radius: np.ndarray, weight: np.ndarray,
    lo: float, hi: float, r_shell: float, r_max: float | None = None,
) -> tuple[float, float, float]:
    """Return (band mean T, whole-solid mean T, band volume)."""
    t = lo + ts * (hi - lo)
    mask = solid > 0
    if not mask.any():
        print("NO TEETH: no solid cell to average", file=sys.stderr)
        raise SystemExit(2)
    w = solid * weight
    band = mask & ((radius <= r_max) if r_max is not None else (radius >= r_shell))
    if not band.any():
        print(f"NO TEETH: shell r >= {r_shell:g} m is empty", file=sys.stderr)
        raise SystemExit(2)
    band_t = float((w[band] * t[band]).sum() / w[band].sum())
    all_t = float((w[mask] * t[mask]).sum() / w[mask].sum())
    return band_t, all_t, float(w[band].sum())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ax", required=True, help="axisymmetric checkpoint (.npz)")
    ap.add_argument("--three-d", required=True, help="3D checkpoint (.npz)")
    ap.add_argument("--dx", type=float, default=1.0e-3, help="[m] grid spacing of both trees")
    ap.add_argument("--trange", nargs=2, type=float, default=(250.0, 2300.0), help="[K] normalize.Trange")
    ap.add_argument("--shell", type=float, default=1.5e-3, help="[m] outer band thickness")
    ap.add_argument("--radius", type=float, default=12.7e-3, help="[m] particle radius")
    ap.add_argument(
        "--mask-t0",
        action="store_true",
        default=True,
        help=(
            "define band membership and weights from the t=0 archive in the same ckpt "
            "directory, so the band is a fixed set of cells even after pyrolysis consumes "
            "the outer solid (otherwise 'outer shell' silently means 'whatever is left')"
        ),
    )
    ap.add_argument("--no-mask-t0", dest="mask_t0", action="store_false")
    ap.add_argument(
        "--r-max",
        type=float,
        default=None,
        help=(
            "[m] measure the CORE band (r <= r-max) instead of the outer shell; "
            "use with the same t=0 mask so the cell set does not move"
        ),
    )
    args = ap.parse_args(argv)

    ax_path, d3_path = Path(args.ax), Path(args.three_d)
    for p in (ax_path, d3_path):
        if not p.exists():
            print(f"NO TEETH: {p} does not exist", file=sys.stderr)
            return 2

    s_ax = _load(ax_path, "solid")
    s_3d = _load(d3_path, "solid")
    if s_ax.shape == s_3d.shape:
        print(f"NO TEETH: both archives have shape {s_ax.shape} — same caliber?", file=sys.stderr)
        return 2

    # Fixed-cell band: membership and weights come from t=0, so the comparison does not
    # silently change its population when pyrolysis consumes the outer layer.
    s_ax_band, s_3d_band = s_ax, s_3d
    if args.mask_t0:
        t0_ax = ax_path.parent / "step_0000000.npz"
        t0_3d = d3_path.parent / "step_0000000.npz"
        if t0_ax.exists() and t0_3d.exists():
            s_ax_band = _load(t0_ax, "solid")
            s_3d_band = _load(t0_3d, "solid")
        else:
            print("note: t=0 archive absent — band defined from the current solid field")

    t_ax = _load(ax_path, "TS_S")
    t_3d = _load(d3_path, "TS_S")
    lo, hi = args.trange
    r_shell = args.radius - args.shell

    rad_a, w_a, _ = _radius_ax(s_ax_band, args.dx)
    rad_3, w_3, _ = _radius_3d(s_3d_band, args.dx)

    r_max = args.r_max
    band_a, all_a, vol_a = _shell_mean(t_ax, s_ax_band, rad_a, w_a, lo, hi, r_shell, r_max)
    band_3, all_3, vol_3 = _shell_mean(t_3d, s_3d_band, rad_3, w_3, lo, hi, r_shell, r_max)

    label = (
        f"core temperature, band r <= {r_max * 1e3:.2f} mm"
        if r_max is not None
        else f"outer-shell temperature, band r >= {r_shell * 1e3:.2f} mm"
    )
    print(f"## {label}")
    print("| quantity | ax | 3D | d (3D-ax) |")
    print("|---|---|---|---|")
    print(f"| band mean T [K] | {band_a:.3f} | {band_3:.3f} | {band_3 - band_a:+.3f} |")
    print(f"| whole-solid mean T [K] | {all_a:.3f} | {all_3:.3f} | {all_3 - all_a:+.3f} |")
    print(f"| shell solid volume [mm3] | {vol_a * 1e9:.3f} | {vol_3 * 1e9:.3f} | "
          f"{vol_3 - vol_a:+.3f} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
