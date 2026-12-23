"""Gas temperature in the shell just outside the particle, both calipers.

Role:
    Read the gas scalar field (``TF_S``, normalised) from a 3D and an axisymmetric
    checkpoint and report the volume-weighted mean gas temperature inside a radial
    band just outside the particle surface.

Callers:
    operator (evidence for the 3D-vs-ax heat-path decomposition)

Why this exists:
    Section 8.58 measured that gas-side convection carries ~2/3 of the early
    solid-temperature gap. This tool asks the next question: is 3D's gas *itself*
    hotter next to the particle, or is the same gas heating 3D's cut-cell surface
    more strongly?

Conventions (R20/R24/R29):
    * ``TF_S`` is the normalised scalar; ``T = lo + S*(hi-lo)`` with the declared
      ``normalize.Trange`` (250-2300 K for the park6 twins).
    * 3D cells carry ``dx**3``; axisymmetric cells are tori, ``2*pi*r*dr*dz`` with
      ``r_i = (i+0.5)*dx``.
    * The band is ``R + r0 <= r <= R + r1`` with ``R`` taken from the solid mask, and
      membership is decided on the solid field so the band does not drift as the
      particle pyrolyses.

Exit codes:
    0 read and compared; 2 NO TEETH (missing file/field, empty band, absurd mean).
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


def _centroid3d(solid: np.ndarray) -> tuple[float, float, float]:
    idx = np.argwhere(solid > 0.5)
    return tuple(float(v) for v in idx.mean(axis=0))


def _band_ax(
    t_solid: np.ndarray, dx: float, r0: float, r1: float
) -> tuple[np.ndarray, np.ndarray]:
    nr = t_solid.shape[0]
    r = (np.arange(nr) + 0.5) * dx
    r_col = r[:, None]  # (nr, 1) so it broadcasts against (nr, nz)
    inside = np.where(t_solid > 0.5, r_col, np.nan)
    r_surf = np.nanmax(inside) if np.isfinite(inside).any() else np.nan
    band = (r >= r_surf + r0) & (r <= r_surf + r1)
    w = 2.0 * np.pi * r * dx * dx
    return band, w


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ax", required=True, help="axisymmetric checkpoint (*.npz)")
    ap.add_argument("--three-d", required=True, dest="three_d", help="3D checkpoint (*.npz)")
    ap.add_argument("--dx", type=float, default=1e-3)
    ap.add_argument("--r0", type=float, default=0.5e-3, help="inner offset from surface [m]")
    ap.add_argument("--r1", type=float, default=5.0e-3, help="outer offset from surface [m]")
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

    # --- 3D -----------------------------------------------------------------
    if s3.ndim != 3:
        return _no_teeth(f"3D field has rank {s3.ndim}, expected 3")
    cx, cy, cz = _centroid3d(sol3)
    i, j, k = np.indices(s3.shape)
    rr = np.sqrt((i - cx) ** 2 + (j - cy) ** 2 + (k - cz) ** 2) * args.dx
    r_surf3 = float(rr[sol3 > 0.5].max()) if (sol3 > 0.5).any() else np.nan
    band3 = (sol3 <= 0.5) & (rr >= r_surf3 + args.r0) & (rr <= r_surf3 + args.r1)
    if not band3.any():
        return _no_teeth("3D band is empty")
    t3 = lo + s3 * (hi - lo)
    w3 = np.full(t3.shape, args.dx**3)
    m3 = float((t3 * w3)[band3].sum() / w3[band3].sum())

    # --- axisymmetric -------------------------------------------------------
    if sa.ndim != 2:
        return _no_teeth(f"ax field has rank {sa.ndim}, expected 2")
    band_a, w_a = _band_ax(sola, args.dx, args.r0, args.r1)
    if not band_a.any():
        return _no_teeth("ax band is empty")
    ta = lo + sa * (hi - lo)
    wmat = np.broadcast_to(w_a[:, None], ta.shape)
    ma = float((ta * wmat)[band_a].sum() / wmat[band_a].sum())

    for name, val in (("3D", m3), ("ax", ma)):
        if not (lo - 1.0 <= val <= hi + 1.0):
            return _no_teeth(f"{name} mean {val:.3f} K is outside the declared band {lo}-{hi} K")

    print(f"band: {args.r0*1e3:.2f}..{args.r1*1e3:.2f} mm outside the surface")
    print(f"3D surface radius      : {r_surf3*1e3:.3f} mm")
    print("|  side | gas mean [K] | cells |")
    print("|---|---|---|")
    print(f"| 3D | {m3:.3f} | {int(band3.sum())} |")
    print(f"| ax | {ma:.3f} | {int(band_a.sum())} |")
    print(f"| d (3D-ax) | {m3 - ma:+.3f} | |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
