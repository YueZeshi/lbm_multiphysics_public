"""Perimeter census of the band radiation book on a parked axial leg.

Reads a checkpoint and reports, for the band book handed out by
``app.py::_load_radiation_props``:

* how many interface cells (``0 < solid < 1 - porosity``) carry a share,
  split by the two halves of the particle (a symmetric body must split
  26/26 - a difference of at most one when the centre sits on a cell face);
* the z range over which shares are handed out, against the interface cells;
* ``sum(sv*V)`` against ``(1 - exp(-a_s*lambda)) * A_analytic`` (the book
  identity ``sum(sv*V) = G*A``; it was 0.76 before the fix);
* mirrored cap pairs about the particle centre: the two rows must deliver the
  same power within 2 % on a symmetric body.

Usage::

    python scripts/experiments/census_band_area_coverage.py RUNS/_chk_cover/ckpt \
        --dx 1e-3 --radius 12.7e-3 --band-absorption 180 --band-thickness 1.5e-3 \
        --centre-z 150.5e-3
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def _pairs(centre_z: float, dx: float, nz: int, offsets_mm: tuple[float, ...]):
    # nearest cell centre to a target z is j = floor(z / dx) (centre (j+0.5)dx)
    for dz_mm in offsets_mm:
        j_lo = int(np.floor((centre_z - dz_mm * 1e-3) / dx))
        j_hi = int(np.floor((centre_z + dz_mm * 1e-3) / dx))
        if 0 <= j_lo < nz and 0 <= j_hi < nz and j_lo != j_hi:
            yield dz_mm, j_lo, j_hi


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt_dir", type=Path)
    ap.add_argument("--dx", type=float, default=1.0e-3)
    ap.add_argument("--radius", type=float, default=12.7e-3)
    ap.add_argument("--band-absorption", type=float, default=180.0)
    ap.add_argument("--band-thickness", type=float, default=1.5e-3)
    ap.add_argument("--centre-z", type=float, default=150.5e-3)
    ap.add_argument("--porosity", type=float, default=0.4)
    args = ap.parse_args(argv)

    files = sorted(args.ckpt_dir.glob("step_*.npz"))
    if not files:
        raise SystemExit(f"no checkpoint under {args.ckpt_dir}")
    with np.load(files[-1]) as d:
        rad = np.asarray(d["TS_radiation_surface"], dtype=float)
        solid = np.asarray(d["solid"], dtype=float)
    nr, nz = rad.shape
    r = (np.arange(nr) + 0.5) * args.dx
    zc = (np.arange(nz) + 0.5) * args.dx
    vol = 2.0 * np.pi * r[:, None] * args.dx * args.dx * np.ones((nr, nz))
    sv = rad / args.dx  # the stored field is sv*dx
    gain = 1.0 - np.exp(-args.band_absorption * args.band_thickness)

    iface = (solid > 0.0) & (solid < 1.0 - args.porosity - 1e-12)
    has = rad > 0.0
    lower = zc < args.centre_z
    print(f"checkpoint: {files[-1].name}")
    print(f"interface cells (0<solid<{1 - args.porosity:.2f}): {int(iface.sum())}")
    print(f"of those with a band share:      {int((iface & has).sum())}")
    print(f"share cells lower/upper half:    {int((has & lower[None, :]).sum())} / {int((has & ~lower[None, :]).sum())}")
    print(f"interface lower/upper half:      {int((iface & lower[None, :]).sum())} / {int((iface & ~lower[None, :]).sum())}")
    if has.any():
        print(f"z range with shares [mm]:  {zc[has.any(axis=0)].min() * 1e3:.1f} .. {zc[has.any(axis=0)].max() * 1e3:.1f}")
    if iface.any():
        print(f"z range of interface [mm]: {zc[iface.any(axis=0)].min() * 1e3:.1f} .. {zc[iface.any(axis=0)].max() * 1e3:.1f}")
    a_true = 4.0 * np.pi * args.radius ** 2
    total = float(np.sum(sv * vol))
    print(f"sum(sv*V) = {total:.6e} m^2 ; G*A = {gain * a_true:.6e} ; ratio = {total / (gain * a_true):.6f}")

    print("\nmirrored cap pairs about z = %.1f mm" % (args.centre_z * 1e3))
    for dz_mm, j_lo, j_hi in _pairs(args.centre_z, args.dx, nz, (11.5, 12.5, 13.0)):
        lo = float(np.sum(sv[:, j_lo] * vol[:, j_lo]))
        hi = float(np.sum(sv[:, j_hi] * vol[:, j_hi]))
        ratio = hi / lo if lo > 0.0 else float("inf")
        print(f"  z={zc[j_lo] * 1e3:6.1f} / {zc[j_hi] * 1e3:6.1f} mm   {lo:.4e} / {hi:.4e}  ratio {ratio:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
