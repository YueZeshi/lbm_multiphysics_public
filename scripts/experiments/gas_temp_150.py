"""Gas-side temperature book at one instant, 3D box vs ax annulus (probe, no solver).

Why: the band power is identical on both calipers (16.0449 W, README §8.31), the books,
gas properties and gas density agree, yet 3D sits hotter at the surface AND the centre.
The only remaining channel is a smaller LOSS: a colder enclosure gas means a smaller
Delta-T at the particle for the same power in. This probe reads that gas temperature.

Usage:
    python scripts/experiments/gas_temp_150.py --three-d <3d.npz> --ax <ax.npz> \
        --trange 250:2300 --radius-mm 12.7 [--dx-mm 1.0] [--off-mm 5]

Archives store normalised scalars (T = lo + S*(hi - lo)); hardware here is 53x53x300 (3D)
and 27x300 (ax half-plane of tori, r_i = (i+0.5)dx, R29), dx = 1 mm on both sides.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np


def _band(text: str) -> tuple[float, float]:
    lo, hi = (float(x) for x in text.replace(",", ":").split(":"))
    if not (hi > lo):
        raise ValueError(f"--trange needs lo < hi, got {text!r}")
    return lo, hi


def _gas_temperature(npz, lo: float, hi: float) -> np.ndarray:
    for name in ("TF", "TF_S"):
        if name in npz:
            return lo + npz[name].astype(np.float64) * (hi - lo)
    raise KeyError(f"no gas temperature field in the archive (keys: {sorted(npz.keys())[:10]}...)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--three-d", dest="three_d", required=True, help="3D checkpoint npz")
    ap.add_argument("--ax", required=True, help="ax checkpoint npz")
    ap.add_argument("--trange", required=True, help="normalize.Trange as lo:hi, kelvin")
    ap.add_argument("--radius-mm", type=float, default=12.7)
    ap.add_argument("--dx-mm", type=float, default=1.0)
    ap.add_argument("--off-mm", type=float, default=5.0, help="probe offset off the surface")
    args = ap.parse_args(argv)

    lo, hi = _band(args.trange)
    dx = args.dx_mm * 1e-3
    radius = args.radius_mm * 1e-3
    off = args.off_mm * 1e-3
    rows: list[tuple[str, str, float, int, float]] = []

    # --- 3D box -----------------------------------------------------------------
    d3 = np.load(args.three_d)
    fluid3 = d3["solid"].astype(np.float64) <= 0.0
    tf3 = _gas_temperature(d3, lo, hi)
    cell = dx**3
    rows.append(("3D", "gas mean (all fluid)", float(tf3[fluid3].mean()), int(fluid3.sum()), fluid3.sum() * cell))

    nx, ny, nz = fluid3.shape
    xc = 0.5 * nx * dx
    yc = 0.5 * ny * dx
    zc3 = 0.5 * nz * dx
    x = ((np.arange(nx) + 0.5) * dx)[:, None, None]
    y = ((np.arange(ny) + 0.5) * dx)[None, :, None]
    z = ((np.arange(nz) + 0.5) * dx)[None, None, :]
    ring = np.sqrt((x - xc) ** 2 + (y - yc) ** 2)
    near3 = (
        fluid3
        & (np.abs(z - zc3) <= radius)
        & (ring >= radius + 0.5 * off)
        & (ring <= radius + off)
    )
    rows.append(
        (
            "3D",
            f"sphere latitude, {args.off_mm:g} mm off the surface",
            float(tf3[near3].mean()) if near3.any() else float("nan"),
            int(near3.sum()),
            near3.sum() * cell,
        )
    )
    wall3 = fluid3 & ((x == 0.0) | (x >= (nx - 1) * dx))
    rows.append(("3D", "x wall layer", float(tf3[wall3].mean()), int(wall3.sum()), wall3.sum() * cell))

    # --- ax half-plane ----------------------------------------------------------
    dax = np.load(args.ax)
    solidax = dax["solid"].astype(np.float64)
    fluidax = solidax <= 0.0
    tfax = _gas_temperature(dax, lo, hi)
    nr, nzz = solidax.shape
    r_m = (np.arange(nr) + 0.5) * dx
    z_m = (np.arange(nzz) + 0.5) * dx
    vol = (2.0 * np.pi * r_m * dx * dx)[:, None] * np.ones((1, nzz))
    w = vol[fluidax]
    rows.append(
        ("ax", "gas mean (all fluid)", float((tfax[fluidax] * w).sum() / w.sum()), int(fluidax.sum()), float(w.sum()))
    )
    zc = float((np.where(solidax > 0, vol * z_m[None, :], 0.0)).sum() / np.where(solidax > 0, vol, 0.0).sum())
    nearax = fluidax & (np.abs(z_m[None, :] - zc) <= radius) & (r_m[:, None] >= radius + 0.5 * off) & (
        r_m[:, None] <= radius + off
    )
    wax = vol[nearax]
    rows.append(
        (
            "ax",
            f"sphere latitude, {args.off_mm:g} mm off the surface",
            float((tfax[nearax] * wax).sum() / max(wax.sum(), 1e-30)),
            int(nearax.sum()),
            float(wax.sum()),
        )
    )
    wallax = fluidax & (np.arange(nr)[:, None] == nr - 1)
    wwall = vol[wallax]
    rows.append(
        ("ax", "outer wall row", float((tfax[wallax] * wwall).sum() / max(wwall.sum(), 1e-30)), int(wallax.sum()), float(wwall.sum()))
    )

    print(f"3D archive {args.three_d}")
    print(f"ax archive {args.ax}")
    print(f"R = {args.radius_mm:g} mm   dx = {args.dx_mm:g} mm   band {lo:g}..{hi:g} K")
    print(f"{'side':4s} {'quantity':44s} {'T [K]':>9s} {'cells':>7s} {'vol [cm^3]':>11s}")
    for side, what, val, n, v in rows:
        print(f"{side:4s} {what:44s} {val:9.2f} {n:7d} {v * 1e6:11.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
