"""Probe: the instantaneous band-absorbed power, from an archive (no solver run).

The band book deposits `gain * A_eff * sigma * (T_amb^4 - T_i^4)` split over the band with
the `a_s exp(-a_s d)` weights, and `A_eff` is the analytic sphere area on both calipers, so
the total should not depend on the caliper.  This probe recomputes that total from a
checkpoint field and prints it together with the weight book it used, so a >few-% gap
between a 3D box and an ax annulus is attributed instead of guessed.

    python scripts/experiments/probe_band_power.py \
        --mesh runs/park6_six/T783_3d150/ckpt/step_0010000.npz --radius-mm 12.7 --tamb-k 879.62
    python scripts/experiments/probe_band_power.py \
        --mesh runs/_axT150/ckpt/step_0000000.npz --radius-mm 12.7 --tamb-k 879.62 --axisym --time 30

Exit 2 (`NO TEETH`) on a missing archive, a missing solid-temperature field, an empty band,
or a geometric volume that is not the declared sphere.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from LBM.GEO.sdf import continuous_band_weights

SIGMA = 5.670374419e-8


def _load(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def _field(data: dict[str, np.ndarray], names: tuple[str, ...], rank: int, path: Path):
    for name in names:
        if name in data:
            arr = np.asarray(data[name], dtype=np.float64)
            if arr.ndim == rank:
                return name, arr
    raise SystemExit(
        f"NO TEETH: none of {names} with rank {rank} in {path} (keys: {sorted(data)[:10]}...)"
    )


def _weights(shape, dx: float, axisym: bool, radius: float, centre: tuple[float, ...]):
    if axisym:
        nr, nz = shape
        r_m = (np.arange(nr) + 0.5) * dx
        z_m = (np.arange(nz) + 0.5) * dx
        sdf = radius - np.sqrt(
            np.maximum((r_m[:, None]) ** 2 + (z_m[None, :] - centre[0]) ** 2, 0.0)
        )
        vol = np.repeat((2.0 * np.pi * r_m * dx * dx)[:, None], nz, axis=1)
    else:
        nx, ny, nz = shape
        x = (np.arange(nx) + 0.5) * dx
        y = (np.arange(ny) + 0.5) * dx
        z = (np.arange(nz) + 0.5) * dx
        X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
        # The sphere sits at the DOMAIN centre, not at the corner: measuring |r| from the
        # origin put every solid cell 12-38 mm outside the surface and silently armed the
        # "band empty -> every solid cell" fallback (all 10138 cells at weight>0).
        sdf = radius - np.sqrt(
            (X - centre[0]) ** 2 + (Y - centre[1]) ** 2 + (Z - centre[2]) ** 2
        )
        vol = np.full(shape, dx**3)
    return sdf, vol


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mesh", type=Path, required=True)
    ap.add_argument("--radius-mm", type=float, required=True)
    ap.add_argument("--tamb-k", type=float, required=True, help="radiative sink temperature")
    ap.add_argument("--abs-coeff", type=float, default=180.0, help="bandAbsorption [1/m]")
    ap.add_argument("--lam-mm", type=float, default=1.5, help="bandThickness")
    ap.add_argument("--emissivity", type=float, default=1.0)
    ap.add_argument("--axisym", action="store_true")
    ap.add_argument("--time", type=float, default=None, help="label only, for the printout")
    ap.add_argument("--profile", action="store_true",
                    help="print power per unit solid mass by depth below the surface")
    ap.add_argument("--rho-bulk-kg", type=float, default=1050.0,
                    help="solid-phase density [kg/m3] used only by the mass column")
    ap.add_argument("--dx-mm", type=float, default=None,
                    help="cell size in mm; the archive does not store dx, so a refined run "
                         "must state it (1 mm default)")
    ap.add_argument("--trange", default=None,
                    help="solid normalize.Trange as lo:hi; required when the archive stores "
                         "the normalised scalar TS_S rather than kelvin")
    args = ap.parse_args()

    if not args.mesh.is_file():
        print(f"NO TEETH: {args.mesh} does not exist", file=sys.stderr)
        return 2
    data = _load(args.mesh)
    rank = 2 if args.axisym else 3
    _, occ = _field(data, ("solid", "eps_s"), rank, args.mesh)
    ts_name, ts = _field(data, ("TS", "TS_S", "TS_solid"), rank, args.mesh)
    dx = float(data["dx"]) if "dx" in data else (args.dx_mm * 1e-3 if args.dx_mm else 1e-3)
    radius = args.radius_mm * 1e-3
    lam = args.lam_mm * 1e-3

    # `TS_S` is the normalised scalar (T = lo + S*(hi-lo)); kelvin needs the declared band.
    if args.trange:
        lo_s, hi_s = (float(x) for x in args.trange.replace(",", ":").split(":"))
        ts = lo_s + ts * (hi_s - lo_s)
        ts_name += f" (mapped {lo_s:g}..{hi_s:g} K)"
    elif float(np.nanmax(ts)) < 200.0:
        print("NO TEETH: the solid temperature looks normalised (max "
              f"{float(np.nanmax(ts)):.3g}); pass --trange lo:hi", file=sys.stderr)
        return 2
    occ_max = float(occ.max())
    if not 0.0 < occ_max <= 1.0 + 1e-9:
        print(f"NO TEETH: occupancy max {occ_max!r} is not in (0, 1]", file=sys.stderr)
        return 2
    geom = occ / occ_max
    solid = occ > 0.0
    if not solid.any():
        print("NO TEETH: no solid cells", file=sys.stderr)
        return 2

    # Centre from the occupancy centroid (never hand-typed): a wrong centre silently
    # empties the band and the book then treats every solid cell as shell.
    if args.axisym:
        nr, nz = occ.shape
        r_m = (np.arange(nr) + 0.5) * dx
        z_m = (np.arange(nz) + 0.5) * dx
        wgt = np.where(solid, r_m[:, None], 0.0)
        centre = (float((wgt * z_m[None, :]).sum() / max(wgt.sum(), 1e-30)),)
    else:
        nx, ny, nz = occ.shape
        ax_ = ((np.arange(nx) + 0.5) * dx)[:, None, None]
        ay_ = ((np.arange(ny) + 0.5) * dx)[None, :, None]
        az_ = ((np.arange(nz) + 0.5) * dx)[None, None, :]
        wsum = float(solid.sum())
        centre = (float((np.where(solid, ax_, 0.0)).sum() / wsum),
                  float((np.where(solid, ay_, 0.0)).sum() / wsum),
                  float((np.where(solid, az_, 0.0)).sum() / wsum))

    sdf, vol = _weights(occ.shape, dx, args.axisym, radius, centre)
    geom_vol = float((geom * vol).sum())
    sphere = 4.0 / 3.0 * np.pi * radius**3
    if abs(geom_vol - sphere) / sphere > 0.02:
        print(f"NO TEETH: geometric volume {geom_vol * 1e9:.0f} mm^3 != sphere "
              f"{sphere * 1e9:.0f} mm^3", file=sys.stderr)
        return 2

    # Both books, so the number is not quoted on the wrong one.
    out = {}
    for book in ("solid", "cell"):
        w, gain = continuous_band_weights(
            sdf, solid, dx, args.abs_coeff, lam,
            cell_volume=vol,
            solid_fraction=np.clip(occ, 0.0, 1.0) if book == "solid" else None,
            support="shell",
        )
        t_band = float((w * ts).sum())  # weight-averaged solid temperature
        # per-cell emission: sum w_i (Tamb^4 - T_i^4); T^4 is what the kernel uses
        p_sigma = float((w * (args.tamb_k**4 - np.clip(ts, 1.0, None) ** 4)).sum())
        area = 4.0 * np.pi * radius**2
        out[book] = {
            "gain": gain,
            "t_band": t_band,
            "power": gain * area * args.emissivity * SIGMA * p_sigma,
            "cells": int((w > 0).sum()),
        }

    print(f"archive            {args.mesh}")
    print(f"solid temperature  {ts_name}   t={args.time if args.time is not None else 'n/a'} s")
    print(f"dx / R / lambda    {dx * 1e3:.3g} / {args.radius_mm:g} / {args.lam_mm:g} mm")
    print(f"bulk solid frac    {occ_max:.4f}   geometric volume {geom_vol * 1e9:.1f} mm^3")
    for book in ("solid", "cell"):
        row = out[book]
        print(f"  book={book:<5} gain {row['gain']:.4f}  cells {row['cells']:>5}  "
              f"T_band(w) {row['t_band']:.2f} K  P_abs {row['power']:+.4f} W")
    delta = out["solid"]["power"] - out["cell"]["power"]
    print(f"  books differ by  {delta:+.4f} W  "
          f"({100 * delta / max(abs(out['cell']['power']), 1e-30):+.1f} % of the cell book)")

    if args.profile:
        # Power per unit solid mass by DEPTH below the surface. This is the quantity that
        # decides dT/dt of the outer shell, and it cannot be read off the total power.
        w, gain = continuous_band_weights(
            sdf, solid, dx, args.abs_coeff, lam,
            cell_volume=vol, solid_fraction=np.clip(occ, 0.0, 1.0), support="shell",
        )
        # sdf is already (radius - |r - centre|), i.e. the depth below the surface.
        depth = np.clip(sdf, 0.0, None)
        edges = [0.0, 0.5e-3, 1.0e-3, 1.5e-3, 3.0e-3, 6.0e-3, np.inf]
        print(f"  depth profile (book=solid, gain {gain:.4f}):")
        ex = np.asarray(data.get("TS_exchangeSurface", np.zeros_like(occ)), dtype=np.float64)
        print("    depth [mm]        mass [mg]     P [W]      P/mass [W/kg]   A_ex/mass [m2/kg]")
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = solid & (depth >= lo) & (depth < hi)
            if not m.any():
                continue
            mass = float((np.clip(occ, 0.0, 1.0)[m] * vol[m]).sum()) * args.rho_bulk_kg
            area_ex = float((ex[m] * vol[m]).sum())
            p_cell = (
                gain
                * args.emissivity
                * SIGMA
                * np.where(m, w * (args.tamb_k**4 - np.clip(ts, 1.0, None) ** 4), 0.0)
            )
            # The band weights already carry the area normalisation inside `gain`,
            # so scale the per-cell power up to watts with the same `A_eff` as the total.
            p = float(p_cell.sum()) * 4.0 * np.pi * radius**2
            per_mass = p / max(mass, 1e-30)
            hi_lbl = "inf" if not np.isfinite(hi) else f"{hi * 1e3:.1f}"
            print(f"    {lo * 1e3:4.1f}-{hi_lbl:>5}   {mass * 1e6:10.3f}   {p:+.5f}   "
                  f"{per_mass:10.1f}   {area_ex / max(mass, 1e-30):14.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
