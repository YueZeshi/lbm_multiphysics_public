"""Probe: how big is the discrete shell volume that carries the band dose?

Two books deposit the same total power, and they normalise it differently:

* **cell-weighted** (`bandVolumeWeighting: cell`, the default): the power in a cell is
  proportional to that cell's VOLUME, so the dose per unit solid volume is
  `gain*A*sigma*(Tamb^4-T^4)/V_shell`.  The book is documented as dx-independent, which
  holds only if `V_shell == A*lambda`; for a curved interface cut by cells it does not,
  and the shortfall multiplies `dT/dt` (measured below: 1.57x at `lambda/dx = 1.5`).
* **solid-weighted** (`bandVolumeWeighting: solid`, what the park6 parity legs use): the
  power is proportional to the ABSORBING SOLID VOLUME, so `dT/dt` is uniform across the
  band and this shell-volume bookkeeping cancels.  The probe prints which book a leg is on
  so the number is not misread as a verdict on the solid book.

`solid` in an archive is the bulk solid fraction (`1 - intraparticle porosity`): a fully
solid cell reads 0.6 for the park6 biomass particle.  The geometric occupancy is
`occ / occ.max`; without that division the shell volume comes out 40 % short (measured
5148 mm^3 instead of the sphere's 8580 mm^3) and the probe reports a fake inflation.

    python scripts/experiments/probe_band_shell_volume.py \
        --mesh runs/park6_six/T783_3d150/ckpt/step_0010000.npz --radius-mm 12.7 --lam-mm 1.5
    python scripts/experiments/probe_band_shell_volume.py \
        --mesh runs/_axT150/ckpt/step_0000000.npz --radius-mm 12.7 --lam-mm 1.5 --axisym

Exit 2 (`NO TEETH`) when the archive lacks an occupancy field, the band is empty, or the
implied geometric volume is nowhere near a sphere of the given radius.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from LBM.GEO.sdf import sdf_from_mask


def _load(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def _occupancy(data: dict[str, np.ndarray], path: Path, rank: int) -> np.ndarray:
    for key in ("solid", "eps_s", "solid_fraction"):
        if key in data:
            occ = np.asarray(data[key], dtype=np.float64)
            if occ.ndim == rank:
                return occ
            raise SystemExit(
                f"NO TEETH: {key} in {path} is {occ.shape}, expected {rank}-D"
            )
    raise SystemExit(f"NO TEETH: no occupancy field in {path} (keys: {sorted(data)[:8]}...)")


def _cell_weights(shape: tuple[int, ...], dx: float, axisym: bool) -> np.ndarray:
    if not axisym:
        return np.full(shape, dx**3)
    if len(shape) != 2:
        raise SystemExit(f"NO TEETH: axisym occupancy must be 2-D, got {shape}")
    nr, nz = shape
    r = (np.arange(nr) + 0.5) * dx  # R29: cell-centred radial rows
    return np.repeat((2.0 * np.pi * r * dx * dx)[:, None], nz, axis=1)


def _sdf(solid: np.ndarray, dx: float, axisym: bool, radius: float, z_centre: float):
    if not axisym:
        return sdf_from_mask(solid, dx)
    # Same analytic sphere the ax band book builds (app.py: radius from the true area,
    # rings at (i+0.5)dx, z centre from the volume-weighted centroid).
    nr, nz = solid.shape
    r_m = (np.arange(nr) + 0.5) * dx
    z_m = (np.arange(nz) + 0.5) * dx
    return radius - np.sqrt(
        np.maximum((r_m[:, None] - 0.0) ** 2 + (z_m[None, :] - z_centre) ** 2, 0.0)
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mesh", type=Path, required=True, help="archive npz with occupancy")
    ap.add_argument("--radius-mm", type=float, required=True)
    ap.add_argument("--lam-mm", type=float, default=1.5, help="bandThickness")
    ap.add_argument("--axisym", action="store_true", help="ax (nr, nz) archive")
    ap.add_argument("--dose-book", choices=("cell", "solid"), default="cell",
                    help="which book the number applies to (default: cell-weighted)")
    ap.add_argument("--dx-mm", type=float, default=None)
    ap.add_argument("--tolerance", type=float, default=0.02,
                    help="max |V_geom - V_sphere|/V_sphere for the teeth leg")
    args = ap.parse_args()

    if not args.mesh.is_file():
        print(f"NO TEETH: {args.mesh} does not exist", file=sys.stderr)
        return 2
    data = _load(args.mesh)
    occ = _occupancy(data, args.mesh, 2 if args.axisym else 3)
    dx = (args.dx_mm * 1e-3) if args.dx_mm else float(data["dx"]) if "dx" in data else 1e-3
    radius = args.radius_mm * 1e-3
    lam = args.lam_mm * 1e-3

    solid = occ > 0.0
    if not solid.any():
        print("NO TEETH: no solid cells in the archive", file=sys.stderr)
        return 2
    occ_max = float(occ.max())
    if not 0.0 < occ_max <= 1.0 + 1e-9:
        print(f"NO TEETH: occupancy max {occ_max!r} is not in (0, 1]", file=sys.stderr)
        return 2
    geom = occ / occ_max
    w = _cell_weights(occ.shape, dx, args.axisym)
    v_geom = float((geom * w).sum())
    v_sphere = 4.0 / 3.0 * np.pi * radius**3
    if abs(v_geom - v_sphere) / v_sphere > args.tolerance:
        print(
            f"NO TEETH: geometric volume {v_geom * 1e9:.1f} mm^3 is not a sphere of "
            f"R={args.radius_mm} mm ({v_sphere * 1e9:.1f} mm^3, "
            f"{100 * (v_geom - v_sphere) / v_sphere:+.1f} %)",
            file=sys.stderr,
        )
        return 2

    # Same centroid the ax band book builds: volume-weighted over the rings (app.py:1711).
    if args.axisym:
        nr, nz = occ.shape
        r_m = (np.arange(nr) + 0.5) * dx
        z_m = (np.arange(nz) + 0.5) * dx
        wgt = np.where(solid, r_m[:, None], 0.0)
        z_centre = float((wgt * z_m[None, :]).sum() / max(wgt.sum(), 1e-30))
    else:
        z_centre = 0.0
    sdf = _sdf(solid, dx, args.axisym, radius, z_centre)
    band = solid & (sdf <= lam)
    if not band.any():
        print("NO TEETH: the band is empty", file=sys.stderr)
        return 2
    v_band = float((geom * w)[band].sum())
    area = 4.0 * np.pi * radius**2
    v_analytic = area * lam
    inflation = v_analytic / v_band

    print(f"archive            {args.mesh}")
    print(f"dx / R / lambda    {dx * 1e3:.3g} / {args.radius_mm:g} / {args.lam_mm:g} mm "
          f"(lambda/dx = {lam / dx:.2f})")
    print(f"bulk solid fraction{occ_max:8.4f}  (1 - intraparticle porosity)")
    print(f"geometric volume   {v_geom * 1e9:.1f} mm^3 (sphere {v_sphere * 1e9:.1f} mm^3)")
    print(f"analytic A*lambda  {v_analytic * 1e9:.2f} mm^3 (A = {area * 1e6:.1f} mm^2)")
    print(f"discrete V_shell   {v_band * 1e9:.2f} mm^3 over {int(band.sum())} cells")
    print(f"dose inflation     {inflation:.4f}x")
    if args.dose_book == "cell":
        print(f"verdict            cell-weighted book: dT/dt is {inflation:.3f}x the "
              f"dx-independent value in this shell")
    else:
        print("verdict            solid-weighted book: this ratio cancels (power is split "
              "by absorbing solid volume), quoted only for bookkeeping")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
