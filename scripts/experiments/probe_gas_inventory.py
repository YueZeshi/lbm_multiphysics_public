"""Gas-phase scalar inventory from a checkpoint archive (mass, not lattice moments).

For each species the archive stores the D3Q7 (3D) / D2Q5 (ax) scalar populations
`specie_<sp>_g_0..g_N`; their sum over the stencil is the mass fraction `Y`, so the gas-phase
mass is `sum(rho * Y * V)` with `V = dx**3` (3D) or `2*pi*r*dr*dz` (ax, ring weights).
This is what `species_mass_closure.py` cannot see, and without it the species ledger cannot
be closed (`solid + gas + vented == initial wood`).

Reads an archive with numpy only (no solver, no GPU); NO TEETH when the species fields or
`rho` are missing, or when the ring radii cannot be derived for an axisymmetric archive.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

SPECIES = ("wood", "tar", "syngas", "intermediate", "char")


def _gas_y(d, sp: str):
    """Mass fraction of `sp` in the gas phase = sum over stencil of g_q (None if absent)."""
    keys = sorted(k for k in d.files if k.startswith(f"specie_{sp}_g_"))
    if not keys:
        return None
    total = None
    for k in keys:
        arr = d[k].astype(np.float64)
        total = arr.copy() if total is None else total + arr
    return total


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", required=True)
    ap.add_argument("--axisym", action="store_true", help="ring weights 2*pi*r*dr*dz")
    ap.add_argument("--dx", type=float, default=1e-3)
    ap.add_argument("--dz", type=float, default=None)
    ap.add_argument("--mirror-y", type=int, default=1,
                    help="ax archives store nx rows; y is symmetric so pass 1 (default)")
    args = ap.parse_args()

    path = Path(args.archive)
    if not path.exists():
        print(f"NO TEETH: archive not found: {path}")
        return 2
    d = np.load(path, allow_pickle=True)
    if "rho" not in d.files:
        print(f"NO TEETH: {path.name} has no 'rho' array")
        return 2

    rho = d["rho"].astype(np.float64)
    dz = args.dz or args.dx

    if args.axisym:
        if rho.ndim != 2:
            print(f"NO TEETH: --axisym expects a 2-D (nr, nz) archive, got {rho.shape}")
            return 2
        nr, nz = rho.shape
        r = (np.arange(nr) + 0.5) * args.dx
        vol = (2.0 * np.pi * r * args.dx * dz)[:, None] * np.ones((1, nz))
    else:
        if rho.ndim != 3:
            print(f"NO TEETH: Cartesian expects a 3-D archive, got {rho.shape}")
            return 2
        vol = np.full(rho.shape, args.dx ** 3)

    print(f"\n### gas-phase inventory  {path.name}   shape={rho.shape}   "
          f"V_total={vol.sum():.6e} m3")
    rows = []
    for sp in SPECIES:
        y = _gas_y(d, sp)
        if y is None:
            print(f"  {sp:12s} -- (no g_* populations)")
            continue
        mass = float(np.sum(rho * y * vol))
        rows.append((sp, mass, float(y.sum())))
        print(f"  {sp:12s} mass {mass:.6e} kg   sum(Y) {float(y.sum()):.6e}")

    if not rows:
        print("NO TEETH: no species gas populations found in this archive")
        return 2
    print(f"\n  gas-phase total (5 species) = {sum(m for _s, m, _y in rows):.6e} kg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
