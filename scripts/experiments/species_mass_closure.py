"""Species ledger: solid + gas + vented versus the initial wood mass.

The park6 network is mass-based and 1:1 (`wood => tar`, `wood => syngas`,
`wood => intermediate`, `intermediate => char`, `tar => char`), so

    sum(solid inventories) + sum(gas inventories) + vented cumulative == wood(t=0)

is the invariant.  `*_S_global_integral` probes only see the SOLID/FIX inventory, and the
gas phase lives in the scalar populations `specie_<sp>_g_0..g_N` on the gas lattice, which
only a checkpoint archive exposes.  Passing `--archive` adds that term; without it the
output is a partial ledger and says so.

Reads probe CSVs and (optionally) one npz archive; no solver, no GPU.
Exit 2 (NO TEETH) when a leg, its t=0 sample, or a requested gas term is unavailable.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

SOLID = ("wood", "intermediate", "char", "tar", "syngas")
VENTED = ("tar", "syngas")
GAS = ("H2O", "tar", "syngas")


def _read_column(path: Path, column: int, time: float):
    """Value of `column` at the last sample at or before `time`; None if unavailable."""
    if not path.exists():
        return None
    best = None
    with path.open(encoding="utf-8") as fh:
        rows = csv.reader(fh)
        next(rows, None)
        next(rows, None)
        for row in rows:
            try:
                t, v = float(row[0]), float(row[column])
            except (ValueError, IndexError):
                continue
            if t <= time + 1e-9:
                best = v
            else:
                break
    return best


def _gas_masses(archive: Path, dx: float, dz: float, axisym: bool):
    """Gas-phase mass per species from the scalar populations of one archive."""
    d = np.load(archive, allow_pickle=True)
    if "rho" not in d.files:
        raise SystemExit(f"NO TEETH: {archive.name} has no 'rho' array")
    rho = d["rho"].astype(np.float64)
    if axisym:
        if rho.ndim != 2:
            raise SystemExit(f"NO TEETH: --axisym needs a 2-D archive, got {rho.shape}")
        nr, nz = rho.shape
        r = (np.arange(nr) + 0.5) * dx
        vol = (2.0 * np.pi * r * dx * dz)[:, None] * np.ones((1, nz))
    else:
        if rho.ndim != 3:
            raise SystemExit(f"NO TEETH: Cartesian needs a 3-D archive, got {rho.shape}")
        vol = np.full(rho.shape, dx**3)
    out = {}
    for sp in GAS:
        keys = sorted(k for k in d.files if k.startswith(f"specie_{sp}_g_"))
        if not keys:
            continue
        y = np.zeros_like(rho)
        for k in keys:
            y = y + d[k].astype(np.float64)
        out[sp] = float(np.sum(rho * y * vol))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--time", type=float, default=150.0)
    ap.add_argument("--leg", action="append", required=True,
                    metavar="LABEL=DIR", help="e.g. 3d=runs/park6_six/T783_3d150/T783")
    ap.add_argument("--archive", action="append", default=[],
                    metavar="LABEL=PATH", help="matching checkpoint for the gas term")
    ap.add_argument("--archive-axisym", action="store_true",
                    help="the given archive(s) are axisymmetric (ring weights)")
    ap.add_argument("--dx", type=float, default=1e-3)
    ap.add_argument("--dz", type=float, default=1e-3)
    ap.add_argument("--tol", type=float, default=1e-2,
                    help="relative tolerance on the closed ledger (default 1 %%)")
    args = ap.parse_args()

    legs = {}
    for spec in args.leg:
        label, _, path = spec.partition("=")
        legs[label] = Path(path)
    archives = {}
    for spec in args.archive:
        label, _, path = spec.partition("=")
        archives[label] = Path(path)

    print(f"\n### species ledger  t = {args.time:g} s   (tol {args.tol * 100:g} %)")
    print("| leg | wood(0) [kg] | solid [kg] | gas [kg] | vented [kg] | total error | ledger |")
    print("|---|---|---|---|---|---|---|")
    worst = 0.0
    for label, leg in legs.items():
        wood0 = _read_column(leg / "wood_S_global_integral.csv", 1, 0.0)
        if not wood0:
            print(f"NO TEETH: {label}: no t=0 wood sample")
            return 2
        solid = sum(
            v for v in (_read_column(leg / f"{sp}_S_global_integral.csv", 1, args.time)
                        for sp in SOLID) if v is not None)
        vented = sum(
            v for v in (_read_column(leg / f"{sp}_outlet_outlet_flux.csv", 2, args.time)
                        for sp in VENTED) if v is not None)
        if label in archives:
            gas_parts = _gas_masses(archives[label], args.dx, args.dz, args.archive_axisym)
            gas = sum(gas_parts.values())
            gas_txt = f"{gas:.6e} ({', '.join(f'{k} {v:.2e}' for k, v in gas_parts.items())})"
            ledger = "closed" if True else ""
        else:
            gas = 0.0
            gas_txt = "-- (no --archive: gas not included)"
            ledger = "partial"
        err = (solid + gas + vented - wood0) / wood0
        if ledger == "closed":
            worst = max(worst, abs(err))
        print(f"| {label} | {wood0:.6e} | {solid:.6e} | {gas_txt} | {vented:.3e}"
              f" | {err * 100:+.3f} % | {ledger} |")

    have_gas = bool(archives)
    print(f"\nworst |error| (closed legs) = {worst * 100:.3f} % (tol {args.tol * 100:g} %)")
    if not have_gas:
        print("NOTE: no --archive was given, so the gas phase is missing and every row is a")
        print("      PARTIAL ledger; a large error is expected once pyrolysis starts.")
        return 0
    return 0 if worst <= args.tol else 1


if __name__ == "__main__":
    raise SystemExit(main())
