"""Role: park6 campaign mass-ledger residual -- offline check that the tracked
species book closes step by step (no gas->solid creation).

Callers: `python scripts/experiments/check_park6_ledger_residual.py --arm <dir>`
(manual / evidence regeneration; README §7.22).

Why: the six park6 reactions all stay inside the subset
{wood, intermediate, char, tar, syngas} -- `wood=>tar`, `wood=>syngas`,
`wood=>intermediate`, `intermediate=>char`, `tar=>char`, `tar=>syngas` -- and all
coefficients are 1.0 with `unit: MASS`. So the summed integral can only change
through the tar/syngas outlet fluxes:

    d/dt SUM(wood+intermediate+char+tar+syngas) = -(tar_out + syngas_out)

A gas->solid bookkeeping defect (the phase mismatch fixed in f5313cee) shows up
as a POSITIVE residual: char rises while tar has not yet fallen.

Reads the sampling CSVs written by the campaign (`*_S_global_integral.csv`,
`*_outlet_outlet_flux.csv`); the outlet files carry a cumulative kg column, so
the residual is evaluated directly on the sampled grid.

Exit codes: 0 = arms read and residual table printed; 2 = NO TEETH (a required
CSV is missing / short), so a green run cannot be mistaken for "the book closes".
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import sys

import numpy as np

SPECIES = ("wood", "intermediate", "char", "tar", "syngas")
OUTLETS = ("tar", "syngas")


def _split(raw: str | None, default: tuple[str, ...]) -> tuple[str, ...]:
    """Parse a comma list, keeping the documented default when not given."""
    if not raw:
        return default
    names = tuple(part.strip() for part in raw.split(",") if part.strip())
    if not names:
        raise SystemExit("--species/--outlets given but empty")
    return names


def load(path: pathlib.Path) -> tuple[np.ndarray, np.ndarray]:
    """Read a sampling CSV: `t (s),<value>[,<extra>]`, skipping '#'/text rows."""
    if not path.is_file():
        raise SystemExit(f"missing sampling file: {path}")
    t: list[float] = []
    v: list[float] = []
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.reader(handle):
            if len(row) < 2 or not row[0].strip():
                continue
            try:
                t.append(float(row[0]))
            except ValueError:
                continue
            v.append(float(row[1]))
    if len(t) < 3:
        raise SystemExit(f"{path}: only {len(t)} numeric row(s) -- needs >= 3")
    return np.asarray(t), np.asarray(v)


def cumulative(arm: pathlib.Path, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Read the cumulative kg column (third column) of an outlet-flux CSV."""
    path = arm / f"{name}_outlet_outlet_flux.csv"
    if not path.is_file():
        raise SystemExit(f"missing sampling file: {path}")
    t: list[float] = []
    v: list[float] = []
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.reader(handle):
            if len(row) < 3 or not row[0].strip():
                continue
            try:
                t.append(float(row[0]))
            except ValueError:
                continue
            v.append(float(row[2]))
    if len(t) < 3:
        raise SystemExit(f"{path}: only {len(t)} numeric row(s) -- needs >= 3")
    return np.asarray(t), np.asarray(v)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", required=True, help="sampling directory of one arm")
    ap.add_argument("--label", default=None, help="name printed in the table")
    ap.add_argument("--species", default=None,
                    help="comma list of tracked species (default: wood,intermediate,char,tar,syngas)")
    ap.add_argument("--outlets", default=None,
                    help="comma list of sampled outlet channels (default: tar,syngas)")
    ap.add_argument("--csv", default=None, help="write the per-time table here")
    ap.add_argument("--tmax", type=float, default=None,
                    help="evaluate only up to this time (in-flight arms whose outlet channel lags)")
    args = ap.parse_args()

    species = _split(args.species, SPECIES)
    outlets = _split(args.outlets, OUTLETS)
    arm = pathlib.Path(args.arm)
    label = args.label or arm.name
    series = {name: load(arm / f"{name}_S_global_integral.csv") for name in species}
    if args.tmax is not None:
        series = {name: (tt[tt <= args.tmax + 1e-9], vv[tt <= args.tmax + 1e-9])
                  for name, (tt, vv) in series.items()}
        for name, (tt, _) in series.items():
            if tt.size < 3:
                raise SystemExit(f"{name}: fewer than 3 samples at t <= {args.tmax} s")
    t = series[species[0]][0]
    for name, (tt, _) in series.items():
        if tt.shape != t.shape or not np.allclose(tt, t):
            raise SystemExit(f"{name}: time grid differs from {species[0]}")

    total = np.zeros_like(t)
    for name in species:
        total += series[name][1]

    out_cum = np.zeros_like(t)
    n_out = 0
    for name in outlets:
        tt, cum = cumulative(arm, name)
        # The outlet channels are sampled on their own cadence (5 s in the archive)
        # while the species integrals are 1 s; interpolate the cumulative kg onto
        # the species grid. Both grids start at 0 and span the same run, so no
        # extrapolation happens -- assert that instead of clamping silently.
        if tt[0] > t[0] + 1e-9 or tt[-1] < t[-1] - 1e-9:
            raise SystemExit(
                f"{name} outlet: span {tt[0]:.3f}..{tt[-1]:.3f} s does not cover "
                f"the species grid {t[0]:.3f}..{t[-1]:.3f} s"
            )
        out_cum += np.interp(t, tt, cum)
        n_out += tt.size

    # residual per sample = observed total change must equal -(cumulative outlet).
    resid = (total - total[0]) + out_cum
    dt = float(np.median(np.diff(t))) if t.size > 1 else 1.0
    rate = np.gradient(resid, dt) if resid.size > 2 else np.zeros_like(resid)
    peak_transfer = float(np.max(np.abs(np.gradient(total, dt)))) if resid.size > 2 else 0.0

    print(f"arm: {label}   samples: {t.size}   t = {t[0]:.3f} .. {t[-1]:.3f} s   dt = {dt:.3f} s")
    print(f"  tracked mass start = {total[0]:.6e} kg, end = {total[-1]:.6e} kg")
    for name in species:
        vals = series[name][1]
        print(f"    {name:<14s} {vals[0]:+.6e} -> {vals[-1]:+.6e} kg  (delta {vals[-1] - vals[0]:+.6e})")
    for name in outlets:
        tt, cum = cumulative(arm, name)
        print(f"    {name + ' (out)':<14s} cumulative {cum[-1]:+.6e} kg over {tt[-1]:.3f} s")
    print(f"  cumulative outlet  = {out_cum[-1]:.6e} kg ({'+'.join(outlets)})")
    print(f"  ledger residual    = {resid[-1]:.3e} kg "
          f"(rel to start {abs(resid[-1]) / max(abs(total[0]), 1e-30):.3e})")
    print(f"  max |d(residual)/dt| = {float(np.max(np.abs(rate))):.3e} kg/s "
          f"vs peak |d(total)/dt| = {peak_transfer:.3e} kg/s")

    if args.csv:
        out = pathlib.Path(args.csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["t_s", "tracked_total_kg", "outlet_cum_kg", "residual_kg"])
            for k in range(t.size):
                writer.writerow([f"{t[k]:.6e}", f"{total[k]:.10e}",
                                 f"{out_cum[k]:.10e}", f"{resid[k]:.10e}"])
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
