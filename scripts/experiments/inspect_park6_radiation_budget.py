"""Read the park6 judge legs and price the band-radiation channel over time.

Role: turn the two 150 s judge runs into an energy-budget table (bands only, no
GPU) so the "3D surface runs away" statement is quoted from measured surface
temperatures instead of narration.

Callers: hand-run diagnostics for ``tests/docs/experiments/park6_3d_2026-11-01/README.md``
§8.9; no importers.

The band book is ``gain * A * sigma * (Tamb^4 - Ts^4)`` with the values the two
solver logs print (``gain=0.236621``, ``area=0.00202682992 m^2``, ``Tamb=879 K``).
Both legs share those numbers to every printed digit, so the *difference* below is
a temperature effect only -- which is exactly why it cannot explain a hotter 3D
shell: a hotter shell absorbs LESS band power, not more.

Exit codes: 0 = table printed, 2 = NO TEETH (a CSV or a requested time is missing,
or both legs print the same surface temperature).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

SIGMA = 5.670374419e-8
GAIN = 0.236621
AREA = 0.00202682992


def read_series(path: Path) -> dict[float, float]:
    """Return ``{time_s: value}`` from a sampling CSV, skipping short rows."""
    if not path.is_file():
        raise FileNotFoundError(path)
    out: dict[float, float] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.reader(handle):
            if len(row) < 2:
                continue
            try:
                out[float(row[0])] = float(row[1])
            except ValueError:
                continue
    return out


def at_time(series: dict[float, float], t: float) -> float:
    """Return the value at ``t`` (exact match, else the nearest later sample)."""
    if t in series:
        return series[t]
    later = [k for k in series if k >= t]
    if not later:
        raise KeyError(t)
    return series[min(later)]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--side", action="append", required=True,
                        metavar="LABEL=DIR", help="sampling tree, repeatable")
    parser.add_argument("--times", nargs="+", type=float, default=[30.0, 60.0, 100.0, 150.0])
    args = parser.parse_args()

    sides: list[tuple[str, dict[float, float], dict[float, float]]] = []
    for spec in args.side:
        label, _, raw = spec.partition("=")
        if not label or not raw:
            raise SystemExit(f"--side needs LABEL=DIR, got {spec!r}")
        tree = Path(raw)
        if not tree.is_dir():
            print(f"NO TEETH: not a directory: {tree}")
            return 2
        sides.append((label, read_series(tree / "TS_surface_point.csv"),
                      read_series(tree / "TF_surface_point.csv")))

    rows: list[tuple[float, str, float, float, float]] = []
    for t in args.times:
        for label, ts, tf in sides:
            try:
                t_solid = at_time(ts, t)
                t_gas = at_time(tf, t)
            except KeyError:
                print(f"NO TEETH: {label} has no sample at or after t={t} s")
                return 2
            q_band = GAIN * AREA * SIGMA * (879.0 ** 4 - t_solid ** 4)
            rows.append((t, label, t_solid, t_gas, q_band))

    if len(sides) >= 2:
        for t in args.times:
            values = [r[2] for r in rows if r[0] == t]
            if len(set(round(v, 9) for v in values)) == 1:
                print(f"NO TEETH: every side prints TS_surface={values[0]} at t={t} s")
                return 2

    print("| t [s] | side | TS_surface [K] | TF_surface [K] | band power [W] | d(band) vs first |")
    print("|---|---|---|---|---|---|")
    for t in args.times:
        group = [r for r in rows if r[0] == t]
        ref = group[0][4]
        for _, label, ts, tf, q in group:
            print(f"| {t:g} | {label} | {ts:.2f} | {tf:.2f} | {q:.3f} | {q - ref:+.3f} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
