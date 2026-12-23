"""Compare several 3D/ax pyrolysis arms at one time on a common table.

Role:
    Read each arm's sampling CSVs (``TS_surface_point.csv``, ``TS_center_point.csv``,
    ``TF_surface_point.csv``, ``wood_S_global_integral.csv``,
    ``syngas_outlet_outlet_flux.csv``) and print surface/centre temperature, the
    wood conversion ``X = 100*(1 - wood_S/wood_S(t=0))`` and the cumulative escaped
    syngas mass at a common physical time.  This is the read-out for the park6
    caliber A/B legs (``eps`` x ``pyroMassSourceEnthalpy``): every arm is the same
    geometry, so a difference in the table is a difference in the book, not in the
    mesh.  Absolute ``*_S`` integrals are NOT comparable across formats (2D uses
    ``dx**2``, ax ``2*pi*r*dx**2``, 3D ``dx**3``); only the conversion ratio is.

Callers:
    ``python scripts/experiments/compare_park6_ab_arms.py --time 30 \\
        --arm epsON=runs/park6_ab_eps/epsON --arm ax=<ax sampling dir>``

Exit codes:
    0  table printed
    2  NO TEETH: an arm has no sample at the requested time, or every arm prints
       the identical surface temperature (the comparison would be reading one
       arm several times)
"""
from __future__ import annotations

import argparse
import pathlib
import sys


def read_series(path: pathlib.Path, column_prefix: str) -> list[tuple[float, float]]:
    """Return ``[(t, value), ...]`` for the first column whose header starts with ``column_prefix``."""
    if not path.exists():
        raise FileNotFoundError(path)
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln and not ln.startswith("#")]
    if not lines:
        raise ValueError(f"{path}: empty sampling file")
    header = [h.strip() for h in lines[0].split(",")]
    idx = next((i for i, h in enumerate(header) if h.startswith(column_prefix)), None)
    if idx is None:
        raise KeyError(f"{path}: no column starting with {column_prefix!r} in {header}")
    rows = [ln.split(",") for ln in lines[1:]]
    return [(float(parts[0]), float(parts[idx])) for parts in rows if len(parts) > idx and parts[0].strip()]


def at(series: list[tuple[float, float]], t: float, tol: float = 1.0) -> float | None:
    if not series:
        return None
    best = min(series, key=lambda tv: abs(tv[0] - t))
    return best[1] if abs(best[0] - t) <= tol else None


def conversion(arm: pathlib.Path, t: float, tol: float) -> float | None:
    series = read_series(arm / "wood_S_global_integral.csv", "wood_S")
    now, zero = at(series, t, tol), series[0][1]
    return None if now is None or zero == 0.0 else 100.0 * (1.0 - now / zero)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True, metavar="LABEL=DIR")
    ap.add_argument("--time", type=float, default=30.0)
    args = ap.parse_args()

    arms = []
    for spec in args.arm:
        label, _, directory = spec.partition("=")
        if not directory:
            print(f"--arm needs LABEL=DIR, got {spec!r}", file=sys.stderr)
            return 2
        arms.append((label, pathlib.Path(directory)))

    rows = []
    for label, directory in arms:
        try:
            ts = at(read_series(directory / "TS_surface_point.csv", "TS_surface"), args.time)
            tc = at(read_series(directory / "TS_center_point.csv", "TS_center"), args.time)
            tf = at(read_series(directory / "TF_surface_point.csv", "TF_surface"), args.time)
            x = conversion(directory, args.time, 1.0)
            gate = pathlib.Path(directory) / "syngas_outlet_outlet_flux.csv"
            gas = at(read_series(gate, "syngas_outlet_cumulative"), args.time) if gate.exists() else None
        except (FileNotFoundError, KeyError, ValueError) as exc:
            print(f"NO TEETH: {label}: {exc}", file=sys.stderr)
            return 2
        if ts is None or tc is None or x is None:
            print(f"NO TEETH: {label}: no sample at t={args.time:g} s", file=sys.stderr)
            return 2
        rows.append((label, directory, ts, tc, tf, x, gas))

    print(f"t = {args.time:g} s")
    print()
    print("| arm | TS_surface [K] | TS_center [K] | TF_surface [K] | X [%] | syngas cum [kg] | dir |")
    print("|---|---|---|---|---|---|---|")
    for label, directory, ts, tc, tf, x, gas in rows:
        tf_s = f"{tf:.2f}" if tf is not None else "-"
        gas_s = f"{gas:.4e}" if gas is not None else "-"
        print(f"| {label} | {ts:.2f} | {tc:.2f} | {tf_s} | {x:.4f} | {gas_s} | {directory} |")

    surfaces = [row[2] for row in rows]
    if len(rows) > 1 and all(abs(v - surfaces[0]) < 1e-9 for v in surfaces):
        print("NO TEETH: every arm printed the same TS_surface (one arm read repeatedly?)", file=sys.stderr)
        return 2
    if len(rows) > 1:
        print()
        base = rows[0]
        for label, _directory, ts, tc, _tf, _x, _gas in rows[1:]:
            print(f"dTS vs {base[0]}: {label} {ts - base[2]:+.2f} K surface, {tc - base[3]:+.2f} K centre")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
