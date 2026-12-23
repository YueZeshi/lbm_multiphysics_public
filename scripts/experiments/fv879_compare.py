"""Role: Compare a segmented 879 K faceFlux leg against archived 879 K legs.

Callers: manual campaign tooling (round 52 P-A/P-B/P-C verdicts), no imports from src.

Reads the 1 s sampling CSVs written by the runner and reports, at matched times:
  - X [%] = 1 - wood_S(t)/wood_S(0)
  - TS_center / TS_surface point series
  - char_S / intermediate_S global integrals (mass fractions of the initial wood)
Exit codes: 0 = read at least one leg at the requested time, 2 = NO TEETH.
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]


def _read_series(path: pathlib.Path) -> dict[float, float]:
    if not path.is_file():
        return {}
    out: dict[float, float] = {}
    with path.open(encoding="utf-8") as fh:
        rows = [r for r in csv.reader(fh) if r and not r[0].startswith("#")]
    for row in rows[1:]:
        try:
            out[float(row[0])] = float(row[1])
        except (ValueError, IndexError):
            continue
    return out


def _at(series: dict[float, float], t: float, tol: float = 0.6) -> float | None:
    best = None
    for key in series:
        if abs(key - t) <= tol and (best is None or abs(key - t) < abs(best - t)):
            best = key
    return None if best is None else series[best]


def summarize(leg: pathlib.Path, times: list[float]) -> tuple[bool, list[str]]:
    wood = _read_series(leg / "wood_S_global_integral.csv")
    char = _read_series(leg / "char_S_global_integral.csv")
    inter = _read_series(leg / "intermediate_S_global_integral.csv")
    tsc = _read_series(leg / "TS_center_point.csv")
    tss = _read_series(leg / "TS_surface_point.csv")
    lines: list[str] = []
    if not wood:
        return False, [f"{leg}: no wood_S_global_integral.csv"]
    t0 = min(wood)
    if t0 > 2.0:
        return False, [f"{leg}: first wood sample at t={t0:g} s (expected t<=0)"]
    w0 = wood[t0]
    if w0 <= 0.0:
        return False, [f"{leg}: wood integral is zero"]
    header = f"{'t[s]':>7} {'X[%]':>8} {'TS_c[K]':>9} {'TS_s[K]':>9} {'char':>11} {'inter':>11}"
    lines.append(f"{leg.name}: {header}")
    for t in times:
        w = _at(wood, t)
        if w is None:
            lines.append(f"{leg.name}: t={t:g} missing (max t={max(wood):g})")
            continue
        x = 100.0 * (1.0 - w / w0)
        c = _at(char, t)
        i = _at(inter, t)
        tc = _at(tsc, t)
        ts = _at(tss, t)
        lines.append(
            f"{leg.name}: {t:7.1f} {x:8.3f} "
            f"{'n/a' if tc is None else f'{tc:9.3f}'} {'n/a' if ts is None else f'{ts:9.3f}'} "
            f"{'n/a' if c is None else f'{c:11.4e}'} {'n/a' if i is None else f'{i:11.4e}'}"
        )
    return True, lines


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--leg", action="append", required=True, help="sampling directory (repeatable)")
    ap.add_argument("--time", action="append", type=float, default=None, help="report time in s")
    args = ap.parse_args(argv)
    times = args.time if args.time else [50.0, 100.0, 150.0]
    any_ok = False
    for raw in args.leg:
        ok, lines = summarize(pathlib.Path(raw), times)
        any_ok = any_ok or ok
        for line in lines:
            print(line)
    if not any_ok:
        print("NO TEETH: no leg produced a readable wood integral", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
