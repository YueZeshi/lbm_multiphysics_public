"""Compare two runs of the same case at several times, per probe file.

Reads `<tree>/TS_surface_point.csv` (or any given file) from two trees and prints the
difference at a list of times, so "deterministic before ignition, chaotic at ignition"
can be told apart from "different code".
"""

from __future__ import annotations

import argparse
from pathlib import Path


def read_curve(path: Path) -> list[tuple[float, float]]:
    rows: list[tuple[float, float]] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split(",")
            if len(parts) != 2:
                continue
            try:
                rows.append((float(parts[0]), float(parts[1])))
            except ValueError:
                continue
    return rows


def at(rows: list[tuple[float, float]], t: float) -> float | None:
    """Value at the last sample at or before ``t`` (None if the run never got there)."""
    best: float | None = None
    for ts, val in rows:
        if ts <= t + 1e-9:
            best = val
        else:
            break
    return best


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--a", required=True, help="first tree (leg directory)")
    ap.add_argument("--b", required=True, help="second tree (leg directory)")
    ap.add_argument("--file", default="TS_surface_point.csv")
    ap.add_argument("--times", default="60,100,120,140,150")
    args = ap.parse_args(argv)

    ta, tb = Path(args.a), Path(args.b)
    fa = next(ta.rglob(args.file), None)
    fb = next(tb.rglob(args.file), None)
    if fa is None or fb is None:
        print(f"NO TEETH: {args.file} missing in {'A' if fa is None else 'B'}", flush=True)
        return 2

    ra, rb = read_curve(fa), read_curve(fb)
    if len(ra) < 2 or len(rb) < 2:
        print("NO TEETH: fewer than two samples in a run", flush=True)
        return 2

    print(f"# {args.file}: A={fa.parent.name} B={fb.parent.name}")
    print(f"# A last sample {ra[-1][0]:.1f} s, B last sample {rb[-1][0]:.1f} s")
    print("| t [s] | A [K] | B [K] | d (A-B) [K] |")
    print("|---|---|---|---|")
    for t in [float(x) for x in args.times.split(",")]:
        va, vb = at(ra, t), at(rb, t)
        if va is None or vb is None:
            print(f"| {t:.0f} | {'--' if va is None else f'{va:.3f}'} | "
                  f"{'--' if vb is None else f'{vb:.3f}'} | -- |")
            continue
        print(f"| {t:.0f} | {va:.3f} | {vb:.3f} | {va - vb:+.4f} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
