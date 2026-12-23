"""Recompute a flux sampler's cumulative column from its own per-sample flux column.

The shipped sampler used a left rectangle (`cum += flux_new * dt`), which under-counts a
rising flux; it now uses the trapezoid.  Every CSV still stores the raw flux at each sample,
so the two rules can be compared offline without re-running any case - that is the whole
point of keeping the instantaneous column.

Usage:
    python scripts/experiments/recompute_flux_cumulative.py <csv> [<csv> ...]
"""

from __future__ import annotations

import io
import sys


def read_rows(path: str) -> tuple[str, list[tuple[float, float, float]]]:
    header = ""
    rows: list[tuple[float, float, float]] = []
    with io.open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith("#"):
                continue
            if line[0].isalpha():
                header = line
                continue
            parts = line.split(",")
            if len(parts) < 3:
                continue
            rows.append((float(parts[0]), float(parts[1]), float(parts[2])))
    if not header:
        raise SystemExit(f"NO TEETH: {path}: no column header found")
    if "cumulative" not in header or "flux" not in header:
        raise SystemExit(f"NO TEETH: {path}: header is not a flux/cumulative pair: {header}")
    if len(rows) < 2:
        raise SystemExit(f"NO TEETH: {path}: only {len(rows)} sample(s)")
    for (t0, _, _), (t1, _, _) in zip(rows, rows[1:]):
        if not t1 > t0:
            raise SystemExit(f"NO TEETH: {path}: time not increasing ({t0} -> {t1})")
    return header, rows


def integrate(rows, trapezoid: bool) -> float:
    total = 0.0
    for (t0, f0, _), (t1, f1, _) in zip(rows, rows[1:]):
        dt = t1 - t0
        total += (0.5 * (f0 + f1) if trapezoid else f1) * dt
    return total


def main(argv: list[str]) -> int:
    paths = argv[1:]
    if not paths:
        raise SystemExit("usage: recompute_flux_cumulative.py <csv> [<csv> ...]")
    print(f"{'file':<44}{'stored':>13}{'rectangle':>13}{'trapezoid':>13}{'trap/store':>12}")
    for path in paths:
        _, rows = read_rows(path)
        stored = rows[-1][2]
        rect = integrate(rows, trapezoid=False)
        trap = integrate(rows, trapezoid=True)
        ratio = trap / stored if stored else float("nan")
        name = path.split("\\")[-1].split("/")[-1]
        print(f"{name:<44}{stored:>13.6e}{rect:>13.6e}{trap:>13.6e}{ratio:>12.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
