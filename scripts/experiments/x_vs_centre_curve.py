"""Overlay the two calipers' conversion history as a function of the CENTRE temperature.

Question: is the 3D-vs-ax conversion gap a different kinetic answer, or the same
kinetic curve sampled at a hotter state?  If both sides' (TS_center, X) points fall
on one curve, the kinetics agree and the gap is purely the temperature field.

Reads, for every available leg under `runs/park6_six/T{T}_{3d|ax}{30|150}`:
`char_S_global_integral.csv` (X in kg) and `char_center_point.csv` (T in K), pairs the
two series on the shared time stamps, and prints (T_center, X) sorted by T_center.

Usage: python scripts/experiments/x_vs_centre_curve.py
"""

from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "runs" / "park6_six"
TEMPS = (633, 688, 736, 783, 831, 879)


def read_two(path_x: Path, path_t: Path) -> list[tuple[float, float, float]]:
    """(time, X, T_center) on the shared time stamps of two CSVs."""
    def load(p: Path) -> dict[float, float]:
        if not p.exists():
            return {}
        out: dict[float, float] = {}
        with p.open(encoding="utf-8", newline="") as fh:
            for row in csv.reader(fh):
                if len(row) < 2:
                    continue
                try:
                    out[round(float(row[0]), 6)] = float(row[1])
                except ValueError:
                    continue
        return out

    xs, ts = load(path_x), load(path_t)
    return [(t, xs[t], ts[t]) for t in sorted(set(xs) & set(ts))]


def main() -> int:
    rows: list[tuple[float, float, str, float]] = []
    for temp in TEMPS:
        for side, tag in (("3d", "3D"), ("ax", "ax")):
            for span in ("30", "150"):
                tree = BASE / f"T{temp}_{side}{span}"
                if not tree.is_dir():
                    continue
                sub = tree / f"T{temp}"
                for t, x, tc in read_two(
                    sub / "char_S_global_integral.csv", sub / "TS_center_point.csv"
                ):
                    if x > 0.0:
                        rows.append((tc, x, tag, t))
    if not rows:
        print("NO TEETH: no (T_center, X) samples found")
        return 2
    rows.sort()
    print("| T_center [K] | X [kg] | side | t [s] |")
    print("|---|---|---|---|")
    for tc, x, tag, t in rows:
        print(f"| {tc:8.2f} | {x:.4e} | {tag} | {t:6.1f} |")
    print(f"\nsamples: {len(rows)}  (3D {sum(1 for r in rows if r[2] == '3D')}"
          f" / ax {sum(1 for r in rows if r[2] == 'ax')})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
