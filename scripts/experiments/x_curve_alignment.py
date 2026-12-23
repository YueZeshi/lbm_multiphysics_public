"""Align two conversion curves in time: characteristic lags and a global lag scan.

Two ways to ask "is this a clock offset?":

* level lags — at which time does each side cross 5/10/25/50/75/90/95 %?  If the lag is
  constant the curve is a pure shift; if it changes sign the curve is stretched;
* global lag scan — the single shift that minimises ``max |dX|`` over a window.

Both are read-only and take legs' ``wood_S_global_integral.csv``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def _no_teeth(message: str) -> None:
    """Refuse to print a verdict.  Exit code 2 is the repository's NO TEETH code."""
    print(f"NO TEETH: {message}", file=sys.stderr)
    raise SystemExit(2)


def read_curve(path: Path) -> tuple[np.ndarray, np.ndarray]:
    rows: list[tuple[float, float]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split(",")
        if len(parts) != 2:
            continue
        try:
            rows.append((float(parts[0]), float(parts[1])))
        except ValueError:
            continue
    if len(rows) < 3:
        _no_teeth(f"{path} has fewer than three samples")
    t = np.array([r[0] for r in rows])
    m = np.array([r[1] for r in rows])
    if m[0] <= 0:
        _no_teeth(f"{path} has m(0) <= 0")
    if np.any(np.diff(t) <= 0):
        _no_teeth(f"{path} has non-increasing time")
    return t, 100.0 * (1.0 - m / m[0])


def cross(t: np.ndarray, x: np.ndarray, level: float) -> float | None:
    hit = np.nonzero(x >= level)[0]
    if len(hit) == 0:
        return None
    i = int(hit[0])
    if i == 0:
        return float(t[0])
    return float(t[i - 1] + (level - x[i - 1]) * (t[i] - t[i - 1]) / (x[i] - x[i - 1]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ax", required=True, help="ax leg directory")
    ap.add_argument("--three-d", required=True, dest="three_d", help="3D leg directory")
    ap.add_argument("--levels", default="5,10,25,50,75,90,95")
    ap.add_argument("--window", default="20,300")
    ap.add_argument("--lag-max", type=float, default=25.0)
    args = ap.parse_args()

    fa = next(Path(args.ax).rglob("wood_S_global_integral.csv"), None)
    fb = next(Path(args.three_d).rglob("wood_S_global_integral.csv"), None)
    if fa is None or fb is None:
        _no_teeth("wood_S_global_integral.csv missing in a leg")
    ta, xa = read_curve(fa)
    tb, xb = read_curve(fb)

    print("## level lags (3D - ax; negative means 3D is ahead)")
    print("| level | t_ax [s] | t_3D [s] | lag [s] |")
    print("|---|---|---|---|")
    for lev in [float(v) for v in args.levels.split(",")]:
        a, b = cross(ta, xa, lev), cross(tb, xb, lev)
        if a is None or b is None:
            print(f"| {lev:g} % | {'--' if a is None else f'{a:.1f}'} | "
                  f"{'--' if b is None else f'{b:.1f}'} | -- |")
            continue
        print(f"| {lev:g} % | {a:.1f} | {b:.1f} | {b - a:+.1f} |")

    lo, hi = (float(v) for v in args.window.split(","))
    grid = np.arange(lo, hi + 1e-9, 1.0)
    ax_at = np.interp(grid, ta, xa)

    print(f"\n## global lag scan, window {lo:.0f}-{hi:.0f} s")
    print("| lag [s] | max |dX| [pp] | mean |dX| [pp] |")
    print("|---|---|---|")
    best: tuple[float, float, float] | None = None
    for lag in np.arange(0.0, args.lag_max + 1e-9, 1.0):
        td = grid - lag
        ok = (td >= tb[0]) & (td <= tb[-1])
        if ok.sum() < 10:
            continue
        d = np.interp(td[ok], tb, xb) - ax_at[ok]
        cand = (float(lag), float(np.abs(d).max()), float(np.abs(d).mean()))
        if best is None or cand[1] < best[1]:
            best = cand
        if lag % 5 == 0:
            print(f"| {lag:.0f} | {cand[1]:.3f} | {cand[2]:.3f} |")
    if best is None:
        _no_teeth("no overlapping window for any lag")
    print(f"\nBEST: lag {best[0]:.0f} s -> max |dX| {best[1]:.3f} pp, mean {best[2]:.3f} pp")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
