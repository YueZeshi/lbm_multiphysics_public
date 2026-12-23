"""Compare the two calipers on the curves, including a time-free (conversion-aligned) view.

Role:
    Read-only probe for a 3D/ax twin pair.  Prints two tables:
      1. the raw time series at requested times: conversion X(t), centre temperature, surface
         temperature (the "看各个曲线" view);
      2. the CONVERSION-ALIGNED view: centre temperature at matched X, and X at matched
         centre temperature.  This is the time-free test -- if the two calipers disagree only
         by a time shift, the aligned curves collapse; if they disagree physically, they do not.

Callers:
    manual; numbers go into the experiment README / audit doc.  Gate:
    tests/misc/test_curve_align.py (synthetic CSVs).

Why the aligned table is the decisive one:
    X is a history integral, so comparing X at a fixed time mixes "how fast" with "how long".
    Comparing the temperature at matched X removes the clock from the question.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

DEFAULT_TIMES = (30.0, 60.0, 90.0, 120.0, 150.0, 200.0, 250.0, 300.0)
LEVELS = (0.01, 0.05, 0.10, 0.20, 0.30, 0.40)


def read_curve(path: Path) -> list[tuple[float, float]]:
    """Two-column CSV (``t,value``) -> [(t, value)], header and comments skipped."""
    if not path.is_file():
        raise FileNotFoundError(str(path))
    rows: list[tuple[float, float]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line[0].isalpha():
            continue
        parts = line.replace(";", ",").split(",")
        if len(parts) < 2:
            continue
        try:
            rows.append((float(parts[0]), float(parts[1])))
        except ValueError:
            continue
    if len(rows) < 3:
        raise ValueError(f"{path}: fewer than 3 samples")
    times = [t for t, _ in rows]
    if any(b <= a for a, b in zip(times, times[1:], strict=False)):
        raise ValueError(f"{path}: time not strictly increasing")
    return rows


def value_at(rows: list[tuple[float, float]], t: float) -> float | None:
    """Last sample at or before ``t``; None before the first sample."""
    if t < rows[0][0]:
        return None
    best = rows[0][1]
    for ts, value in rows:
        if ts <= t:
            best = value
        else:
            break
    return best


def time_at(rows: list[tuple[float, float]], target: float) -> float | None:
    """First time the series reaches ``target`` (linear interpolation); None if never."""
    for (t0, v0), (t1, v1) in zip(rows, rows[1:], strict=False):
        if v0 < target <= v1:
            if v1 == v0:
                return t0
            return t0 + (target - v0) * (t1 - t0) / (v1 - v0)
    if rows and rows[0][1] >= target:
        return rows[0][0]
    return None


def conversion(rows: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """wood mass series -> conversion X = 1 - m/m(0)."""
    m0 = rows[0][1]
    if m0 <= 0.0:
        raise ValueError("initial wood mass is not positive")
    return [(t, 1.0 - m / m0) for t, m in rows]


def rate_at(curve: list[tuple[float, float]], t: float) -> float | None:
    """dX/dt at ``t`` by a central difference on the conversion curve.

    The conversion curve is sampled every probe interval (1 s here), so a plain central
    difference is enough; None outside the curve (no extrapolation).
    """
    if t <= curve[0][0] or t >= curve[-1][0]:
        return None
    for (t0, v0), (t1, v1) in zip(curve, curve[1:], strict=False):
        if t0 <= t <= t1:
            if t1 == t0:
                return None
            return (v1 - v0) / (t1 - t0)
    return None


def fmt(value: float | None, digits: int = 2) -> str:
    return "--" if value is None else f"{value:.{digits}f}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ax", required=True, type=Path)
    ap.add_argument("--3d", dest="three_d", required=True, type=Path)
    ap.add_argument("--case", default="twin")
    ap.add_argument("--times", default=",".join(str(t) for t in DEFAULT_TIMES))
    ap.add_argument("--wood", default="wood_S_global_integral.csv")
    ap.add_argument("--centre", default="TS_center_point.csv")
    ap.add_argument("--surface", default="TS_surface_point.csv")
    ap.add_argument(
        "--surface-levels",
        default="500,530,560,590,620",
        help="surface temperatures [K] at which to compare the reaction rate",
    )
    args = ap.parse_args(argv)

    times = [float(tok) for tok in args.times.split(",") if tok.strip()]
    data: dict[str, dict[str, list[tuple[float, float]]]] = {}
    for label, tree in (("ax", args.ax), ("3d", args.three_d)):
        try:
            data[label] = {
                "x": conversion(read_curve(tree / args.wood)),
                "centre": read_curve(tree / args.centre),
                "surface": read_curve(tree / args.surface),
            }
        except (FileNotFoundError, ValueError) as exc:
            print(f"NO TEETH: {exc}", file=sys.stderr)
            return 2

    print(f"## curve compare — {args.case}")
    print(f"legs: ax={args.ax}  3d={args.three_d}")
    print()
    print("### 1. raw time series")
    print("| t [s] | X ax | X 3d | T_c ax | T_c 3d | T_s ax | T_s 3d |")
    print("|---|---|---|---|---|---|---|")
    for t in times:
        cells = [fmt(value_at(data["ax"]["x"], t), 4), fmt(value_at(data["3d"]["x"], t), 4),
                 fmt(value_at(data["ax"]["centre"], t)), fmt(value_at(data["3d"]["centre"], t)),
                 fmt(value_at(data["ax"]["surface"], t)), fmt(value_at(data["3d"]["surface"], t))]
        print(f"| {t:g} | " + " | ".join(cells) + " |")
    print()
    print("### 2. conversion-aligned (time-free): T_centre and T_surface at matched X")
    print("| X | t ax [s] | t 3d [s] | T_c ax [K] | T_c 3d [K] | dT_c [K] | T_s ax [K] | T_s 3d [K] | dT_s [K] |")
    print("|---|---|---|---|---|---|---|---|---|")
    for level in LEVELS:
        t_ax = time_at(data["ax"]["x"], level)
        t_3d = time_at(data["3d"]["x"], level)
        tc_ax = None if t_ax is None else value_at(data["ax"]["centre"], t_ax)
        tc_3d = None if t_3d is None else value_at(data["3d"]["centre"], t_3d)
        delta = "--" if tc_ax is None or tc_3d is None else f"{tc_3d - tc_ax:+.2f}"
        ts_ax = None if t_ax is None else value_at(data["ax"]["surface"], t_ax)
        ts_3d = None if t_3d is None else value_at(data["3d"]["surface"], t_3d)
        ds = "--" if ts_ax is None or ts_3d is None else f"{ts_3d - ts_ax:+.2f}"
        print(
            f"| {level:.0%} | {fmt(t_ax)} | {fmt(t_3d)} | {fmt(tc_ax)} | {fmt(tc_3d)} | "
            f"{delta} | {fmt(ts_ax)} | {fmt(ts_3d)} | {ds} |"
        )
    print()
    print()
    print("### 3. reaction rate at matched SURFACE temperature (is the rate law the same?)")
    print("| T_s [K] | dX/dt ax [1/s] | dX/dt 3d [1/s] | ratio 3d/ax |")
    print("|---|---|---|---|")
    levels = [float(tok) for tok in args.surface_levels.split(",") if tok.strip()]
    for level in levels:
        cells: list[str] = []
        rates: list[float | None] = []
        for label in ("ax", "3d"):
            t_hit = time_at(data[label]["surface"], level)
            rate = None if t_hit is None else rate_at(data[label]["x"], t_hit)
            rates.append(rate)
            cells.append(fmt(rate, 6))
        ratio = "--" if rates[0] in (None, 0.0) or rates[1] is None else f"{rates[1] / rates[0]:.3f}"
        print(f"| {level:g} | {cells[0]} | {cells[1]} | {ratio} |")
    print()
    print("Read: if the two rate columns collapse at matched surface temperature, the")
    print("      Arrhenius law is shared and only the thermal profile differs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
