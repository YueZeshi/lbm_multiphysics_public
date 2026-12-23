"""Role: Quantify WHEN each side of a pyrolysis twin starts reacting (ignition timing).

Callers: `tests/docs/experiments/park6_3d_2026-11-01/README.md` §8.37; the audit doc
`docs/audit/lbm3d_vs_lbm_ax_parity_2026-11-16.md` §3.4.  Gate: `tests/misc/test_ignition_onset.py`.

Why this exists
---------------
The 150 s conversions differ by up to +12.9 pp, and every honest reading so far attributes
that to "the two sides ignite at different times" — but that was an assertion, not a
measurement.  The conversion is a history integral, so the number to compare is not `X`
itself but the *time axis* of the reaction: at 783/831/879 K the two runs leave the band
first on `X` and only later on `TS_surface`, which is the signature of a shifted reaction
clock rather than a wrong rate constant.

What it reads
-------------
`wood_S_global_integral.csv` (two columns: `t`, remaining wood mass in kg) from a sampling
tree, converts to `X(t) = 1 - m(t)/m(0)`, and reports, per side:

- `t@1%`, `t@5%`, `t@10%` — the first time `X` crosses each threshold (never, if the run
  stays below it);
- `t@max dX/dt` and the value of `max dX/dt` — where the reaction front is steepest;
- the lag `3D - ax` for each of those times (positive = 3D starts later).

It refuses to answer (exit 2) when a tree lacks the CSV, when a CSV has fewer than 3
samples or non-increasing time, or when `m(0)` is not positive — a silent zero-division or
a single-sample file would otherwise print a confident table.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

CROSSINGS = (0.01, 0.05, 0.10)


def read_curve(path: Path) -> list[tuple[float, float]]:
    """Return [(t, mass)] in file order. Raises ValueError when the file is unusable."""
    rows: list[tuple[float, float]] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.reader(fh):
            if len(row) < 2:
                continue
            try:
                t, m = float(row[0]), float(row[1])
            except ValueError:
                continue  # header or comment
            rows.append((t, m))
    if len(rows) < 3:
        raise ValueError(f"{path}: fewer than 3 samples")
    if any(rows[i + 1][0] <= rows[i][0] for i in range(len(rows) - 1)):
        raise ValueError(f"{path}: time is not strictly increasing")
    return rows


def conversion_curve(rows: list[tuple[float, float]]) -> list[tuple[float, float]]:
    m0 = rows[0][1]
    if not m0 > 0.0:
        raise ValueError("initial wood mass is not positive")
    return [(t, 1.0 - m / m0) for t, m in rows]


def crossing_time(curve: list[tuple[float, float]], level: float) -> float | None:
    """First t with X >= level, linearly interpolated between samples."""
    prev_t, prev_x = curve[0]
    if prev_x >= level:
        return prev_t
    for t, x in curve[1:]:
        if x >= level:
            if x == prev_x:
                return t
            frac = (level - prev_x) / (x - prev_x)
            return prev_t + frac * (t - prev_t)
        prev_t, prev_x = t, x
    return None


def steepest(curve: list[tuple[float, float]]) -> tuple[float, float]:
    """(t at max dX/dt, max dX/dt) using forward differences on the sample interval."""
    best_t, best_rate = curve[0][0], 0.0
    for (t0, x0), (t1, x1) in zip(curve, curve[1:], strict=False):
        dt = t1 - t0
        if dt <= 0.0:
            continue
        rate = (x1 - x0) / dt
        if rate > best_rate:
            best_t, best_rate = 0.5 * (t0 + t1), rate
    return best_t, best_rate


def describe(label: str, curve: list[tuple[float, float]]) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for level in CROSSINGS:
        out[f"t@{level:.0%}"] = crossing_time(curve, level)
    t_peak, rate = steepest(curve)
    out["t@max dX/dt"] = t_peak if rate > 0.0 else None
    out["max dX/dt [1/s]"] = rate
    out["X_end"] = curve[-1][1]
    return out


def _fmt(value: float | None, digits: int = 2) -> str:
    return "--" if value is None else f"{value:.{digits}f}"


def _interp_at(rows: list[tuple[float, float]], t: float) -> float | None:
    """Value of a monotone-in-time series at `t`, linearly interpolated; None outside."""
    if t < rows[0][0] or t > rows[-1][0]:
        return None
    for (t0, v0), (t1, v1) in zip(rows, rows[1:], strict=False):
        if t0 <= t <= t1:
            if t1 == t0:
                return v0
            return v0 + (v1 - v0) * (t - t0) / (t1 - t0)
    return rows[-1][1]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ax", required=True, type=Path, help="axisymmetric sampling tree (has the CSV)")
    ap.add_argument("--3d", dest="three_d", required=True, type=Path, help="3D sampling tree")
    ap.add_argument("--case", default="ignition onset")
    ap.add_argument(
        "--surface-csv",
        default="TS_surface_point.csv",
        help=(
            "optional surface-temperature series used to print T_surf at each crossing; "
            "pass an empty string to skip. Same kinetics => the two sides cross a threshold "
            "at a similar surface temperature; different kinetics => 3D crosses colder."
        ),
    )
    args = ap.parse_args(argv)

    csv_name = "wood_S_global_integral.csv"
    curves: dict[str, list[tuple[float, float]]] = {}
    for label, tree in (("ax", args.ax), ("3d", args.three_d)):
        path = tree / csv_name
        if not path.is_file():
            print(f"NO TEETH: {path} not found", file=sys.stderr)
            return 2
        try:
            curves[label] = conversion_curve(read_curve(path))
        except ValueError as exc:
            print(f"NO TEETH: {exc}", file=sys.stderr)
            return 2

    stats = {label: describe(label, curve) for label, curve in curves.items()}
    surfaces: dict[str, list[tuple[float, float]]] = {}
    if args.surface_csv:
        for label, tree in (("ax", args.ax), ("3d", args.three_d)):
            path = tree / args.surface_csv
            if not path.is_file():
                # The timing table is the primary product; a missing surface probe only
                # costs the enrichment column.  Say so instead of failing silently.
                print(f"NOTE: {path} not found — T_surf column unavailable for '{label}'")
                continue
            try:
                surfaces[label] = read_curve(path)
            except ValueError as exc:
                print(f"NOTE: {path}: {exc} — T_surf column unavailable for '{label}'")
        if len(surfaces) != 2:
            surfaces = {}

    print(f"## ignition onset — {args.case}")
    print(f"legs: ax={args.ax}  3d={args.three_d}")
    print()
    print("| quantity | ax | 3d | 3D - ax |")
    print("|---|---|---|---|")
    for key in ("t@1%", "t@5%", "t@10%", "t@max dX/dt", "max dX/dt [1/s]", "X_end"):
        left, right = stats["ax"][key], stats["3d"][key]
        if left is None or right is None:
            lag = "--"
        else:
            lag = f"{right - left:+.3f}" if "t@" in key else "--"
        digits = 3 if "1/s" in key or key == "X_end" else 2
        print(f"| {key} | {_fmt(left, digits)} | {_fmt(right, digits)} | {lag} |")
    if surfaces:
        # The discriminator: SAME kinetics => both sides cross a threshold at a similar
        # surface temperature (the clock is merely shifted); DIFFERENT kinetics => 3D
        # crosses at a visibly lower temperature.
        for level in CROSSINGS:
            key = f"t@{level:.0%}"
            row = []
            for label in ("ax", "3d"):
                t_cross = stats[label][key]
                row.append(None if t_cross is None else _interp_at(surfaces[label], t_cross))
            left, right = row
            delta = "--" if left is None or right is None else f"{right - left:+.2f}"
            print(f"| T_surf @ {level:.0%} | {_fmt(left)} | {_fmt(right)} | {delta} |")
    print()
    if all(stats["ax"][f"t@{lvl:.0%}"] is None or stats["3d"][f"t@{lvl:.0%}"] is None for lvl in CROSSINGS):
        print("NOTE: neither side reached 1 % conversion — this pair never ignites in the window;")
        print("      the lag column is meaningless here (pre-ignition temperatures).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
