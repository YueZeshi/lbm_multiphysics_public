"""Enclosure-matched long-window comparison of the T879 surface probe (53 mm vs 106 mm box vs ax).

Role:
    Rebuilds README §7.13: reads the archived 1 mm arms (``raw_sampling/3d_w50poly``,
    ``raw_sampling/3d_box106``, ``raw_sampling/ax_depth_1e7_50s``; all darcy 1e7, same
    chemistry) and prints / writes ``TS_surface`` at common times with the two deltas.
Callers:
    manual during the park6 3-D parity campaign; the numbers land in
    ``tests/docs/experiments/park6_3d_2026-11-01/enclosure_timeseries_T879.csv`` and
    README §7.13 / §8.4.

Why it exists: §7.11 measured the enclosure term at 10 s only.  The archived box106 leg
runs to 32 s, and the residual re-opens afterwards (+2.4 K at 10 s -> +31.8 K at 32 s),
which is the finding this script documents.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "tests/docs/experiments/park6_3d_2026-11-01/raw_sampling"

ARMS = {
    "3d_box53_1mm": BASE / "3d_w50poly/park6_T879_3d/T879/TS_surface_point.csv",
    "3d_box106_1mm": BASE / "3d_box106/park6_T879_3d/T879/TS_surface_point.csv",
    "ax_narrow_1mm": BASE / "ax_depth_1e7_50s/park6_T879/T879/TS_surface_point.csv",
}
TIMES = (5.0, 10.0, 20.0, 30.0, 32.0)


def read_series(path: Path) -> list[tuple[float, float]]:
    points: list[tuple[float, float]] = []
    if not path.exists():
        raise SystemExit(f"missing archived arm: {path}")
    with path.open(encoding="utf-8", newline="") as fh:
        for row in csv.reader(fh):
            if not row or row[0].startswith("#"):
                continue
            try:
                points.append((float(row[0]), float(row[1])))
            except (ValueError, IndexError):
                continue
    if not points:
        raise SystemExit(f"no numeric rows in {path}")  # NO TEETH guard (R62)
    return points


def interp(points: list[tuple[float, float]], t: float) -> float | None:
    for (t0, v0), (t1, v1) in zip(points, points[1:]):
        if t0 <= t <= t1:
            return v0 if t1 == t0 else v0 + (t - t0) / (t1 - t0) * (v1 - v0)
    if abs(points[0][0] - t) < 1e-9:
        return points[0][1]
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", type=Path, default=None)
    args = ap.parse_args()
    data = {name: read_series(path) for name, path in ARMS.items()}
    rows = []
    for t in TIMES:
        vals = {name: interp(series, t) for name, series in data.items()}
        row = {"t_s": t, **{f"{k}_K": v for k, v in vals.items()}}
        if vals["3d_box53_1mm"] is not None and vals["ax_narrow_1mm"] is not None:
            row["d_box53_minus_ax_K"] = vals["3d_box53_1mm"] - vals["ax_narrow_1mm"]
        if vals["3d_box106_1mm"] is not None and vals["ax_narrow_1mm"] is not None:
            row["d_box106_minus_ax_K"] = vals["3d_box106_1mm"] - vals["ax_narrow_1mm"]
        rows.append(row)
    cols = list(rows[0])
    print("| t [s] | box53 | box106 | ax | Δ box53 | Δ box106 |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['t_s']:.0f} | {r.get('3d_box53_1mm_K', float('nan')):.2f} | "
              f"{r.get('3d_box106_1mm_K', float('nan')):.2f} | "
              f"{r.get('ax_narrow_1mm_K', float('nan')):.2f} | "
              f"{r.get('d_box53_minus_ax_K', float('nan')):+.2f} | "
              f"{r.get('d_box106_minus_ax_K', float('nan')):+.2f} |")
    if args.csv is not None:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=cols)
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
