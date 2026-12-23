"""Compare two PLIC surface-area books (A/B arms of `park_open_3d`).

Role:
    Read the sampling CSVs of two runs that differ ONLY in the 3-D analytic-sphere
    area book and print/write a common-time table plus relative differences.
    Production of the numbers in `tests/docs/experiments/park6_3d_2026-11-01/README.md`
    §7.20 (old Monte-Carlo book vs exact per-cell patch book, defect ⑨).

Callers:
    Manual runs only (evidence regeneration); nothing in `src/` imports it.

Usage:
    python scripts/experiments/compare_plic_area_ab.py \
        --root runs/_plic_ab --arms new,old --times 2,5,9,10 \
        --csv tests/docs/experiments/park6_3d_2026-11-01/plic_area_ab_T879.csv

Each arm is expected at ``<root>/<arm>/sampling/*_point.csv``,
``*_global_integral.csv`` and ``*_outlet_flux.csv``.  Exit code 2 when either arm
contributes no series (NO TEETH: a typo'd root would otherwise print empty tables).
"""
from __future__ import annotations

import argparse
import csv
import pathlib
import sys

import numpy as np

PATTERNS = ("*_point.csv", "*_global_integral.csv", "*_outlet_flux.csv")
DEFAULT_ITEMS = (
    "TS_center_point,TF_center_point,char_S_global_integral,syngas_S_global_integral,"
    "tar_outlet_outlet_flux,syngas_outlet_outlet_flux"
)


def load(path: pathlib.Path) -> tuple[np.ndarray, np.ndarray] | None:
    """Read a two-column sampling CSV, tolerating a textual header row."""
    if not path.exists():
        return None
    rows = [ln.split(",") for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rows = [r for r in rows if len(r) >= 2 and not r[0].startswith("#")]
    if not rows:
        return None
    try:
        t = np.array([float(r[0]) for r in rows], dtype=float)
        v = np.array([float(r[1]) for r in rows], dtype=float)
    except ValueError:
        rows = rows[1:]
        try:
            t = np.array([float(r[0]) for r in rows], dtype=float)
            v = np.array([float(r[1]) for r in rows], dtype=float)
        except ValueError:
            return None
    return t, v


def series(arm_dir: pathlib.Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for pattern in PATTERNS:
        for path in sorted(arm_dir.glob(pattern)):
            data = load(path)
            if data is not None:
                out[path.name.replace(".csv", "")] = data
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/_plic_ab")
    ap.add_argument("--arms", default="new,old")
    ap.add_argument("--items", default=DEFAULT_ITEMS)
    ap.add_argument("--times", default="0.5,1.0,2.0,4.0,6.0,8.0,10.0")
    ap.add_argument("--csv", default=None, help="write the long-form table here")
    args = ap.parse_args()

    root = pathlib.Path(args.root)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    data = {arm: series(root / arm / "sampling") for arm in arms}
    for arm, table in data.items():
        print(f"[{arm}] {len(table)} series: {sorted(table)}")
    empty = [arm for arm, table in data.items() if not table]
    if len(arms) < 2 or empty:
        print(f"NO TEETH: missing series for arm(s) {empty or arms}", file=sys.stderr)
        return 2

    items = [i.strip() for i in args.items.split(",") if i.strip()]
    times = [float(x) for x in args.times.split(",") if x.strip()]
    rows: list[dict[str, object]] = []
    for item in items:
        axis = next((data[arm][item][0] for arm in arms if item in data[arm]), None)
        if axis is None:
            print(f"\n== {item}: MISSING in all arms ==")
            continue
        print(f"\n== {item} ==")
        print("t(s)   " + "".join(f"{arm:>14}" for arm in arms) + f"{'rel':>12}")
        for tq in times:
            if tq > axis[-1] + 1e-9:
                continue
            values = []
            for arm in arms:
                table = data[arm].get(item)
                values.append(None if table is None else float(np.interp(tq, table[0], table[1])))
            rel = "n/a"
            if values[0] is not None and values[1] is not None and values[1]:
                rel = f"{(values[0] - values[1]) / values[1]:12.4%}"
            printed = ["      -       " if v is None else f"{v:14.6g}" for v in values]
            print(f"{tq:6.2f} " + "".join(printed) + (f"{rel:>12}"))
            rows.append({"item": item, "t_s": tq, **{arm: v for arm, v in zip(arms, values)},
                         "rel": rel.strip()})

    if args.csv:
        out = pathlib.Path(args.csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["item", "t_s", *arms, "rel"])
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
