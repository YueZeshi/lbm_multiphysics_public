"""Side-by-side table of park6 comparison arms (3D twins vs ax enclosure variants).

Role:
    Reads any number of labelled sampling trees through the comparator's NUL-tolerant
    loader and prints one markdown table per temperature: conversion X and the two
    temperature probes at a few times.  Used to read the 150 s trend arm (both the
    constant-conductivity and the Eucken-polynomial 3D books) against the ax wide /
    area-matched / gap-matched enclosures.

Callers:
    manual evidence reading; the numbers are copied into
    tests/docs/experiments/park6_3d_2026-11-01/README.md §7.3.

Example:
    python scripts/experiments/compare_park6_arms.py \\
        --ax "ax_wide=…/raw_sampling/ax_matched_1e7" \\
        --d3 "3d_poly=…/raw_sampling/3d_w150poly"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import compare_3d_vs_ax_park6 as cmp  # noqa: E402

DEFAULT_TIMES = (10.0, 60.0, 100.0, 150.0)


def _arms(specs: list[str] | None) -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    for spec in specs or []:
        label, _, root = spec.partition("=")
        if not root:
            raise SystemExit(f"bad arm spec {spec!r}; expected LABEL=ROOT")
        out.append((label.strip(), Path(root.strip())))
    return out


def _leg(root: Path, temp: int, tag: str) -> Path | None:
    direct = cmp.find_dir(root, temp, tag)
    if direct.is_dir():
        return direct
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ax", action="append", metavar="LABEL=ROOT")
    ap.add_argument("--d3", action="append", metavar="LABEL=ROOT")
    ap.add_argument("--temps", type=int, nargs="+", default=[879])
    ap.add_argument("--times", type=float, nargs="+", default=list(DEFAULT_TIMES))
    args = ap.parse_args()

    ax_arms = _arms(args.ax)
    d3_arms = _arms(args.d3)
    if not ax_arms and not d3_arms:
        raise SystemExit("nothing to plot: pass --ax and/or --d3")

    for temp in args.temps:
        print(f"\n### T{temp} [K]\n")
        head = "| arm | t_end | " + " | ".join(
            f"X@{t:g}s | TS_s@{t:g}s | TS_c@{t:g}s" for t in args.times
        ) + " |"
        print(head)
        print("|" + "---|" * (head.count("|") - 1))
        rows: list[tuple[str, Path, str]] = []
        for label, root in ax_arms:
            d = _leg(root, temp, "park6")
            if d is not None:
                rows.append((label, d, "park6"))
        for label, root in d3_arms:
            d = _leg(root, temp, "3d")
            if d is not None:
                rows.append((label, d, "3d"))
        if not rows:
            print(f"| (no legs for T{temp}) |")
            continue
        for label, d, _tag in rows:
            try:
                leg = cmp.load_leg(d)
            except Exception as exc:  # noqa: BLE001 - report and continue
                print(f"| {label} | LOAD ERROR: {exc} |")
                continue
            t = np.asarray(leg["t"], dtype=float)
            x = cmp.conversion(leg) * 100.0
            cells = []
            for tt in args.times:
                if t.size == 0 or float(t[-1]) < tt - 1e-9:
                    cells.extend(["—", "—", "—"])
                    continue
                i = int(np.argmin(np.abs(t - tt)))
                cells.append(f"{x[i]:.4g}%")
                cells.append(f"{leg['TS_surface'][i]:.1f}")
                cells.append(f"{leg['TS_center'][i]:.1f}")
            print(f"| {label} | {float(t[-1]) if t.size else 0:.1f} | " + " | ".join(cells) + " |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
