"""Compare the old Monte-Carlo and the new exact 3-D analytic-sphere area books.

Role:
    Field-level (per-cell) A/B of the `analyticSphere` surface-area book on the
    production geometry of `configs/park_open_3d.yaml`: the retired
    Fibonacci-Monte-Carlo book (samples dropped whole into the nearest border-cell
    lower corner, `samples_per_cell` = 12) versus the exact per-cell sphere patch
    integral.  Produces the coverage/mis-allocation numbers in
    `tests/docs/experiments/park6_3d_2026-11-01/README.md` §7.20 (defect ⑨).

Callers:
    Manual runs only (evidence regeneration); nothing in `src/` imports it.

Usage:
    python scripts/experiments/check_plic_area_book_3d.py \
        [--csv tests/docs/experiments/park6_3d_2026-11-01/plic_area_book_3d.csv]

Exit code 2 (NO TEETH) when the exact book covers no cut cell — that would mean the
grid/centre arguments are wrong and every statistic below would be vacuous.
"""
from __future__ import annotations

import argparse
import csv
import sys

import numpy as np
from scipy.spatial import cKDTree

from LBM.GEO._volume_fraction import (
    cartesian_sphere_occupancy,
    cartesian_sphere_patch_areas,
)

# The production case: 16x16x300 mm, DX 0.5 mm, R=3 mm sphere on the axis.
SHAPE = (32, 32, 600)
DX = 5e-4
CENTER = np.array([0.008, 0.008, 0.150])
RADIUS = 0.003
SAMPLES_PER_CELL = 12.0


def old_book(border: np.ndarray) -> np.ndarray:
    """Verbatim pre-fix book: MC samples assigned to the nearest lower corner."""
    surface_indices = np.argwhere(border > 0.0)
    tree = cKDTree(surface_indices.astype(np.float64) * DX)
    areas = np.zeros(border.shape, dtype=np.float64)
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
    nominal_cells = 4.0 * np.pi * RADIUS**2 / DX**2
    count = max(4096, int(np.ceil(SAMPLES_PER_CELL * nominal_cells)))
    sample = np.arange(count, dtype=np.float64)
    cos_theta = 1.0 - 2.0 * (sample + 0.5) / count
    sin_theta = np.sqrt(np.maximum(1.0 - cos_theta**2, 0.0))
    phi = golden_angle * sample
    points = CENTER + RADIUS * np.column_stack(
        (sin_theta * np.cos(phi), sin_theta * np.sin(phi), cos_theta)
    )
    _, nearest = tree.query(points)
    sample_area = 4.0 * np.pi * RADIUS**2 / count
    np.add.at(areas, tuple(surface_indices[nearest].T), sample_area)
    return areas


def summarise(name: str, areas: np.ndarray, exact: np.ndarray) -> dict[str, object]:
    target = 4.0 * np.pi * RADIUS**2
    cut = exact > 1e-12
    covered = areas > 1e-15
    rel = areas[cut] / np.where(exact[cut] > 1e-15, exact[cut], np.inf) - 1.0
    mag = np.abs(rel)
    row = {
        "book": name,
        "sum_over_analytic": float(areas.sum() / target),
        "cells_with_area": int(covered.sum()),
        "cut_cells": int(cut.sum()),
        "cut_cells_without_area": int((cut & ~covered).sum()),
        "cut_cells_without_area_pct": 100.0 * float((cut & ~covered).sum()) / max(int(cut.sum()), 1),
        "cells_with_area_but_no_patch": int((covered & ~cut).sum()),
        "rel_err_median_pct": 100.0 * float(np.median(mag)),
        "rel_err_mean_pct": 100.0 * float(mag.mean()),
        "rel_err_p90_pct": 100.0 * float(np.percentile(mag, 90)),
        "rel_err_max_pct": 100.0 * float(mag.max()),
        "max_over_mean_area": float(areas.max() / max(areas[covered].mean(), 1e-30)),
    }
    print(f"\n[{name}]")
    for key in (
        "sum_over_analytic",
        "cells_with_area",
        "cut_cells",
        "cut_cells_without_area",
        "cut_cells_without_area_pct",
        "cells_with_area_but_no_patch",
        "rel_err_median_pct",
        "rel_err_mean_pct",
        "rel_err_p90_pct",
        "rel_err_max_pct",
        "max_over_mean_area",
    ):
        value = row[key]
        print(f"  {key:28s} = {value:.4f}" if isinstance(value, float) else f"  {key:28s} = {value}")
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()

    occupancy = cartesian_sphere_occupancy(SHAPE, DX, CENTER, RADIUS)
    cut = (occupancy > 1e-9) & (occupancy < 1.0 - 1e-9)
    exact = cartesian_sphere_patch_areas(SHAPE, DX, CENTER, RADIUS)
    print(f"grid {SHAPE} DX={DX} R={RADIUS}  cut cells = {int(cut.sum())}  "
          f"(4 pi R^2 / dx^2 = {4 * np.pi * RADIUS**2 / DX**2:.1f})")
    if int((exact > 1e-15).sum()) == 0:
        print("NO TEETH: exact book covered no cell", file=sys.stderr)
        return 2

    rows = [
        summarise("old (MC + nearest lower corner)", old_book(cut.astype(np.float64)), exact),
        summarise("new (exact patch integral)", exact, exact),
    ]
    if args.csv:
        with open(args.csv, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nwrote {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
