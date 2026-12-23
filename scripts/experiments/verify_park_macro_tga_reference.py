"""Role:
    Independent re-derivation of a handful of readings that build_park_macro_tga_reference.py
    and compare_park_macro_tga_scan.py report — a cross-check with NO shared code paths.

Callers:
    Manual, after the reference table and comparison artefacts were regenerated; the printed
    numbers are what  quotes as
    "independent recomputation".

Method:
    np.genfromtxt / pandas with hard-coded column POSITIONS (not the helper module's name-based
    reader), straight-line interpolation written out by hand, and manual constant-tail detection.
    Each check names the artefact value it is supposed to reproduce and the tolerance.
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REF_ROOT = ROOT / "data" / "reference" / "park_macro_tga"
LONG_TABLE = ROOT / "tests" / "docs" / "experiments" / "data" / "park_macro_tga_reference.csv"
METRICS = ROOT / "tests" / "docs" / "experiments" / "figs" / "park_macro_tga_3way" / "metrics.csv"
LBM_736 = ROOT / "runs" / "benchmarks" / "park3_ax" / "ax_T736_park3_v1" / "sampling"


def numeric(path: Path, **kwargs) -> np.ndarray:
    """Read numeric rows, treating '#' lines as comments (positions are what matter here)."""
    table = np.genfromtxt(path, delimiter=",", comments="#", encoding="utf-8", **kwargs)
    # fig3 files carry a plain (non '#') header line; genfromtxt turns it into a NaN row.
    return table[np.isfinite(table).all(axis=1)]


def manual_crossing(t: np.ndarray, y: np.ndarray, level: float) -> float:
    """First upward crossing of `level`, written out longhand (no shared helper)."""
    for index in range(1, len(y)):
        if y[index - 1] < level <= y[index]:
            fraction = (level - y[index - 1]) / (y[index] - y[index - 1])
            return float(t[index - 1] + fraction * (t[index] - t[index - 1]))
    return math.nan


def artefact(path: Path, level: int, source: str, metric: str) -> float:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if path == LONG_TABLE:
        hits = [
            row
            for row in rows
            if row["T_furnace_K"] == str(level)
            and row["source"] == source
            and row["metric"] == metric
        ]
        return float(hits[0]["value"])
    hits = [row for row in rows if row["T_furnace_K"] == str(level) and row["quantity"] == metric]
    return float(hits[0][source])


def main() -> int:
    checks: list[tuple[str, float, float, float]] = []  # label, recomputed, artefact, tolerance

    # (1) fig3 digitised 736 K centre peak: np.argmax on the raw curve, column positions 0/1.
    table = numeric(REF_ROOT / "fig3" / "park_fig3_T736_center.csv")
    checks.append(
        (
            "fig3 736 K centre peak [K]",
            float(table[:, 1].max()),
            artefact(LONG_TABLE, 736, "fig3_center", "T_center_peak_K"),
            0.01,
        )
    )
    checks.append(
        (
            "fig3 736 K centre peak time [s]",
            float(table[int(np.argmax(table[:, 1])), 0]),
            artefact(LONG_TABLE, 736, "fig3_center", "T_center_peak_t_s"),
            0.05,
        )
    )

    # (2) experiment 633 K te_Ys_050: X = 1 - m/m0 (column 1) crossing 50 %.
    exp = numeric(REF_ROOT / "633K" / "experiment" / "massdrop_633K_column.csv")
    checks.append(
        (
            "exp 633 K te_Ys_050 [s]",
            manual_crossing(exp[:, 0], 100.0 * (1.0 - exp[:, 1]), 50.0),
            artefact(LONG_TABLE, 633, "exp_mass", "te_Ys_050"),
            0.05,
        )
    )

    # (3) OpenFOAM ax 736 K solid-centre temperature at 300 s (probe column index 4).
    of = numeric(REF_ROOT / "736K" / "ofax" / "temperature_probes_1s.csv")
    checks.append(
        (
            "ofax 736 K T_center at 300 s [K]",
            float(np.interp(300.0, of[:, 0], of[:, 4])),
            artefact(LONG_TABLE, 736, "ofax", "T_center_at_300s"),
            0.02,
        )
    )

    # (4) OpenFOAM ax 736 K final char fraction: char[-1] / m_total[0] (columns 4 and 1).
    yields = numeric(REF_ROOT / "736K" / "ofax" / "mass_yields.csv")
    checks.append(
        (
            "ofax 736 K char_frac_end",
            float(yields[-1, 4] / yields[0, 1]),
            artefact(LONG_TABLE, 736, "ofax", "char_frac_end"),
            1e-6,
        )
    )

    # (5) OpenFOAM 3D 879 K centre peak: the raw probe tail is a filled constant, so find the
    #     last index that differs from its successor and take the max strictly before it.
    of3d = numeric(REF_ROOT / "879K" / "of3d" / "temperature_probes_1s.csv")
    tail = len(of3d) - 1
    while tail > 0 and of3d[tail, 4] == of3d[tail - 1, 4]:
        tail -= 1
    checks.append(
        (
            "of3d 879 K T_center peak before frozen tail [K]",
            float(of3d[: tail + 1, 4].max()),
            artefact(LONG_TABLE, 879, "of3d", "T_center_peak_K"),
            0.01,
        )
    )

    # (6) LBM 736 v1 conversion end: pandas on the three global integrals, m0 from the first row.
    wood = pd.read_csv(LBM_736 / "wood_S_global_integral.csv", skiprows=2, header=None)
    inter = pd.read_csv(LBM_736 / "intermediate_S_global_integral.csv", skiprows=2, header=None)
    char = pd.read_csv(LBM_736 / "char_S_global_integral.csv", skiprows=2, header=None)
    m0 = float(wood.iloc[0, 1] + inter.iloc[0, 1] + char.iloc[0, 1])
    solid_end = float(wood.iloc[-1, 1] + inter.iloc[-1, 1] + char.iloc[-1, 1])
    checks.append(
        (
            "LBM 736 v1 conversion_end_pct [%]",
            100.0 * (1.0 - solid_end / m0),
            artefact(METRICS, 736, "lbm", "conversion_end_pct"),
            0.01,
        )
    )
    checks.append(
        (
            "LBM 736 v1 char_frac_end",
            float(char.iloc[-1, 1]) / m0,
            artefact(METRICS, 736, "lbm", "char_frac_end"),
            1e-6,
        )
    )

    failures = 0
    print(f"{'check':48s} {'recomputed':>16s} {'artefact':>16s} {'delta':>11s}")
    for label, recomputed, expected, tolerance in checks:
        delta = recomputed - expected
        passed = math.isfinite(delta) and abs(delta) <= tolerance
        failures += 0 if passed else 1
        print(
            f"{label:48s} {recomputed:16.9g} {expected:16.9g} {delta:+11.3g} "
            f"{'PASS' if passed else 'FAIL'} (tol {tolerance:g})"
        )
    print(f"independent checks: {len(checks) - failures}/{len(checks)} passed")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
