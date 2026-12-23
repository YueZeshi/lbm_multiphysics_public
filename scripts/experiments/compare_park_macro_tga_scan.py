"""Role:
    Three-way comparison harness for the Park macro-TGA 6-temperature scan: LBM legs vs the
    OpenFOAM ax/3D reference legs vs the Park 2010 experiment (mass loss + digitised Fig. 3).

Callers:
    Manual CLI run by the reference/compare owner (task-2); the readings it prints are the
    numbers quoted in .

Inputs:
    --reference   tidy long table written by scripts/experiments/build_park_macro_tga_reference.py
    --lbm-root    parent of the LBM runs (default runs/benchmarks/park3_ax). A leg is matched by
                  priority: explicit --lbm-dir T=PATH > tscan_ofprops_/T{T}_park3_ofprops
                  > any `<...>_T{T}_park3[...]/sampling`; among the last group the leg that ran
                  longest wins. Missing legs are reported as "missing: T{level}".

Outputs (to --out-dir, default tests/docs/experiments/figs/park_macro_tga_3way):
    park_macro_tga_3way_T{level}K.png / .pdf   three stacked panels (centre T, surface T, X)
    metrics.csv                                per-temperature quantity table with LBM deltas
    summary.json                               machine-readable run summary
    stdout                                     a human table, then ONE parseable JSON line
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REF_ROOT = ROOT / "data" / "reference" / "park_macro_tga"
FIG3_ROOT = REF_ROOT / "fig3"
DEFAULT_REFERENCE = ROOT / "tests" / "docs" / "experiments" / "data" / "park_macro_tga_reference.csv"
DEFAULT_LBM_ROOT = ROOT / "runs" / "benchmarks" / "park3_ax"
DEFAULT_OUT_DIR = ROOT / "tests" / "docs" / "experiments" / "figs" / "park_macro_tga_3way"
SCAN_SUBDIR = "tscan_ofprops_2026-10-20"
TEMPERATURES = (633, 688, 736, 783, 831, 879)
EXPECTED_END_S = {633: 1500.0, 688: 1200.0, 736: 800.0, 783: 600.0, 831: 600.0, 879: 600.0}
SAMPLE_TIMES_S = (250.0, 300.0, 400.0, 600.0)
# Early-conversion probes used by the three-arm scan report (section on the 2.5x early mismatch).
EARLY_SAMPLE_TIMES_S = (200.0, 300.0)
TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

# (quantity, unit, reference sources that own this quantity)
QUANTITIES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("conversion_end_pct", "pct", ("exp_mass", "ofax", "of3d")),
    ("conversion_at_200s", "pct", ("exp_mass", "ofax", "of3d")),
    ("conversion_at_300s", "pct", ("exp_mass", "ofax", "of3d")),
    ("char_frac_end", "1", ("ofax", "of3d")),
    ("m0_kg", "kg", ("ofax", "of3d")),
    ("te_Ys_090", "s", ("exp_mass", "ofax", "of3d")),
    ("te_Ys_075", "s", ("exp_mass", "ofax", "of3d")),
    ("te_Ys_050", "s", ("exp_mass", "ofax", "of3d")),
    ("T_center_peak_K", "K", ("fig3_center", "ofax", "of3d")),
    ("T_center_peak_t_s", "s", ("fig3_center", "ofax", "of3d")),
    ("T_center_at_250s", "K", ("fig3_center", "ofax", "of3d")),
    ("T_center_at_300s", "K", ("fig3_center", "ofax", "of3d")),
    ("T_center_at_400s", "K", ("fig3_center", "ofax", "of3d")),
    ("T_center_at_600s", "K", ("fig3_center", "ofax", "of3d")),
    ("T_surface_peak_K", "K", ("fig3_surface", "ofax", "of3d")),
    ("T_surface_peak_t_s", "s", ("fig3_surface", "ofax", "of3d")),
    ("T_surface_at_300s", "K", ("fig3_surface", "ofax", "of3d")),
    ("Tgas_center_peak_K", "K", ("ofax", "of3d")),
)
SOURCE_COLUMNS = ("fig3_center", "fig3_surface", "ofax", "of3d", "exp_mass")
DELTA_OF = (("ofax", "delta_lbm_minus_ofax"), ("of3d", "delta_lbm_minus_of3d"))


class CompareError(RuntimeError):
    """Raised when an input is missing or self-inconsistent (R16: fail loudly, never guess)."""


# --------------------------------------------------------------------------------------------
# reading
# --------------------------------------------------------------------------------------------


def _is_float(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def _token(cell: str) -> str:
    match = TOKEN.search(cell)
    return match.group(0) if match else ""


def read_table(path: Path) -> tuple[list[str], np.ndarray]:
    """Read a CSV whose header may sit in a '#' comment line; cells keep only identifier tokens."""
    if not path.is_file():
        raise CompareError(f"missing input file: {path}")
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    data_start = None
    for index, line in enumerate(lines):
        if line and _is_float(line.split(",")[0].strip()):
            data_start = index
            break
    if data_start is None:
        raise CompareError(f"{path}: no numeric data rows")
    header: list[str] | None = None
    width = len(lines[data_start].split(","))
    fallback: list[str] | None = None
    for index in range(0, data_start):
        line = lines[index]
        if not line:
            continue
        tokens = [token for token in (_token(cell) for cell in line.split(",")) if token]
        if len(tokens) < width:
            continue
        candidate = tokens[:width]
        if candidate[0].lower().startswith("time") or candidate[0].lower() == "t":
            header = candidate
        else:
            fallback = candidate
    header = header or fallback
    if not header:
        raise CompareError(f"{path}: cannot locate a header with {width} columns")
    rows: list[list[float]] = []
    for line in lines[data_start:]:
        if not line or line.startswith("#"):
            continue
        cells = line.split(",")
        try:
            values = [float(cell) for cell in cells]
        except ValueError:
            continue
        rows.append(values)
    table = np.asarray(rows, dtype=float)
    if table.size == 0:
        raise CompareError(f"{path}: header found but no parseable rows")
    if table.shape[1] != len(header):
        raise CompareError(f"{path}: {table.shape[1]} columns vs header {len(header)}")
    return header, table


def _column(header: list[str], table: np.ndarray, name: str) -> np.ndarray:
    if name not in header:
        raise CompareError(f"column {name!r} missing; columns are {header}")
    return table[:, header.index(name)]


def _drop_duplicate_times(t: np.ndarray, *series: np.ndarray) -> tuple[np.ndarray, ...]:
    keep = np.concatenate(([True], np.diff(t) > 0))
    return (t[keep], *(values[keep] for values in series))


class Curve:
    """A time series plus the optional start of a frozen (filled) tail."""

    def __init__(
        self,
        t: np.ndarray,
        y: np.ndarray,
        label: str,
        plateau_start: float | None = None,
    ) -> None:
        self.t = t
        self.y = y
        self.label = label
        self.plateau_start = plateau_start

    @property
    def t_end(self) -> float:
        return float(self.t[-1])


def plateau_start(t: np.ndarray, y: np.ndarray) -> float | None:
    """First time of the constant tail whose samples are exactly equal through the last row."""
    index = len(y) - 1
    while index > 0 and y[index] == y[index - 1]:
        index -= 1
    return None if index == len(y) - 1 else float(t[index])


def crossing(t: np.ndarray, y: np.ndarray, threshold: float) -> float:
    """First threshold crossing (either direction), linearly interpolated; NaN if never."""
    for index in range(1, len(y)):
        before, after = y[index - 1], y[index]
        if (before >= threshold > after) or (before < threshold <= after):
            return float(t[index - 1] + (threshold - before) / (after - before) * (t[index] - t[index - 1]))
    return math.nan


def fig3_curve(level: int, probe: str) -> Curve:
    header, table = read_table(FIG3_ROOT / f"park_fig3_T{level}_{probe}.csv")
    t, t_kelvin = _column(header, table, "time_s"), _column(header, table, "T_K")
    t, t_kelvin = _drop_duplicate_times(t, t_kelvin)
    return Curve(t, t_kelvin, f"Fig.3 {probe} (digitised Park 2010)")


def of_probe_curve(level: int, source: str, which: str) -> Curve:
    column = {
        "center": "Ts_solid_center_K",
        "surface": "Ts_solid_surface_K",
        "gas_center": "T_gas_center_K",
    }[which]
    header, table = read_table(REF_ROOT / f"{level}K" / source / "temperature_probes_1s.csv")
    t, values = _column(header, table, "time_s"), _column(header, table, column)
    return Curve(t, values, f"OpenFOAM {source} {which}", plateau_start(t, values))


def of_conversion_curve(level: int, source: str) -> Curve:
    header, table = read_table(REF_ROOT / f"{level}K" / source / "mass_yields.csv")
    t = _column(header, table, "time_s")
    wood = _column(header, table, "m_wood_kg")
    char1 = _column(header, table, "m_char1_kg")
    char = _column(header, table, "m_char_kg")
    m0 = float(_column(header, table, "m_total_kg")[0])
    conversion = 100.0 * (1.0 - (wood + char1 + char) / m0)
    return Curve(t, conversion, f"OpenFOAM {source}")


def experiment_conversion_curve(level: int) -> Curve:
    header, table = read_table(REF_ROOT / f"{level}K" / "experiment" / f"massdrop_{level}K_column.csv")
    t = _column(header, table, "time_s")
    mass = _column(header, table, "m_over_m0")
    return Curve(t, 100.0 * (1.0 - mass), "Park macro-TGA experiment (mass loss)")


# --------------------------------------------------------------------------------------------
# LBM legs
# --------------------------------------------------------------------------------------------


def _lbm_curve(sampling: Path, filename: str, column: str) -> Curve:
    header, table = read_table(sampling / filename)
    return Curve(_column(header, table, "t"), _column(header, table, column), filename)


class LbmLeg:
    """Everything the comparison needs from one LBM sampling directory."""

    def __init__(self, sampling: Path, origin: str) -> None:
        self.sampling = sampling
        self.origin = origin
        self.center = _lbm_curve(sampling, "TS_center_point.csv", "TS_center")
        self.surface = _lbm_curve(sampling, "TS_surface_point.csv", "TS_surface")
        self.gas_center = _lbm_curve(sampling, "TF_center_point.csv", "TF_center")
        wood = _lbm_curve(sampling, "wood_S_global_integral.csv", "wood_S")
        char1 = _lbm_curve(sampling, "intermediate_S_global_integral.csv", "intermediate_S")
        char = _lbm_curve(sampling, "char_S_global_integral.csv", "char_S")
        length = min(len(wood.t), len(char1.t), len(char.t))
        self.m0 = float(wood.y[0] + char1.y[0] + char.y[0])
        if not self.m0 > 0:
            raise CompareError(f"{sampling}: non-positive LBM initial mass")
        self.conversion = Curve(
            wood.t[:length],
            100.0 * (1.0 - (wood.y[:length] + char1.y[:length] + char.y[:length]) / self.m0),
            "LBM",
        )
        self.char_frac = float(char.y[length - 1] / self.m0)
        self.rows = int(len(wood.t))
        self._require_finite()

    def _require_finite(self) -> None:
        """Reject diverged legs (NaN/Inf) instead of feeding NaN into peaks and crossings."""
        for name, curve in (
            ("TS_center", self.center),
            ("TS_surface", self.surface),
            ("conversion", self.conversion),
        ):
            bad = np.flatnonzero(~np.isfinite(curve.y))
            if bad.size:
                index = int(bad[0])
                raise CompareError(
                    f"{self.sampling}: non-finite {name} at t={curve.t[index]:.1f} s "
                    f"({bad.size} of {len(curve.y)} samples); leg treated as invalid"
                )

    @property
    def t_end(self) -> float:
        return float(self.conversion.t[-1])

    def metrics(self) -> dict[str, float]:
        out: dict[str, float] = {
            "conversion_end_pct": float(self.conversion.y[-1]),
            "char_frac_end": self.char_frac,
            "m0_kg": self.m0,
        }
        for label, threshold in (("te_Ys_090", 10.0), ("te_Ys_075", 25.0), ("te_Ys_050", 50.0)):
            out[label] = crossing(self.conversion.t, self.conversion.y, threshold)
        for query in EARLY_SAMPLE_TIMES_S:
            out[f"conversion_at_{int(query)}s"] = (
                float(np.interp(query, self.conversion.t, self.conversion.y))
                if query <= self.t_end
                else math.nan
            )
        for prefix, curve in (("T_center", self.center), ("T_surface", self.surface)):
            peak_index = int(np.argmax(curve.y))
            out[f"{prefix}_peak_K"] = float(curve.y[peak_index])
            out[f"{prefix}_peak_t_s"] = float(curve.t[peak_index])
            for query in SAMPLE_TIMES_S:
                out[f"{prefix}_at_{int(query)}s"] = (
                    float(np.interp(query, curve.t, curve.y)) if query <= curve.t_end else math.nan
                )
        peak_index = int(np.argmax(self.gas_center.y))
        out["Tgas_center_peak_K"] = float(self.gas_center.y[peak_index])
        return out


def resolve_lbm_dirs(
    levels: tuple[int, ...], lbm_root: Path, explicit: dict[int, Path]
) -> dict[int, tuple[Path, str]]:
    """Match one sampling directory per level using the documented priority order."""
    found: dict[int, tuple[Path, str]] = {}
    for level in levels:
        if level in explicit:
            directory = explicit[level]
            if not (directory / "TS_center_point.csv").is_file():
                raise CompareError(f"--lbm-dir {level}={directory}: lacks TS_center_point.csv")
            found[level] = (directory, "explicit")
            continue
        scan = lbm_root / SCAN_SUBDIR / f"T{level}_park3_ofprops" / "sampling"
        if (scan / "TS_center_point.csv").is_file():
            found[level] = (scan, "tscan_ofprops")
            continue
        candidates = []
        for directory in sorted(lbm_root.rglob("sampling")):
            parent = directory.parent.name
            if not (directory / "TS_center_point.csv").is_file():
                continue
            # Accept the legacy `ax_T{level}_park3[_suffix]` naming and the scan-tree
            # `T{level}_park3_{arm}` naming (the latter carries no leading underscore).
            matches = (
                parent == f"T{level}_park3"
                or parent.startswith(f"T{level}_park3_")
                or parent.endswith(f"_T{level}_park3")
                or f"_T{level}_park3_" in parent
            )
            if matches:
                header, table = read_table(directory / "TS_center_point.csv")
                candidates.append((float(_column(header, table, "t")[-1]), str(directory), directory))
        if candidates:
            _, _, directory = max(candidates)
            found[level] = (directory, "glob")
    return found


# --------------------------------------------------------------------------------------------
# reference table
# --------------------------------------------------------------------------------------------


def _path_text(path: Path) -> str:
    """Repo-relative path when possible, so committed summaries carry no machine prefix."""
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def load_reference(path: Path) -> dict[tuple[int, str], dict[str, float]]:
    if not path.is_file():
        raise CompareError(
            f"missing reference table {path}; run scripts/experiments/"
            "build_park_macro_tga_reference.py first"
        )
    reference: dict[tuple[int, str], dict[str, float]] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = (int(row["T_furnace_K"]), row["source"])
            value = float(row["value"]) if row["value"] else math.nan
            reference.setdefault(key, {})[row["metric"]] = value
    if not reference:
        raise CompareError(f"{path}: reference table is empty")
    return reference


def fig3_source_for(quantity: str) -> str:
    return "fig3_surface" if quantity.startswith("T_surface") else "fig3_center"


def metrics_rows(
    level: int,
    reference: dict[tuple[int, str], dict[str, float]],
    lbm: LbmLeg | None,
) -> list[dict[str, str]]:
    lbm_values = lbm.metrics() if lbm is not None else {}
    rows: list[dict[str, str]] = []
    for quantity, unit, sources in QUANTITIES:
        row = {
            "T_furnace_K": str(level),
            "quantity": quantity,
            "unit": unit,
            **(dict.fromkeys(SOURCE_COLUMNS, "")),
            "lbm": "",
            **(dict.fromkeys((name for _, name in DELTA_OF), "")),
            "delta_lbm_minus_fig3": "",
            "delta_lbm_minus_exp": "",
        }
        for source in sources:
            value = reference.get((level, source), {}).get(quantity, math.nan)
            row[source] = "" if not math.isfinite(value) else f"{value:.6g}"
        lbm_value = lbm_values.get(quantity, math.nan)
        if math.isfinite(lbm_value):
            row["lbm"] = f"{lbm_value:.6g}"
            for source, column in DELTA_OF:
                ref_value = reference.get((level, source), {}).get(quantity, math.nan)
                if math.isfinite(ref_value):
                    row[column] = f"{lbm_value - ref_value:+.6g}"
            fig3_value = reference.get((level, fig3_source_for(quantity)), {}).get(quantity, math.nan)
            if math.isfinite(fig3_value):
                row["delta_lbm_minus_fig3"] = f"{lbm_value - fig3_value:+.6g}"
            exp_value = reference.get((level, "exp_mass"), {}).get(quantity, math.nan)
            if math.isfinite(exp_value):
                row["delta_lbm_minus_exp"] = f"{lbm_value - exp_value:+.6g}"
        if lbm is not None:
            row["lbm_leg_dir"] = _path_text(lbm.sampling)
            row["lbm_leg_t_end_s"] = f"{lbm.t_end:.6g}"
            row["lbm_leg_origin"] = lbm.origin
        else:
            row["lbm_leg_dir"] = "missing: T{}".format(level)
            row["lbm_leg_t_end_s"] = ""
            row["lbm_leg_origin"] = "missing"
        rows.append(row)
    return rows


# --------------------------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------------------------

PANEL_STYLE = {
    "fig3": {"color": "black", "linestyle": "-", "linewidth": 1.8},
    "ofax": {"color": "tab:orange", "linestyle": "--", "linewidth": 1.3},
    "of3d": {"color": "tab:green", "linestyle": "-.", "linewidth": 1.3},
    "lbm": {"color": "tab:blue", "linestyle": "-", "linewidth": 2.2},
    "exp": {"color": "black", "linestyle": "-", "linewidth": 1.6},
}


def _curve(axis: plt.Axes, curve: Curve, style: dict, label: str) -> None:
    axis.plot(curve.t, curve.y, label=label, **style)


def _shade_plateau(axis: plt.Axes, curves: list[Curve], already: bool) -> bool:
    shaded = already
    for curve in curves:
        if curve.plateau_start is None or curve.plateau_start >= curve.t_end - 1e-9:
            continue
        axis.axvspan(
            curve.plateau_start,
            curve.t_end,
            color="gold",
            alpha=0.12,
            linewidth=0,
            label=None if shaded else "OF probe tail filled (frozen)",
        )
        axis.annotate(
            "",
            xy=(curve.plateau_start + 0.02 * curve.t_end, 0.02),
            xytext=(curve.plateau_start, 0.02),
            textcoords=("data", "axes fraction"),
        )
        shaded = True
    return shaded


def _invalid_banner(note: str) -> str:
    """One-line digest of a CompareError raised for a diverged leg."""
    tail = note.split(": ", 1)[-1]
    return tail.replace("; leg treated as invalid", "")


def make_figure(
    level: int,
    lbm: LbmLeg | None,
    fig3_center: Curve,
    fig3_surface: Curve,
    ofax_center: Curve,
    of3d_center: Curve,
    ofax_surface: Curve,
    of3d_surface: Curve,
    ofax_conversion: Curve,
    of3d_conversion: Curve,
    exp_conversion: Curve,
    out_dir: Path,
    invalid_note: str | None = None,
) -> dict[str, object]:
    figure, axes = plt.subplots(3, 1, figsize=(10.0, 12.0), constrained_layout=True)
    axes[0].set_title(f"Centre temperature — {level} K furnace")
    _curve(axes[0], fig3_center, PANEL_STYLE["fig3"], fig3_center.label)
    _curve(axes[0], ofax_center, PANEL_STYLE["ofax"], ofax_center.label)
    _curve(axes[0], of3d_center, PANEL_STYLE["of3d"], of3d_center.label)
    shaded = _shade_plateau(axes[0], [ofax_center, of3d_center], False)
    if lbm is not None:
        _curve(axes[0], lbm.center, PANEL_STYLE["lbm"], "LBM TS centre")

    axes[1].set_title(f"Surface temperature — {level} K furnace")
    _curve(axes[1], fig3_surface, PANEL_STYLE["fig3"], fig3_surface.label)
    _curve(axes[1], ofax_surface, PANEL_STYLE["ofax"], ofax_surface.label)
    _curve(axes[1], of3d_surface, PANEL_STYLE["of3d"], of3d_surface.label)
    shaded = _shade_plateau(axes[1], [ofax_surface, of3d_surface], shaded)
    if lbm is not None:
        _curve(axes[1], lbm.surface, PANEL_STYLE["lbm"], "LBM TS surface")

    axes[2].set_title(f"Conversion X = 1 - m/m0 — {level} K furnace")
    _curve(axes[2], exp_conversion, PANEL_STYLE["exp"], exp_conversion.label)
    _curve(axes[2], ofax_conversion, PANEL_STYLE["ofax"], ofax_conversion.label)
    _curve(axes[2], of3d_conversion, PANEL_STYLE["of3d"], of3d_conversion.label)
    if lbm is not None:
        _curve(axes[2], lbm.conversion, PANEL_STYLE["lbm"], "LBM conversion")
        axes[2].axvline(lbm.t_end, color="tab:blue", linestyle=":", linewidth=1.0)
    else:
        axes[2].axvline(EXPECTED_END_S[level], color="0.5", linestyle=":", linewidth=1.0)

    x_max = max(
        fig3_center.t_end,
        fig3_surface.t_end,
        ofax_center.t_end,
        of3d_center.t_end,
        exp_conversion.t_end,
        lbm.t_end if lbm is not None else 0.0,
    )
    for axis in axes:
        axis.set_xlim(0.0, x_max)
        axis.grid(alpha=0.25)
        axis.set_ylabel({"0": "T [K]", "1": "T [K]", "2": "X [%]"}[str(list(axes).index(axis))])
    axes[0].set_ylabel("T [K]")
    axes[1].set_ylabel("T [K]")
    axes[2].set_ylabel("X [%]")
    axes[2].set_xlabel("time [s]")
    axes[2].set_ylim(-2.0, 105.0)
    for axis in axes[:2]:
        lower, upper = axis.get_ylim()
        axis.set_ylim(lower - 5.0, upper + 15.0)

    if lbm is not None:
        leg_note = (
            f"LBM leg: {lbm.sampling.relative_to(ROOT)} | {lbm.t_end:.0f} s of "
            f"{EXPECTED_END_S[level]:.0f} s planned | {lbm.rows} samples"
        )
        axes[2].text(
            0.01,
            0.04,
            leg_note,
            transform=axes[2].transAxes,
            fontsize=8.0,
            color="tab:blue",
            va="bottom",
        )
    else:
        if invalid_note:
            banner = f"LBM leg invalid (diverged): T{level}\n{_invalid_banner(invalid_note)}"
        else:
            banner = f"LBM leg missing: T{level}"
        for axis in axes:
            axis.text(
                0.5,
                0.92,
                banner,
                transform=axis.transAxes,
                ha="center",
                va="top",
                fontsize=10.0 if invalid_note else 12.0,
                color="tab:red",
                fontweight="bold",
            )
    notes = []
    if shaded:
        notes.append("gold band = OpenFOAM probe tail is a filled constant (frozen), not new data")
    if level == 633:
        notes.append(
            "Fig.3 curves are digitised from the paper's 638 K furnace run (README); "
            "this level is labelled 633 K in the dataset"
        )
    if level == 879:
        notes.append("OpenFOAM 879 K leg runs to t=500 s only; 600 s rows are the frozen tail value")
    if notes:
        axes[2].text(
            0.01,
            0.99,
            "\n".join(notes),
            transform=axes[2].transAxes,
            ha="left",
            va="top",
            fontsize=7.5,
            color="0.35",
        )
    axes[0].legend(loc="upper left", fontsize=8.0, framealpha=0.85)
    axes[1].legend(loc="upper left", fontsize=8.0, framealpha=0.85)
    axes[2].legend(loc="lower right", fontsize=8.0, framealpha=0.85)

    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f"park_macro_tga_3way_T{level}K.png"
    pdf = out_dir / f"park_macro_tga_3way_T{level}K.pdf"
    figure.savefig(png, dpi=160)
    figure.savefig(pdf)
    plt.close(figure)
    return validate_figure(level, png, pdf)


def validate_figure(level: int, png: Path, pdf: Path) -> dict[str, object]:
    """Fail loudly if a plot came out blank (a blank PNG has a near-zero grey-level spread)."""
    from PIL import Image

    if not png.is_file() or not pdf.is_file():
        raise CompareError(f"figure files not written for T{level}")
    image = np.asarray(Image.open(png).convert("L"), dtype=float)
    spread = float(image.std())
    if spread < 5.0:
        raise CompareError(f"{png}: looks blank (grey-level std {spread:.2f})")
    if png.stat().st_size < 5000 or pdf.stat().st_size < 5000:
        raise CompareError(f"T{level}: figure file suspiciously small ({png.stat().st_size} B)")
    return {
        "png": _path_text(png),
        "pdf": _path_text(pdf),
        "pixels": [int(image.shape[1]), int(image.shape[0])],
        "png_bytes": int(png.stat().st_size),
        "pdf_bytes": int(pdf.stat().st_size),
        "png_grey_std": round(spread, 2),
    }


# --------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--temperatures",
        default=",".join(str(level) for level in TEMPERATURES),
        help="comma-separated furnace temperatures (default: all six)",
    )
    parser.add_argument("--lbm-root", type=Path, default=DEFAULT_LBM_ROOT)
    parser.add_argument(
        "--lbm-dir",
        action="append",
        default=[],
        metavar="T=PATH",
        help="explicit LBM sampling directory for one temperature; repeatable, wins over matching",
    )
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--require-all",
        action="store_true",
        help="exit 2 when any requested temperature has no LBM leg or a truncated (unfinished) leg",
    )
    return parser.parse_args(argv)


def _parse_temperatures(text: str) -> tuple[int, ...]:
    levels = tuple(int(part) for part in text.replace(" ", "").split(",") if part)
    unknown = [level for level in levels if level not in TEMPERATURES]
    if unknown:
        raise CompareError(f"unknown temperatures {unknown}; choose from {TEMPERATURES}")
    return levels


def _parse_lbm_dirs(items: list[str]) -> dict[int, Path]:
    explicit: dict[int, Path] = {}
    for item in items:
        level_text, _, path_text = item.partition("=")
        if not path_text:
            raise CompareError(f"--lbm-dir wants T=PATH, got {item!r}")
        level = int(level_text)
        if level not in TEMPERATURES:
            raise CompareError(f"--lbm-dir {level}: unknown temperature; choose from {TEMPERATURES}")
        path = Path(path_text)
        explicit[level] = path if path.is_absolute() else (ROOT / path)
    return explicit


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    levels = _parse_temperatures(args.temperatures)
    explicit = _parse_lbm_dirs(args.lbm_dir)
    reference = load_reference(args.reference)
    lbm_root = args.lbm_root if args.lbm_root.is_absolute() else (ROOT / args.lbm_root)
    legs = resolve_lbm_dirs(levels, lbm_root, explicit)

    rows: list[dict[str, str]] = []
    figures: dict[str, dict[str, object]] = {}
    summary_legs: dict[str, dict[str, object]] = {}
    missing: list[str] = []
    invalid: list[str] = []
    for level in levels:
        ofax_center = of_probe_curve(level, "ofax", "center")
        of3d_center = of_probe_curve(level, "of3d", "center")
        lbm = None
        leg_error: str | None = None
        if level in legs:
            sampling, origin = legs[level]
            try:
                lbm = LbmLeg(sampling, origin)
            except CompareError as exc:
                leg_error = str(exc)
                invalid.append(f"T{level}")
                print(f"INVALID LBM LEG: {leg_error}", file=sys.stderr)
            if lbm is not None:
                summary_legs[str(level)] = {
                    "sampling_dir": _path_text(sampling),
                    "origin": origin,
                    "samples": lbm.rows,
                    "t_end_s": round(lbm.t_end, 3),
                    "expected_end_s": EXPECTED_END_S[level],
                    "truncated": bool(lbm.t_end < EXPECTED_END_S[level] - 1e-6),
                }
        if lbm is None:
            missing.append(f"T{level}")
            summary_legs[str(level)] = {
                "sampling_dir": None,
                "origin": "invalid" if leg_error else "missing",
                "samples": 0,
                "t_end_s": None,
                "expected_end_s": EXPECTED_END_S[level],
                "truncated": True,
                "error": leg_error,
            }
        rows.extend(metrics_rows(level, reference, lbm))
        figures[str(level)] = make_figure(
            level,
            lbm,
            fig3_curve(level, "center"),
            fig3_curve(level, "surface"),
            ofax_center,
            of3d_center,
            of_probe_curve(level, "ofax", "surface"),
            of_probe_curve(level, "of3d", "surface"),
            of_conversion_curve(level, "ofax"),
            of_conversion_curve(level, "of3d"),
            experiment_conversion_curve(level),
            args.out_dir,
            invalid_note=leg_error,
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.out_dir / "metrics.csv"
    fieldnames = [
        "T_furnace_K",
        "quantity",
        "unit",
        *SOURCE_COLUMNS,
        "lbm",
        "delta_lbm_minus_fig3",
        "delta_lbm_minus_exp",
        *(name for _, name in DELTA_OF),
        "lbm_leg_dir",
        "lbm_leg_origin",
        "lbm_leg_t_end_s",
    ]
    with metrics_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    print(f"{'T':>5} {'X_exp':>7} {'X_ofax':>7} {'X_of3d':>7} {'X_lbm':>7} "
          f"{'Tc_peak':>8} {'t_peak':>7} {'lbm_end':>7}")
    for level in levels:
        index = {(row["T_furnace_K"], row["quantity"]): row for row in rows}
        conversion = index[(str(level), "conversion_end_pct")]
        peak = index[(str(level), "T_center_peak_K")]
        peak_time = index[(str(level), "T_center_peak_t_s")]

        def show(cell: str) -> str:
            return f"{float(cell):7.2f}" if cell else f"{'-':>7}"

        print(
            f"{level:>5} {show(conversion['exp_mass'])} {show(conversion['ofax'])} "
            f"{show(conversion['of3d'])} {show(conversion['lbm'])} "
            f"{show(peak['lbm'])} {show(peak_time['lbm'])} "
            f"{summary_legs[str(level)]['t_end_s'] or '-':>7}"
        )

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "ok": not missing,
        "reference_csv": _path_text(args.reference),
        "lbm_root": _path_text(args.lbm_root),
        "temperatures": list(levels),
        "missing": missing,
        "legs": summary_legs,
        "figures": figures,
        "metrics_csv": _path_text(metrics_path),
        "quantities": [quantity for quantity, _, _ in QUANTITIES],
    }
    summary_path = args.out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "ok": not missing,
                "missing": missing,
                "legs": summary_legs,
                "figures": {level: figures[level]["png"] for level in figures},
                "metrics_csv": _path_text(metrics_path),
                "summary_json": str(summary_path),
            },
            sort_keys=True,
        )
    )
    incomplete = [
        f"T{level}"
        for level, info in summary_legs.items()
        if info["truncated"] and info["origin"] not in ("missing", "invalid")
    ]
    if missing or incomplete:
        message = []
        absent = [name for name in missing if name not in invalid]
        if absent:
            message.append(
                "MISSING LBM LEGS: " + ", ".join(absent) + " (figures show reference legs only)"
            )
        if invalid:
            message.append(
                "INVALID LBM LEGS: " + ", ".join(invalid) + " (diverged to NaN/Inf; not plotted)"
            )
        if incomplete:
            message.append(
                "INCOMPLETE LBM LEGS: "
                + ", ".join(incomplete)
                + " (shorter than the expected endTime; not a plateau)"
            )
        print("; ".join(message), file=sys.stderr)
        if args.require_all:
            return 2
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except CompareError as error:
        print(f"COMPARE FAILED: {error}", file=sys.stderr)
        sys.exit(1)
