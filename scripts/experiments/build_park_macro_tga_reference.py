#!/usr/bin/env python
"""Build the tidy long-format reference table for the Park macro-TGA 6-temperature scan.

Role:
    Read the archived raw CSV/JSON under data/reference/park_macro_tga/ (Park 2010 macro-TGA
    experiment, OpenFOAM axisymmetric + full-3D reproductions, digitised Fig. 3 temperature
    histories) and emit one tidy long table:
    T_furnace_K, source, metric, value, unit, notes.
    The table is the single reference input of compare_park_macro_tga_scan.py.
Callers:
    scripts/experiments/compare_park_macro_tga_scan.py (--reference, default path below);
     (numbers quoted verbatim).

Reference definition (reused from data/reference/park_macro_tga/anchors.csv):
    crossing = linear interpolation of the first crossing of a threshold.
    te_Ys_xxx  = t where Y_solid = m_total/m0 <= xxx  (0.90 / 0.75 / 0.50 / 0.25)
    te_wood_xxx = t where m_wood/m0 <= xxx            (0.50 / 0.10 / 0.01 / 0.001)
    te_char_090 = t where m_char reaches 90 % of its final value
    char_frac_end = m_char[-1] / m0
    conversion_end_pct = 100 * (1 - m_total_m0[-1]) = 100 * (1 - m_total_kg[-1] / m0)

Known data defects handled here (documented in the report, flagged in `notes`):
    * temperature_probes_1s.csv repeats the last row verbatim over a long tail (resampling
      artefact: solid/gas probe columns freeze while mass_yields still evolves). Peak values
      and peak times are evaluated on data strictly before that freeze and the freeze time is
      emitted as probe_plateau_start_s; any metric taken from the frozen part is marked
      "platform value since t=...".
    * the experiment mass-drop table of 736 K stops at t=600 s, 783/831 K at t=320 s,
      879 K at t=360 s -> conversion_end_pct is not a common-time comparison across levels;
      conversion_at_300s is emitted for that purpose.
    * fig3/park_fig3_T633_*.csv is the furnace-638 K run of Park 2010 (README); all 633 rows
      of fig3_* carry that note.
    * {633,688,879}K/experiment/temperature_park.csv is a raw (unsmoothed) copy of the same
      Park temperature history; it is used only as a cross-check of the digitised Fig. 3 curve.

Usage:
    .venv/Scripts/python.exe scripts/experiments/build_park_macro_tga_reference.py
    ... --out tests/docs/experiments/data/park_macro_tga_reference.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REF_ROOT = ROOT / "data/reference/park_macro_tga"
FIG3_ROOT = REF_ROOT / "fig3"
DEFAULT_OUT = ROOT / "tests/docs/experiments/data/park_macro_tga_reference.csv"

TEMPERATURES = (633, 688, 736, 783, 831, 879)
SAMPLE_TIMES_S = (250.0, 300.0, 400.0, 600.0)
OF_SOURCES = ("ofax", "of3d")
SOURCE_ORDER = {"exp_mass": 0, "ofax": 1, "of3d": 2, "fig3_center": 3, "fig3_surface": 4}
CSV_COLUMNS = ("T_furnace_K", "source", "metric", "value", "unit", "notes")

# 633 K row of fig3 = furnace 638 K run of Park 2010 (see README.md).
FIG3_FURNACE_NOTE = {633: "fig3 curve is the Park 2010 furnace-638 K run (README), not a 633 K run"}

EXP_MASS_REQUIRED = ("time_s", "m_over_m0")
MASS_YIELDS_REQUIRED = (
    "time_s",
    "m_total_kg",
    "m_wood_kg",
    "m_char1_kg",
    "m_char_kg",
    "m_total_m0",
    "m_wood_m0",
    "m_char1_m0",
    "m_char_m0",
    "m_gas_plus_tar_m0",
    "Ts_avg_K",
)
PROBES_REQUIRED = (
    "time_s",
    "T_gas_center_K",
    "Ts_solid_center_K",
    "Ts_solid_surface_K",
)
FIG3_REQUIRED = ("time_s", "T_K")
TEMP_HISTORY_REQUIRED = ("time_s", "T_center_K")

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")
_LEVEL_RE = re.compile(r"^(\d+)K$")


class ReferenceCheckError(RuntimeError):
    """Raised when the reference tree is missing data or violates an expected invariant."""


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ReferenceCheckError(msg)


def _ident_header(text: str) -> list[str] | None:
    """Return an identifier-only header parsed from a comment line, or None."""
    body = text.split("(")[0]
    cells = [c.strip() for c in body.split(",") if c.strip()]
    if len(cells) < 2 or not all(_IDENT_RE.match(c) for c in cells):
        return None
    return cells


def _parse_numeric(cells: list[str]) -> list[float] | None:
    while cells and cells[-1] == "":
        cells.pop()
    try:
        return [float(c) for c in cells]
    except ValueError:
        return None


def read_series(path: Path, required: tuple[str, ...] = ()) -> dict[str, np.ndarray]:
    """Read a reference CSV whose header is either a '#' comment line or a plain first row."""
    _require(path.is_file(), f"missing reference file: {path}")
    header: list[str] | None = None
    rows: list[list[float]] = []
    for lineno, raw in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            if header is None:
                header = _ident_header(line.lstrip("#").strip())
            continue
        cells = [c.strip() for c in line.split(",")]
        values = _parse_numeric(cells)
        if values is None:
            if header is not None:
                raise ReferenceCheckError(f"{path}:{lineno}: non-numeric row after header: {line!r}")
            header = _ident_header(line)
            if header is None:
                raise ReferenceCheckError(f"{path}:{lineno}: unparsable header row: {line!r}")
            continue
        _require(header is not None, f"{path}:{lineno}: numeric row before any header")
        assert header is not None
        _require(
            len(values) == len(header),
            f"{path}:{lineno}: {len(values)} values vs {len(header)} header columns",
        )
        rows.append(values)
    _require(header is not None, f"{path}: no header found")
    _require(len(rows) >= 5, f"{path}: only {len(rows)} data rows (need >= 5)")
    data = np.asarray(rows, dtype=float)
    missing = [name for name in required if name not in header]
    _require(not missing, f"{path}: header lacks {missing}; got {header}")
    t = data[:, header.index("time_s")]
    # fig3 digitisation repeats the last sample of a chunk at the next chunk boundary;
    # callers that can tolerate it drop the duplicates explicitly (see drop_duplicate_times).
    _require(np.all(np.diff(t) >= 0), f"{path}: time_s is not non-decreasing")
    return {name: data[:, header.index(name)] for name in header}


def drop_duplicate_times(
    data: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], int, float]:
    """Keep the first sample of every repeated timestamp; return (data, n_dropped, max|dT|)."""
    t = data["time_s"]
    keep = np.concatenate(([True], np.diff(t) > 0))
    keep[0] = True
    dropped = np.nonzero(~keep)[0]
    spread = 0.0
    for i in dropped:
        for column, values in data.items():
            if column != "time_s":
                spread = max(spread, abs(float(values[i]) - float(values[i - 1])))
    out = {name: values[keep] for name, values in data.items()}
    _require(np.all(np.diff(out["time_s"]) > 0), "duplicate timestamps not fully removed")
    return out, int(len(dropped)), spread


def crossing(t: np.ndarray, y: np.ndarray, threshold: float, rising: bool = False) -> float:
    """Linear-interpolated first crossing time (NaN if the level is never reached)."""
    series = -y if rising else y
    limit = -threshold if rising else threshold
    hits = np.nonzero(series <= limit)[0]
    if hits.size == 0:
        return math.nan
    i = int(hits[0])
    if i == 0:
        return float(t[0])
    y0, y1 = float(series[i - 1]), float(series[i])
    if not y0 > limit:
        return float(t[i])
    return float(t[i - 1] + (y0 - limit) / (y0 - y1) * (t[i] - t[i - 1]))


def plateau_start(t: np.ndarray, y: np.ndarray) -> float | None:
    """Start time of the final verbatim-constant run of y (None when it is shorter than 2)."""
    k = len(y) - 1
    while k > 0 and y[k - 1] == y[-1]:
        k -= 1
    return float(t[k]) if len(y) - 1 - k >= 1 else None


def _fmt(value: float, digits: int = 10) -> str:
    return f"{value:.{digits}g}"


class RowWriter:
    """Accumulate long-format rows and enforce the NaN-needs-a-note contract."""

    def __init__(self) -> None:
        self.rows: list[dict[str, str]] = []

    def add(
        self,
        level: int,
        source: str,
        metric: str,
        value: float,
        unit: str = "",
        notes: str = "",
    ) -> None:
        if value is None or not math.isfinite(float(value)):
            _require(bool(notes.strip()), f"{level} {source} {metric}: NaN/empty without notes")
            text = ""
        else:
            text = _fmt(float(value))
        self.rows.append(
            {
                "T_furnace_K": str(level),
                "source": source,
                "metric": metric,
                "value": text,
                "unit": unit,
                "notes": notes.strip(),
            }
        )

    def sorted_rows(self) -> list[dict[str, str]]:
        return sorted(
            self.rows,
            key=lambda r: (int(r["T_furnace_K"]), SOURCE_ORDER[r["source"]], r["metric"]),
        )


def _interp_at(t: np.ndarray, y: np.ndarray, query: float) -> float:
    if query > float(t[-1]):
        return math.nan
    return float(np.interp(query, t, y))


def load_manifest() -> dict:
    path = REF_ROOT / "manifest.json"
    _require(path.is_file(), f"missing {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_fig3_manifest() -> dict[tuple[int, str], dict[str, float]]:
    path = FIG3_ROOT / "manifest.csv"
    _require(path.is_file(), f"missing {path}")
    out: dict[tuple[int, str], dict[str, float]] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("level_K"):
            continue
        parts = line.split(",")
        out[(int(parts[0]), parts[1])] = {
            "n": float(parts[3]),
            "t1_s": float(parts[5]),
            "peak_K": float(parts[6]),
            "t_peak_s": float(parts[7]),
        }
    _require(len(out) == len(TEMPERATURES) * 2, f"{path}: expected 12 rows, got {len(out)}")
    return out


def check_level_tree(manifest: dict) -> None:
    found = {}
    for child in sorted(REF_ROOT.iterdir()):
        match = _LEVEL_RE.match(child.name)
        if match and child.is_dir():
            found[int(match.group(1))] = child
    _require(
        tuple(sorted(found)) == TEMPERATURES,
        f"temperature directories mismatch: found {sorted(found)}, expected {list(TEMPERATURES)}",
    )
    for level in TEMPERATURES:
        _require(
            str(level) in manifest.get("levels", {}),
            f"manifest.json has no levels[{level!r}] entry",
        )
        for src in ("ofax", "of3d"):
            for name in ("mass_yields.csv", "temperature_probes_1s.csv", "meta.json"):
                _require(
                    (found[level] / src / name).is_file(),
                    f"missing {level}K/{src}/{name}",
                )
        _require(
            (found[level] / "experiment" / f"massdrop_{level}K_column.csv").is_file(),
            f"missing {level}K/experiment/massdrop_{level}K_column.csv",
        )
        for probe in ("center", "surface"):
            _require(
                (FIG3_ROOT / f"park_fig3_T{level}_{probe}.csv").is_file(),
                f"missing fig3/park_fig3_T{level}_{probe}.csv",
            )


def build_experiment_mass(writer: RowWriter, level: int, root: Path) -> float:
    """Experiment mass drop -> conversion / te_Ys_* rows. Returns conversion at t=300 s."""
    path = root / "experiment" / f"massdrop_{level}K_column.csv"
    data = read_series(path, EXP_MASS_REQUIRED)
    t = data["time_s"]
    y = data["m_over_m0"]
    t_end = float(t[-1])
    m_end = float(y[-1])
    writer.add(
        level,
        "exp_mass",
        "conversion_end_pct",
        100.0 * (1.0 - m_end),
        "pct",
        f"experiment mass-drop table ends at t={t_end:.0f} s (m/m0={m_end:.3f}); "
        "not a common-time comparison across levels",
    )
    writer.add(level, "exp_mass", "m_over_m0_end", m_end, "1", f"t={t_end:.0f} s")
    writer.add(level, "exp_mass", "t_end_s", t_end, "s", f"n_rows={len(t)}")
    writer.add(level, "exp_mass", "n_rows", float(len(t)), "1", "")
    conv300 = _interp_at(t, 100.0 * (1.0 - y), 300.0) if t_end >= 300.0 else math.nan
    writer.add(
        level,
        "exp_mass",
        "conversion_at_300s",
        conv300,
        "pct",
        "" if math.isfinite(conv300) else f"experiment table ends at t={t_end:.0f} s",
    )
    for level_frac in (0.90, 0.75, 0.50, 0.25):
        metric = f"te_Ys_{int(round(level_frac * 100)):03d}"
        value = crossing(t, y, level_frac)
        writer.add(
            level,
            "exp_mass",
            metric,
            value,
            "s",
            "" if math.isfinite(value) else f"not reached by experiment t_end={t_end:.0f} s "
            f"(m/m0_end={m_end:.3f})",
        )
    return conv300


def build_openfoam(
    writer: RowWriter,
    level: int,
    source: str,
    root: Path,
    manifest_level: dict,
    ts_avg_threshold: float = 0.5,
) -> None:
    mass = read_series(root / source / "mass_yields.csv", MASS_YIELDS_REQUIRED)
    probes = read_series(root / source / "temperature_probes_1s.csv", PROBES_REQUIRED)

    t = mass["time_s"]
    m0 = float(mass["m_total_kg"][0])
    listed = float(manifest_level["files"][source]["m0_kg"])
    _require(
        abs(m0 - listed) / listed < 1e-6,
        f"{level}K {source}: m0 {m0!r} vs manifest {listed!r}",
    )
    total = mass["m_total_kg"]
    parts = mass["m_wood_kg"] + mass["m_char1_kg"] + mass["m_char_kg"]
    # columns are stored with 6 significant digits -> 1e-8 kg absolute floor.
    _require(
        np.allclose(total, parts, rtol=1e-6, atol=1e-8),
        f"{level}K {source}: m_total != wood + char1 + char",
    )
    # m_*_m0 columns are stored with 6 decimal places -> 2e-6 absolute floor.
    _require(
        np.allclose(mass["m_total_m0"], total / m0, rtol=1e-6, atol=2e-6),
        f"{level}K {source}: m_total_m0 != m_total / m0",
    )

    t_end = float(t[-1])
    ts_avg = mass["Ts_avg_K"]
    freeze = plateau_start(probes["time_s"], probes["Ts_solid_center_K"])
    ts_avg_after = math.nan
    if freeze is not None:
        i0 = int(np.searchsorted(t, freeze))
        if i0 < len(t):
            ts_avg_after = float(np.max(np.abs(ts_avg[i0:] - ts_avg[i0])))
    warn = ""
    if freeze is not None and math.isfinite(ts_avg_after) and ts_avg_after > ts_avg_threshold:
        warn = (
            f"probe tail frozen at t={freeze:.0f} s while Ts_avg still changes by "
            f"{ts_avg_after:.2f} K -> frozen tail is a resampling artefact"
        )

    char_end = float(mass["m_char_kg"][-1])
    writer.add(level, source, "m0_kg", m0, "kg", "OF initial biomass mass, m_total_kg[0]")
    writer.add(
        level,
        source,
        "conversion_end_pct",
        100.0 * (1.0 - float(mass["m_total_m0"][-1])),
        "pct",
        f"OF endTime t={t_end:.0f} s",
    )
    writer.add(
        level,
        source,
        "conversion_at_300s",
        _interp_at(t, 100.0 * (1.0 - mass["m_total_m0"]), 300.0) if t_end >= 300.0 else math.nan,
        "pct",
        "" if t_end >= 300.0 else f"OF endTime only t={t_end:.0f} s",
    )
    writer.add(level, source, "char_frac_end", float(mass["m_char_m0"][-1]), "1", f"t={t_end:.0f} s")
    writer.add(
        level, source, "char1_frac_end", float(mass["m_char1_m0"][-1]), "1", f"t={t_end:.0f} s"
    )
    writer.add(level, source, "char_mass_end_kg", char_end, "kg", f"t={t_end:.0f} s")
    writer.add(
        level, source, "gas_plus_tar_frac_end", float(mass["m_gas_plus_tar_m0"][-1]), "1", ""
    )
    writer.add(level, source, "y_solid_end", float(mass["m_total_m0"][-1]), "1", f"t={t_end:.0f} s")
    writer.add(level, source, "Ts_avg_end_K", float(ts_avg[-1]), "K", f"t={t_end:.0f} s")
    writer.add(level, source, "t_end_s", t_end, "s", f"n_rows={len(t)}")

    for frac in (0.90, 0.75, 0.50, 0.25):
        metric = f"te_Ys_{int(round(frac * 100)):03d}"
        value = crossing(t, mass["m_total_m0"], frac)
        writer.add(
            level,
            source,
            metric,
            value,
            "s",
            "" if math.isfinite(value) else f"not reached by t_end={t_end:.0f} s",
        )
    for metric, frac in (
        ("te_wood_050", 0.50),
        ("te_wood_010", 0.10),
        ("te_wood_001", 0.01),
        ("te_wood_0001", 0.001),
    ):
        value = crossing(t, mass["m_wood_m0"], frac)
        writer.add(
            level,
            source,
            metric,
            value,
            "s",
            "" if math.isfinite(value) else f"not reached by t_end={t_end:.0f} s",
        )
    te_char = crossing(t, mass["m_char_m0"], 0.90 * float(mass["m_char_m0"][-1]), rising=True)
    writer.add(
        level,
        source,
        "te_char_090",
        te_char,
        "s",
        f"t where m_char/m0 first reaches 0.90 * char_frac_end "
        f"({0.9 * float(mass['m_char_m0'][-1]):.6g}); char_frac_end="
        f"{float(mass['m_char_m0'][-1]):.6g}",
    )

    pt = probes["time_s"]
    freeze = plateau_start(pt, probes["Ts_solid_center_K"])
    freeze_s = plateau_start(pt, probes["Ts_solid_surface_K"])
    freeze_gas = plateau_start(pt, probes["T_gas_center_K"])
    starts = {
        "solid center": freeze,
        "solid surface": freeze_s,
        "gas center": freeze_gas,
    }
    note = "; ".join(
        f"{name} frozen from t={val:.0f} s" for name, val in starts.items() if val is not None
    )
    writer.add(
        level,
        source,
        "probe_plateau_start_s",
        freeze if freeze is not None else math.nan,
        "s",
        (note + ("; " + warn if warn else "")) if note else "no constant tail",
    )

    def probe_metric(
        prefix: str,
        column: str,
        plateau: float | None,
        extra: str = "",
    ) -> None:
        series = probes[column]
        mask = np.ones(len(pt), dtype=bool) if plateau is None else pt < plateau
        _require(bool(mask.any()), f"{level}K {source}: no data before plateau for {column}")
        peak = float(series[mask].max())
        t_peak = float(pt[mask][np.argmax(series[mask])])
        _require(
            plateau is None or t_peak < plateau,
            f"{level}K {source}: {column} peak at t={t_peak} s not before plateau {plateau}",
        )
        notes = extra
        if plateau is not None:
            notes = (
                notes + "; " if notes else ""
            ) + f"peak evaluated on t<{plateau:.0f} s (probe tail frozen from there)"
        writer.add(level, source, f"{prefix}_peak_K", peak, "K", notes)
        writer.add(level, source, f"{prefix}_peak_t_s", t_peak, "s", notes)
        for query in SAMPLE_TIMES_S:
            value = float(np.interp(query, pt, series))
            frozen = plateau is not None and query >= plateau
            if query > float(pt[-1]):
                text = f"probe series ends at t={float(pt[-1]):.0f} s"
            elif frozen:
                text = f"platform value since t={plateau:.0f} s (frozen probe tail, not new data)"
            else:
                text = ""
            writer.add(level, source, f"{prefix}_at_{int(query)}s", value, "K", text)
        end_val = float(series[-1])
        end_note = (
            f"platform value since t={plateau:.0f} s (frozen probe tail)"
            if plateau is not None and plateau < float(pt[-1])
            else ""
        )
        writer.add(level, source, f"{prefix}_end_K", end_val, "K", end_note)

    probe_metric("T_center", "Ts_solid_center_K", freeze, "solid centre probe")
    probe_metric("T_surface", "Ts_solid_surface_K", freeze_s, "solid surface probe")
    probe_metric("Tgas_center", "T_gas_center_K", freeze_gas, "gas centre probe")


def build_fig3(
    writer: RowWriter,
    level: int,
    probe: str,
    fig3_manifest: dict[tuple[int, str], dict[str, float]],
) -> dict[str, np.ndarray]:
    """Emit fig3_center / fig3_surface rows and return the deduplicated curve."""
    path = FIG3_ROOT / f"park_fig3_T{level}_{probe}.csv"
    raw = read_series(path, FIG3_REQUIRED)
    data, n_dup, spread = drop_duplicate_times(raw)
    t = data["time_s"]
    y = data["T_K"]
    source = f"fig3_{probe}"
    prefix = "T_center" if probe == "center" else "T_surface"
    indexed = fig3_manifest[(level, probe)]
    peak = float(y.max())
    t_peak = float(t[int(np.argmax(y))])
    _require(
        abs(peak - indexed["peak_K"]) <= 0.01 and abs(t_peak - indexed["t_peak_s"]) <= 0.05,
        f"fig3 {level} {probe}: recomputed peak {peak!r}@{t_peak!r} vs manifest "
        f"{indexed['peak_K']!r}@{indexed['t_peak_s']!r}",
    )
    base_note = FIG3_FURNACE_NOTE.get(level, "")
    extra = f"; {base_note}" if base_note else ""
    writer.add(level, source, f"{prefix}_peak_K", peak, "K", f"digitised Park 2010 Fig. 3{extra}")
    writer.add(level, source, f"{prefix}_peak_t_s", t_peak, "s", f"digitised Fig. 3{extra}")
    for query in SAMPLE_TIMES_S:
        value = _interp_at(t, y, query)
        note = "" if math.isfinite(value) else f"fig3 curve ends at t={float(t[-1]):.0f} s"
        writer.add(level, source, f"{prefix}_at_{int(query)}s", value, "K", note)
    writer.add(
        level,
        source,
        "t_end_s",
        float(t[-1]),
        "s",
        f"n_rows={len(t)}; digitised curve length{extra}",
    )
    writer.add(
        level,
        source,
        "n_rows",
        float(len(t)),
        "1",
        (
            ""
            if n_dup == 0
            else f"{n_dup} duplicated chunk-boundary timestamps dropped "
            f"(max |dT| between duplicates {spread:.2f} K, first sample kept)"
        ),
    )
    return data


def cross_check_temperature_history(ref_root: Path, levels: tuple[int, ...], fig3_cache: dict) -> list[str]:
    """fig3 digitisation vs the raw Park temperature table; returns human-readable readouts."""
    readouts = []
    for level in levels:
        path = ref_root / f"{level}K" / "experiment" / "temperature_park.csv"
        if not path.is_file():
            continue
        raw = read_series(path, TEMP_HISTORY_REQUIRED)
        t = raw["time_s"]
        center = raw["T_center_K"]
        surface = raw["T_surface_K"]
        fig = fig3_cache[level]
        ft, fy = fig["time_s"], fig["T_K"]
        overlap = min(float(t[-1]), float(ft[-1]))
        # The digitised curve's very first sample (t ~= 1 s) can be off by several K because the
        # vectorised curve starts at the plot frame; compare from t=40 s on.
        grid = np.arange(40.0, overlap, 20.0)
        _require(grid.size >= 3, f"{level}K: no overlap grid for the fig3 cross-check")
        diff = np.abs(np.interp(grid, t, center) - np.interp(grid, ft, fy))
        _require(
            float(diff.max()) <= 2.5,
            f"{level}K: fig3 center vs temperature_park center max diff {diff.max():.2f} K > 2.5 K",
        )
        peak_gap = abs(float(fy.max()) - float(center.max()))
        _require(
            peak_gap <= 2.0,
            f"{level}K: fig3 center peak {fy.max():.2f} K vs raw table peak {center.max():.2f} K",
        )
        start_gap = abs(float(np.interp(ft[0], ft, fy)) - float(center[0]))
        readouts.append(
            f"  {level} K: fig3_center vs experiment/temperature_park.csv "
            f"max|dT| = {float(diff.max()):.2f} K over 40..{overlap:.0f} s, "
            f"peak gap {peak_gap:.2f} K, first-sample gap {start_gap:.2f} K (digitisation edge)"
        )
        if float(np.max(np.abs(surface - center))) < 1e-9:
            readouts.append(
                f"  {level} K: temperature_park.csv T_surface == T_center (duplicated column) -> "
                "surface temperature taken from fig3_surface only"
            )
    return readouts


def load_anchors() -> dict[tuple[int, str], dict[str, float]]:
    """Load anchors.csv (reference levelled anchor table) keyed by (level_K, source)."""
    path = REF_ROOT / "anchors.csv"
    _require(path.is_file(), f"missing {path}")
    body = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    _require(len(body) >= len(TEMPERATURES) * 3, f"{path}: only {len(body)} rows")
    header = [c.strip() for c in body[0].split(",")]
    out: dict[tuple[int, str], dict[str, float]] = {}
    for raw in body[1:]:
        parts = [c.strip() for c in raw.split(",")]
        _require(len(parts) == len(header), f"{path}: {len(parts)} columns vs {len(header)}")
        values = {}
        for name, cell in zip(header[2:], parts[2:]):
            values[name] = float(cell) if cell else math.nan
        # anchors.csv calls the experimental leg "experiment"; this table calls it exp_mass.
        source = {"experiment": "exp_mass"}.get(parts[1], parts[1])
        out[(int(parts[0]), source)] = values
    _require(
        len(out) == len(TEMPERATURES) * 3,
        f"{path}: {len(out)} rows, expected {len(TEMPERATURES) * 3}",
    )
    return out


def cross_check_anchors(
    writer: RowWriter, anchors: dict[tuple[int, str], dict[str, float]]
) -> list[str]:
    """Assert that the te_* / char_frac_end recomputed here reproduce anchors.csv."""
    time_metrics = (
        "te_Ys_090",
        "te_Ys_075",
        "te_Ys_050",
        "te_Ys_025",
        "te_wood_050",
        "te_wood_010",
        "te_wood_001",
        "te_wood_0001",
        "te_char_090",
    )
    worst: dict[str, float] = {}
    for (level, source), reference in anchors.items():
        for metric in time_metrics:
            mine = find_metric(writer, level, source, metric)
            ref = reference.get(metric, math.nan)
            if mine is None:
                _require(not math.isfinite(ref), f"{source} {level}: anchors has {metric} but we do not")
                continue
            _require(
                math.isfinite(ref) == math.isfinite(mine),
                f"{source} {level} {metric}: anchors={ref} vs recomputed={mine}",
            )
            if math.isfinite(ref):
                gap = abs(mine - ref)
                worst[source] = max(worst.get(source, 0.0), gap)
        ref_char = reference.get("char_m0_end", math.nan)
        mine_char = find_metric(writer, level, source, "char_frac_end")
        if mine_char is not None and math.isfinite(ref_char):
            gap = abs(mine_char - ref_char)
            _require(gap <= 2e-5, f"{source} {level}: char_frac_end {mine_char} vs anchors {ref_char}")
    _require(worst, "anchors cross-check compared nothing")
    readout = "  anchors.csv te_* max gap [s]: " + ", ".join(
        f"{src}={gap:.3f}" for src, gap in sorted(worst.items())
    )
    _require(
        max(worst.values()) <= 0.6,
        f"te_* anchors disagree with anchors.csv by more than 0.6 s: {worst}",
    )
    return [readout]


def find_metric(writer: RowWriter, level: int, source: str, metric: str) -> float | None:
    """Metric lookup that returns None when the (level, source) simply has no such row."""
    for row in writer.rows:
        if row["T_furnace_K"] == str(level) and row["source"] == source and row["metric"] == metric:
            return float(row["value"]) if row["value"] else math.nan
    return None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ref-root", type=Path, default=REF_ROOT, help="reference data root")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output long CSV")
    return parser.parse_args(argv)


def metric_value(writer: RowWriter, level: int, source: str, metric: str) -> float:
    for row in writer.rows:
        if row["T_furnace_K"] == str(level) and row["source"] == source and row["metric"] == metric:
            return float(row["value"]) if row["value"] else math.nan
    raise ReferenceCheckError(f"metric not found: {level} {source} {metric}")


def main(argv: list[str] | None = None) -> int:
    global REF_ROOT, FIG3_ROOT
    args = parse_args(argv)
    ref_root = args.ref_root.resolve()
    _require(ref_root.is_dir(), f"reference root does not exist: {ref_root}")
    REF_ROOT = ref_root
    FIG3_ROOT = ref_root / "fig3"
    manifest = load_manifest()
    fig3_manifest = load_fig3_manifest()
    check_level_tree(manifest)

    writer = RowWriter()
    fig3_cache: dict[tuple[int, str], dict[str, np.ndarray]] = {}
    conversions: dict[str, list[float]] = {"exp_mass": [], **{s: [] for s in OF_SOURCES}}
    te_ys050: dict[str, list[float]] = {"exp_mass": [], **{s: [] for s in OF_SOURCES}}
    peak_times: dict[str, list[float]] = {s: [] for s in OF_SOURCES}
    plateau_list: dict[str, list[float]] = {s: [] for s in OF_SOURCES}
    readouts: list[str] = []

    for level in TEMPERATURES:
        level_dir = ref_root / f"{level}K"
        manifest_level = manifest["levels"][str(level)]
        conversions["exp_mass"].append(build_experiment_mass(writer, level, level_dir))
        te_ys050["exp_mass"].append(metric_value(writer, level, "exp_mass", "te_Ys_050"))
        for source in OF_SOURCES:
            build_openfoam(writer, level, source, level_dir, manifest_level)
            te_ys050[source].append(metric_value(writer, level, source, "te_Ys_050"))
            conversions[source].append(metric_value(writer, level, source, "conversion_at_300s"))
            peak_times[source].append(metric_value(writer, level, source, "T_center_peak_t_s"))
            plateau_list[source].append(metric_value(writer, level, source, "probe_plateau_start_s"))
        for probe in ("center", "surface"):
            fig3_cache[(level, probe)] = build_fig3(writer, level, probe, fig3_manifest)

    centers = {level: fig3_cache[(level, "center")] for level in TEMPERATURES}
    readouts.extend(cross_check_temperature_history(ref_root, (633, 688, 879), centers))
    readouts.extend(cross_check_anchors(writer, load_anchors()))

    # Invariants that make the table trustworthy as a reference.
    for source in OF_SOURCES:
        for level in TEMPERATURES:
            char90 = metric_value(writer, level, source, "te_char_090")
            wood50 = metric_value(writer, level, source, "te_wood_050")
            _require(
                char90 > wood50,
                f"{level}K {source}: te_char_090={char90} s before te_wood_050={wood50} s",
            )
    for source, series in conversions.items():
        _require(
            all(math.isfinite(v) for v in series),
            f"{source}: conversion_at_300s is NaN somewhere ({series})",
        )
    for source in ("exp_mass",) + OF_SOURCES:
        _require(
            all(te_ys050[source][i] > te_ys050[source][i + 1] for i in range(len(TEMPERATURES) - 1)),
            f"{source}: te_Ys_050 is not strictly decreasing with furnace temperature "
            f"({te_ys050[source]})",
        )
    for source in OF_SOURCES:
        _require(
            all(
                peak_times[source][i] > peak_times[source][i + 1]
                for i in range(len(TEMPERATURES) - 1)
            ),
            f"{source}: T_center peak time is not strictly decreasing with furnace temperature "
            f"({peak_times[source]})",
        )
        _require(
            all(peak_times[source][i] < plateau_list[source][i] for i in range(len(TEMPERATURES))),
            f"{source}: peak time {peak_times[source]} vs plateau {plateau_list[source]}",
        )

    rows = writer.sorted_rows()
    _require(len(rows) >= 300, f"only {len(rows)} rows produced (need >= 300)")
    _require(
        {r["source"] for r in rows} == set(SOURCE_ORDER),
        f"sources present: {sorted({r['source'] for r in rows})}",
    )
    for row in rows:
        if not row["value"]:
            _require(bool(row["notes"]), f"empty value without notes: {row}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as handle:
        writer_csv = csv.DictWriter(handle, fieldnames=CSV_COLUMNS, lineterminator="\n")
        writer_csv.writeheader()
        writer_csv.writerows(rows)
    digest = hashlib.sha256(args.out.read_bytes()).hexdigest()[:16]
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["source"]] = counts.get(row["source"], 0) + 1
    print(f"wrote {args.out} rows={len(rows)} sha256[:16]={digest}")
    print(f"rows per source: {counts}")
    print("cross-checks:")
    for line in readouts:
        print(line)
    print(
        "conversion_at_300s [pct]: "
        + ", ".join(
            f"{src}=" + "/".join(f"{v:.2f}" for v in vals) for src, vals in conversions.items()
        )
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ReferenceCheckError as exc:
        print(f"REFERENCE CHECK FAILED: {exc}", file=sys.stderr)
        sys.exit(2)
