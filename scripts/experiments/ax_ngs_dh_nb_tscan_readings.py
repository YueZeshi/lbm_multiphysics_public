"""Role: extract the per-temperature readings of the darcy-high x no-birth-enthalpy
ax T-scan (the `..._kt_ngs_dh_nb.yaml` family) from the run sampling output.

Callers: ``
(the report whose table this script prints); re-run it to re-derive every number
in that table instead of quoting it.

Why this exists (AGENTS R68): a published table must be script-generated, and
every row must be refutable by the script.  The run directories live under
`runs/` (gitignored, local-only), so the numbers have to be re-derivable from
the machine that produced them -- this script is the re-derivation recipe.

    .venv/Scripts/python.exe scripts/experiments/ax_ngs_dh_nb_tscan_readings.py

Reads (one sampling directory per temperature):

    runs/sampling_axT<T>_ngs_dh_nb/char_center_point.csv
    runs/sampling_axT<T>_ngs_dh_nb/wood_center_point.csv
    runs/sampling_axT<T>_ngs_dh_nb/wood_S_global_integral.csv
    runs/sampling_axT<T>_ngs_dh_nb/char_S_global_integral.csv
    runs/sampling_axT<T>_ngs_dh_nb/syngas_outlet_outlet_flux.csv
    runs/sampling_axT<T>_ngs_dh_nb/tar_outlet_outlet_flux.csv
    runs/sampling_axT<T>_ngs_dh_nb/TS_center_point.csv
    runs/sampling_axT<T>_ngs_dh_nb/TS_surface_point.csv
    runs/sampling_axT<T>_ngs_dh_nb/TF_center_point.csv

The T736 member of the same family (already reported in
``) is read from the
same place when it is present, so the table can carry it as the family anchor.
"""

from __future__ import annotations

import csv
import io
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RUNS = os.path.join(ROOT, "runs")

# The T-scan legs, in the order the family sweeps them.  736 K is the family
# anchor (it has its own report); the other five are the members this script
# was written for.
TEMPERATURES = (633, 688, 736, 783, 831, 879)

# End time each leg was run to (s).  The sampling CSVs must reach it, otherwise
# the leg died mid-flight and the "final" numbers would be a mid-run snapshot.
EXPECTED_END_S = {633: 800.0, 688: 800.0, 736: 800.0, 783: 800.0, 831: 800.0, 879: 800.0}

# The initial centre-point density of the wood, pinned by the family geometry:
# m0 / (4/3 pi R^3) with m0 = 5.4056e-3 kg and R = 12.7 mm  ->  630.0 kg/m3.
# (Same constant the family already uses: scripts/experiments/ax_centre_species_probe.py.)
WOOD_DENSITY_0 = 630.0


def _read_series(path: str) -> tuple[list[tuple[float, list[float]]], str]:
    """Read one sampling CSV -> ([(t, [values...]), ...], provenance comment).

    The first line is a `#` provenance comment (it names the leg), the second is
    the header.  The provenance string is returned so the caller can print
    WHICH leg a number came from instead of assuming it (AGENTS R64).
    """
    with io.open(path, "r", encoding="utf-8", newline="") as fh:
        raw = fh.read().splitlines()
    provenance = ""
    body: list[str] = []
    for ln in raw:
        if not ln.strip():
            continue
        if ln.startswith("#"):
            provenance = ln.lstrip("#").strip()
            continue
        body.append(ln)
    reader = csv.reader(io.StringIO("\n".join(body)))
    rows = list(reader)
    if not rows:
        raise RuntimeError(f"{path}: no data rows -- the leg produced nothing")
    out: list[tuple[float, list[float]]] = []
    for row in rows[1:]:
        out.append((float(row[0]), [float(v) for v in row[1:]]))
    return out, provenance


def _final(series: list[tuple[float, list[float]]], column: int = 0) -> float:
    return series[-1][1][column]


def _peak(series: list[tuple[float, list[float]]], column: int = 0) -> tuple[float, float]:
    """(peak value, time of peak) for one column."""
    best_t, best_v = series[0][0], series[0][1][column]
    for t, vals in series:
        if vals[column] > best_v:
            best_t, best_v = t, vals[column]
    return best_v, best_t


def _leg_name(provenance: str) -> str:
    """The leg name out of the sampling CSV's provenance comment.

    The comment reads e.g.
    ``#,"LBM simulation: park_macro_ax_m3_T783_..., dx=0.001, dt=0.005, ..."``
    """
    marker = "LBM simulation:"
    if marker not in provenance:
        return provenance.strip()
    return provenance.split(marker, 1)[1].split(",", 1)[0].strip()


def read_leg(temp: int) -> dict:
    """Per-leg readings.  Raises if any expected file is missing."""
    base = os.path.join(RUNS, f"sampling_axT{temp}_ngs_dh_nb")
    if not os.path.isdir(base):
        raise RuntimeError(f"T{temp}: sampling directory missing: {base}")

    def series(name: str) -> tuple[list[tuple[float, list[float]]], str]:
        path = os.path.join(base, f"{name}.csv")
        if not os.path.isfile(path):
            raise RuntimeError(f"T{temp}: missing sampling file: {path}")
        return _read_series(path)

    char_c, prov = series("char_center_point")
    wood_c, _ = series("wood_center_point")
    wood_s, _ = series("wood_S_global_integral")
    char_s, _ = series("char_S_global_integral")
    syngas, _ = series("syngas_outlet_outlet_flux")
    tar, _ = series("tar_outlet_outlet_flux")
    ts_c, _ = series("TS_center_point")
    ts_s, _ = series("TS_surface_point")
    tf_c, _ = series("TF_center_point")

    # Identity check with teeth (AGENTS R62): the centre probe of a solid species
    # is a physical DENSITY in kg/m3, and the initial wood density is pinned by
    # the geometry: m0 / (4/3 pi R^3) with m0 = 5.4056e-3 kg and R = 12.7 mm.
    # If the sampling directory belongs to another particle, the table below
    # would silently mix two legs -- this is what makes each row attributable.
    wood_density_0 = wood_c[0][1][0]
    if abs(wood_density_0 - WOOD_DENSITY_0) > 1e-3 * WOOD_DENSITY_0:
        raise RuntimeError(
            f"T{temp}: the centre probe starts at {wood_density_0} kg/m3, not the "
            f"pinned {WOOD_DENSITY_0} kg/m3 -- this sampling directory is not the "
            "R = 12.7 mm particle of the family; refusing to publish its numbers")

    end_t = char_c[-1][0]
    expected = EXPECTED_END_S[temp]
    if abs(end_t - expected) > 1e-6:
        raise RuntimeError(
            f"T{temp}: the leg stopped at t={end_t} s, not the expected {expected} s -- "
            "the final numbers below would be a mid-run snapshot, not the leg's end")

    ts_c_peak, ts_c_peak_t = _peak(ts_c)
    ts_s_peak, ts_s_peak_t = _peak(ts_s)
    return {
        "T": temp,
        "leg": _leg_name(prov),
        "t_end": end_t,
        "n_samples": len(char_c),
        "wood_density_0": wood_density_0,
        "char_center_final": _final(char_c),
        "wood_center_final": _final(wood_c),
        "wood_S_final": _final(wood_s),
        "char_S_final": _final(char_s),
        "syngas_cum": _final(syngas, column=1),
        "tar_cum": _final(tar, column=1),
        "TS_center_peak": ts_c_peak,
        "TS_center_peak_t": ts_c_peak_t,
        "TS_surface_peak": ts_s_peak,
        "TS_surface_peak_t": ts_s_peak_t,
        "TF_center_final": _final(tf_c),
    }


def main() -> int:
    rows = []
    missing = []
    for temp in TEMPERATURES:
        try:
            rows.append(read_leg(temp))
        except RuntimeError as exc:
            missing.append(str(exc))
    if missing:
        for msg in missing:
            print(f"SKIP  {msg}", file=sys.stderr)
    if not rows:
        print("NO TEETH: no leg could be read", file=sys.stderr)
        return 1

    print("| T (K) | leg | t_end (s) | wood_center final (kg/m3) | char_center final (kg/m3) "
          "| TS_center peak (K) @ t (s) | TS_surface peak (K) @ t (s) | wood_S final "
          "| char_S final | syngas cum (kg) | tar cum (kg) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['T']} | `{r['leg']}` | {r['t_end']:.1f} "
              f"| {r['wood_center_final']:.4f} | {r['char_center_final']:.4f} "
              f"| {r['TS_center_peak']:.2f} @ {r['TS_center_peak_t']:.1f} "
              f"| {r['TS_surface_peak']:.2f} @ {r['TS_surface_peak_t']:.1f} "
              f"| {r['wood_S_final']:.6e} | {r['char_S_final']:.6e} "
              f"| {r['syngas_cum']:.6e} | {r['tar_cum']:.6e} |")
    print()
    print(f"(legs read: {len(rows)}/{len(TEMPERATURES)}; "
          f"samples per leg: {rows[0]['n_samples']}; "
          f"identity check: centre wood density starts at {rows[0]['wood_density_0']:.4f} kg/m3 "
          f"(pinned {WOOD_DENSITY_0} kg/m3, R = 12.7 mm particle))")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
