"""Role: Park 2010 macro-TGA replay of the offline 1D particle model (the P0 validation leg).

Callers:
    ``python scripts/experiments/particle1d_park_replay.py`` (prints the table and writes
    ``tests/docs/experiments/particle1d_park_replay_2026-11-30.{md,json}``).  The numbers it
    prints are the measured basis of the P0 Park rows in
    ``docs/design/lbm-dem-biomass-pyrolysis.md`` section 9; it reports, the design decides.

Why a replay and not a constant-temperature envelope
    ``scripts/experiments/particle1d_park_sweep.py`` holds the surface at a constant level, so
    its ``t90`` (79 s at 688 K) is *not* comparable to the furnace experiment (192.9 s): the
    experiment heats the sample from 305 K through a 20 s furnace insertion and a ~200 s ramp,
    which delays the first 10 % of mass loss.  The mismatch is a boundary condition, not a
    solver defect, so the validation leg drives the model with the **measured surface
    temperature** (Park 2010 Fig. 3, vector-digitised at 1 s resolution) and compares the centre
    thermocouple, ``t90`` and the terminal yield of the *same* furnace run.

What is asserted, and against what
    centre peak (K)   vs 722.0 K @ 720 s (``anchors.csv``, ``Ts_center_peak``; the
                      vector-digitised fig3 curve peaks at 722.42 K @ 719.9 s, 0.4 K apart;
                      the peak is reported, not judged, on this leg)
    t90 (s)           vs 192.9 s (``anchors.csv``, ``te_Ys_090``: Y_solid first reaches 0.90)
    y_end             vs 0.242 (``anchors.csv``, ``y_solid_end``: m_total/m0 at t_end)
    ``t90`` uses the same convention as the anchor table (linear interpolation of the first
    crossing), so the two numbers are comparable by construction.

Boundary condition, stated because it decides the answer
    The surface cell is driven by a Dirichlet condition (``h`` = 1e9 W/(m2 K), emissivity 0):
    the measured curve *is* the surface temperature, and a finite ``h`` would have to guess a
    gas temperature that the experiment did not record.  Radiation is off for the same reason:
    ``T_wall`` is unknown, and the measured curve already contains the net surface flux.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from LBM.particle1d import (  # noqa: E402
    KineticsScheme,
    Particle1D,
    Particle1DConfig,
    read_chemical_properties,
)

DATA = REPO_ROOT / "data" / "reference" / "park_macro_tga"
SURFACE_CSV = DATA / "fig3" / "park_fig3_T688_surface.csv"
CENTER_CSV = DATA / "fig3" / "park_fig3_T688_center.csv"
ANCHORS_CSV = DATA / "anchors.csv"
PARK_YAML = REPO_ROOT / "configs" / "park_macro_ax_m3_688_asphere_dry_ofgeom_h300_ofalign_kt.yaml"
EVIDENCE = REPO_ROOT / "tests" / "docs" / "experiments" / "particle1d_park_replay_2026-11-30"

RADIUS_M = 0.0127
T_INIT_K = 305.0
K_S_W_MK = 0.25
CP_S_J_KG_K = 2400.0
RHO_S_KG_M3 = 630.0
DIRICHLET_H_W_M2K = 1.0e9
T_END_S = 1200.0
Y_SOLID_T90 = 0.90

# P0 exit criteria (`docs/design/lbm-dem-biomass-pyrolysis.md` section 9).  The 15 % `t90`
# tolerance is not a round number: on this same 688 K anchor the full solver's two formats bracket
# the experiment at +3.4 % (`of3d`) and -10.6 % (`ofax`), a 14.0-point spread.  A particle-only
# subsystem is not required to beat the spread of the coupled solver it feeds.
TOL_PEAK_K = 20.0
TOL_T90_REL = 0.15
TOL_YIELD_REL = 0.10


def _read_curve(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read a two-column ``time_s, value`` CSV, skipping ``#`` comments."""
    times: list[float] = []
    values: list[float] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.reader(fh):
            if not row or row[0].lstrip().startswith("#"):
                continue
            try:
                t, v = float(row[0]), float(row[1])
            except (ValueError, IndexError):
                continue  # header row
            times.append(t)
            values.append(v)
    if len(times) < 3:
        raise ValueError(f"{path} has {len(times)} usable rows; expected a curve")
    return np.asarray(times), np.asarray(values)


def _anchors_688() -> dict[str, float]:
    """The ``level_K == 688`` ``experiment`` row of the frozen anchor table."""
    with ANCHORS_CSV.open("r", encoding="utf-8", newline="") as fh:
        rows = [row for row in csv.reader(fh) if row and not row[0].lstrip().startswith("#")]
    header = rows[0]
    wanted = None
    for row in rows[1:]:
        if len(row) == len(header) and row[0] == "688" and row[1] == "experiment":
            wanted = row
            break
    if wanted is None:
        raise ValueError(f"{ANCHORS_CSV} has no 688 K experiment row")
    record = {k: v for k, v in zip(header, wanted)}
    return {
        "t90_s": float(record["te_Ys_090"]),
        "y_solid_end": float(record["y_solid_end"]),
        "t_end_s": float(record["t_end_s"]),
        "center_peak_K": float(record["Ts_center_peak_K"]),
        "center_peak_t_s": float(record["Ts_center_peak_t_s"]),
    }


def _crossing(times: list[float], values: list[float], level: float) -> float | None:
    """First time ``values`` falls to ``level``, linearly interpolated (anchor convention)."""
    for i in range(1, len(values)):
        if values[i] <= level < values[i - 1]:
            span = values[i] - values[i - 1]
            if span == 0.0:
                return times[i]
            weight = (values[i - 1] - level) / -span
            return times[i - 1] + weight * (times[i] - times[i - 1])
    return None


def run(n_cells: int, dt_s: float, t_end_s: float = T_END_S) -> dict[str, Any]:
    """Drive one 1D particle with the measured surface temperature and collect the readings."""
    surface_t, surface_k = _read_curve(SURFACE_CSV)
    scheme = KineticsScheme.from_chemical_properties(read_chemical_properties(PARK_YAML))
    config = Particle1DConfig(
        k_s_W_mK=K_S_W_MK,
        cp_s_J_kgK=CP_S_J_KG_K,
        rho_s_kg_m3=RHO_S_KG_M3,
        n_cells=n_cells,
        emissivity=0.0,
        T_init_K=T_INIT_K,
    )
    particle = Particle1D(config, scheme, RADIUS_M)
    m0 = particle.state().mass_kg

    steps = int(round(t_end_s / dt_s))
    times: list[float] = []
    centers: list[float] = []
    ys: list[float] = []
    peak_k, peak_t = float(particle.state().T_K[0]), 0.0
    started = time.perf_counter()
    for step in range(1, steps + 1):
        t = step * dt_s
        t_surf = float(np.interp(t, surface_t, surface_k))
        particle.step(dt_s, t_surf, DIRICHLET_H_W_M2K, t_surf)
        state = particle.state()
        times.append(t)
        centers.append(float(state.T_K[0]))
        ys.append(float(state.mass_kg / m0))
        if centers[-1] > peak_k:
            peak_k, peak_t = centers[-1], t
    wall = time.perf_counter() - started

    anchors = _anchors_688()
    t90 = _crossing(times, ys, Y_SOLID_T90)
    # ``y_solid_end`` is the yield at the *experiment's* end time (1000 s), not at our t_end, so the
    # comparison is made at the same instant rather than at "at least as long".
    anchor_end_s = anchors["t_end_s"]
    y_anchor_end = float(np.interp(anchor_end_s, times, ys)) if anchor_end_s <= times[-1] else ys[-1]
    return {
        "n_cells": n_cells,
        "dt_s": dt_s,
        "t_end_s": t_end_s,
        "wall_s": round(wall, 1),
        "m0_kg": m0,
        "center_peak_K": round(peak_k, 2),
        "center_peak_t_s": round(peak_t, 1),
        "t90_s": None if t90 is None else round(t90, 1),
        "y_anchor_end": round(y_anchor_end, 4),
        "y_end": round(ys[-1], 4),
        "anchors": anchors,
        "peak_vs_anchor_K": round(peak_k - anchors["center_peak_K"], 2),
        "t90_rel_err": None if t90 is None else round(abs(t90 - anchors["t90_s"]) / anchors["t90_s"], 4),
        "yield_rel_err": round(abs(y_anchor_end - anchors["y_solid_end"]) / anchors["y_solid_end"], 4),
    }


def _verdict(reading: dict[str, Any]) -> dict[str, bool]:
    """Only the criteria this leg carries: the peak belongs to the constant-temperature envelope.

    Pinning a peak criterion here would compare two different boundary conditions; the design
    table (section 9) therefore assigns the peak to the envelope leg and ``t90``/yield to this one.
    """
    return {
        "t90_within_tol": reading["t90_rel_err"] is not None and reading["t90_rel_err"] <= TOL_T90_REL,
        "yield_within_tol": reading["yield_rel_err"] <= TOL_YIELD_REL,
    }


def _render(readings: list[dict[str, Any]], surface_peak: tuple[float, float]) -> str:
    head = (
        "| N | dt [s] | center peak [K] (t [s]) | t90 [s] | y (1000 s) | y (t_end) "
        "| peak - anchor [K] | t90 err | yield err | wall [s] |"
    )
    rule = "|---|---|---|---|---|---|---|---|---|---|"
    rows = [head, rule]
    for r in readings:
        t90 = "not reached" if r["t90_s"] is None else f"{r['t90_s']:.1f}"
        t90e = "-" if r["t90_rel_err"] is None else f"{100.0 * r['t90_rel_err']:.1f} %"
        rows.append(
            f"| {r['n_cells']} | {r['dt_s']:g} | {r['center_peak_K']:.2f} ({r['center_peak_t_s']:.0f}) "
            f"| {t90} | {r['y_anchor_end']:.4f} | {r['y_end']:.4f} | {r['peak_vs_anchor_K']:+.2f} "
            f"| {t90e} | {100.0 * r['yield_rel_err']:.1f} % | {r['wall_s']:.1f} |"
        )
    a = readings[0]["anchors"]
    lines = [
        "# Offline 1D particle - Park 2010 macro-TGA replay (688 K level)",
        "",
        "Boundary condition: **measured surface temperature** "
        f"(`{SURFACE_CSV.relative_to(REPO_ROOT).as_posix()}`, 1 s, peak "
        f"{surface_peak[0]:.1f} K @ {surface_peak[1]:.0f} s) imposed as a Dirichlet condition "
        f"(h = {DIRICHLET_H_W_M2K:.0e} W/(m2 K), emissivity 0). Not a constant-688 K envelope: "
        "the envelope's `t90` is a boundary-condition artefact, see "
        "`particle1d_park_sweep_2026-11-30.md`.",
        "",
        "Anchors (`data/reference/park_macro_tga/anchors.csv`, 688 K experiment row): "
        f"center peak {a['center_peak_K']:.2f} K @ {a['center_peak_t_s']:.1f} s, "
        f"t90 = {a['t90_s']:.1f} s (Y_solid first reaches 0.90), "
        f"y_end = {a['y_solid_end']:.3f} at the experiment's end time {a['t_end_s']:.0f} s. "
        "The `y (1000 s)` column interpolates our series at that same instant, so the yield error "
        "compares equal times; `y (t_end)` is our run's final value and is not judged.",
        "",
        *rows,
        "",
        "P0 exit criteria (`docs/design/lbm-dem-biomass-pyrolysis.md` section 9): "
        f"t90 <= {100.0 * TOL_T90_REL:.0f} %, terminal yield <= {100.0 * TOL_YIELD_REL:.0f} %. "
        "The centre peak is **not** judged on this leg: imposing the embedded thermocouple's "
        "history as a Dirichlet surface removes the surface's own exotherm, so the interior "
        "overshoot is clipped (measured below). The peak criterion is carried by the "
        "constant-688 K envelope leg, `particle1d_park_sweep_2026-11-30.md` "
        f"({TOL_PEAK_K:.0f} K band, measured -6.1 K).",
        "",
        "```text",
        *(
            f"N={r['n_cells']:>3} dt={r['dt_s']:<4g} peak={r['center_peak_K']:.2f} K "
            f"({r['peak_vs_anchor_K']:+.2f} K, not a criterion here) "
            + " ".join(f"{k}={'PASS' if v else 'FAIL'}" for k, v in _verdict(r).items())
            for r in readings
        ),
        "```",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cells", type=int, nargs="+", default=[40, 80], help="radial cell counts")
    parser.add_argument("--dt", type=float, default=1.0, help="time step [s]")
    parser.add_argument("--end", type=float, default=T_END_S, help="end time [s]")
    parser.add_argument("--no-write", action="store_true", help="print only, write no evidence file")
    args = parser.parse_args(argv)

    surface_t, surface_k = _read_curve(SURFACE_CSV)
    surface_peak = (float(surface_k.max()), float(surface_t[int(surface_k.argmax())]))

    readings = [run(n, args.dt, args.end) for n in args.cells]
    report = _render(readings, surface_peak)
    print(report)
    if not args.no_write:
        EVIDENCE.parent.mkdir(parents=True, exist_ok=True)
        EVIDENCE.with_suffix(".md").write_text(report + "\n", encoding="utf-8")
        EVIDENCE.with_suffix(".json").write_text(
            json.dumps({"readings": readings, "surface_peak": surface_peak}, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"wrote {EVIDENCE.with_suffix('.md').relative_to(REPO_ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
