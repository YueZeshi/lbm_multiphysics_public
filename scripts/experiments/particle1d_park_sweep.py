"""Offline 1D particle sweep for the Park macro-TGA levels.

Role:
    Reproduces the P0 acceptance table of ``docs/design/lbm-dem-biomass-pyrolysis.md``
    §9 from the *reference* chemistry (the Park YAML, not a hard-coded copy): grid
    refinement ``N in {20, 40, 80}`` and film-coefficient sensitivity
    ``h in {100, 300, 500} W/m2K`` for one temperature level.  Writes a markdown table
    plus a JSON sidecar under ``tests/docs/experiments/`` (R68: evidence in the repo).

Callers:
    ``python scripts/experiments/particle1d_park_sweep.py --level 688 --grid both``
    (manual experiment, not a test lane; ~10 minutes on one core).

Boundary conditions (must be stated, see ``docs/design/lbm-dem-biomass-pyrolysis.md``):
    dead-skin ``T_gas = T_wall = level`` and ``h`` constant.  The reference solver's own
    ``of3d`` trajectory heats the gas as the particle dries, so its ``t90`` is not
    comparable to this run; the P0 table is an *idealised* envelope.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))


from LBM.particle1d import (  # noqa: E402
    KineticsScheme,
    Particle1D,
    Particle1DConfig,
    read_chemical_properties,
)

PARK_YAML = (
    REPO_ROOT / "configs" / "park_macro_ax_m3_688_asphere_dry_ofgeom_h300_ofalign_kt.yaml"
)

#: Experimental anchors (``data/reference/park_macro_tga/anchors.csv``), 688 K only.
ANCHORS_688 = {
    "center_peak_K": 722.0,
    "center_peak_t_s": 720.0,
    "te_Ys_090_s": 192.9,
    "y_solid_end": 0.242,
}


def _run(scheme: KineticsScheme, level: float, n_cells: int, h: float, dt: float, end: float):
    """Integrate one particle and return ``(peak_K, peak_t_s, t90_s, y_end, wall_s)``."""
    config = Particle1DConfig(
        k_s_W_mK=0.25,
        cp_s_J_kgK=2400.0,
        rho_s_kg_m3=630.0,
        n_cells=n_cells,
        emissivity=0.9,
        T_init_K=305.0,
    )
    particle = Particle1D(config, scheme, 0.0127)
    m0 = particle.state().mass_kg
    t0 = time.perf_counter()
    t = 0.0
    peak, peak_t, t90, y = 0.0, 0.0, math.nan, 1.0
    while t < end - 1e-9:
        particle.step(dt, level, h, level)
        t += dt
        state = particle.state()
        if state.T_K[0] > peak:
            peak, peak_t = state.T_K[0], t
        y = state.mass_kg / m0
        if math.isnan(t90) and y <= 0.9:
            t90 = t
    return peak, peak_t, t90, y, time.perf_counter() - t0


def _row(label: str, peak, peak_t, t90, y, wall) -> dict:
    return {
        "case": label,
        "peak_K": round(peak, 1),
        "peak_t_s": round(peak_t, 0),
        "t90_s": None if math.isnan(t90) else round(t90, 1),
        "y_end": round(y, 4),
        "wall_s": round(wall, 1),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--level", type=float, default=688.0, help="gas/wall temperature [K]")
    parser.add_argument("--grid", choices=("resolution", "film", "both"), default="both")
    parser.add_argument("--n-cells", default="20,40,80")
    parser.add_argument("--h", default="100,300,500", help="film coefficient [W/m2K]")
    parser.add_argument("--dt", type=float, default=0.5)
    parser.add_argument("--end", type=float, default=1500.0)
    parser.add_argument("--quick", action="store_true", help="one run per grid instead of three")
    parser.add_argument(
        "--out",
        default=str(REPO_ROOT / "tests" / "docs" / "experiments" / "particle1d_park_sweep_2026-11-30.md"),
    )
    args = parser.parse_args(argv)

    if not PARK_YAML.is_file():
        print(f"ERROR: missing reference case {PARK_YAML}", file=sys.stderr)
        return 2
    scheme = KineticsScheme.from_chemical_properties(read_chemical_properties(PARK_YAML))
    grids = [int(v) for v in args.n_cells.split(",")]
    films = [float(v) for v in args.h.split(",")]
    if args.quick:
        grids, films = grids[:1], films[:1]

    rows: list[dict] = []
    if args.grid in ("resolution", "both"):
        for n in grids:
            print(f"[resolution] N={n} h=300 T={args.level:g} ...", flush=True)
            rows.append(_row(f"N={n}", *_run(scheme, args.level, n, 300.0, args.dt, args.end)))
    if args.grid in ("film", "both"):
        for h in films:
            print(f"[film] N=40 h={h:g} T={args.level:g} ...", flush=True)
            rows.append(_row(f"h={h:g}", *_run(scheme, args.level, 40, h, args.dt, args.end)))

    header = "| case | center peak [K] | peak at [s] | t90 [s] | y_end | wall [s] |"
    lines = [
        f"# Offline 1D particle sweep - Park level {args.level:g} K",
        "",
        f"- date: 2026-11-30, dt={args.dt:g} s, end={args.end:g} s, "
        "boundary: dead-skin T_gas = T_wall = level, h as listed.",
        f"- chemistry: `{PARK_YAML.name}` (P0 reference), "
        "k=0.25 W/mK, cp=2400 J/kgK, rho=630 kg/m3, R=12.7 mm, eps=0.9.",
        "",
        header,
        "| --- | --- | --- | --- | --- | --- |",
    ]
    lines += [
        "| {case} | {peak_K} | {peak_t_s:.0f} | {t90_s} | {y_end} | {wall_s} |".format(**row)
        for row in rows
    ]
    if abs(args.level - 688.0) < 1e-9:
        lines += [
            "",
            "Experimental anchors (688 K, `data/reference/park_macro_tga/anchors.csv`): "
            f"center peak {ANCHORS_688['center_peak_K']:.0f} K @{ANCHORS_688['center_peak_t_s']:.0f} s, "
            f"t90 = {ANCHORS_688['te_Ys_090_s']:.1f} s, y_end = {ANCHORS_688['y_solid_end']:.3f}.",
            "The anchors are *coupled* furnace data (gas heats as the particle dries); "
            "this table is the idealised constant-temperature envelope.",
            "",
        ]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    sidecar = out.with_suffix(".json")
    sidecar.write_text(
        json.dumps({"level_K": args.level, "rows": rows}, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {out} and {sidecar}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
