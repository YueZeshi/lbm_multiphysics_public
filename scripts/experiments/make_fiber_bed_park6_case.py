"""Role:
    Build a 40-mesh fibre-like (capsule-chain) Park6 bed: packing JSON, case request and manifest.
Callers:
    manual only -- `.venv/bin/python scripts/experiments/make_fiber_bed_park6_case.py`.

The solver's solid field is a mask, so a capsule is emitted as a chain of overlapping
sub-disks (spacing r/2) along its axis: the union is the capsule to O(spacing^2) and no
kernel change is needed.  `bed.particle_count` therefore counts sub-disks, and the packing
JSON records the true capsule list (centers/angles/aspect) plus the analytic capsule area
fraction next to the realised chain occupancy.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from capsule_cutcell import capsule_union_volume_fraction
from random_capsule_rsa import capsule_area, capsule_half_segment, random_sequential_adsorption_capsules

ROOT = Path(__file__).resolve().parents[2]
BASE_CASE = ROOT / "configs/packed_disks_2d_20x40mm_bed3mm_200um_porosity050_ramp500to1000_20Kmin_20261207.json"
BASE_PARK6 = Path("/data/yuezeshi/lbm_multiphysics/runs/packed_disks_2d_thermochem_200um_phi50_park6_table10_20261210/provenance/park6_manifest.json")


def _chain(centers: np.ndarray, angles: np.ndarray, radius: float, aspect: float, spacing_factor: float) -> np.ndarray:
    half = capsule_half_segment(radius, aspect)
    spacing = radius * spacing_factor
    out = []
    for (cx, cy), theta in zip(centers, angles):
        ux, uy = math.cos(theta), math.sin(theta)
        n = max(1, int(math.ceil(2 * half / spacing)))
        for k in range(n + 1):
            s = -half + 2 * half * k / n if n else 0.0
            out.append((cx + s * ux, cy + s * uy))
    return np.asarray(out, dtype=np.float64)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--diameter-um", type=float, default=380.0, help="40 mesh sieve width")
    p.add_argument("--aspect", type=float, default=5.0, help="total length / width")
    p.add_argument("--fiber-length-mm", type=float, default=None,
                   help="fibre length in mm; overrides --aspect as length/diameter")
    p.add_argument("--bed-x-mm", default=None,
                   help="bed x range 'x0,x1' in mm; default keeps the source case bed")
    p.add_argument("--buffer-y-mm", type=float, default=0.0,
                   help="gas buffer at each end of the bed along y to keep boundaries away")
    p.add_argument("--inlet-buffer-mm", type=float, default=0.0,
                   help="extra gas buffer before the inlet and after the outlet (x direction)")
    p.add_argument("--seed", type=int, default=20261217)
    p.add_argument("--attempts", type=int, default=2_000_000)
    p.add_argument("--stall-attempts", type=int, default=20000)
    p.add_argument("--spacing-factor", type=float, default=0.5, help="sub-disk spacing / radius")
    p.add_argument("--out-run", default="runs/packed_disks_2d_thermochem_380um_ar5_fiber_park6_20261217")
    p.add_argument("--write", action="store_true", help="write the three config files")
    a = p.parse_args()

    case = json.loads(BASE_CASE.read_text(encoding="utf-8"))
    park6 = json.loads(BASE_PARK6.read_text(encoding="utf-8"))
    width = float(case["domain"]["width_m"]); height = float(case["domain"]["height_m"])
    bed_height = height
    buffer = a.buffer_y_mm * 1e-3
    if buffer:
        height = bed_height + 2 * buffer
        case["domain"]["height_m"] = height
    x0, x1 = float(case["bed"]["x_min_m"]), float(case["bed"]["x_max_m"])
    if a.bed_x_mm:
        x0, x1 = (float(v) * 1e-3 for v in a.bed_x_mm.split(","))
    if a.inlet_buffer_mm:
        inlet_buffer = a.inlet_buffer_mm * 1e-3
        span = x1 - x0
        x0, x1 = inlet_buffer, inlet_buffer + span
        width = x1 + inlet_buffer
        case["domain"]["width_m"] = width
    case["bed"]["x_min_m"], case["bed"]["x_max_m"] = x0, x1
    case["bed"]["packing_bounds_m"] = [x0, x1]
    diameter = a.diameter_um * 1e-6; radius = diameter / 2
    aspect = a.fiber_length_mm * 1e-3 / diameter if a.fiber_length_mm else a.aspect
    centers, angles, meta = random_sequential_adsorption_capsules(
        x1 - x0, bed_height, radius, aspect, a.attempts, a.seed, wall_contact=True,
        stall_attempts=a.stall_attempts)
    centers = centers + np.array([x0, buffer])
    chain = _chain(centers, angles, radius, aspect, a.spacing_factor)
    chain = chain[(chain[:, 0] >= radius) & (chain[:, 0] <= width - radius)
                  & (chain[:, 1] >= radius) & (chain[:, 1] <= height - radius)]
    capsule_fraction = meta["realized_projected_fraction"]
    nx, ny = round(width / case["domain"]["dx_m"]), round(height / case["domain"]["dx_m"])
    occupancy = capsule_union_volume_fraction(nx, ny, case["domain"]["dx_m"], centers, angles,
                                              capsule_half_segment(radius, aspect), radius)
    dx = case["domain"]["dx_m"]
    i0c, i1c = round(x0 / dx), round(x1 / dx)
    j0c, j1c = round(buffer / dx) + 1, round((buffer + bed_height) / dx) - 1
    chain_fraction = float(np.asarray(occupancy)[i0c:i1c, j0c:j1c].mean())
    print(json.dumps({"fibers": meta["count"], "capsule_fraction": capsule_fraction,
                      "chain_subdisks": len(chain), "chain_union_fraction": chain_fraction,
                      "aspect": aspect, "fiber_length_mm": aspect * diameter * 1e3,
                      "bed_mm": [(x1 - x0) * 1e3, bed_height * 1e3], "domain_mm": [width * 1e3, height * 1e3]}, indent=2), flush=True)

    stem = f"fiber_bed_d{a.diameter_um:g}um_L{aspect * diameter * 1e3:g}mm_bed{(x1 - x0) * 1e3:g}mm_seed{a.seed}"
    if buffer:
        stem += f"_buf{buffer * 1e3:g}mm"
    if a.inlet_buffer_mm:
        stem += f"_inbuf{a.inlet_buffer_mm:g}mm"
    packing_path = ROOT / "configs" / f"{stem}_packing.json"
    case_path = ROOT / "configs" / f"{stem}_case.json"
    manifest_path = ROOT / "configs" / f"{stem}_park6.json"
    packing = {
        "schema": "capsule-chain-packing-v1",
        "shape": "capsule_chain",
        "centers_m": chain.tolist(),
        "capsule_centers_m": centers.tolist(),
        "capsule_angles_rad": angles.tolist(),
        "aspect_ratio": aspect,
        "diameter_m": diameter,
        "bed_x_m": [x0, x1],
        "bed_y_m": [buffer, buffer + bed_height],
        "domain_width_m": width,
        "domain_height_m": height,
        "dx_m": case["domain"]["dx_m"], "dt_s": case["domain"]["dt_s"],
        "geometry_mode": "tube-wall",
        "wall_temperature_K": case["thermal"]["wall_temperature_K"],
        "wall_clearance_cells": 0,
        "solid_volume_fraction_inside_particle_envelope": case["bed"]["solid_volume_fraction_inside_envelope"],
        "seed": a.seed,
        "packing": dict(meta, count=len(chain), capsule_count=meta["count"],
                        analytic_capsule_fraction=capsule_fraction,
                        chain_union_fraction=chain_fraction,
                        subdisk_spacing_factor=a.spacing_factor,
                        note="count is the sub-disk chain length the solver sees; capsule_count is the fibre count"),
    }
    case["bed"].update({"particle_count": len(chain), "particle_diameter_m": diameter,
                        "packing_seed": a.seed, "packing_metadata_file": str(packing_path.relative_to(ROOT)),
                        "realized_projected_fraction": chain_fraction,
                        "minimum_surface_gap_m": 0.0, "packing_attempts": meta["attempts"]})
    case["bed"].pop("centers_m", None)
    case["reporting"]["note"] = (
        f"40-mesh fibre-like bed: capsule width {a.diameter_um:g} um, length {aspect * diameter * 1e3:g} mm, "
        f"sub-disk chain. This case file is a provenance request, not a production LBM YAML.")
    park6.update({"source_case": str(case_path.relative_to(ROOT)),
                  "source_packing": str(packing_path.relative_to(ROOT))})
    park6["domain"]["height_m"] = height
    park6["domain"]["width_m"] = width
    park6["bed"].update({"x_min_m": x0, "x_max_m": x1,
                         "particle_count": len(chain), "particle_diameter_m": diameter,
                         "packing_seed": a.seed, "packing_metadata_file": str(packing_path.relative_to(ROOT)),
                         "packing_bounds_m": list(case["bed"]["packing_bounds_m"]),
                         "note": "Fibre-like capsule-chain bed; centres are overlapping sub-disks of capsules."})
    park6["reporting"]["output_directory"] = a.out_run
    park6["reporting"]["note"] = "40-mesh fibre-like morphology study; capsule chains, not a production model-3 case."
    if a.write:
        for path, payload in ((packing_path, packing), (case_path, case), (manifest_path, park6)):
            path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
            print("wrote", path, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
