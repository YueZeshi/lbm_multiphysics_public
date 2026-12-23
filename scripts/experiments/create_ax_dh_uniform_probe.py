"""Generate the ax darcy-high uniform-flow probe cases by text surgery.

Role: builds the case set for the two questions of -- (Q1) what is
      the largest porous resistance the ax ``darcy-high`` lane carries in a
      pyrolysis run, and how that limit scales with DT; (Q2) whether a
      1 mm biomass packed bed (Kozeny-Carman ``darcy`` ~ 1e9 m^-2) can be run.
      Every case is the Park model-3 uniform-inflow base
      ``benchmarks/park3_ax/ax_T736_park3_test1.yaml`` with ONLY the listed
      lines changed (comment-stripped diff is the contract, R50).
Callers: hand-run before ``scripts/experiments/run_ax_T736_darcy_case.py``;
         results go to docs/devlog//.md and
         .

Cases (see the manifest for the machine-readable list):
  sweep: sphere base, darcy-high, DT 5e-3, end 250 s, darcy 2e7 / 5e7
  dt-scaling: same base, darcy 2e7, DT 1e-3 (beta is proportional to DT)
  1mm bed: box bed filling the tube, eps 0.40, Kozeny-Carman darcy 1.0125e9,
           DT 5e-3 (30 s, expect blow-up) and DT 5e-5 (150 s, feasibility)

Radiation is disabled on the bed cases only: ``surfaceAreaMode:
analyticSphere`` is a sphere area model and the bed is a box.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "benchmarks/park3_ax/ax_T736_park3_test1.yaml"
OUT = ROOT / "benchmarks/park3_ax/dh_uniform_probe"

SPHERE_GEOMETRY = """geometry:
  wood_particle:
    type: sphere            # Park 25.4mm sphere centered ON the r=0 axis
    center:                 # ax sphere cross-section, z centered (OF hf/2)
    - 0
    - 0.15
    radius: 0.0127          # R = 12.7 mm (unchanged; 12.7 cells at DX=1e-3)

    volumeFraction: true
"""

BED_GEOMETRY = """geometry:
  wood_particle:
    type: box
    center: [0.0265, 0.15, 0.0]
    size: [0.053, 0.10, 0.01]     # fills the tube radius, z in 0.10..0.20
"""

# (tag, darcy, DT, endTime, geometry, radiation, exchangeSurface)
CASES = [
    ("dh_2e7_dt5m3", 2.0e7, 5.0e-3, 250.0, "sphere", True, None),
    ("dh_5e7_dt5m3", 5.0e7, 5.0e-3, 250.0, "sphere", True, None),
    ("dh_2e7_dt1m3", 2.0e7, 1.0e-3, 250.0, "sphere", True, None),
    ("bed1mm_dt5m3", 1.0125e9, 5.0e-3, 250.0, "bed", False, 3600.0),
    ("bed1mm_dt1m4", 1.0125e9, 1.0e-4, 150.0, "bed", False, 3600.0),
    ("bed1mm_dt5m5", 1.0125e9, 5.0e-5, 150.0, "bed", False, 3600.0),
    # Lane-only leg: no chemistry / no pyrolysis source, beta = 1.7e5. Isolates
    # the drag integrator from the gas-source overload.
    ("lane_only_dc1e12", 1.0e12, 5.0e-3, 20.0, "bed", False, None),
]


def main() -> None:
    text = SOURCE.read_text(encoding="utf-8")
    if SPHERE_GEOMETRY not in text:
        raise SystemExit("sphere geometry block not found verbatim in %s" % SOURCE)
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = []
    for tag, darcy, dt, end, geometry, radiation, exchange in CASES:
        case = text.replace("darcy: 6e10", "darcy: %.6g" % darcy, 1)
        case = case.replace("endTime: 800", "endTime: %.6g" % end, 1)
        case = case.replace("DT: 5.0e-3", "DT: %.6g" % dt, 1)
        case = case.replace("name: ax_T736_park3", "name: " + tag, 1)
        base = "runs/benchmarks/park3_ax/dh_uniform_probe/" + tag
        case = case.replace("runs/benchmarks/park3_ax/ax_T736_park3_v2/", base + "/")
        case = case.replace("runs/benchmarks/park3_ax/ax_T736_park3_v2/snapshot.yaml",
                            base + "/snapshot.yaml")
        changes = ["darcy", "endTime", "DT", "name", "output paths"]
        if geometry == "bed":
            case = case.replace(SPHERE_GEOMETRY, BED_GEOMETRY, 1)
            changes.append("geometry: sphere -> box bed")
        if not radiation:
            case = case.replace("  radiation: true", "  radiation: false", 1)
            changes.append("module.radiation: false")
        if exchange is not None:
            case = case.replace("exchangeSurface: 100000.0",
                                "exchangeSurface: %.6g" % exchange, 1)
            changes.append("exchangeSurface")
        target = OUT / ("ax_%s.yaml" % tag)
        target.write_text(case, encoding="utf-8", newline="\n")
        manifest.append({
            "tag": tag,
            "config": str(target.relative_to(ROOT)).replace("\\", "/"),
            "darcy_m-2": darcy,
            "DT_s": dt,
            "endTime_s": end,
            "geometry": geometry,
            "changes": changes,
        })
        print("%-28s darcy=%.4g DT=%.3g end=%g %s" % (tag, darcy, dt, end, geometry))
    (OUT / "probe_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
