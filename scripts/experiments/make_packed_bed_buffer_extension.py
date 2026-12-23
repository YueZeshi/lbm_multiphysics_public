"""Role:
    Build the 20 mm x 40 mm extended-buffer 1,070-disk case from the tracked 10 mm case.
Callers:
    Reproducible packed-bed geometry generation and long-run setup.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def shift_centers(items, shift_m: float):
    return [[float(x) + shift_m, float(y)] for x, y in items]


def shift_pair(pair, shift_m: float):
    return [float(pair[0]) + shift_m, float(pair[1]) + shift_m]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-packing", type=Path, required=True)
    ap.add_argument("--source-case", type=Path, required=True)
    ap.add_argument("--out-packing", type=Path, required=True)
    ap.add_argument("--out-case", type=Path, required=True)
    ap.add_argument("--shift-m", type=float, default=0.005)
    ap.add_argument("--width-m", type=float, default=0.02)
    a = ap.parse_args()
    if a.shift_m <= 0:
        raise ValueError("--shift-m must be positive")
    pack = json.loads(a.source_packing.read_text(encoding="utf-8"))
    case = json.loads(a.source_case.read_text(encoding="utf-8"))
    if len(pack["centers_m"]) != 1070:
        raise ValueError("source packing must contain exactly 1,070 centers")
    if case["bed"]["particle_count"] != 1070:
        raise ValueError("source case must contain exactly 1,070 particles")
    old_width = float(pack["domain_width_m"])
    expected_width = old_width + 2.0 * a.shift_m
    if abs(a.width_m - expected_width) > 1e-12:
        raise ValueError(f"width {a.width_m} does not match old width + 2*shift ({expected_width})")
    pack["centers_m"] = shift_centers(pack["centers_m"], a.shift_m)
    pack["packing"]["x_bounds_m"] = shift_pair(pack["packing"]["x_bounds_m"], a.shift_m)
    pack["bed_x_m"] = shift_pair(pack["bed_x_m"], a.shift_m)
    pack["domain_width_m"] = a.width_m
    case["basic"]["name"] = "packed_disks_2d_thermochem_1070_buffer5mm"
    case["domain"]["width_m"] = a.width_m
    case["bed"]["x_min_m"] = float(case["bed"]["x_min_m"]) + a.shift_m
    case["bed"]["x_max_m"] = float(case["bed"]["x_max_m"]) + a.shift_m
    case["bed"]["centers_m"] = shift_centers(case["bed"]["centers_m"], a.shift_m)
    case["bed"]["packing_metadata_file"] = str(a.out_packing)
    case["bed"]["packing_bounds_m"] = shift_pair(case["bed"]["packing_bounds_m"], a.shift_m)
    case["bed"]["buffer_extension_m_per_side"] = a.shift_m
    case["reporting"]["note"] = (
        "Extended-buffer case: 10 mm flow length increased by 5 mm on each side to 20 mm; "
        "the 3 mm particle bed and all physics settings are unchanged."
    )
    a.out_packing.parent.mkdir(parents=True, exist_ok=True)
    a.out_case.parent.mkdir(parents=True, exist_ok=True)
    a.out_packing.write_text(json.dumps(pack, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    a.out_case.write_text(json.dumps(case, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "out_packing": str(a.out_packing), "out_case": str(a.out_case),
        "width_m": a.width_m, "height_m": pack["domain_height_m"],
        "bed_x_m": pack["bed_x_m"], "centers": len(pack["centers_m"]),
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
