#!/usr/bin/env python3
"""Check whether the late-time rho-consistent species inventory gap equals the
mass-fraction normalization deficit (1 - sum_i Y_i)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", required=True, type=Path, help="JSON produced by audit_species_density_gap.py")
    ap.add_argument("--out", type=Path, help="optional JSON output path")
    args = ap.parse_args()

    data = json.loads(args.audit.read_text(encoding="utf-8-sig"))
    gap = float(data["gap_pct_last"])
    sum_y = float(data["mass_fraction_sum_last"])
    norm_deficit = (1.0 - sum_y) * 100.0
    result = {
        "gap_pct_last": gap,
        "mass_fraction_sum_last": sum_y,
        "normalization_deficit_pct": norm_deficit,
        "residual_after_renormalization_pct": gap - norm_deficit,
        "inlet_composition": float(data["inlet_composition"]),
        "outlet_composition": float(data["outlet_composition"]),
        "note": "Diagnostic identity on the terminal frame; does not assert full species conservation.",
    }
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
