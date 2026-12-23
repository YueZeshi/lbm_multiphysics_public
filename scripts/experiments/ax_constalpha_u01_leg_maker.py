"""Build the `const-alpha` six-temperature family from the `final_u01` legs.

Role:
    The `final_u01` legs carry `thermalPropertiesSolid.thermalDiff:
    derived` (alpha = k/(cp*rhos_ref)).  This maker derives a parallel family
    that keeps every OTHER corrected knob (darcy 6e10, gas cp NASA-7, the
    0.70 -> 0.92 emissivity ramp, inlet 0.010 m/s, per-level endTime) and swaps
    only the solid diffusivity to the measured constant 1.8042328042328043e-07
    m2/s, so the two scans differ in exactly one physical knob.
Callers: operator ("constant alpha scan" request).

Usage:
    .venv/Scripts/python.exe scripts/experiments/ax_constalpha_u01_leg_maker.py
    .venv/Scripts/python.exe scripts/experiments/ax_constalpha_u01_leg_maker.py --check
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "benchmarks/park3_ax/final_u01_2026-10-22"
DST = REPO / "benchmarks/park3_ax/constalpha_u01_2026-10-22"
LEVELS = (633, 688, 736, 783, 831, 879)

# derived block as the final_u01 maker writes it (asserted unique before swap)
DERIVED = """  thermalDiff:
    type: derived # alpha = k/(cp*rhos_ref)，rhos_ref 冻结在 t=0 表观密度（Zuk Table 6 配对； 二次改）
"""
CONSTANT = """  thermalDiff:
    type: constant
    value: 1.8042328042328043e-07 # 实测配对 0.2046/(630*1800)；常数口径对照族（OF v2606 体相基准）
"""

PATH_RE = re.compile(r"(path: runs/[a-z]+_axT\d+_final_u01)|(output_dir: runs/sampling_axT\d+_final_u01)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="verify outputs are up to date")
    args = ap.parse_args()

    DST.mkdir(parents=True, exist_ok=True)
    problems: list[str] = []
    for level in LEVELS:
        src = SRC / f"ax_T{level}_final_u01.yaml"
        dst = DST / f"ax_T{level}_constalpha_u01.yaml"
        text = src.read_text(encoding="utf-8")
        if text.count(DERIVED) != 1:
            problems.append(f"T{level}: derived block not unique in {src.name}")
            continue
        out = text.replace(DERIVED, CONSTANT)
        out = out.replace(f"_final_u01_T{level}", f"_constalpha_u01_T{level}")
        out = out.replace(f"ax_T{level}_final_u01", f"ax_T{level}_constalpha_u01")
        out = PATH_RE.sub(lambda m: m.group(0).replace("_final_u01", "_constalpha_u01"), out)
        kept = "type: constant\n    value: 1.8042328042328043e-07" in out
        if not kept:
            problems.append(f"T{level}: constant block not written")
            continue
        if f"_constalpha_u01_T{level}" not in out or f"axT{level}_constalpha_u01" not in out:
            problems.append(f"T{level}: name not rewritten")
            continue
        if args.check:
            if not dst.exists() or dst.read_text(encoding="utf-8") != out:
                problems.append(f"T{level}: {dst.name} stale")
            else:
                print(f"T{level}  OK   {dst.name}")
        else:
            dst.write_text(out, encoding="utf-8", newline="\n")
            print(f"wrote {dst.relative_to(REPO)}")

    if problems:
        for p in problems:
            print(f"PROBLEM {p}")
        return 1
    if args.check:
        print(f"{len(LEVELS)}/{len(LEVELS)} legs OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
