"""Generate the corrected-parameter six-temperature family (u = 0.010 m/s).

WHY
    The 2026-10-22 experiments use the *experimental* solid heat conduction and
    surface emissivity, but the shipped legs ran a constant alpha (0.25/(630*2400),
    apparent-density book) and an unsourced constant emissivity 0.6.  The owner of
    the case confirms the experimental values are
        solid thermalDiff : mixture, ``derived``  (alpha = k/(cp*rho_matrix))
        emissivity        : 0.72 -> 0.90 ramp
    so the corrected legs are a *parameter fix*, not a new knob to fit with.

WHAT
    Parent = benchmarks/park3_ax/tscan_u01_2026-10-22/ax_T{T}_u01.yaml  (u = 0.010)
    Child  = benchmark/park3_ax/tscan_corr_u01_2026-10-22/ax_T{T}_corr_u01.yaml
    Two edits only, asserted unique per template:
        1. solid thermalDiff  ``type: constant`` + value  ->  ``type: derived``
        2. radiation ``emissivity: 0.6``                  ->  ``emissivityUdf`` ramp
    Everything else (gas cp constant 1000, darcy-high + 2.5e6, Sutherland, endTime
    per temperature) is inherited verbatim, so the family differs from the
    already-run ``tscan_u01`` by exactly these two physical inputs.

Text surgery, not YAML round-trip (CONTRIBUTING.md R50): comments and layout survive.
"""

from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PARENT_DIR = ROOT / "benchmarks/park3_ax/tscan_u01_2026-10-22"
OUT_DIR = ROOT / "benchmarks/park3_ax/tscan_corr_u01_2026-10-22"

LEVELS = (633, 688, 736, 783, 831, 879)

THERMAL_DIFF_CONST = """  thermalDiff:
    type: constant
    value: 1.6534391534391534e-07 # 参考值（wood 锚定）；传输容量走 mixture
"""
THERMAL_DIFF_DERIVED = """  thermalDiff:
    type: derived # alpha = k/(cp*rho_matrix)，mixture 加权；与实验口径一致
"""
EMISSIVITY_CONST = "      emissivity: 0.6\n"
EMISSIVITY_UDF = (
    '      emissivityUdf: "0.7 + 0.22*min(max((T-450)/100,0),1)"'
    " # 实验口径：0.70 -> 0.92 斜坡\n"
)


def replace_once(text: str, old: str, new: str, what: str, level: int) -> str:
    """Replace exactly one occurrence; a silent miss would ship a wrong leg."""
    count = text.count(old)
    if count != 1:
        raise SystemExit(f"T{level}: expected exactly 1 {what} block, found {count}")
    return text.replace(old, new)


def build(level: int) -> Path:
    src = PARENT_DIR / f"ax_T{level}_u01.yaml"
    if not src.is_file():
        raise SystemExit(f"missing parent leg: {src}")
    text = src.read_text(encoding="utf-8")

    text = replace_once(text, THERMAL_DIFF_CONST, THERMAL_DIFF_DERIVED, "solid thermalDiff", level)
    text = replace_once(text, EMISSIVITY_CONST, EMISSIVITY_UDF, "emissivity", level)

    # Output dirs + snapshot + the name suffix all carry the same stem.
    stem = f"axT{level}_u01"
    n_stem = text.count(stem)
    if n_stem != 4:
        raise SystemExit(f"T{level}: expected 4 '{stem}' occurrences, found {n_stem}")
    text = text.replace(stem, f"axT{level}_corr_u01")

    name_old = f"_u01_T{level}"
    name_new = f"_corr_u01_T{level}"
    text = replace_once(text, name_old, name_new, "name suffix", level)

    dst = OUT_DIR / f"ax_T{level}_corr_u01.yaml"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dst.write_text(text, encoding="utf-8", newline="\n")
    return dst


def check(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    assert "type: derived # alpha" in text, f"{path.name}: solid alpha not derived"
    assert "emissivityUdf" in text, f"{path.name}: emissivity UDF missing"
    assert "emissivity: 0.6" not in text, f"{path.name}: constant emissivity survived"
    assert "value: 1.6534391534391534e-07" not in text, f"{path.name}: constant alpha survived"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="verify the legs on disk instead of writing")
    args = ap.parse_args()

    if args.check:
        bad = 0
        for level in LEVELS:
            path = OUT_DIR / f"ax_T{level}_corr_u01.yaml"
            if not path.is_file():
                print(f"T{level:<4} MISSING {path.name}")
                bad += 1
                continue
            try:
                check(path)
            except AssertionError as exc:
                print(f"T{level:<4} FAIL    {exc}")
                bad += 1
            else:
                print(f"T{level:<4} OK      {path.name}")
        print(f"{len(LEVELS) - bad}/{len(LEVELS)} legs OK")
        return 1 if bad else 0

    for level in LEVELS:
        path = build(level)
        check(path)
        print(f"wrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
