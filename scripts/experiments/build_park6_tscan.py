"""Generate the ax `park6` legs (Park 2010 Table 10, "proposed", six reactions).

Base = the SAME-level `park5` leg (`configs/ax_ofcp_T{T}_park5.yaml`, Park Table 3
model-1, five reactions) -- the family this campaign just ran.  The only difference
is the `chemicalProperties.reactions` block plus the run name and the four output
paths, so park5 -> park6 is a single-variable swap and the comparison against both
park5 and the model-3 T-scan is like for like.

WHY THIS FAMILY EXISTS
    model-1's exotherm is two tar routes at -42 kJ/kg on a tar pool that is mostly
    swept out of the particle before it can decompose: the measured solid-side
    exotherm was <= 2 J against 346 J of endotherm, and no leg developed a peak.
    Table 10 moves the exotherm to `intermediate => char` at **-300 kJ/kg**, and the
    intermediate is a SOLID species that stays inside the particle -- so the budget
    is 100-200x larger and a genuine interior peak becomes possible.

        R1 wood -> tar           A=1.08e10 Ea=148000  dH=+80 kJ/kg
        R2 wood -> gas           A=4.38e9  Ea=152700  dH=+80 kJ/kg
        R3 wood -> intermediate  A=3.75e6  Ea=111700  dH=+80 kJ/kg
        R4 intermediate -> char  A=1.38e10 Ea=161000  dH=-300 kJ/kg
        R5 tar  -> char          A=1.00e5  Ea=108000  dH=-42 kJ/kg
        R6 tar  -> gas           A=4.28e6  Ea=108000  dH=-42 kJ/kg

    Provenance = `data/reference/park2010_kinetics.csv` (Park, Atreya & Baum 2010,
    Combustion and Flame 157:481-494, Table 10 "proposed").

    R6 is taken at the PUBLISHED 4.28e6, not the x0.05 = 2.14e5 that the
    `park_open_*` family carries: that calibration was fitted for a 3 mm / 45 s
    particle residence time, whereas this family is compared against the 12.7 mm
    sphere T-scan.  Using the published value also makes R5/R6 identical to
    model-1's P4/P5, so the whole park5 -> park6 change is exactly
    "five reactions -> six reactions" and nothing else.

    `D0_drying` is kept unchanged, as in park5 (`moisture` initial is 0.0 at every
    level, so it is inert either way).

PRE-REGISTERED ARITHMETIC (isothermal Arrhenius on the configs' own parameters,
computed before any park6 leg existed -- see the generated header for the table):
    the fraction of wood taking the intermediate route falls with temperature
    (~23 % at 633 K, ~14 % at 688 K, ~10 % at 736 K, ~4 % at 879 K, because R3 has
    the lowest activation energy of the three primaries), so the exotherm budget is
    LARGEST at the cold end; the net reaction heat stays endothermic at every level
    (-60 J at 633 K, -200 J at 688 K, -270 J at 736 K against a ~440-590 J sensible
    deficit), so a peak is possible but a large one is not expected.

Usage
    .venv/Scripts/python.exe scripts/experiments/build_park6_tscan.py           # write
    .venv/Scripts/python.exe scripts/experiments/build_park6_tscan.py --check    # verify only
"""
from __future__ import annotations

import argparse
import difflib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LEVELS = (633, 688, 736, 783, 831, 879)

SCHEME_OLD = """\
  # ==========================================================================
  # Park 2010 Table 3, model-1 -- the FIVE reactions (see this file's header and
  # data/reference/park2010_kinetics.csv).  Unit mass yields come from the
  # Model-1 column of Table 2, not from a fitting choice.
  # ==========================================================================
  - name: P1_wood_to_char
    equation: wood => char
    rate-constant: {A: 3.27e6, b: 0.0, Ea: 111700.0}
    deltaH: 64000.0
    unit: mass-based
    kinetics: mass-based
  - name: P2_wood_to_tar
    equation: wood => tar
    rate-constant: {A: 1.08e10, b: 0.0, Ea: 148000.0}
    deltaH: 64000.0
    unit: mass-based
    kinetics: mass-based
  - name: P3_wood_to_gas
    equation: wood => syngas
    rate-constant: {A: 4.38e9, b: 0.0, Ea: 152700.0}
    deltaH: 64000.0
    unit: mass-based
    kinetics: mass-based
  - name: P4_tar_to_char
    equation: tar => char
    rate-constant: {A: 1.00e5, b: 0.0, Ea: 108000.0}
    deltaH: -42000.0
    unit: mass-based
    kinetics: mass-based
  - name: P5_tar_to_gas
    equation: tar => syngas
    rate-constant: {A: 4.28e6, b: 0.0, Ea: 108000.0}
    deltaH: -42000.0
    unit: mass-based
    kinetics: mass-based
"""

SCHEME_NEW = """\
  # ==========================================================================
  # Park 2010 Table 10, "proposed" -- the SIX reactions (see this file's header
  # and data/reference/park2010_kinetics.csv).  R5/R6 are model-1's P4/P5 at their
  # PUBLISHED pre-exponential (4.28e6), NOT the x0.05 = 2.14e5 calibration that
  # park_open_* carries for its 3 mm / 45 s residence time: this family is
  # compared against the 12.7 mm sphere scan, so the paper's table is used
  # unchanged and the park5 -> park6 change is exactly five -> six reactions.
  # ==========================================================================
  - name: R1_wood_to_tar
    equation: wood => tar
    rate-constant: {A: 1.08e10, b: 0.0, Ea: 148000.0}
    deltaH: 80000.0
    unit: mass-based
    kinetics: mass-based
  - name: R2_wood_to_syngas
    equation: wood => syngas
    rate-constant: {A: 4.38e9, b: 0.0, Ea: 152700.0}
    deltaH: 80000.0
    unit: mass-based
    kinetics: mass-based
  - name: R3_wood_to_intermediate
    equation: wood => intermediate
    rate-constant: {A: 3.75e6, b: 0.0, Ea: 111700.0}
    deltaH: 80000.0
    unit: mass-based
    kinetics: mass-based
  - name: R4_intermediate_to_char
    equation: intermediate => char
    rate-constant: {A: 1.38e10, b: 0.0, Ea: 161000.0}
    deltaH: -300000.0
    unit: mass-based
    kinetics: mass-based
  - name: R5_tar_to_char
    equation: tar => char
    rate-constant: {A: 1.00e5, b: 0.0, Ea: 108000.0}
    deltaH: -42000.0
    unit: mass-based
    kinetics: mass-based
  - name: R6_tar_to_gas
    equation: tar => syngas
    rate-constant: {A: 4.28e6, b: 0.0, Ea: 108000.0}
    deltaH: -42000.0
    unit: mass-based
    kinetics: mass-based
"""

AUTHOR_OLD = (
    "  author: LBM vs porousGasificationFoam macro-TGA benchmark"
    " \u2014 Park model-1 (Table 3) five-reaction scheme"
)
AUTHOR_NEW = (
    "  author: LBM vs porousGasificationFoam macro-TGA benchmark"
    " \u2014 Park proposed (Table 10) six-reaction scheme"
)

PATH_REPL = (
    ("    path: runs/vtk_ofcp_T{T}_park5", "    path: runs/vtk_ofcp_T{T}_park6"),
    ("    path: runs/ckpt_ofcp_T{T}_park5", "    path: runs/ckpt_ofcp_T{T}_park6"),
    ("    path: runs/snap_ofcp_T{T}_park5.yaml", "    path: runs/snap_ofcp_T{T}_park6.yaml"),
)
OUTDIR_REPL = (
    "  output_dir: runs/sampling_ofcp_T{T}_park5",
    "  output_dir: runs/sampling_ofcp_T{T}_park6",
)

HEADER = """\
# ax park6 (Park 2010 Table 10, "proposed", SIX reactions), temperature level {T} K.
#
# Generated by scripts/experiments/build_park6_tscan.py from
# configs/{base} -- the SAME-level park5 leg (Park Table 3 model-1, five reactions).
# The ONLY differences are the reactions block (model-1 -> proposed), the name and
# the four output paths, verified by a comment-stripped diff (run the builder with
# --check), not by inspection.
#
# WHY: model-1's exotherm is two tar routes at -42 kJ/kg, and the tar is mostly
# swept out of the particle before it decomposes -- the measured solid-side exotherm
# was <= 2 J against 346 J of endotherm, and no park5 leg developed a peak
# ( 4.3).  Table 10 puts the
# exotherm on `intermediate => char` at -300 kJ/kg, and the intermediate is a SOLID
# species that stays inside the particle:
#     R1 wood -> tar           A=1.08e10 Ea=148000  dH=+80 kJ/kg
#     R2 wood -> gas           A=4.38e9  Ea=152700  dH=+80 kJ/kg
#     R3 wood -> intermediate  A=3.75e6  Ea=111700  dH=+80 kJ/kg
#     R4 intermediate -> char  A=1.38e10 Ea=161000  dH=-300 kJ/kg
#     R5 tar  -> char          A=1.00e5  Ea=108000  dH=-42 kJ/kg
#     R6 tar  -> gas           A=4.28e6  Ea=108000  dH=-42 kJ/kg
# Parameter provenance = data/reference/park2010_kinetics.csv (Table 10, proposed).
# `D0_drying` is kept unchanged (moisture initial 0.0 at every level => inert).
#
# PRE-REGISTERED ARITHMETIC (isothermal Arrhenius on these parameters, written
# before any park6 leg existed).  R3 has the LOWEST activation energy of the three
# primaries, so the intermediate route loses share as temperature rises and the
# exotherm budget is largest at the COLD end:
#     T [K]    R3 share of wood    exotherm budget (all of it decomposed)   dH_prim
#     633      ~23 %               ~372 J                                   -432 J
#     688      ~14 %               ~232 J                                   -432 J
#     736      ~10 %               ~162 J                                   -432 J
#     879       ~4 %                ~65 J                                   -432 J
# Net reaction heat therefore stays ENDOTHERMIC (-60 J at 633 K, -200 J at 688 K,
# -270 J at 736 K) against a ~440-590 J sensible deficit, so a genuine interior
# peak is possible but a large one is not expected.  Predictions, in priority
# order:
#   Q1  park6 releases far more reaction heat than park5 at every level
#       (>= 50x), so its centre must run warmer than park5's -- falsified if the
#       park6 centre is not warmer at any level.
#   Q2  the extra heat is largest at the cold end, so the park6-minus-park5 centre
#       difference must be ordered 633 > 688 > 736 > 783 > 831 > 879 K -- falsified
#       if the ordering inverts at more than one level.
#   Q3  "does it reproduce the experimental peak" is the open question: the
#       experiment wants +4.0 / +34.0 / +58.6 / +25.3 / -5.9 / -16.0 K at
#       633/688/736/783/831/879 K.  Reaching +34 K at 688 K would need the whole
#       ~232 J budget deposited faster than conduction removes it.
#   Q4  park6 must not be a no-op replay of park5: max|dTS| > 30 K somewhere.
#   Q5  if park6 reproduces a rise-peak-decay excursion (fallback >= 0.05 K in
#       scripts/experiments/park5_overheat_shape.py) at any level, then the
#       exotherm budget IS the governing quantity and the accepted-limitation
#       framing needs revisiting.
#
# END TIME {end:g} s is the same canonical porousGasificationFoam endTime as the
# park5 and model-3 legs of this level, so all three schemes are compared at every
# level on identical windows.
#
"""


def body(text: str) -> list[str]:
    """Comment-stripped body: the part of the file that the solver actually reads."""
    return [ln.split("#")[0].rstrip() for ln in text.splitlines() if ln.split("#")[0].strip()]


def build(T: int) -> tuple[str, Path, str]:
    base = f"ax_ofcp_T{T}_park5.yaml"
    src = ROOT / "configs" / base
    if not src.is_file():
        raise SystemExit(f"REFUSED -- base leg is missing: {src.relative_to(ROOT)}")
    text = src.read_text(encoding="utf-8")

    m = re.search(r"^  name: (\S+)$", text, re.M)
    if m is None:
        raise SystemExit(f"[{T} K] no `  name: <run>` line in {base}")
    old_name = m.group(0)
    if text.count(old_name) != 1:
        raise SystemExit(f"[{T} K] name line occurs {text.count(old_name)} times, expected 1")
    text = text.replace(old_name, f"  name: ax_ofcp_T{T}_park6")

    if text.count(AUTHOR_OLD) != 1:
        raise SystemExit(f"[{T} K] author line occurs {text.count(AUTHOR_OLD)} times, expected 1")
    text = text.replace(AUTHOR_OLD, AUTHOR_NEW)

    for old, new in PATH_REPL:
        old_t, new_t = old.format(T=T), new.format(T=T)
        n = text.count(old_t)
        if n != 1:
            raise SystemExit(f"[{T} K] pattern occurs {n} times, expected 1:\n{old_t!r}")
        text = text.replace(old_t, new_t)
    old_t, new_t = (s.format(T=T) for s in OUTDIR_REPL)
    n = text.count(old_t)
    if n != 1:
        raise SystemExit(f"[{T} K] pattern occurs {n} times, expected 1:\n{old_t!r}")
    text = text.replace(old_t, new_t)

    n = text.count(SCHEME_OLD)
    if n != 1:
        raise SystemExit(
            f"[{T} K] model-1 reactions block occurs {n} times, expected 1 -- the base"
            " leg is not the canonical park5 leg this builder assumes."
        )
    text = text.replace(SCHEME_OLD, SCHEME_NEW)

    lines = text.splitlines(keepends=True)
    i = next(k for k, ln in enumerate(lines) if ln.strip() and not ln.lstrip().startswith("#"))
    end = next(
        float(ln.split(":")[1].split("#")[0]) for ln in lines if ln.startswith("  endTime:")
    )
    out = "".join(HEADER.format(T=T, end=end, base=base).splitlines(keepends=True) + lines[i:])
    return out, src, base


def non_comment_diff(src_text: str, out: str, tag: str) -> list[str]:
    lines = [
        ln
        for ln in difflib.unified_diff(
            body(src_text), body(out), f"{tag}_park5", f"{tag}_park6", lineterm="", n=1
        )
        if not ln.startswith(("---", "+++", "@@"))
    ]
    # Judge console is GBK: never let it die on its own evidence.
    return [ln.encode("ascii", "replace").decode("ascii") for ln in lines]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="verify on-disk legs, write nothing")
    args = ap.parse_args()

    rc = 0
    print(f"{'leg':<16} {'base leg':<26} {'endTime':>8} {'lines':>6} {'diff':>5}  status")
    print("-" * 88)
    for T in LEVELS:
        out, src, base = build(T)
        dst = ROOT / "configs" / f"ax_ofcp_T{T}_park6.yaml"
        d = non_comment_diff(src.read_text(encoding="utf-8"), out, f"T{T}")
        end = next(
            ln.split(":")[1].split("#")[0].strip()
            for ln in out.splitlines()
            if ln.startswith("  endTime:")
        )
        if args.check:
            on_disk = dst.read_text(encoding="utf-8") if dst.is_file() else None
            ok = on_disk == out
            rc |= 0 if ok else 1
            status = "MATCHES on-disk" if ok else "STALE/ABSENT"
        else:
            dst.write_text(out, encoding="utf-8")
            status = "written"
        print(
            f"ax_ofcp_T{T}_park6  {base:<26} {end:>8} {len(out.splitlines()):>6}"
            f" {len(d):>5}  [{status}]"
        )

    print()
    print("NON-COMMENT DIFF (park5 base -> park6) for the 879 K leg: the whole")
    print("physical change of this family.")
    out, src, _ = build(879)
    for ln in non_comment_diff(src.read_text(encoding="utf-8"), out, "T879"):
        print("   " + ln)
    return rc


if __name__ == "__main__":
    sys.exit(main())
