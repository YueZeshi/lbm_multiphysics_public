"""Generate the ax `park5` legs (Park 2010 Table 3, model-1) at all six scan temperatures.

Base = the canonical model-3 leg of the SAME level (`configs/ax_ofcp_T{T}_paperprop.yaml`;
the 688 K level's base is `ax_ofcp_T688_paperprop_radfix.yaml`, the origin of the
family).  The only difference is the `chemicalProperties.reactions` block, the run
name and the four output paths -- every replacement is asserted to occur exactly
once and the result is shown by a comment-stripped diff, so "one variable across
the family" is demonstrated rather than claimed.  End time, geometry, initial
state, drying reaction, boundary conditions, sampling items and numerics are
inherited byte-for-byte.

WHY THIS FAMILY EXISTS
    The existing T-scan family carries Park's THREE-reaction scheme (model-3,
    Table 9).  This family carries the FIVE-reaction scheme (model-1, Table 3) --
    the first model Park lists:

        wood -> char    A=3.27e6  Ea=111700  dH=+64 kJ/kg
        wood -> tar     A=1.08e10 Ea=148000  dH=+64 kJ/kg
        wood -> gas     A=4.38e9  Ea=152700  dH=+64 kJ/kg
        tar  -> char    A=1.00e5  Ea=108000  dH=-42 kJ/kg
        tar  -> gas     A=4.28e6  Ea=108000  dH=-42 kJ/kg

    Provenance = `data/reference/park2010_kinetics.csv`
    (Park, Atreya & Baum 2010, Combustion and Flame 157:481-494, Table 3 model-1).
    Unit mass yields are READ OFF the Model-1 column of Table 2 (its governing
    equations: d(rho_a)/dt = -(k_t+k_g+k_c) rho_a and
    d(rho_c)/dt = k_c rho_a + k_c2 rho_t), not assumed.  A.c = 3.27e6 is the
    paper's "adjusted" pre-exponential; no config in this repository has ever
    carried it, i.e. model-1 has never been run here before.

    `D0_drying` is deliberately KEPT unchanged: it is the same drying mechanism in
    both families, and `moisture` initial is 0.0 at every level (Zuk Table 9
    macro-TGA is dry wood), so it is inert either way -- keeping it makes the
    model-3 -> model-1 swap the single changed variable.

Usage
    .venv/Scripts/python.exe scripts/experiments/build_park5_tscan.py           # write
    .venv/Scripts/python.exe scripts/experiments/build_park5_tscan.py --check    # verify only
"""
from __future__ import annotations

import argparse
import difflib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# canonical end times of the existing family (data/reference/park_macro_tga/README.md)
LEVELS = (633, 688, 736, 783, 831, 879)

# the model-3 leg each park5 leg is generated from.  688 K is the one level whose
# base carries the `_radfix` run name (it is the origin of the family; the
# radiation-area split itself lives in the code, not in the config text).
BASES = {T: f"ax_ofcp_T{T}_paperprop.yaml" for T in LEVELS}
BASES[688] = "ax_ofcp_T688_paperprop_radfix.yaml"

SCHEME_OLD = """\
  - name: M1_wood_to_tar
    equation: wood => tar
    rate-constant: {A: 2.0e10, b: 0.0, Ea: 147996.9}
    deltaH: 110000
    unit: mass-based
    kinetics: mass-based
  - name: M2_wood_to_intermediate
    equation: wood => intermediate
    rate-constant: {A: 2.51e7, b: 0.0, Ea: 116402.5}
    deltaH: 0
    unit: mass-based
    kinetics: mass-based
  - name: M3_intermediate_to_char_gas
    equation: intermediate => 0.65 char + 0.35 syngas
    rate-constant: {A: 1.38e10, b: 0.0, Ea: 157975.3}
    deltaH: -210000
    unit: mass-based
    kinetics: mass-based
"""

SCHEME_NEW = """\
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

AUTHOR_OLD = (
    "  author: LBM vs porousGasificationFoam macro-TGA benchmark"
    " \u2014 Park model-3 scheme"
)
AUTHOR_NEW = (
    "  author: LBM vs porousGasificationFoam macro-TGA benchmark"
    " \u2014 Park model-1 (Table 3) five-reaction scheme"
)

PATH_REPL = (
    ("    path: runs/vtk_ofcp_T{T}_paperprop", "    path: runs/vtk_ofcp_T{T}_park5"),
    ("    path: runs/ckpt_ofcp_T{T}_paperprop", "    path: runs/ckpt_ofcp_T{T}_park5"),
    ("    path: runs/snap_ofcp_T{T}_paperprop.yaml",
     "    path: runs/snap_ofcp_T{T}_park5.yaml"),
)
OUTDIR_REPL = (
    "  output_dir: runs/sampling_ofcp_T{T}_paperprop",
    "  output_dir: runs/sampling_ofcp_T{T}_park5",
)

HEADER = """\
# ax park5 (Park 2010 Table 3, model-1, FIVE reactions), temperature level {T} K.
#
# Generated by scripts/experiments/build_park5_tscan.py from
# configs/{base} -- the SAME-level canonical leg of the model-3 T-scan.
# The ONLY differences are the reactions block (model-3 -> model-1), the name and
# the four output paths, verified by a comment-stripped diff (run the builder with
# --check), not by inspection.
#
# WHY: the T-scan family carries Zuk/Park model-3 (three reactions, Table 9).
# This family is the paper's model-1 (Table 3, five reactions, unit mass yields
# taken from the Model-1 column of Table 2):
#     P1 wood -> char   A=3.27e6  Ea=111700  dH=+64 kJ/kg
#     P2 wood -> tar    A=1.08e10 Ea=148000  dH=+64 kJ/kg
#     P3 wood -> gas    A=4.38e9  Ea=152700  dH=+64 kJ/kg
#     P4 tar  -> char   A=1.00e5  Ea=108000  dH=-42 kJ/kg
#     P5 tar  -> gas    A=4.28e6  Ea=108000  dH=-42 kJ/kg
# Parameter provenance = data/reference/park2010_kinetics.csv (authoritative file
# of the paper's four schemes).  `D0_drying` is kept unchanged on purpose: it is
# the same drying mechanism in both families and `moisture` initial is 0.0 (dry
# wood, Zuk Table 9), so the scheme swap is the single changed variable.
#
# PRE-REGISTERED READING FRAME (written before the run, from the paper text):
#   * model-1's wood->char route is ~7.7x slower in pre-exponential than model-3's
#     wood->char1 route (3.27e6 vs 2.51e7) and its primaries release +64 kJ/kg
#     against model-3's +110 (wood->tar) / 0 (wood->char1) / -210 (char1->char+gas)
#     -- so BOTH the mass-loss timing and the in-particle heat release are expected
#     to move; the point of the scan is which way, per temperature.
#   * Park's own text (park2010.txt:566-573) states that secondary tar decomposition
#     "is not significant to cause the center temperature peak to exceed the
#     surface temperature as observed in the experiments".  Model-1 is the scheme
#     that HAS those two -42 kJ/kg tar reactions, so a centre hot spot that still
#     falls short here is evidence about the peak's origin, not about a missing
#     exothermic path.  The same question stands in
#     .
#
# PARAMETERS (everything except the reactions block is inherited unchanged):
#   solidCp 2400/1500/1500, solidCond 0.25/0.20/0.20, thermalDiff constant
#   1.6534391534391535e-07, eps UDF 0.7 -> 0.92, darcy 2.5e6, exchangeCoef 2.0,
#   inlet 0.01 m/s, DT 5e-3, DX 1e-3, 15900 cells, sample initial 305 K.
#
# END TIME {end:g} s is the canonical porousGasificationFoam endTime for this level
# (data/reference/park_macro_tga/README.md) -- unchanged from the model-3 leg, so
# the two schemes are compared at EVERY level.
#
"""


def body(text: str) -> list[str]:
    """Comment-stripped body: the part of the file that the solver actually reads."""
    return [ln.split("#")[0].rstrip() for ln in text.splitlines() if ln.split("#")[0].strip()]


def build(T: int) -> tuple[str, Path, str]:
    base = BASES[T]
    src = ROOT / "configs" / base
    if not src.is_file():
        raise SystemExit(f"REFUSED -- base leg is missing: {src.relative_to(ROOT)}")
    text = src.read_text(encoding="utf-8")

    # ---- run name: read whatever the base calls itself, then rename it
    m = re.search(r"^  name: (\S+)$", text, re.M)
    if m is None:
        raise SystemExit(f"[{T} K] no `  name: <run>` line in {base}")
    old_name = m.group(0)
    if text.count(old_name) != 1:
        raise SystemExit(f"[{T} K] name line occurs {text.count(old_name)} times, expected 1")
    text = text.replace(old_name, f"  name: ax_ofcp_T{T}_park5")

    # ---- author: names the scheme, so it must not keep saying model-3
    if text.count(AUTHOR_OLD) != 1:
        raise SystemExit(f"[{T} K] author line occurs {text.count(AUTHOR_OLD)} times, expected 1")
    text = text.replace(AUTHOR_OLD, AUTHOR_NEW)

    # ---- the four output paths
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

    # ---- the scheme itself: model-3 (three reactions) -> model-1 (five reactions)
    n = text.count(SCHEME_OLD)
    if n != 1:
        raise SystemExit(
            f"[{T} K] model-3 reactions block occurs {n} times, expected 1 -- the base"
            " leg is not the canonical paperprop leg this builder assumes."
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
            body(src_text), body(out), f"{tag}_model3", f"{tag}_park5", lineterm="", n=1
        )
        if not ln.startswith(("---", "+++", "@@"))
    ]
    # The console is GBK here, and the diff carries the author line's em dash: a
    # judge console must not die on its own evidence (AGENTS: 判决台 print 必须
    # GBK 可编).  Sanitising the printout cannot hide anything -- the numbers and
    # the config text on disk are unchanged, only the console rendering is.
    return [ln.encode("ascii", "replace").decode("ascii") for ln in lines]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="verify on-disk legs, write nothing")
    args = ap.parse_args()

    rc = 0
    print(f"{'leg':<16} {'base leg':<34} {'endTime':>8} {'lines':>6} {'diff':>5}  status")
    print("-" * 96)
    for T in LEVELS:
        out, src, base = build(T)
        dst = ROOT / "configs" / f"ax_ofcp_T{T}_park5.yaml"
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
            f"ax_ofcp_T{T}_park5  {base:<34} {end:>8} {len(out.splitlines()):>6}"
            f" {len(d):>5}  [{status}]"
        )

    print()
    print("NON-COMMENT DIFF (model-3 base -> park5) for the 879 K leg: the whole")
    print("physical change of this family.")
    out, src, _ = build(879)
    for ln in non_comment_diff(src.read_text(encoding="utf-8"), out, "T879"):
        print("   " + ln)
    return rc


if __name__ == "__main__":
    sys.exit(main())
