"""Generate the "all-corrected" six-temperature family (u = 0.010 m/s).

WHY
    Three parameter口径 were wrong in the shipped legs and are corrected here in
    one consistent set (owner ruling, m01722 / m01872):
        gas cp          : NASA-7 (already the HEAD base config)
        solid thermalDiff: mixture/derived  (alpha = k/(cp*rhos_ref), rhos_ref = t=0 apparent density)
        surface emissivity: eps(T) ramp 0.7 -> 0.92  (Park Table 7 + Eq.15)
    plus the two case-level choices already agreed:
        darcy-high coefficient: 6.0e10 m^-2   (was 2.5e6)
        inlet velocity        : 0.010 m/s     (already the u01 value)

WHAT
    Parent = configs/park_macro_ax_m3_T736_asphere_dry_ofgeom_h300_kt_ngs_dh_nb.yaml
             (HEAD; carries NASA-7 gas cp, Sutherland, darcy-high lane, gasState)
    Child  = benchmarks/park3_ax/final_u01_/ax_T{T}_final_u01.yaml
    Seven asserted-unique edits per level: darcy, solid alpha, emissivity, inlet
    velocity, the two wall/inlet set-points + Tambient, endTime, identity/paths.

Text surgery, not YAML round-trip (CONTRIBUTING.md R50).
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PARENT = ROOT / "configs/park_macro_ax_m3_T736_asphere_dry_ofgeom_h300_kt_ngs_dh_nb.yaml"
OUT_DIR = ROOT / "benchmarks/park3_ax/final_u01_2026-10-22"

BASELINE_T = 736
# OF windows from the earlier sweep so all temperatures share a clock.
END_TIME = {633: 1500.0, 688: 1200.0, 736: 800.0, 783: 800.0, 831: 600.0, 879: 500.0}

SOLID_CONST = """  thermalDiff:
    type: constant
    value: 1.8042328042328043e-07 # 参考值（wood 锚定）；OF v2606 配对 = 0.2046/(1800*630)；传输容量走 mixture
"""
SOLID_DERIVED = """  thermalDiff:
    type: derived # alpha = k/(cp*rhos_ref)，rhos_ref 冻结在 t=0 表观密度（Zuk Table 6 配对； 二次改）
"""
EMIS_CONST = "      emissivity: 0.6\n"
EMIS_UDF = (
    '      emissivityUdf: "0.7 + 0.22*min(max((T-450)/100,0),1)"'
    " # 实验口径：eps 0.70 -> 0.92（Park Table 7 + Eq.15）\n"
)
VELOCITY_OLD = """      velocity:
      - 0.0
      - 0.005
"""
VELOCITY_NEW = """      velocity:
      - 0.0
      - 0.010
"""


INLET_COMMENT_RE = re.compile(
    r"(      # units: si ⇒ 本腿入口物理速度 0\.005 m/s.*?)(?=\n      velocity:)", re.S
)
INLET_COMMENT_NEW = (
    "      # units: si ⇒ 本腿入口物理速度 0.010 m/s"
    "（DX=0.001, DT=0.005 ⇒ loader 换算 u_lu = u·dt/dx = 0.050）.\n"
    "      # 0.010 m/s = 实测入口风速（Zuk 2022 Table 10）：本族按 P7 忠实化落地，"
    "父腿只有它的一半 0.005 m/s。"
)


def sub_once(text: str, old: str, new: str, what: str, level: int, count: int = 1) -> str:
    n = text.count(old)
    if n != count:
        raise SystemExit(f"T{level}: expected {count} {what}, found {n}")
    return text.replace(old, new)


def build(level: int) -> Path:
    text = PARENT.read_text(encoding="utf-8")
    T = f"{level}.0"

    text = sub_once(text, "      darcy: 2.5e6\n", "      darcy: 6.0e10\n", "darcy line", level)
    text = sub_once(text, SOLID_CONST, SOLID_DERIVED, "solid thermalDiff block", level)
    text = sub_once(text, EMIS_CONST, EMIS_UDF, "constant emissivity", level)
    text = sub_once(text, VELOCITY_OLD, VELOCITY_NEW, "inlet velocity block", level)
    m = INLET_COMMENT_RE.search(text)
    if m is None:
        raise SystemExit(f"T{level}: R52/R55 — the inlet comment block still says 0.005 m/s")
    text = text[: m.start(1)] + INLET_COMMENT_NEW + text[m.end(1):]
    text = sub_once(text, "value: 736.0\n", f"value: {T}\n", "wall/inlet set-point", level, count=2)
    text = sub_once(text, "Tambient: 736.0", f"Tambient: {T}", "Tambient", level)
    text = sub_once(text, "endTime: 800.0", f"endTime: {END_TIME[level]:g}",
                    "endTime", level)

    old_name = "park_macro_ax_m3_T736_asphere_dry_ofgeom_h300_kt_ngs_dh_nb_suth_nasa7"
    new_name = f"park_macro_ax_m3_T{level}_asphere_dry_ofgeom_h300_final_u01_T{level}"
    text = sub_once(text, f"name: {old_name}", f"name: {new_name}", "basic.name", level)

    rewrites = (
        (re.compile(r"^(\s*)path: runs/vtk_\S+$", re.M), r"\1path: runs/vtk_axT" + str(level) + "_final_u01"),
        (re.compile(r"^(\s*)path: runs/ckpt_\S+$", re.M), r"\1path: runs/ckpt_axT" + str(level) + "_final_u01"),
        (re.compile(r"^(\s*)path: runs/snap_\S+$", re.M),
         r"\1path: runs/snap_axT" + str(level) + "_final_u01.yaml"),
        (re.compile(r"^(\s*)output_dir: runs/sampling_\S+$", re.M),
         r"\1output_dir: runs/sampling_axT" + str(level) + "_final_u01"),
    )
    for pattern, repl in rewrites:
        text, n = pattern.subn(repl, text)
        if n != 1:
            raise SystemExit(f"T{level}: expected 1 {pattern.pattern!r} line, rewrote {n}")

    dst = OUT_DIR / f"ax_T{level}_final_u01.yaml"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dst.write_text(text, encoding="utf-8", newline="\n")
    return dst


def check(path: Path, level: int) -> None:
    text = path.read_text(encoding="utf-8")
    assert "darcy: 6.0e10" in text, "darcy not 6e10"
    assert "type: derived # alpha = k/(cp*rhos_ref)" in text, "solid alpha not derived"
    assert "emissivityUdf" in text and "emissivity: 0.6" not in text, "emissivity not UDF"
    assert "- 0.010" in text, "inlet not 0.010"
    assert "本腿入口物理速度 0.005 m/s" not in text, "stale inlet comment (R52)"
    assert f"endTime: {END_TIME[level]:g}" in text, "endTime wrong"
    assert "type: NASA7" in text, "gas cp not NASA-7"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    if args.check:
        bad = 0
        for level in END_TIME:
            path = OUT_DIR / f"ax_T{level}_final_u01.yaml"
            try:
                if not path.is_file():
                    raise AssertionError("missing")
                check(path, level)
            except AssertionError as exc:
                print(f"T{level:<4} FAIL {exc}")
                bad += 1
            else:
                print(f"T{level:<4} OK   {path.name}")
        print(f"{len(END_TIME) - bad}/{len(END_TIME)} legs OK")
        return 1 if bad else 0

    for level in END_TIME:
        path = build(level)
        check(path, level)
        print(f"wrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
