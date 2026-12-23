"""Build the alpha-basis A/B pair at 879 K: solid thermalDiff constant vs derived.

Role:
    Two legs that differ in exactly one physical knob — thermalPropertiesSolid
    .thermalDiff: `constant 1.6534e-7` vs `derived` (alpha = k/(cp*rhos)) — on a
    base of darcy 1e10 + constant gas cp.  Because derived evaluates to the same
    1.6534e-7 while the solid is pure wood and only grows (+28 %) once charring
    lowers cp, the pair must agree early and separate late; that is the claim
    this A/B exists to test.
Callers: the operator (2026-10-22 solid-conduction investigation).

Usage:
    .venv/Scripts/python.exe scripts/experiments/ax_alpha_ab_879_leg_maker.py [--check]
"""

from __future__ import annotations

import argparse
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PARENT = REPO / "benchmarks/park3_ax/tscan_u01_2026-10-22/ax_T879_u01.yaml"
OUTDIR = REPO / "benchmarks/park3_ax/alpha_ab_879_2026-10-22"

CONST_ALPHA = """  thermalDiff:
    type: constant
    value: 1.6534391534391534e-07 # 参考值（wood 锚定）；传输容量走 mixture
"""

DERIVED_ALPHA = """  thermalDiff:
    type: derived               # alpha = k/(cp*rhos)，rhos = 表观密度（与源项容量同底）
"""

LEGS = {
    "alpha_const": ("const", None),
    "alpha_derived": ("derived", DERIVED_ALPHA),
}


def render(text: str, tag: str, derived_block: str | None) -> str:
    assert text.count("value: 1.6534391534391534e-07") == 1
    assert "darcy: 2.5e6" in text, "parent is expected to carry darcy 2.5e6"
    assert "type: constant\n    value: 1000" in text, "parent is expected to carry const cp 1000"

    out = text
    out = out.replace("darcy: 2.5e6", "darcy: 1.0e10   # A/B base: Zuk D_c scaled x4000 from 2.5e6")
    out = out.replace("endTime: 500.0", "endTime: 300.0          # A/B window: early=identical, late=derived")
    if derived_block is not None:
        assert out.count(CONST_ALPHA) == 1, "solid thermalDiff block not found verbatim"
        out = out.replace(CONST_ALPHA, derived_block)

    out = out.replace("name: park_macro_ax_m3_T879_asphere_dry_ofgeom_h300_kt_ngs_dh_nb_suth_u01",
                      f"name: park_macro_ax_m3_T879_alpha_ab_{tag}")
    for stem in ("vtk", "ckpt", "snap"):
        out = out.replace(f"path: runs/{stem}_axT879_u01", f"path: runs/{stem}_axT879_alpha_ab_{tag}")
    out = out.replace("output_dir: runs/sampling_axT879_u01", f"output_dir: runs/sampling_axT879_alpha_ab_{tag}")
    assert f"runs/sampling_axT879_alpha_ab_{tag}" in out
    assert "darcy: 1.0e10" in out and "endTime: 300.0" in out
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="verify the tree already matches")
    args = ap.parse_args()

    parent = PARENT.read_text(encoding="utf-8")
    OUTDIR.mkdir(parents=True, exist_ok=True)
    bad = 0
    for tag, (kind, block) in LEGS.items():
        dst = OUTDIR / f"ax_T879_dc1e10_alpha_{'const' if kind == 'const' else 'derived'}.yaml"
        text = render(parent, tag, block)
        if args.check:
            ok = dst.is_file() and dst.read_text(encoding="utf-8") == text
            print(f"{dst.name:44s} {'OK' if ok else 'MISMATCH'}")
            bad += 0 if ok else 1
            continue
        dst.write_text(text, encoding="utf-8", newline="\n")
        print("wrote", dst.relative_to(REPO))

    if args.check:
        print(f"{len(LEGS) - bad}/{len(LEGS)} legs OK")
        return 1 if bad else 0

    from LBM.config import load_config

    for dst in sorted(OUTDIR.glob("*.yaml")):
        cfg = load_config(str(dst))
        solid = cfg["thermalPropertiesSolid"]["thermalDiff"]["type"]
        print(f"{dst.name:44s} darcy={cfg['initialCondition']['solid']['particle']['darcy']:g} "
              f"solidDiff={solid} gasCp={cfg['thermalPropertiesFluid']['capacity']} "
              f"endTime={cfg['timeControl']['endTime']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
