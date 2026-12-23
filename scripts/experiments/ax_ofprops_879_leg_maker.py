"""Build the "OpenFOAM solid thermophysical properties" arm at 879 K.

Role:
    Takes `benchmarks/park3_ax/final_u01_/ax_T879_final_u01.yaml` and
    rewrites exactly one physical input: the solid species heat capacity and
    conductivity, so they reproduce the upstream OpenFOAM case
    `pjzuk/porousGasificationFoam @ a9da3e5`, `tutorials/macroTGA_879K`
    (`constant/solidThermophysicalProperties`).

    The translation is NOT the OF number verbatim: our kernel divides by the
    *apparent* density `rhos_ref` (= 630 kg/m3 for this particle), while OF's
    solid energy equation carries `K*(1-eps)` against `rho*Cp*(1-eps)` -- the
    porosity factor cancels there, so OF's effective diffusivity is
    `alpha = K/(rho*Cp)` with rho = 1050 kg/m3.  To land on the same alpha with a
    630 kg/m3 denominator we must feed the bulk-weighted conductivity:

        alpha = K_OF*(1-eps) / (630 * Cp_OF)
        wood : 0.341*0.6 = 0.2046 W/m/K, Cp 1800 -> alpha 1.804e-7 m2/s
        char : 0.156*0.6 = 0.0936 W/m/K, Cp 1054 -> alpha 1.409e-7 m2/s

    Evidence and the full parameter map:
    ``.
Callers: operator ("OF solid properties" arm); runner
    `scripts/experiments/ax_ofprops_879_runner.py`.

Usage:
    .venv/Scripts/python.exe scripts/experiments/ax_ofprops_879_leg_maker.py
    .venv/Scripts/python.exe scripts/experiments/ax_ofprops_879_leg_maker.py --check
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "benchmarks/park3_ax/final_u01_2026-10-22/ax_T879_final_u01.yaml"
OUTDIR = REPO / "benchmarks/park3_ax/ofprops_879_2026-10-22"
TAG = "ofprops"
NAME_SUFFIX = "_ofprops"

# species -> (capacity [J/kg/K], conductivity [W/m/K]), both on the bulk (630 kg/m3) basis
PROPS = {
    "wood": (1800.0, 0.2046),
    "intermediate": (1054.0, 0.0936),
    "char": (1054.0, 0.0936),
}
THERMAL_RE = re.compile(r"^(\s*)thermal:\s*\{capacity:\s*[0-9.eE+-]+,\s*conductivity:\s*[0-9.eE+-]+\}\s*$")
SPECIES_RE = re.compile(r"^    (wood|intermediate|char|moisture):\s*$")
OLD_NOTE = "type: derived               # α(T) = κ_eff(T)/(ρ·cp)，runtime 求值 + 子循环自动武装"


def build(text: str, name: str) -> str:
    """Rewrite the three solid thermals, the name and the four output paths."""
    out = []
    species = None
    hits: dict[str, int] = {}
    for line in text.splitlines():
        m = SPECIES_RE.match(line)
        if m:
            species = m.group(1)
        elif species in PROPS and THERMAL_RE.match(line):
            indent = THERMAL_RE.match(line).group(1)
            cap, cond = PROPS[species]
            line = f"{indent}thermal: {{capacity: {cap:g}, conductivity: {cond:.4f}}}"
            hits[species] = hits.get(species, 0) + 1
        out.append(line)
    if set(hits) != set(PROPS) or any(v != 1 for v in hits.values()):
        raise SystemExit(f"expected one thermal line per species, got {hits}")
    text = "\n".join(out) + "\n"

    def once(old: str, new: str) -> str:
        n = text.count(old)
        if n != 1:
            raise SystemExit(f"expected exactly one hit, got {n}: {old!r}")
        return text.replace(old, new)

    text = once("  name: park_macro_ax_m3_T879_asphere_dry_ofgeom_h300_final_u01_T879",
                f"  name: park_macro_ax_m3_T879_asphere_dry_ofgeom_h300_final_u01_T879{NAME_SUFFIX}")
    text = once("    path: runs/vtk_axT879_final_u01\n", f"    path: runs/vtk_axT879_{TAG}\n")
    text = once("    path: runs/ckpt_axT879_final_u01\n", f"    path: runs/ckpt_axT879_{TAG}\n")
    text = once("    path: runs/snap_axT879_final_u01.yaml\n",
                f"    path: runs/snap_axT879_{TAG}.yaml\n")
    text = once("  output_dir: runs/sampling_axT879_final_u01\n",
                "  output_dir: runs/sampling_axT879_ofprops\n")
    text = once(OLD_NOTE,
                "type: derived               # α(T) = κ_eff(T)/(ρ·cp)，runtime 求值 + 子循环自动武装\n"
                "# [ofprops 2026-10-22] 固相 k/cp 换成上游 OF macroTGA_879K 的配对值（bulk 口径）：\n"
                "#   wood 0.2046 = 0.341*(1-0.4), cp 1800;  intermediate/char 0.0936 = 0.156*(1-0.4), cp 1054\n"
                "#   分母仍是 rhos_ref=630（表观），故 α = 1.804e-7 / 1.409e-7，与 OF 的 K/(rho*Cp) 逐位一致。\n"
                "#   OF 字典与映射见 tests/docs/experiments/of_v2606_macroTGA_parameter_map_2026-10-22.md。")
    return text


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="verify the leg on disk, do not write")
    args = ap.parse_args()

    out = OUTDIR / "ax_T879_ofprops.yaml"
    if args.check:
        if not out.exists():
            print(f"MISSING {out.relative_to(REPO)}")
            return 1
        want = build(BASE.read_text(encoding="utf-8"), "x")
        got = out.read_text(encoding="utf-8")
        if want != got:
            print("STALE: on-disk leg differs from what the maker would write")
            return 1
        print(f"OK {out.relative_to(REPO)} ({len(got.splitlines())} lines)")
        return 0

    OUTDIR.mkdir(parents=True, exist_ok=True)
    text = build(BASE.read_text(encoding="utf-8"), "x")
    out.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {out.relative_to(REPO)} ({len(text.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
