"""Generate the park6 3D caliber A/B arms (eps x pyroMassSourceEnthalpy).

Role:
    Write the four 30 s 3D arms at 879 K that separate the two books the 3D side
    used to run with switched OFF while the ax reference runs them ON:

    ``basic.fluidCapacityVolumetric``    ax: rho_g*cp_g*phi (per pore volume)
    ``basic.pyroMassSourceEnthalpy``     ax: volatiles leave at the solid temperature

    Every arm is generated from ONE parent config by line surgery (R50: never
    round-trip YAML), and every arm owns its own ``vtk``/``checkpoint``/
    ``snapshot``/``sampling.output_dir`` tree under ``runs/park6_ab_caliber/``.
    That isolation is not cosmetic: the first draft of this A/B reused the
    parent's paths, so two arms wrote the same sampling CSVs and the second arm
    would have erased the first one's trace (and the arms shared the archived
    150 s leg's checkpoint directory).

Callers:
    ``python scripts/experiments/make_park6_caliber_arms.py [--write]``
    Without ``--write`` it only prints what it would change (dry run).

Exit codes:
    0  configs written (or dry run printed)
    1  a marker line was not found in the parent config
"""
from __future__ import annotations

import argparse
import pathlib
import re

PARENT = pathlib.Path(
    "configs/park6_3d_2026-11-01/variants/"
    "T879_park6_3d_end150_dar1e07_axial150_gas_capd_chunked.yaml"
)
OUT_DIR = pathlib.Path("configs/park6_3d_2026-11-01/variants")
RUN_ROOT = "runs/park6_ab_caliber"
END_TIME = "30.0"
CKPT_INTERVAL = "15.0"

#: (arm tag, fluidCapacityVolumetric, pyroMassSourceEnthalpy)
ARMS = (
    ("epsOFF_enthOFF", False, False),  # the pre-fix caliber: must reproduce the archive
    ("epsON_enthOFF", True, False),
    ("epsOFF_enthON", False, True),
    ("epsON_enthON", True, True),  # the full ax caliber
)


def rewrite(parent_text: str, tag: str, eps: bool, enth: bool) -> str:
    """Return the arm's config text (LF, utf-8) built from ``parent_text``."""
    lines = parent_text.splitlines()
    out: list[str] = []
    seen = {"name": False, "eps": False, "enth": False, "end": False, "paths": 0}

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("name: park3_T879_park6_3d_axial150_gas_capd"):
            out.append(f"  name: park6_T879_3d_ab_{tag}")
            # A YAML COMMENT, not `basic.note`: the loader only knows its declared
            # basic keys (R16), so a `note` key warns on every run.
            out.append(
                f"  # caliber A/B arm {tag} at 879 K, endTime {END_TIME} s, 53 mm open box. "
                "fluidCapacityVolumetric="
                + ("true" if eps else "false")
                + ", pyroMassSourceEnthalpy="
                + ("true" if enth else "false")
                + ". The ax reference (park6_ax_dar1e7_2026-11-02/"
                "T879_park6_dar1e7_e150_narrow.yaml) runs BOTH books ON, so "
                "epsON_enthON is the same-caliber arm."
            )
            seen["name"] = True
            continue
        if stripped.startswith("fluidCapacityVolumetric:"):
            out.append(f"  fluidCapacityVolumetric: {'true' if eps else 'false'}")
            out.append(f"  pyroMassSourceEnthalpy: {'true' if enth else 'false'}")
            seen["eps"] = True
            seen["enth"] = True
            continue
        if stripped.startswith("pyroMassSourceEnthalpy:"):  # never duplicate the key
            continue
        if stripped.startswith("endTime:"):
            out.append(f"  endTime: {END_TIME}")
            seen["end"] = True
            continue
        if stripped.startswith("interval: 8.0"):
            out.append(f"    interval: {CKPT_INTERVAL}  # 30 s leg, two banked checkpoints")
            continue
        if "runs/park6_3d_2026-11-01_axial150_chunked/park6_T879_3d/" in stripped:
            out.append(
                re.sub(
                    r"runs/park6_3d_2026-11-01_axial150_chunked/park6_T879_3d",
                    f"{RUN_ROOT}/{tag}",
                    line,
                )
            )
            seen["paths"] += 1
            continue
        out.append(line)

    missing = [k for k, v in seen.items() if not v]
    if missing:
        raise SystemExit(f"{PARENT}: markers not found: {missing}")
    if seen["paths"] != 4:
        raise SystemExit(f"{PARENT}: expected 4 output paths, rewrote {seen['paths']}")
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="write the files (default: dry run)")
    args = ap.parse_args()

    parent_text = PARENT.read_text(encoding="utf-8")
    for tag, eps, enth in ARMS:
        text = rewrite(parent_text, tag, eps, enth)
        target = OUT_DIR / f"T879_ab_{tag}_30s.yaml"
        if args.write:
            target.write_text(text, encoding="utf-8", newline="\n")
        print(f"{'wrote' if args.write else 'would write'} {target}")
        for line in text.splitlines():
            if line.strip().startswith(("fluidCapacityVolumetric:", "pyroMassSourceEnthalpy:", "endTime:")):
                print("   ", line.strip())
            if line.strip().startswith("path:") or line.strip().startswith("output_dir:"):
                print("   ", line.strip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
