"""Generate constant-emissivity legs from the final_u01 family (text surgery, R50).

Role:
    The `final_u01` family carries the Park Table 7 emissivity ramp (0.70 -> 0.92,
    `emissivityUdf`).  This maker replaces it with a single constant emissivity so the
    value can be fitted against the Park experiment, and then be reused for the whole
    six-temperature scan.  Every replacement asserts it matched exactly once, and the
    script also rewrites the four output paths so a fit leg can never overwrite the
    family it was derived from (that mistake already cost one run, 2026-10-23).

    Legs land in ``benchmarks/park3_ax/epsfit_2026-10-23/ax_T{T}_epsfit_e{eps}.yaml``.
Callers:
    scripts/experiments/ax_epsfit_runner.py; ``--check`` in CI-ish reruns.
    Run: python scripts/experiments/ax_epsfit_leg_maker.py --eps 0.65 --levels 879
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BASE_DIR = REPO / "benchmarks/park3_ax/final_u01_2026-10-22"
OUT_DIR = REPO / "benchmarks/park3_ax/epsfit_2026-10-23"
LEVELS = (879, 831, 783, 736, 688, 633)

UDF_RE = re.compile(r'emissivityUdf: "[^"]*"[^\n]*\n')


def replace_once(text: str, old: str, new: str) -> str:
    count = text.count(old)
    if count != 1:
        raise SystemExit(f"expected exactly one {old!r}, found {count}")
    return text.replace(old, new)


def leg_name(level: int, eps: float) -> str:
    return f"ax_T{level}_epsfit_e{eps:.2f}"


def build(base: str, level: int, eps: float) -> tuple[str, str]:
    name = leg_name(level, eps)
    text, n = UDF_RE.subn(
        f"emissivity: {eps:.2f}                        # fitted constant（Park 表格口径的单一等效值）\n",
        base,
    )
    if n != 1:
        raise SystemExit(f"expected exactly one emissivityUdf line, found {n}")
    text = replace_once(
        text,
        f"  name: park_macro_ax_m3_T{level}_asphere_dry_ofgeom_h300_final_u01_T{level}",
        f"  name: park_macro_ax_m3_T{level}_asphere_dry_ofgeom_h300_{name}",
    )
    for kind, suffix in (("vtk", ""), ("ckpt", ""), ("snap", ".yaml")):
        text = replace_once(
            text,
            f"    path: runs/{kind}_axT{level}_final_u01{suffix}",
            f"    path: runs/{kind}_{name}{suffix}",
        )
    text = replace_once(
        text,
        f"  output_dir: runs/sampling_axT{level}_final_u01",
        f"  output_dir: runs/sampling_{name}",
    )
    return name, text


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--eps", type=float, required=True)
    ap.add_argument("--levels", default=",".join(str(v) for v in LEVELS))
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    outs = []
    for token in args.levels.split(","):
        level = int(token)
        base = (BASE_DIR / f"ax_T{level}_final_u01.yaml").read_text(encoding="utf-8")
        name, text = build(base, level, args.eps)
        outs.append((name, text))

    if args.check:
        bad = 0
        for name, text in outs:
            path = OUT_DIR / f"{name}.yaml"
            if not path.exists():
                print(f"MISSING {path.name}")
                bad += 1
                continue
            cur = path.read_text(encoding="utf-8")
            if cur != text:
                print(f"STALE   {path.name} (regenerate)")
                bad += 1
            else:
                print(f"OK      {path.name} ({text.count(chr(10))} lines)")
        return 1 if bad else 0

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, text in outs:
        path = OUT_DIR / f"{name}.yaml"
        path.write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote {path.relative_to(REPO)} ({text.count(chr(10))} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
