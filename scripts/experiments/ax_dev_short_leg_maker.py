"""Derive a short benchmark-dev leg: shorter axial pipe + developed inlet profile.

Role:
    The production Park legs use a 300 mm axial domain so the sphere sits 10.8 R away
    from inlet and outlet.  For algorithm work that is pure overhead: the particle only
    ever sees the gas in a few R around it.  This maker rebuilds a leg on a 120 mm pipe
    (sphere centred, 3.7 R standoff both ways) and puts a developed pipe profile on the
    inlet (``velocityProfile: parabolic``, ring-weighted normalisation, so the declared
    0.010 m/s stays the BULK velocity and the inlet mass flux is unchanged).
    Every edit is a single asserted text replacement (R50), and the four output paths are
    rewritten per leg so a dev run can never overwrite the production sampler.
Callers:
    scripts/experiments/run_ax_leg.py (or a runner) on the emitted YAML; ``--check`` reruns
    the derivation idempotently.
    Run: python scripts/experiments/ax_dev_short_leg_maker.py --level 879
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BASE_DIR = REPO / "benchmarks/park3_ax/final_u01_2026-10-22"
OUT_DIR = REPO / "benchmarks/park3_ax/dev_short_2026-10-23"

# 53 mm radius x 120 mm axial = 6360 cells instead of 15900 (2.5x fewer);
# sphere centre at mid-length keeps the 3.7 R standoff symmetric.
SHORT_AXIAL_M = 0.120
SHORT_CENTRE_Z_M = 0.060


def replace_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise SystemExit(f"expected exactly one occurrence of {old!r}, got {text.count(old)}")
    return text.replace(old, new)


def leg_name(level: int, eps: float | None = None) -> str:
    if eps is None:
        return f"ax_T{level}_dev_short_u01"
    return f"ax_T{level}_dev_short_e{eps:.2f}"


UDF_RE = re.compile(r"^[ \t]*emissivityUdf:.*$", re.MULTILINE)


def build(base: str, level: int, eps: float | None = None,
          end_time: float | None = None) -> tuple[str, str]:
    name = leg_name(level, eps)
    if eps is not None:
        base, n = UDF_RE.subn(
            f"    emissivity: {eps:.2f}                        # constant fitted across all reactor temperatures\n",
            base,
        )
        if n != 1:
            raise SystemExit(f"expected exactly one emissivityUdf line, found {n}")
    text = replace_once(
        text=base,
        old="  - 0.300\n",
        new=f"  - {SHORT_AXIAL_M:.3f}\n",
    )
    text = replace_once(
        text=text,
        old="    - 0.15\n",
        new=f"    - {SHORT_CENTRE_Z_M:.3f}\n",
    )
    text = replace_once(
        text=text,
        old="""      velocity:
      - 0.0
      - 0.010
""",
        new="""      velocity:
      - 0.0
      - 0.010
      # 开发腿：入口给充分发展的管流剖面（ring 加权归一化 ⇒ 声明速度仍是体均速度，
      # 入口质量流与 plug 相同）。生产腿仍是均匀入流。
      velocityProfile: parabolic
""",
    )
    text = replace_once(text, old=f"  name: park_macro_ax_m3_T{level}_asphere_dry_ofgeom_h300_final_u01_T{level}",
                        new=f"  name: park_macro_ax_m3_T{level}_asphere_dry_ofgeom_h{int(SHORT_AXIAL_M*1e3)}_{name.replace(f'ax_T{level}_', '')}")
    # every comment that carries the old length has to move with the geometry (R52)
    text = replace_once(text, old="  up:        # z=0.300 outlet", new="  up:        # z=0.120 outlet")
    text = replace_once(
        text,
        old="  geometry:                   # radial 53 mm (pipe r, OF df=106mm), axial 300 mm (OF hf)",
        new="  geometry:                   # radial 53 mm (pipe r, OF df=106mm), axial 120 mm (dev leg; production is h300)",
    )
    text = replace_once(
        text,
        old="  DX: 0.001                   # 53 x 300 = 15900 cells",
        new="  DX: 0.001                   # 53 x 120 = 6360 cells (dev leg; production h300 = 15900)",
    )
    # the point samplers pin an absolute location, so they have to follow the sphere
    # (R52: a probe left at the old z would silently sample gas and read 305 K — it did)
    for old_loc, count in (("[0.0, 0.15]", 5), ("[0.0, 0.162]", 2)):
        new_loc = old_loc.replace("0.15", f"{SHORT_CENTRE_Z_M:.3f}").replace("0.162", f"{SHORT_CENTRE_Z_M + 0.012:.3f}")
        if text.count(old_loc) != count:
            raise SystemExit(f"expected {count} point samplers at {old_loc}, found {text.count(old_loc)}")
        text = text.replace(old_loc, new_loc)
    for kind, suffix in (("vtk", ""), ("ckpt", ""), ("snap", ".yaml")):
        text = replace_once(
            text,
            old=f"    path: runs/{kind}_axT{level}_final_u01{suffix}",
            new=f"    path: runs/{kind}_{name}{suffix}",
        )
    text = replace_once(
        text,
        old=f"  output_dir: runs/sampling_axT{level}_final_u01",
        new=f"  output_dir: runs/sampling_{name}",
    )
    return name, text


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--level", type=int, default=879)
    ap.add_argument("--eps", type=float, default=None, help="replace the emissivity UDF with this constant")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    base = (BASE_DIR / f"ax_T{args.level}_final_u01.yaml").read_text(encoding="utf-8")
    name, text = build(base, args.level, args.eps)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{name}.yaml"
    if args.check:
        if not path.exists():
            print(f"MISSING {path.name}")
            return 1
        cur = path.read_text(encoding="utf-8")
        same = cur == text
        print(("OK      " if same else "STALE   ") + path.name)
        return 0 if same else 1
    path.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {path.relative_to(REPO)} ({text.count(chr(10))} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
