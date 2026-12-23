"""Early-heat-path discrimination legs: which channel gates the surface heating?

Role:
    Build two 60 s probe legs off the frozen 879 K band baseline, each changing
    exactly one heat-path knob, so the cold-surface diagnosis can be settled by
    measurement instead of argument:

    * ``difphys`` — ``flowProperties.fluidDiffusivityDensityBasis: physical``
      multiplies the gas thermal diffusivity by 1/rho_g = 2.575 at 879 K.
      If the surface heats up faster, gas *conduction* is the gate.
    * ``hx3``     — ``exchangeCoef: 2.0 -> 6.0`` triples h*SAV. If the surface
      heats up faster, the solid-gas exchange is the gate. It should not: the
      measured surface Ts - Tf gap is 1-7 K at 10/25/50 s, i.e. already
      equilibrated, so a null result here is the expected outcome.

    Both keep ``endTime`` at 60 s: the diagnosis only needs 10/25/50 s, and the
    legs then cost a few minutes instead of the full 25.

Callers:
    ``python scripts/experiments/ax_heatpath_leg_maker.py`` (writes the legs,
    ``--check`` verifies idempotency), then ``run_ax_leg.py`` on each YAML.
"""

from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "benchmarks/park3_ax/baseline_band_2026-10-24/ax_T879_baseline_band.yaml"
OUT = ROOT / "benchmarks/park3_ax/heatpath_879_2026-10-24"
TAG = "ax_T879_baseline_band"
END_S = 60.0


def _replace_line(lines: list[str], stripped: str, new_stripped: str) -> list[str]:
    hits = [i for i, ln in enumerate(lines) if ln.strip() == stripped]
    if len(hits) != 1:
        raise SystemExit(f"line {stripped!r} must appear exactly once, got {len(hits)}")
    i = hits[0]
    indent = lines[i][: len(lines[i]) - len(lines[i].lstrip())]
    out = list(lines)
    out[i] = indent + new_stripped
    return out


def _insert_after(lines: list[str], stripped: str, new_line: str) -> list[str]:
    hits = [i for i, ln in enumerate(lines) if ln.strip() == stripped]
    if len(hits) != 1:
        raise SystemExit(f"anchor {stripped!r} must appear exactly once, got {len(hits)}")
    i = hits[0]
    out = list(lines)
    out.insert(i + 1, new_line)
    return out


def build(text: str, tag: str) -> str:
    lines = text.splitlines()
    lines = _replace_line(lines, "endTime: 500", f"endTime: {END_S:g}")
    if tag == "difphys":
        # 锚点改成 `flowProperties:` 本身：`openZScalarBC: true` 曾是这个键的锚，
        # 但它在 2026-11-15 折入标准路径后不再出现在任何配置里（声明它现在会报错），
        # 拿它当锚会让本生成器直接 SystemExit。
        lines = _insert_after(lines, "flowProperties:",
                              "  fluidDiffusivityDensityBasis: physical")
    elif tag == "hx3":
        lines = _replace_line(lines, "exchangeCoef: 2.0", "exchangeCoef: 6.0")
    else:
        raise SystemExit(f"unknown tag {tag}")
    body = "\n".join(lines) + "\n"
    if body.count(TAG) != 5:
        raise SystemExit(f"tag must appear 5 times (name + 4 paths), got {body.count(TAG)}")
    return body.replace(TAG, f"{TAG}_hp_{tag}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    text = BASE.read_text(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    for tag in ("difphys", "hx3"):
        target = OUT / f"ax_T879_hp_{tag}.yaml"
        body = build(text, tag)
        if args.check:
            same = target.exists() and target.read_text(encoding="utf-8") == body
            print(f"{tag}: idempotent={same}")
            continue
        target.write_text(body, encoding="utf-8", newline="\n")
        print(f"{tag}: wrote {target.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
