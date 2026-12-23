"""Derive the 10 s early-time twins (§8.53 discriminator) from the 879 K judge configs.

Role:
    Text surgery (R50: never a YAML round-trip) producing
    `configs/_early/T879_{ax,3d}_early10.yaml`: `endTime: 10`, the checkpoint cadence inside the
    `checkpoint:` block set to 1 s, and EVERY sink (vtk/ckpt/snap/output_dir/sampling.output_dir)
    moved into `runs/park6_early/<side>`.

Callers:
    operator (one-off, regeneres the two derived configs); the derived files are regenerated from
    this script, so `configs/_early/` is gitignored.
"""

from __future__ import annotations

import io
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

PAIRS = {
    "ax": ROOT / "configs/park6_ax_dar1e7_2026-11-02/T879_park6_dar1e7_probe30s_judge.yaml",
    "3d": ROOT / "configs/park6_3d_2026-11-01/parity/T879_park6_3d_probe30s_judge.yaml",
}


def _set_end_time(text: str, value: float) -> str:
    new, n = re.subn(r"(?m)^(\s*)endTime:\s*\S+$", lambda m: f"{m.group(1)}endTime: {value}", text)
    if n != 1:
        raise SystemExit(f"endTime matched {n} times")
    return new


def _set_checkpoint_interval(text: str, value: float) -> str:
    lines = text.split("\n")
    start = next(i for i, ln in enumerate(lines) if re.match(r"^\s*checkpoint:\s*$", ln))
    for i in range(start + 1, len(lines)):
        m = re.match(r"^(\s*)interval:\s*\S+$", lines[i])
        if m:
            lines[i] = f"{m.group(1)}interval: {value}"
            return "\n".join(lines)
        if lines[i].strip() and not lines[i].startswith(" "):
            break
    raise SystemExit("checkpoint.interval not found")


def _move_sinks(text: str, donor: str, target: str) -> str:
    if donor not in text:
        raise SystemExit(f"donor prefix {donor!r} absent")
    return text.replace(donor, target)


def main() -> int:
    out_dir = ROOT / "configs/_early"
    out_dir.mkdir(parents=True, exist_ok=True)
    for side, src in PAIRS.items():
        text = io.open(src, encoding="utf-8").read()
        donor = re.search(r"(?m)^\s*output_dir:\s*(\S+)\s*$", text)
        if not donor:
            raise SystemExit(f"{side}: no output_dir")
        donor_root = donor.group(1).rsplit("/", 1)[0]
        target_root = f"runs/park6_early/T879_{side}"
        text = _move_sinks(text, donor_root, target_root)
        text = _set_end_time(text, 10.0)
        text = _set_checkpoint_interval(text, 1.0)
        if donor_root in text:
            raise SystemExit(f"{side}: donor sink prefix survived")
        if f"output_dir: {target_root}/" not in text:
            raise SystemExit(f"{side}: output_dir not redirected")
        dst = out_dir / f"T879_{side}_early10.yaml"
        io.open(dst, "w", encoding="utf-8", newline="\n").write(text)
        print(f"wrote {dst.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
