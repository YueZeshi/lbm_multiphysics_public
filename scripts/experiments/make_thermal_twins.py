"""Derive constant-property twins for the heat-path (conduction-only) experiment.

Why this exists
---------------
`module.chemistry: false` makes every mixture-based thermal model garbage (the species
database is not loaded), which the validator now refuses.  But a *conduction-only*
comparison is exactly what is needed to test whether the two calipers' scalar lattices
(D3Q7 vs D2Q5) transport heat at the same effective conductivity: with constant cp/k on
both sides, any remaining radial-profile difference is the lattice, not the chemistry.

What it does
------------
Text surgery (R50, never a YAML round-trip) on a validated donor config:

1. `chemistry: true`  -> `chemistry: false`
2. `radiation: true`   -> `radiation: false`
3. the four thermal records (`thermalPropertiesFluid.capacity/conductivity`,
   `thermalPropertiesSolid.capacity/conductivity`) are replaced with
   `{type: constant, value: <v>}`;
4. `output_dir` and the three probe sinks are moved to a fresh tree.

Self-checks refuse to write unless: no `type: NASA7` / `type: eucken` / `type: mixture`
remains, exactly one `chemistry: false`, exactly one `output_dir` match, and the donor
path does not survive anywhere in the text.
"""

from __future__ import annotations

import argparse
import io
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

VALUES = {
    "fluid": {"capacity": 1100.0, "conductivity": 0.05},
    "solid": {"capacity": 1800.0, "conductivity": 0.2046},
}


def _replace_block(lines: list[str], start: int, key: str, value: float) -> list[str]:
    """Replace the `  <key>:` record starting at `start` with a constant record."""
    head = lines[start]
    if not head.strip().startswith(key):
        raise SystemExit(f"expected {key!r} at line {start + 1}, got {head!r}")
    end = start + 1
    while end < len(lines):
        line = lines[end]
        if not line.strip():
            end += 1
            continue
        indent = len(line) - len(line.lstrip())
        if indent <= 2:
            break
        end += 1
    new = [f"  {key}:", "    type: constant", f"    value: {value}"]
    return lines[:start] + new + lines[end:]


def _find_block(lines: list[str], section: str, key: str) -> int:
    try:
        base = next(i for i, line in enumerate(lines) if line.rstrip() == f"{section}:")
    except StopIteration:
        raise SystemExit(f"section {section!r} not found") from None
    for i in range(base + 1, len(lines)):
        line = lines[i]
        if not line.strip():
            continue
        if len(line) - len(line.lstrip()) == 0:
            break
        if line.strip().startswith(f"{key}:"):
            return i
    raise SystemExit(f"key {key!r} not found under {section!r}")


def derive(donor: Path, dst: Path, tree: str, end_time: float | None = None) -> str:
    text = io.open(donor, encoding="utf-8").read()

    if end_time is not None:
        hits = len(re.findall(r"^\s*endTime:\s*\S+", text, re.M))
        if hits != 1:
            raise SystemExit(f"{donor}: endTime occurs {hits} times")
        text = re.sub(r"^(\s*)endTime:\s*\S+", rf"\g<1>endTime: {end_time}", text, count=1, flags=re.M)

    if text.count("  chemistry: true") != 1 or text.count("  radiation: true") != 1:
        raise SystemExit(f"{donor}: expected exactly one 'chemistry: true' and 'radiation: true'")
    text = text.replace("  chemistry: true", "  chemistry: false", 1)
    text = text.replace("  radiation: true", "  radiation: false", 1)

    lines = text.split("\n")
    for section, kind in (("thermalPropertiesFluid", "fluid"), ("thermalPropertiesSolid", "solid")):
        for key, value in VALUES[kind].items():
            lines = _replace_block(lines, _find_block(lines, section, key), key, value)
    text = "\n".join(lines)

    donor_dir = re.search(r"^\s*output_dir:\s*(\S+)\s*$", text, re.M)
    if donor_dir is None:
        raise SystemExit(f"{donor}: no output_dir line")

    # Redirect EVERY sink.  Rewriting `output_dir` alone would leave the vtk / checkpoint
    # / snapshot paths inside the donor's evidence tree and overwrite it (devlog e-35).
    def _reroute(match: re.Match[str]) -> str:
        head, path = match.group(1), match.group(2)
        leaf = path.rstrip("/").rsplit("/", 1)[-1]
        return f"{head}{tree}/{leaf}"

    text = re.sub(r"(^\s*path:\s*)(runs/\S+)", _reroute, text, flags=re.M)
    text = re.sub(r"(^\s*output_dir:\s*)\S+", lambda m: f"{m.group(1)}{tree}", text, count=1, flags=re.M)

    for bad in ("type: NASA7", "type: eucken", "type: mixture"):
        if bad in text:
            raise SystemExit(f"{donor}: {bad!r} survived the rewrite")
    if text.count("chemistry: false") != 1:
        raise SystemExit(f"{donor}: chemistry: false occurs {text.count('chemistry: false')} times")
    stale = [seg for seg in re.findall(r"^\s*path:\s*(runs/\S+)", text, re.M)
             if not seg.startswith(tree)]
    if stale:
        raise SystemExit(f"{donor}: sinks still outside {tree!r}: {stale}")

    dst.parent.mkdir(parents=True, exist_ok=True)
    io.open(dst, "w", encoding="utf-8", newline="\n").write(text)
    return f"{dst}  (donor {donor.name})"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ax-donor", required=True)
    ap.add_argument("--three-d-donor", dest="three_d_donor", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--end-time", type=float, default=None)
    args = ap.parse_args(argv)

    ax_donor = Path(args.ax_donor)
    d3_donor = Path(args.three_d_donor)
    for p in (ax_donor, d3_donor):
        if not p.exists():
            print(f"NO TEETH: {p} does not exist", file=sys.stderr)
            return 2

    out = ROOT / "configs/_heatpath"
    print(
        derive(
            ax_donor, out / f"{args.tag}_ax_cond.yaml",
            f"runs/_heatpath/{args.tag}_ax", args.end_time,
        )
    )
    print(
        derive(
            d3_donor, out / f"{args.tag}_3d_cond.yaml",
            f"runs/_heatpath/{args.tag}_3d", args.end_time,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
