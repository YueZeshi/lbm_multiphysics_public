"""Role: build a refined ax depth-probe config (DX/DT/probes/name/run-root) by text surgery.

Callers: the park6 3D-vs-ax value-agreement evidence (README §7.10/§7.15/§7.16,
devlog 2026-11/2026-11-05.md).  Not imported by the solver.

Why this exists
---------------
``build_park6_depth_profiles.py`` places the probes at per-mesh cell centres but
deliberately leaves ``DX``/``DT`` alone, so refining an ax arm needs a second
step: scale ``DX`` and (with the same 1.25 ratio the 0.5 mm arm uses) ``DT``,
rename the case, repoint the sampling root, and only then place probes.  Doing
that by hand is how a leg ends up with a 0.5 mm grid and 1 mm probe locations.

The ax surface reference is the limiting side of the "outermost cell" question:
on a 0.5 mm grid the deepest cell centre *inside* R = 12.7 mm is 12.25 mm
(0.45 mm below the surface), while a 0.25 mm grid reaches 12.625 mm (0.075 mm
below the surface) -- which is where the 3D 0.6625 mm arm's outermost solid cell
sits (12.644 mm).  This script exists to make that arm.

R50 only: read-modify-write text surgery, every substitution counted and asserted
to hit exactly once.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# DT = 0.5 * DX.  The 0.5 mm arm happens to run DT = 6.25e-4 = 1.25 * DX, but that
# ratio is NOT safe to carry down: a 0.25 mm arm built with DT = 1.25 * DX
# (DX 2.5e-4, DT 3.125e-4) turned every TS probe into NaN by t = 1 s, while the
# working 0.25 mm leg uses DT = 1.25e-4 = 0.5 * DX.
DT_PER_DX = 0.5


def _sub(text: str, old: str, new: str, *, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise SystemExit(f"R50 substitution '{label}' hit {count} times, expected 1: {old!r}")
    return text.replace(old, new)


def _sub_regex(text: str, pattern: str, new: str, *, label: str) -> str:
    matches = list(re.finditer(pattern, text, flags=re.M))
    if len(matches) != 1:
        raise SystemExit(f"R50 substitution '{label}' matched {len(matches)} times, expected 1")
    return re.sub(pattern, lambda _m: new, text, count=1, flags=re.M)


def build(src: Path, out: Path, dx: float, end: float, name: str, run_root: str) -> str:
    text = src.read_text(encoding="utf-8")
    dt = dx * DT_PER_DX
    text = _sub_regex(text, r"^  DX: .*$", f"  DX: {dx:g}", label="DX")
    text = _sub_regex(text, r"^  DT: .*$", f"  DT: {dt:g}", label="DT")
    text = _sub_regex(text, r"^  endTime: .*$", f"  endTime: {end:g}", label="endTime")
    old_name = re.search(r"^  name: (.*)$", text, flags=re.M)
    if old_name is None:
        raise SystemExit("source has no basic.name line")
    text = _sub(text, f"  name: {old_name.group(1)}\n", f"  name: {name}\n", label="name")
    old_root = re.search(r"^  output_dir: (.*)$", text, flags=re.M)
    if old_root is None:
        raise SystemExit("source has no sampling.output_dir line")
    text = _sub(text, f"  output_dir: {old_root.group(1)}\n",
                f"  output_dir: {run_root}\n", label="output-dir")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")
    return f"DX={dx:g} DT={dt:g} endTime={end:g} -> {out}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dx", type=float, required=True)
    ap.add_argument("--end", type=float, default=10.0)
    ap.add_argument("--name", required=True)
    ap.add_argument("--run-root", required=True)
    args = ap.parse_args(argv)
    print(build(Path(args.src), Path(args.out), args.dx, args.end, args.name, args.run_root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
