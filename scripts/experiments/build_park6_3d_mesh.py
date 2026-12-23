"""Role: build a mesh-refined (or coarsened) variant of a park6 3D twin by text surgery.

Callers: the 3D-vs-ax value comparison workflow (``tests/docs/experiments/park6_3d_2026-11-01/``
§7.10).  Copies ``configs/park6_3d_2026-11-01/T{T}_park6_3d.yaml`` and rewrites only the
mesh/time/output knobs, so the chemistry, boundary conditions and sampling points stay
bit-identical to the committed twin (R50 text surgery, no YAML round-trip).

Held fixed by design:

* domain geometry (0.053 x 0.053 x 0.300 m) -- the box is the gap-matched enclosure,
* sampler locations -- they are physical points, not cell indices,
* ``darcy`` is re-booked to 1e7 (the campaign variants' matched arm).

Usage::

    .venv/Scripts/python.exe scripts/experiments/build_park6_3d_mesh.py --temp 831 --dx 0.0006625 \\
        --dt 0.001097 --end 10 --tag dx0p66mm
"""

from __future__ import annotations

import argparse
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "configs/park6_3d_2026-11-01"
OUT_DIR = SRC_DIR / "mesh"
RUN_PREFIX = "runs/park6_3d_"


def rewrite(text: str, pattern: str, repl: str, *, expect: int = 1) -> str:
    new, hits = re.subn(pattern, repl, text, flags=re.MULTILINE)
    if hits != expect:
        raise SystemExit(f"pattern {pattern!r} matched {hits} times, expected {expect}")
    return new


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--temp", type=int, required=True)
    ap.add_argument("--dx", type=float, required=True)
    ap.add_argument("--dt", type=float, required=True)
    ap.add_argument("--end", type=float, required=True)
    ap.add_argument("--tag", required=True, help="short label used in name / run root")
    ap.add_argument("--darcy", type=float, default=1.0e7)
    args = ap.parse_args()

    src = SRC_DIR / f"T{args.temp}_park6_3d.yaml"
    if not src.is_file():
        raise SystemExit(f"missing twin: {src}")
    text = src.read_text(encoding="utf-8")

    text = rewrite(text, r"^(\s*)DX:.*$", rf"\g<1>DX: {args.dx}")
    text = rewrite(text, r"^(\s*)DT:.*$", rf"\g<1>DT: {args.dt}")
    text = rewrite(text, r"^(\s*)endTime:.*$", rf"\g<1>endTime: {args.end}")
    text = rewrite(text, r"(^\s*)name: park3_T%d_park6_3d" % args.temp, rf"\g<1>name: park3_T{args.temp}_park6_3d_{args.tag}")
    text = rewrite(text, r"^(\s*)darcy:.*$", rf"\g<1>darcy: {args.darcy}")
    text = rewrite(
        text,
        re.escape("runs/park6_3d_2026-11-01/"),
        f"{RUN_PREFIX}{args.temp}_{args.tag}/",
        expect=4,
    )

    out = OUT_DIR / f"T{args.temp}_park6_3d_{args.tag}.yaml"
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
