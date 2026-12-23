"""Role: build a mesh-refined / coarsened variant of an ax park6 reference leg.

Callers: the 3D-vs-ax discretisation study (``tests/docs/experiments/park6_3d_2026-11-01/``
§7.10).  Copies an ax narrow reference config and rewrites only the mesh and time knobs so
the chemistry, boundary conditions, radiation book and sampling points stay identical to
the committed leg (R50 text surgery, no YAML round-trip).

The axial resolution is kept at 1 mm (the axial wall temperature has no band to resolve);
only the radial resolution is coarsened so that the same-mesh comparison with the 3D twin
is meaningful.  ``DT`` is scaled to keep the lattice diffusion number ``dt/dx**2`` constant.

Usage::

    .venv/Scripts/python.exe scripts/experiments/build_park6_ax_mesh.py --temp 879 --dx 0.002 \\
        --end 20 --tag dx2mm
"""

from __future__ import annotations

import argparse
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "configs/park6_ax_dar1e7_2026-11-02"
OUT_DIR = SRC_DIR / "mesh"
DT_PER_DX2 = 2.5e-3 / 1.0e-3**2  # the reference leg keeps this ratio fixed


def rewrite(text: str, pattern: str, repl: str, *, expect: int = 1) -> str:
    new, hits = re.subn(pattern, repl, text, flags=re.MULTILINE)
    if hits != expect:
        raise SystemExit(f"pattern {pattern!r} matched {hits} times, expected {expect}")
    return new


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--temp", type=int, required=True)
    ap.add_argument("--dx", type=float, required=True)
    ap.add_argument("--end", type=float, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--src-tag", default="_e150_narrow", help="suffix of the base config")
    args = ap.parse_args()

    src = SRC_DIR / f"T{args.temp}_park6_dar1e7{args.src_tag}.yaml"
    if not src.is_file():
        raise SystemExit(f"missing ax reference: {src}")
    text = src.read_text(encoding="utf-8")

    dt = DT_PER_DX2 * args.dx**2
    text = rewrite(text, r"^(\s*)DX:.*$", rf"\g<1>DX: {args.dx}")
    text = rewrite(text, r"^(\s*)DT:.*$", rf"\g<1>DT: {dt}")
    text = rewrite(text, r"^(\s*)endTime:.*$", rf"\g<1>endTime: {args.end}")
    text = rewrite(text, r"(^\s*)name: park3_T%d_park6_dar1e7" % args.temp,
                   rf"\g<1>name: park3_T{args.temp}_park6_dar1e7_{args.tag}")
    old_root = "runs/park6_ax_2026-11-02_dar1e7_narrow/"
    hits = text.count(old_root)
    if hits:
        text = rewrite(text, re.escape(old_root), f"runs/park6_ax_2026-11-02_dar1e7_{args.tag}/", expect=hits)

    out = OUT_DIR / f"T{args.temp}_park6_ax_dar1e7_{args.tag}.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}  (DX={args.dx}, DT={dt:g})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
