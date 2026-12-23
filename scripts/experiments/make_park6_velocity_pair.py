"""Build the velocity-probe pair (ax + 3D) at the 30 s ladder depths.

Question: at 30 s 3D's gas at +0.8 mm reads 547.6 K against ax's 521.6 K, and by 150 s the
gap is +190 K.  If 3D's gas there is much SLOWER, the box recirculation lets it soak heat
from the 879 K walls instead of being swept past the cold pellet -- a setup/geometry effect,
not a solver book error.

Each config gets ``umag`` and ``vz`` point probes at the five ladder cells already used for
TF (162 surface cut cell, 163 +0.8 mm, 165 +2.8 mm, 170 +7.8 mm, 180 +17.8 mm).
"""

from __future__ import annotations

from pathlib import Path

AX_SRC = Path("configs/park6_ax_dar1e7_2026-11-02/T879_park6_dar1e7_probe30s_dyn_bwsolid.yaml")
AX_DST = Path("configs/park6_ax_dar1e7_2026-11-02/T879_park6_dar1e7_probe30s_u.yaml")
TD_SRC = Path("configs/park6_3d_2026-11-01/parity/T879_park6_3d_probe30s_dyn_euck.yaml")
TD_DST = Path("configs/park6_3d_2026-11-01/parity/T879_park6_3d_probe30s_u.yaml")

CELLS = (162, 163, 165, 170, 180)
FIELDS = ("umag", "vz")
TREES = ("runs/park6_probe30s/axisym_dyn_bwsolid", "runs/park6_probe30s/three_d_dyn_euck",
         "runs/park6_probe30s/three_d_box48_30s")


def probes(loc: tuple[str, ...]) -> str:
    out: list[str] = []
    for cell in CELLS:
        z = f"{(cell + 0.4) * 1.0e-3:.4f}"
        coords = [z if v == "z" else v for v in loc]
        for field in FIELDS:
            out += [
                "  - type: point\n",
                f"    field: {field}\n",
                f"    name: {field}_i{cell}\n",
                "    location:\n",
            ] + [f"    - {c}\n" for c in coords]
    return "".join(out)


def build(src: Path, dst: Path, tree: str, loc: tuple[str, ...]) -> None:
    lines = src.read_text(encoding="utf-8").splitlines(keepends=True)
    start = next(i for i, ln in enumerate(lines) if ln.startswith("sampling:"))
    end = next(i for i in range(start + 1, len(lines)) if lines[i] and not lines[i][0].isspace())
    lines.insert(end, probes(loc))
    text = "".join(lines).replace(TREES[0], f"runs/park6_probe30s/{tree}") \
                        .replace(TREES[1], f"runs/park6_probe30s/{tree}") \
                        .replace(TREES[2], f"runs/park6_probe30s/{tree}")
    count = sum(1 for ln in text.splitlines() if ln.strip() == "- type: point")
    if count < 20:
        raise SystemExit(f"{dst}: probe insertion failed (count={count})")
    dst.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {dst} ({count} point items)")


build(AX_SRC, AX_DST, "u_axisym", ("0.0", "z"))
build(TD_SRC, TD_DST, "u_three_d", ("0.0265", "0.0265", "z"))
