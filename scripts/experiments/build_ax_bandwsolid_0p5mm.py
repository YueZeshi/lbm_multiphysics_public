"""R50 text surgery: add ``bandVolumeWeighting: solid`` to the ax 0.5 mm depth config.

Why: the T879 outermost-layer residual is confined to cells with partial solid
occupancy.  The 3D twins run ``bandVolumeWeighting: solid`` while the ax reference
runs the default ``cell``; this variant makes the ax reference use the same
convention so the residual can be attributed to the convention rather than to a
solver difference.

Read-modify-write only (no YAML round-trip, R50); every substitution is counted.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "configs/park6_ax_dar1e7_2026-11-02/depth/T879_ax_dx0p5mm_depth.yaml"
OUT = ROOT / "configs/park6_ax_dar1e7_2026-11-02/depth/T879_ax_dx0p5mm_depth_bandwsolid.yaml"


def sub_once(text: str, old: str, new: str) -> str:
    count = text.count(old)
    assert count == 1, f"anchor {old!r} matched {count} times"
    return text.replace(old, new)


def main() -> int:
    text = SRC.read_text(encoding="utf-8")
    text = sub_once(
        text,
        "  bandAbsorption: 180.0\n",
        "  bandAbsorption: 180.0\n  bandVolumeWeighting: solid\n",
    )
    text = sub_once(
        text,
        "  name: park3_T879_ax_dx0p5mm_depth\n",
        "  name: park3_T879_ax_dx0p5mm_depth_bandwsolid\n",
    )
    text = sub_once(
        text,
        "  output_dir: runs/park6_depth/ax_0p5mm/T879\n",
        "  output_dir: runs/park6_depth/ax_0p5mm_bandwsolid/T879\n",
    )
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
