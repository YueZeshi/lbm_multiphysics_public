"""Recompute the caliper numbers behind L19 (square box vs round tube) from first principles.

L19 says a square duct and a round tube are not equivalent calipers even when the wall-sphere gap
matches.  The published numbers (perimeter +27.3 %, inlet area +27.3 %, open area at the sphere's
latitude +35.5 %) used to live only in prose; this script makes them reproducible and asserts them,
so a reader can否证 them instead of trusting the text.

Usage:
    python scripts/experiments/open_area_calipers.py                     # park6 53 mm box vs 26.5 mm tube
    python scripts/experiments/open_area_calipers.py --box 0.053 --tube-r 0.0265 --sphere-r 0.0127
    python scripts/experiments/open_area_calipers.py --check             # assert the published set

Exit codes: 0 ok, 1 a published number no longer reproduces, 2 NO TEETH (degenerate input).
"""

from __future__ import annotations

import argparse
import math

# The two published calipers (configs/park6_3d_2026-11-01/parity/T*_park6_3d_parity.yaml uses a
# 0.053 m box; configs/park6_ax_dar1e7_2026-11-02/T*_park6_dar1e7_e150_narrow.yaml uses a 0.0265 m
# radius; the pellet is R = 0.0127 m in both).
PARK6 = dict(box=0.053, tube_r=0.0265, sphere_r=0.0127)
SHORT_BOX = dict(box=0.048, tube_r=0.0265, sphere_r=0.0127)

# What L19 publishes today (README §8.17 / §8.18 / §8.21).
PUBLISHED = {
    "perimeter_pct": 27.3,
    "inlet_area_pct": 27.3,
    "open_area_pct": 35.5,
    "gap_mm": 13.8,
}


def calipers(box: float, tube_r: float, sphere_r: float) -> dict[str, float]:
    """Return the geometric calipers of the two domains for one pellet radius."""
    if min(box, tube_r, sphere_r) <= 0.0:
        raise ValueError("all lengths must be positive")
    if box / 2.0 <= sphere_r or tube_r <= sphere_r:
        raise ValueError("the pellet must fit inside both domains with a positive wall gap")

    box_area = box * box
    tube_area = math.pi * tube_r * tube_r
    box_open = box_area - math.pi * sphere_r * sphere_r
    tube_open = math.pi * (tube_r * tube_r - sphere_r * sphere_r)
    return {
        "box_perimeter_mm": 4.0 * box * 1e3,
        "tube_perimeter_mm": 2.0 * math.pi * tube_r * 1e3,
        "perimeter_pct": 100.0 * (4.0 * box / (2.0 * math.pi * tube_r) - 1.0),
        "box_inlet_area_mm2": box_area * 1e6,
        "tube_inlet_area_mm2": tube_area * 1e6,
        "inlet_area_pct": 100.0 * (box_area / tube_area - 1.0),
        "box_open_area_mm2": box_open * 1e6,
        "tube_open_area_mm2": tube_open * 1e6,
        "open_area_pct": 100.0 * (box_open / tube_open - 1.0),
        "box_gap_mm": (box / 2.0 - sphere_r) * 1e3,
        "tube_gap_mm": (tube_r - sphere_r) * 1e3,
    }


def _print(tag: str, c: dict[str, float]) -> None:
    print(f"## {tag}")
    print(f"perimeter      : box {c['box_perimeter_mm']:.1f} mm vs tube {c['tube_perimeter_mm']:.1f} mm"
          f"  ({c['perimeter_pct']:+.1f} %)")
    print(f"inlet area     : box {c['box_inlet_area_mm2']:.1f} mm^2 vs tube {c['tube_inlet_area_mm2']:.1f}"
          f" mm^2  ({c['inlet_area_pct']:+.1f} %)")
    print(f"open at sphere : box {c['box_open_area_mm2']:.1f} mm^2 vs tube {c['tube_open_area_mm2']:.1f}"
          f" mm^2  ({c['open_area_pct']:+.1f} %)")
    print(f"wall-sphere gap: box {c['box_gap_mm']:.2f} mm vs tube {c['tube_gap_mm']:.2f} mm")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--box", type=float, default=PARK6["box"], help="square-duct side [m]")
    ap.add_argument("--tube-r", type=float, default=PARK6["tube_r"], help="tube radius [m]")
    ap.add_argument("--sphere-r", type=float, default=PARK6["sphere_r"], help="pellet radius [m]")
    ap.add_argument("--check", action="store_true", help="assert the numbers published in L19")
    args = ap.parse_args(argv)

    try:
        c = calipers(args.box, args.tube_r, args.sphere_r)
    except ValueError as exc:
        print(f"NO TEETH: {exc}")
        return 2

    _print(f"box {args.box * 1e3:.1f} mm vs tube r {args.tube_r * 1e3:.2f} mm, pellet r "
           f"{args.sphere_r * 1e3:.2f} mm", c)
    _print("48 mm box (the equal-flow-area attempt that made the 30 s gap worse)",
           calipers(SHORT_BOX["box"], SHORT_BOX["tube_r"], SHORT_BOX["sphere_r"]))

    if not args.check:
        return 0

    problems = []
    observed = dict(c)
    observed["gap_mm"] = c["box_gap_mm"]
    for key, want in PUBLISHED.items():
        got = observed[key]
        if abs(got - want) > 0.05:
            problems.append(f"{key}: published {want}, recomputed {got:.2f}")
    if abs(c["box_gap_mm"] - c["tube_gap_mm"]) > 0.05:
        problems.append(
            f"gap mismatch: box {c['box_gap_mm']:.2f} mm vs tube {c['tube_gap_mm']:.2f} mm "
            "(L19 only claims equivalence when the gaps match)"
        )
    if problems:
        print("L19 NUMBER MISMATCH:")
        for item in problems:
            print("  " + item)
        return 1
    print("L19 numbers reproduce (perimeter +27.3 %, inlet area +27.3 %, open area +35.5 %, gap 13.8 mm)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
