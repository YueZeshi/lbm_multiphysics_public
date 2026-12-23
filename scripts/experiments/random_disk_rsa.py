"""Role:
    Generate nonoverlapping analytic disk centers for packed-bed geometry.
Callers:
    scripts/experiments/run_2d_packed_disk_bed.py and RSA command-line experiments.

Generate reproducible DEM-like 2D disk packings for pyrolysis studies.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def random_sequential_adsorption(
    width: float,
    height: float,
    radius: float,
    target_fraction: float,
    seed: int,
    periodic_y: bool = True,
    max_attempts: int = 500_000,
    wall_contact: bool = False,
    x_bounds: tuple[float, float] | None = None,
    periodic_x: bool = False,
) -> tuple[list[tuple[float, float]], dict]:
    """Place non-overlapping disks with optional periodic axes and tube contact."""
    if min(width, height, radius) <= 0.0:
        raise ValueError("width, height and radius must be positive")
    if not 0.0 < target_fraction < math.pi / (2.0 * math.sqrt(3.0)):
        raise ValueError("target_fraction must be in (0, hexagonal close-pack fraction)")
    if 2 * radius >= min(width, height):
        raise ValueError("particle diameter must be smaller than each domain dimension")
    if periodic_x and x_bounds is None:
        x_bounds = (0.0, width)
    elif x_bounds is None:
        x_bounds = (radius, width - radius)
    x0, x1 = x_bounds
    if ((not periodic_x and (x0 < radius or x1 > width - radius))
            or x1 <= x0 or x0 < 0 or x1 > width):
        raise ValueError("x_bounds violate domain bounds or nonperiodic particle-radius clearance")

    rng = np.random.default_rng(seed)
    disk_area = math.pi * radius**2
    bed_height = height if wall_contact or periodic_y else height - 2 * radius
    bed_area = (x1 - x0) * bed_height
    target_count = math.ceil(bed_area * target_fraction / disk_area)
    if target_count * disk_area / bed_area > 0.40:
        raise ValueError("random sequential adsorption target exceeds practical packing; use <= 0.38")

    cell = 2 * radius
    nx_bins = max(1, math.ceil(width / cell))
    ny_bins = max(1, math.ceil(height / cell))
    buckets: dict[tuple[int, int], list[int]] = {}
    centers: list[tuple[float, float]] = []
    attempts = 0
    while len(centers) < target_count and attempts < max_attempts:
        attempts += 1
        x = rng.uniform(x0, x1)
        if wall_contact and rng.random() < 0.18:
            y = radius if rng.random() < 0.5 else height - radius
        elif wall_contact or not periodic_y:
            y = rng.uniform(radius, height - radius)
        else:
            y = rng.uniform(0.0, height)

        bx, by = int(x / cell), int(y / cell)
        accepted = True
        for ox in (-1, 0, 1):
            for oy in (-1, 0, 1):
                key = (bx + ox, by + oy)
                if periodic_x:
                    key = (key[0] % nx_bins, key[1])
                if periodic_y:
                    key = (key[0], key[1] % ny_bins)
                if not (0 <= key[0] < nx_bins and 0 <= key[1] < ny_bins):
                    continue
                for px, py in (centers[idx] for idx in buckets.get(key, ())):
                    dx = abs(x - px)
                    dy = abs(y - py)
                    if periodic_x:
                        dx = min(dx, width - dx)
                    if periodic_y:
                        dy = min(dy, height - dy)
                    if dx * dx + dy * dy < (2 * radius) ** 2 * (1 + 1e-12):
                        accepted = False
                        break
                if not accepted:
                    break
            if not accepted:
                break
        if accepted:
            idx = len(centers)
            centers.append((x, y))
            key = (bx % nx_bins if periodic_x else bx,
                   by % ny_bins if periodic_y else by)
            buckets.setdefault(key, []).append(idx)

    realized = len(centers) * disk_area / bed_area
    if realized + 1e-12 < target_fraction:
        raise RuntimeError(
            f"RSA attained {realized:.4f}, below target {target_fraction:.4f} "
            f"after {attempts} attempts; reduce target_fraction"
        )
    gaps = []
    for i, (x, y) in enumerate(centers):
        for px, py in centers[:i]:
            dx = abs(x - px)
            dy = abs(y - py)
            if periodic_x:
                dx = min(dx, width - dx)
            if periodic_y:
                dy = min(dy, height - dy)
            gaps.append(math.hypot(dx, dy) - 2 * radius)

    return centers, {
        "method": "random_sequential_adsorption",
        "requested_projected_fraction": target_fraction,
        "realized_projected_fraction": realized,
        "count": len(centers),
        "attempts": attempts,
        "seed": seed,
        "periodic_y": periodic_y,
        "periodic_x": periodic_x,
        "wall_contact": wall_contact,
        "x_bounds_m": [x0, x1],
        "minimum_surface_gap_m": min(gaps) if gaps else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--width", type=float, default=0.020)
    parser.add_argument("--height", type=float, default=0.012)
    parser.add_argument("--diameter", type=float, default=1.6e-3)
    parser.add_argument("--target-fraction", type=float, default=0.30)
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--packing-json", type=Path, default=None,
                        help="reuse the exact ordered centers and metadata from a packing JSON")
    parser.add_argument("--nonperiodic-y", action="store_true")
    args = parser.parse_args()
    if args.packing_json is not None:
        source=json.loads(args.packing_json.read_text(encoding="utf-8"))
        centers=[tuple(map(float,pair)) for pair in source["centers_m"]]
        metadata=dict(source.get("packing",{}))
        if len(centers)!=int(metadata.get("count",len(centers))):
            raise ValueError("packing-json centers_m count does not match metadata count")
        if not math.isclose(float(source.get("diameter_m",args.diameter)),args.diameter,rel_tol=0,abs_tol=1e-15):
            raise ValueError("packing-json diameter_m does not match --diameter")
        metadata={"packing":metadata,"seed":source.get("seed",metadata.get("seed",args.seed)),
                  "diameter_m":args.diameter,"bed_x_m":source.get("bed_x_m",metadata.get("x_bounds_m")),
                  "width_m":args.width,"height_m":args.height,"centers_m":centers}
    else:
        centers, metadata = random_sequential_adsorption(
            args.width,
            args.height,
            args.diameter / 2,
            args.target_fraction,
            args.seed,
            periodic_y=not args.nonperiodic_y,
        )
        metadata.update({
            "width_m": args.width,
            "height_m": args.height,
            "diameter_m": args.diameter,
            "centers_m": centers,
        })
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in metadata.items() if k != "centers_m"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
