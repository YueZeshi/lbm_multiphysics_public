"""Role:
    Generate nonoverlapping 2D capsule (fibre-like) packings and measure their attainable fraction.
Callers:
    manual experiments / packing_porosity_model calibration; the solver geometry path is still
    disk-only, so this packing JSON is a morphology study, not a runnable case.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def _point_segment_distance(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    vx, vy = bx - ax, by - ay
    denom = vx * vx + vy * vy
    if denom <= 0.0:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / denom))
    return math.hypot(px - (ax + t * vx), py - (ay + t * vy))


def _segments_intersect(a0, a1, b0, b1) -> bool:
    def cross(o, p, q):
        return (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0])
    d1, d2 = cross(b0, b1, a0), cross(b0, b1, a1)
    d3, d4 = cross(a0, a1, b0), cross(a0, a1, b1)
    return ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0))


def segment_distance(a0, a1, b0, b1) -> float:
    """Shortest distance between two 2D segments (0 when they cross)."""
    if _segments_intersect(a0, a1, b0, b1):
        return 0.0
    return min(
        _point_segment_distance(a0[0], a0[1], b0[0], b0[1], b1[0], b1[1]),
        _point_segment_distance(a1[0], a1[1], b0[0], b0[1], b1[0], b1[1]),
        _point_segment_distance(b0[0], b0[1], a0[0], a0[1], a1[0], a1[1]),
        _point_segment_distance(b1[0], b1[1], a0[0], a0[1], a1[0], a1[1]),
    )


def capsule_half_segment(radius: float, aspect: float) -> float:
    """Half axis-segment length for a capsule of total-length/width ratio ``aspect`` (1 = disk)."""
    if aspect < 1.0:
        raise ValueError("aspect ratio is total length/width and must be >= 1")
    return radius * (aspect - 1.0)


def capsule_area(radius: float, aspect: float) -> float:
    """Area of one 2D capsule (stadium): pi r^2 + 2 r L, L the axis-segment length."""
    return math.pi * radius**2 + 4.0 * radius * capsule_half_segment(radius, aspect)


def capsule_perimeter(radius: float, aspect: float) -> float:
    return 2.0 * math.pi * radius + 4.0 * capsule_half_segment(radius, aspect)


def random_sequential_adsorption_capsules(width: float, height: float, radius: float, aspect: float,
                                          max_attempts: int, seed: int, wall_contact: bool = False,
                                          stall_attempts: int = 0,
                                          progress_every: int = 0) -> tuple[np.ndarray, np.ndarray, dict]:
    """Place randomly oriented capsules until the attempt budget is exhausted.

    Returns ``(centers, angles, meta)``.  Unlike the disk generator this does not raise on a
    shortfall: the attained fraction is the measurement.  Periodicity is applied on both axes
    so the result is a bulk packing measure, not a finite-box artifact.
    """
    if min(width, height, radius) <= 0:
        raise ValueError("width, height, radius must be positive")
    half = capsule_half_segment(radius, aspect)
    reach = half + radius
    if wall_contact and (width <= 2 * radius or height <= 2 * radius):
        raise ValueError("domain must exceed the capsule diameter on both axes")
    if not wall_contact and (width <= 2 * reach or height <= 2 * reach):
        raise ValueError("domain must exceed the capsule bounding circle on both axes")
    periodic = not wall_contact
    rng = np.random.default_rng(seed)
    cell = 2 * reach
    nx = max(1, math.ceil(width / cell))
    ny = max(1, math.ceil(height / cell))
    buckets: dict[tuple[int, int], list[int]] = {}
    centers: list[tuple[float, float]] = []
    angles: list[float] = []
    attempts = 0
    consecutive_rejections = 0
    while attempts < max_attempts and not (stall_attempts and consecutive_rejections >= stall_attempts):
        attempts += 1
        x = float(rng.uniform(0.0, width))
        y = float(rng.uniform(0.0, height))
        theta = float(rng.uniform(0.0, math.pi))
        ux, uy = math.cos(theta), math.sin(theta)
        ax, ay = x - half * ux, y - half * uy
        bx, by = x + half * ux, y + half * uy
        if wall_contact and not (radius <= min(ax, bx) and max(ax, bx) <= width - radius
                                 and radius <= min(ay, by) and max(ay, by) <= height - radius):
            # A capsule is the convex hull of its end disks, so both end disks inside the
            # convex box implies the whole capsule is inside, whatever its orientation.
            # This lets long fibres lie in a narrow bed instead of demanding a bounding circle.
            consecutive_rejections += 1
            continue
        bx_bin, by_bin = int(x / cell), int(y / cell)
        if periodic:
            bx_bin, by_bin = bx_bin % nx, by_bin % ny
        accepted = True
        for ox in (-1, 0, 1):
            for oy in (-1, 0, 1):
                key = ((bx_bin + ox) % nx, (by_bin + oy) % ny) if periodic else (bx_bin + ox, by_bin + oy)
                for idx in buckets.get(key, ()):
                    px, py = centers[idx]
                    dx, dy = px - x, py - y
                    if periodic:
                        if dx > width / 2: px -= width
                        elif dx < -width / 2: px += width
                        if dy > height / 2: py -= height
                        elif dy < -height / 2: py += height
                    ph = half * math.cos(angles[idx]), half * math.sin(angles[idx])
                    if segment_distance((ax, ay), (bx, by), (px - ph[0], py - ph[1]), (px + ph[0], py + ph[1])) < 2 * radius:
                        accepted = False
                        break
                if not accepted:
                    break
            if not accepted:
                break
        if accepted:
            consecutive_rejections = 0
            buckets.setdefault((bx_bin, by_bin), []).append(len(centers))
            centers.append((x, y))
            angles.append(theta)
        else:
            consecutive_rejections += 1
        if progress_every and attempts % progress_every == 0:
            print(f"attempts={attempts} placed={len(centers)} fraction={len(centers) * capsule_area(radius, aspect) / (width * height):.6f}", flush=True)
    area = capsule_area(radius, aspect)
    realized = len(centers) * area / (width * height)
    return (np.asarray(centers, dtype=np.float64).reshape(-1, 2), np.asarray(angles, dtype=np.float64),
            {"method": "rsa_capsule_v1", "count": len(centers), "attempts": attempts,
             "radius_m": radius, "aspect_ratio": aspect, "length_m": 2 * half,
             "realized_projected_fraction": realized, "seed": seed,
             "stall_attempts": stall_attempts,
             "domain_width_m": width, "domain_height_m": height,
             "area_per_particle_m2": area, "perimeter_per_particle_m": capsule_perimeter(radius, aspect)})


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--width", type=float, default=0.02)
    p.add_argument("--height", type=float, default=0.02)
    p.add_argument("--diameter", type=float, default=3.8e-4)
    p.add_argument("--aspects", default="1,2,5,10")
    p.add_argument("--attempts", type=int, default=2000000)
    p.add_argument("--stall-attempts", type=int, default=20000)
    p.add_argument("--seed", type=int, default=20261217)
    a = p.parse_args()
    rows = []
    for aspect in [float(v) for v in a.aspects.split(",") if v.strip()]:
        centers, angles, meta = random_sequential_adsorption_capsules(a.width, a.height, a.diameter / 2, aspect,
                                                                      a.attempts, a.seed, stall_attempts=a.stall_attempts)
        rows.append({"aspect_ratio": aspect, "count": meta["count"], "attempts": meta["attempts"],
                     "realized_projected_fraction": meta["realized_projected_fraction"],
                     "perimeter_per_area_m_inv": meta["count"] * meta["perimeter_per_particle_m"] / (a.width * a.height)})
        print(json.dumps(rows[-1]), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"domain_m": [a.width, a.height], "diameter_m": a.diameter,
                                 "attempts_per_case": a.attempts, "seed": a.seed, "rows": rows}, indent=2) + "\n",
                     encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
