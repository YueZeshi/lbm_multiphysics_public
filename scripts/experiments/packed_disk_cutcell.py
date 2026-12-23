"""Analytic cut-cell area fractions for disk packings."""

from __future__ import annotations

import math

import numpy as np


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def circle_rectangle_area(x0, x1, y0, y1, cx, cy, radius) -> float:
    """Exact area of a circle intersecting an axis-aligned rectangle."""
    xa = max(x0, cx - radius)
    xb = min(x1, cx + radius)
    if xb <= xa or y1 <= y0:
        return 0.0

    def primitive_sqrt(x):
        u = _clamp(x - cx, -radius, radius)
        return 0.5 * (u * math.sqrt(max(0.0, radius**2 - u**2))
                      + radius**2 * math.asin(u / radius))

    cuts = [xa, xb]
    for y_edge in (y0, y1):
        offset = y_edge - cy
        if abs(offset) < radius:
            root = math.sqrt(radius**2 - offset**2)
            cuts.extend(x for x in (cx - root, cx + root) if xa < x < xb)
    cuts = sorted(set(cuts))
    area = 0.0
    for left, right in zip(cuts, cuts[1:]):
        middle = 0.5 * (left + right)
        half = math.sqrt(max(0.0, radius**2 - (middle - cx)**2))
        upper_circle = cy + half
        lower_circle = cy - half
        if upper_circle <= y0 or lower_circle >= y1:
            continue
        if upper_circle < y1:
            upper_integral = cy * (right - left) + primitive_sqrt(right) - primitive_sqrt(left)
        else:
            upper_integral = y1 * (right - left)
        if lower_circle > y0:
            lower_integral = cy * (right - left) - (primitive_sqrt(right) - primitive_sqrt(left))
        else:
            lower_integral = y0 * (right - left)
        area += upper_integral - lower_integral
    return max(0.0, area)


def _circle_cell_bounds(n, dx, radius, center):
    lo = max(0, int(math.floor((center - radius) / dx)))
    hi = min(n - 1, int(math.floor(np.nextafter((center + radius) / dx, -np.inf))))
    return lo, hi


def _check_occupancy(occupancy, message):
    if np.any(occupancy > 1.0 + 1e-10):
        raise ValueError(message)
    return np.clip(occupancy, 0.0, 1.0).astype(np.float32)


def circle_union_volume_fraction(nx, ny, dx, radius, centres):
    """Exact per-cell circle fractions for nonperiodic nonoverlapping disks."""
    occupancy = np.zeros((nx, ny), dtype=np.float64)
    for cx, cy in centres:
        ilo, ihi = _circle_cell_bounds(nx, dx, radius, cx)
        jlo, jhi = _circle_cell_bounds(ny, dx, radius, cy)
        for i in range(ilo, ihi + 1):
            for j in range(jlo, jhi + 1):
                occupancy[i, j] += circle_rectangle_area(
                    i * dx, (i + 1) * dx, j * dx, (j + 1) * dx,
                    cx, cy, radius
                ) / dx**2
    return _check_occupancy(occupancy, "bounded disk volume fractions overlap within a cell")


def circle_union_volume_fraction_periodic_y(nx, ny, dx, radius, centres):
    """Exact per-cell disk fractions with periodic images across y boundaries."""
    occupancy = np.zeros((nx, ny), dtype=np.float64)
    height = ny * dx
    for cx, cy in centres:
        ilo, ihi = _circle_cell_bounds(nx, dx, radius, cx)
        for shift in (-height, 0.0, height):
            image_y = cy + shift
            jlo, jhi = _circle_cell_bounds(ny, dx, radius, image_y)
            for i in range(ilo, ihi + 1):
                for j in range(jlo, jhi + 1):
                    occupancy[i, j] += circle_rectangle_area(
                        i * dx, (i + 1) * dx, j * dx, (j + 1) * dx,
                        cx, image_y, radius
                    ) / dx**2
    return _check_occupancy(occupancy, "periodic disk volume fractions overlap within a cell")
