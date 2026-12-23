"""Role:
    Cell-wise union volume fraction of 2D capsules (stadium shapes) on a Cartesian grid.
Callers:
    scripts/experiments/make_fiber_bed_park6_case.py and its gate.

The union is integrated by sub-cell quadrature: each cell is split into ``sub x sub``
sample points and a point counts once if it lies inside ANY capsule (the union), so
overlapping capsules never double count.  ``sub`` is a convergence parameter; the gate
aligns the method against the analytic circle union (aspect ratio 1) and checks that the
reported fraction is stable between refinement levels.  Only the area inside a cell is
estimated -- no sample point is ever reassigned to another cell.
"""
from __future__ import annotations

import math

import numpy as np


def _segment_distance2(px: np.ndarray, py: np.ndarray, ax: float, ay: float, bx: float, by: float) -> np.ndarray:
    vx, vy = bx - ax, by - ay
    denom = vx * vx + vy * vy
    if denom <= 0.0:
        return (px - ax) ** 2 + (py - ay) ** 2
    t = np.clip(((px - ax) * vx + (py - ay) * vy) / denom, 0.0, 1.0)
    qx, qy = ax + t * vx, ay + t * vy
    return (px - qx) ** 2 + (py - qy) ** 2


def capsule_union_volume_fraction(nx: int, ny: int, dx: float,
                                  centers, angles, half_length: float, radius: float,
                                  sub: int = 8) -> np.ndarray:
    """Return ``(nx, ny)`` cell area fractions covered by the union of capsules."""
    if nx <= 0 or ny <= 0 or not math.isfinite(dx) or dx <= 0:
        raise ValueError("nx, ny and dx must be positive finite")
    if radius <= 0 or half_length < 0:
        raise ValueError("capsule radius must be positive and half length nonnegative")
    if sub < 1:
        raise ValueError("sub must be a positive integer refinement level")
    centers = np.asarray(centers, dtype=np.float64).reshape(-1, 2)
    angles = np.asarray(angles, dtype=np.float64).reshape(-1)
    if len(centers) != len(angles):
        raise ValueError("capsule centers and angles must have the same length")
    fraction = np.zeros((nx, ny), dtype=np.float64)
    if len(centers) == 0:
        return fraction
    ux, uy = np.cos(angles), np.sin(angles)
    ax = centers[:, 0] - half_length * ux; ay = centers[:, 1] - half_length * uy
    bx = centers[:, 0] + half_length * ux; by = centers[:, 1] + half_length * uy
    cells: dict[tuple[int, int], list[int]] = {}
    for k in range(len(centers)):
        i0 = max(0, int(math.floor((min(ax[k], bx[k]) - radius) / dx)))
        i1 = min(nx - 1, int(math.ceil((max(ax[k], bx[k]) + radius) / dx)))
        j0 = max(0, int(math.floor((min(ay[k], by[k]) - radius) / dx)))
        j1 = min(ny - 1, int(math.ceil((max(ay[k], by[k]) + radius) / dx)))
        for i in range(i0, i1 + 1):
            for j in range(j0, j1 + 1):
                cells.setdefault((i, j), []).append(k)
    offsets = (np.arange(sub) + 0.5) / sub
    for (i, j), members in cells.items():
        px = np.repeat((i + offsets) * dx, sub)
        py = np.tile((j + offsets) * dx, sub)
        hit = np.zeros(px.shape, dtype=bool)
        for k in members:
            hit |= _segment_distance2(px, py, ax[k], ay[k], bx[k], by[k]) <= radius * radius
        fraction[i, j] = float(hit.mean())
    return fraction
