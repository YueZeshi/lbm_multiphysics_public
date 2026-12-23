"""Linear cut-cell reconstruction for arbitrary closed STL surfaces."""

from __future__ import annotations

import numpy as np

_CUBE_CORNERS = np.asarray(
    [
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (1.0, 1.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (1.0, 0.0, 1.0),
        (1.0, 1.0, 1.0),
        (0.0, 1.0, 1.0),
    ],
    dtype=np.float64,
)
_CUBE_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)


def _affine_coeff(points: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Fit ``value = c + ax*x + ay*y (+ az*z)`` in local unit-cell coordinates."""
    design = np.column_stack((np.ones(len(points)), points))
    return np.linalg.lstsq(design, np.asarray(values, dtype=np.float64), rcond=None)[0]


def _plane_value(coeff: np.ndarray, point: np.ndarray) -> float:
    return float(coeff[0] + np.dot(coeff[1:], point))


def _clip_polygon(poly: list[np.ndarray], coeff: np.ndarray) -> list[np.ndarray]:
    """Clip a convex polygon by the inside half-space ``plane <= 0``."""
    if not poly:
        return []
    out: list[np.ndarray] = []
    eps = 1.0e-14
    for start, end in zip(poly, poly[1:] + poly[:1]):
        fs = _plane_value(coeff, start)
        fe = _plane_value(coeff, end)
        start_in = fs <= eps
        end_in = fe <= eps
        if start_in:
            out.append(start)
        if start_in != end_in:
            denom = fs - fe
            if abs(denom) > 1.0e-30:
                out.append(start + (end - start) * (fs / denom))
    return out


def polygon_area_centroid(poly: list[np.ndarray]) -> tuple[float, np.ndarray]:
    """Return area and centroid of an ordered planar polygon."""
    if len(poly) < 3:
        return 0.0, np.zeros(2, dtype=np.float64)
    points = np.asarray(poly, dtype=np.float64)
    cross = points[:, 0] * np.roll(points[:, 1], -1) - np.roll(points[:, 0], -1) * points[:, 1]
    twice_area = float(np.sum(cross))
    area = abs(twice_area) * 0.5
    if area <= 1.0e-30:
        return 0.0, np.zeros(2, dtype=np.float64)
    centroid = np.sum((points + np.roll(points, -1, axis=0)) * cross[:, None], axis=0) / (3.0 * twice_area)
    return area, centroid


def linear_square_fraction(values: np.ndarray) -> float:
    """Area fraction of the unit square on the negative side of a fitted plane."""
    values = np.asarray(values, dtype=np.float64).reshape(4)
    if np.max(values) <= 0.0:
        return 1.0
    if np.min(values) > 0.0:
        return 0.0
    points = np.asarray(((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)))
    coeff = _affine_coeff(points, values)
    area, _ = polygon_area_centroid(_clip_polygon([p.copy() for p in points], coeff))
    return float(np.clip(area, 0.0, 1.0))


def linear_axisymmetric_fraction(values: np.ndarray, r0: float, dx: float) -> float:
    """Revolved volume fraction of a linearly clipped ``(r,z)`` unit cell."""
    values = np.asarray(values, dtype=np.float64).reshape(4)
    if np.max(values) <= 0.0:
        return 1.0
    if np.min(values) > 0.0:
        return 0.0
    points = np.asarray(((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)))
    coeff = _affine_coeff(points, values)
    area, centroid = polygon_area_centroid(_clip_polygon([p.copy() for p in points], coeff))
    if area <= 0.0:
        return 0.0
    # V = 2*pi*int(r dA), with r = r0 + dx*x and dA = dx^2 d(x,z).
    weighted = area * (r0 + dx * float(centroid[0]))
    full = np.pi * ((r0 + dx) ** 2 - r0**2) * dx
    return float(np.clip(2.0 * np.pi * dx**2 * weighted / full, 0.0, 1.0))


def _clipped_cube_volume(coeff: np.ndarray) -> float:
    """Volume fraction of the unit cube on the negative side of a plane."""
    values = np.asarray([_plane_value(coeff, p) for p in _CUBE_CORNERS])
    if np.max(values) <= 0.0:
        return 1.0
    if np.min(values) > 0.0:
        return 0.0

    points: list[np.ndarray] = [
        p.copy() for p, value in zip(_CUBE_CORNERS, values) if value <= 0.0
    ]
    for a, b in _CUBE_EDGES:
        fa, fb = values[a], values[b]
        if (fa < 0.0 and fb > 0.0) or (fa > 0.0 and fb < 0.0):
            points.append(_CUBE_CORNERS[a] + (fa / (fa - fb)) * (_CUBE_CORNERS[b] - _CUBE_CORNERS[a]))
    if len(points) < 4:
        return 0.0
    from scipy.spatial import ConvexHull

    unique = np.unique(np.round(np.asarray(points, dtype=np.float64), decimals=14), axis=0)
    if len(unique) < 4:
        return 0.0
    return float(np.clip(ConvexHull(unique).volume, 0.0, 1.0))


def linear_cube_fraction(values: np.ndarray) -> float:
    """Volume fraction of the unit cube on the negative side of a fitted plane."""
    values = np.asarray(values, dtype=np.float64).reshape(8)
    if np.max(values) <= 0.0:
        return 1.0
    if np.min(values) > 0.0:
        return 0.0
    coeff = _affine_coeff(_CUBE_CORNERS, values)
    return _clipped_cube_volume(coeff)


__all__ = [
    "linear_axisymmetric_fraction",
    "linear_cube_fraction",
    "linear_square_fraction",
]
