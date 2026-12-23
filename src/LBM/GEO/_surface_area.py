"""Strict per-cell interface measures (PLIC) -- real radiating surface area.

Role:
    Fill ``TS.radiation_surface`` (dimensionless S/V·dx) from the same PLIC
    interface the cut-cell occupancy uses, so arbitrary STL geometry carries the
    real per-cell area instead of a user-guessed uniform ``surfaceSV``.
Callers:
    ``GEO._strict_geometry.run_strict_geometry``.

Per format: 2D planar -- segment length ``L`` (unit-cell coords), area per unit
depth ``L·dx·1 m``; LBM_ax -- the segment revolved around r=0 (Pappus, exact);
LBM3D -- interface polygon area inside the cube, patch ``A·dx²``.  Grid-aligned
interfaces produce no mixed cells, so the staircase face area between exactly
full and empty cells is the degenerate fallback (exact for an axis-aligned box).

Conservation contract: the raw PLIC patch sum is renormalised in one
multiplicative pass to the geometry's true surface measure (mesh triangle area
for 3D/ax, ``z=0`` contour perimeter for 2D), so ``Σ (S/V)·V_cell = A_total``.
"""

from __future__ import annotations

import numpy as np

from ._plic import (
    _CUBE_CORNERS,
    _CUBE_EDGES,
    _affine_coeff,
    _clip_polygon,
    _clipped_cube_volume,
    _plane_value,
    polygon_area_centroid,
)

_SQUARE_CORNERS = np.asarray(((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)))
_SQUARE_EDGES = ((0, 1), (1, 2), (2, 3), (3, 0))


# Fused entry: one affine fit and one edge walk return both (fraction, patch
# measure) -- bit-identical to the separate fraction/area pair.


def linear_square_fraction_and_length(values: np.ndarray) -> tuple[float, float]:
    """Unit-square area fraction AND interface segment length, one affine fit."""
    values = np.asarray(values, dtype=np.float64).reshape(4)
    if np.max(values) <= 0.0:
        return 1.0, 0.0
    if np.min(values) > 0.0:
        return 0.0, 0.0
    coeff = _affine_coeff(_SQUARE_CORNERS, values)
    poly = _clip_polygon([p.copy() for p in _SQUARE_CORNERS], coeff)
    area, _ = polygon_area_centroid(poly)
    crossings: list[np.ndarray] = []
    for a, b in _SQUARE_EDGES:
        fa = _plane_value(coeff, _SQUARE_CORNERS[a])
        fb = _plane_value(coeff, _SQUARE_CORNERS[b])
        if (fa > 0.0 > fb) or (fb > 0.0 > fa):
            t = fa / (fa - fb)
            crossings.append(_SQUARE_CORNERS[a] + t * (_SQUARE_CORNERS[b] - _SQUARE_CORNERS[a]))
    length = float(np.linalg.norm(crossings[0] - crossings[1])) if len(crossings) == 2 else 0.0
    return float(np.clip(area, 0.0, 1.0)), length


def linear_axisymmetric_fraction_and_area(
    values: np.ndarray, r0: float, dx: float
) -> tuple[float, float]:
    """Revolved volume fraction AND Pappus interface patch, one affine fit."""
    values = np.asarray(values, dtype=np.float64).reshape(4)
    if np.max(values) <= 0.0:
        return 1.0, 0.0
    if np.min(values) > 0.0:
        return 0.0, 0.0
    coeff = _affine_coeff(_SQUARE_CORNERS, values)
    poly = _clip_polygon([p.copy() for p in _SQUARE_CORNERS], coeff)
    area, centroid = polygon_area_centroid(poly)
    if area <= 0.0:
        return 0.0, 0.0
    full = np.pi * ((r0 + dx) ** 2 - r0**2) * dx
    fraction = float(np.clip(2.0 * np.pi * dx**2 * area * (r0 + dx * float(centroid[0])) / full, 0.0, 1.0))
    crossings: list[np.ndarray] = []
    for a, b in _SQUARE_EDGES:
        fa = _plane_value(coeff, _SQUARE_CORNERS[a])
        fb = _plane_value(coeff, _SQUARE_CORNERS[b])
        if (fa > 0.0 > fb) or (fb > 0.0 > fa):
            t = fa / (fa - fb)
            crossings.append(_SQUARE_CORNERS[a] + t * (_SQUARE_CORNERS[b] - _SQUARE_CORNERS[a]))
    patch = 0.0
    if len(crossings) == 2:
        (sx, sz), (ex, ez) = crossings
        r_start, r_end = r0 + dx * float(sx), r0 + dx * float(ex)
        z_start, z_end = dx * float(sz), dx * float(ez)
        length = float(np.hypot(r_end - r_start, z_end - z_start))
        patch = 2.0 * np.pi * 0.5 * (r_start + r_end) * length
    return fraction, patch


def linear_cube_fraction_and_area(values: np.ndarray) -> tuple[float, float]:
    """Cube volume fraction AND interface polygon area, one affine fit."""
    values = np.asarray(values, dtype=np.float64).reshape(8)
    if np.max(values) <= 0.0:
        return 1.0, 0.0
    if np.min(values) > 0.0:
        return 0.0, 0.0
    coeff = _affine_coeff(_CUBE_CORNERS, values)
    fraction = _clipped_cube_volume(coeff)
    points: list[np.ndarray] = []
    for a, b in _CUBE_EDGES:
        fa = _plane_value(coeff, _CUBE_CORNERS[a])
        fb = _plane_value(coeff, _CUBE_CORNERS[b])
        if (fa > 0.0 > fb) or (fb > 0.0 > fa):
            t = fa / (fa - fb)
            points.append(_CUBE_CORNERS[a] + t * (_CUBE_CORNERS[b] - _CUBE_CORNERS[a]))
    area = 0.0
    if len(points) >= 3:
        unique = np.unique(np.round(np.asarray(points), decimals=14), axis=0)
        if len(unique) >= 3:
            normal = coeff[1:]
            norm = float(np.linalg.norm(normal))
            if norm > 1.0e-30:
                normal = normal / norm
                reference = np.asarray((1.0, 0.0, 0.0))
                if abs(float(np.dot(normal, reference))) > 0.9:
                    reference = np.asarray((0.0, 1.0, 0.0))
                basis_u = reference - np.dot(reference, normal) * normal
                basis_u /= np.linalg.norm(basis_u)
                basis_v = np.cross(normal, basis_u)
                flat = np.column_stack((unique @ basis_u, unique @ basis_v))
                centered = flat - flat.mean(axis=0)
                order = np.argsort(np.arctan2(centered[:, 1], centered[:, 0]))
                area, _ = polygon_area_centroid([row.copy() for row in flat[order]])
                area = max(area, 0.0)
    return fraction, area

def _square_interface_segment(values: np.ndarray):
    """End points (unit-cell coords) of the affine interface in a unit square.

    Returns ``None`` for full/empty cells and corner-touching degeneracies (zero
    sampled measure -- the caller's aligned-face fallback handles those).
    """
    values = np.asarray(values, dtype=np.float64).reshape(4)
    if np.max(values) <= 0.0 or np.min(values) > 0.0:
        return None
    coeff = _affine_coeff(_SQUARE_CORNERS, values)
    crossings: list[np.ndarray] = []
    for a, b in _SQUARE_EDGES:
        fa, fb = _plane_value(coeff, _SQUARE_CORNERS[a]), _plane_value(coeff, _SQUARE_CORNERS[b])
        if (fa > 0.0 > fb) or (fb > 0.0 > fa):
            t = fa / (fa - fb)
            crossings.append(_SQUARE_CORNERS[a] + t * (_SQUARE_CORNERS[b] - _SQUARE_CORNERS[a]))
    if len(crossings) != 2:
        return None
    return crossings[0], crossings[1]


def linear_square_interface_length(values: np.ndarray) -> float:
    """Interface segment length inside a unit square (2D planar cut cells)."""
    segment = _square_interface_segment(values)
    if segment is None:
        return 0.0
    return float(np.linalg.norm(segment[0] - segment[1]))


def linear_axisymmetric_interface_area(values: np.ndarray, r0: float, dx: float) -> float:
    """Area of the cell's interface patch revolved around ``r = 0``.

    The PLIC segment is straight, so Pappus is exact: ``A = 2π·r_mid·L``.
    """
    segment = _square_interface_segment(values)
    if segment is None:
        return 0.0
    start, end = segment
    r_start, r_end = r0 + dx * float(start[0]), r0 + dx * float(end[0])
    z_start, z_end = dx * float(start[1]), dx * float(end[1])
    length = float(np.hypot(r_end - r_start, z_end - z_start))
    return 2.0 * np.pi * 0.5 * (r_start + r_end) * length


def linear_cube_interface_area(values: np.ndarray) -> float:
    """Interface polygon area inside a unit cube (3D cut cells).

    The zero level set crosses cube edges in an even number of points; ordered by
    in-plane angle they bound the polygon.
    """
    values = np.asarray(values, dtype=np.float64).reshape(8)
    if np.max(values) <= 0.0 or np.min(values) > 0.0:
        return 0.0
    coeff = _affine_coeff(_CUBE_CORNERS, values)
    points: list[np.ndarray] = []
    for a, b in _CUBE_EDGES:
        fa, fb = _plane_value(coeff, _CUBE_CORNERS[a]), _plane_value(coeff, _CUBE_CORNERS[b])
        if (fa > 0.0 > fb) or (fb > 0.0 > fa):
            t = fa / (fa - fb)
            points.append(_CUBE_CORNERS[a] + t * (_CUBE_CORNERS[b] - _CUBE_CORNERS[a]))
    if len(points) < 3:
        return 0.0
    unique = np.unique(np.round(np.asarray(points), decimals=14), axis=0)
    if len(unique) < 3:
        return 0.0
    normal = coeff[1:]
    norm = float(np.linalg.norm(normal))
    if norm <= 1.0e-30:
        return 0.0
    normal = normal / norm
    reference = np.asarray((1.0, 0.0, 0.0))
    if abs(float(np.dot(normal, reference))) > 0.9:
        reference = np.asarray((0.0, 1.0, 0.0))
    basis_u = reference - np.dot(reference, normal) * normal
    basis_u /= np.linalg.norm(basis_u)
    basis_v = np.cross(normal, basis_u)
    flat = np.column_stack((unique @ basis_u, unique @ basis_v))
    # The interface polygon is convex (plane ∩ cube), so ordering by angle around
    # its own centroid is valid; around the projection origin it can bowtie.
    centered = flat - flat.mean(axis=0)
    order = np.argsort(np.arctan2(centered[:, 1], centered[:, 0]))
    area, _ = polygon_area_centroid([row.copy() for row in flat[order]])
    # No unit-interval clip: a planar section of the unit cube reaches √3
    # (the x+y+z=1.5 hexagon).
    return float(max(area, 0.0))


def renormalize_interface_area(area: np.ndarray, target: float) -> float:
    """Scale a per-cell interface-area field so ``Σ area == target`` exactly.

    One multiplicative pass over the positive entries preserves the PLIC
    distribution.  Returns the integrated total; a positive target with no
    interface cells raises.
    """
    area = np.asarray(area, dtype=np.float64)
    total = float(area.sum())
    if target <= 0.0:
        area[...] = 0.0
        return 0.0
    if total <= 0.0:
        raise ValueError(
            f"strict interface area: no interface cells found but target measure "
            f"is {target:.9e} — the geometry is probably degenerate on this grid"
        )
    area *= target / total
    integrated = float(area.sum())
    if abs(integrated / target - 1.0) > 1.0e-12:
        raise ValueError(f"interface area renormalization stalled at {integrated / target - 1.0:.3e}")
    return integrated


__all__ = [
    "linear_axisymmetric_fraction_and_area",
    "linear_axisymmetric_interface_area",
    "linear_cube_fraction_and_area",
    "linear_cube_interface_area",
    "linear_square_fraction_and_length",
    "linear_square_interface_length",
    "renormalize_interface_area",
]
