"""Analytic partial-volume (VOF-style) occupancy for spherical solid zones.

Role:
    Replace the node-sampled, then binarised, STL occupancy of a sphere with the
    analytic per-cell volume fraction ``alpha in [0, 1]``.
Callers:
    ``src/LBM/config/_case_factory.py`` (zone ``volumeFraction``); the solvers'
    solid and porosity fields.

Why: sampling at grid NODES and binarising is wrong by O(DX) on a curved
interface -- measured +22.2 % (LBM_ax) / -22.2 % (LBM3D) on the Park 3 mm sphere
at DX = 1 mm, with opposite signs -- and solid mass, heat capacity and the wood
initial condition are all volume-weighted.  The occupancy is static, so only the
cut-cell fraction is needed (no VOF advection).

Grid conventions: ``LBM_ax`` cell ``(i, j)`` covers ``r in [i*dx, (i+1)*dx]``,
``z in [(j-0.5)*dx, (j+0.5)*dx]``; its control volume is the revolved annulus
``pi*(r_o^2 - r_i^2)*dx``.  ``LBM3D`` node ``index*dx`` is the cell's lower corner
(volume ``dx^3``); the cut volume ``int A(x) dx`` is Gauss-Legendre integrated on
sub-intervals split at every branch change, then renormalised to machine
precision.
"""

from __future__ import annotations

import numpy as np

_GAUSS_ORDER = 16
_GAUSS_X, _GAUSS_W = np.polynomial.legendre.leggauss(_GAUSS_ORDER)


def occupancy_fraction(mask) -> np.ndarray:
    """Normalise a geometry occupancy mask to a float fraction in ``[0, 1]``.

    Consumers must use this instead of ``(mask > 0) * 1.0`` -- re-binarising
    silently undoes the ``volumeFraction`` correction.
    """
    return np.clip(np.asarray(mask, dtype=np.float64), 0.0, 1.0)


def cell_weights(shape, dx: float, *, axisymmetric: bool) -> np.ndarray:
    """Physical volume represented by each occupancy cell."""
    if axisymmetric:
        nr, nz = shape
        radius = (np.arange(nr, dtype=np.float64) + 0.5) * dx
        return 2.0 * np.pi * radius[:, None] * np.full((1, nz), dx * dx)
    return np.full(tuple(shape), dx**3, dtype=np.float64)


def _segment_primitive(t: float, radius: float) -> float:
    """Antiderivative of sqrt(radius^2 - t^2) evaluated at ``t``."""
    clipped = float(np.clip(t, -radius, radius))
    return 0.5 * (
        clipped * np.sqrt(max(radius * radius - clipped * clipped, 0.0))
        + radius * radius * float(np.arcsin(clipped / radius))
    )


def _disc_box_area(lo_y: float, hi_y: float, lo_z: float, hi_z: float, radius: float) -> float:
    """Exact area of ``{y^2 + z^2 <= radius^2}`` clipped to an axis-aligned box."""
    if radius <= 0.0 or hi_y <= lo_y or hi_z <= lo_z:
        return 0.0
    x_lo, x_hi = max(lo_y, -radius), min(hi_y, radius)
    if x_hi <= x_lo:
        return 0.0
    cuts = [x_lo, 0.0, x_hi]
    for bound in (lo_z, hi_z):
        offset = abs(bound)
        if offset < radius:
            chord = np.sqrt(radius * radius - offset * offset)
            cuts.extend(value for value in (-chord, chord) if x_lo < value < x_hi)
    grid = np.unique(np.clip(np.asarray(cuts, dtype=np.float64), x_lo, x_hi))

    area = 0.0
    for u, v in zip(grid[:-1], grid[1:]):
        if v <= u:
            continue
        mid = 0.5 * (u + v)
        chord = np.sqrt(max(radius * radius - mid * mid, 0.0))
        upper_is_flat = chord >= hi_z
        lower_is_flat = chord >= -lo_z
        upper = hi_z if upper_is_flat else chord
        lower = lo_z if lower_is_flat else -chord
        if upper <= lower:
            continue
        if upper_is_flat:
            area += hi_z * (v - u)
        else:
            area += _segment_primitive(v, radius) - _segment_primitive(u, radius)
        # lower edge is max(lo_z, -chord): subtracting a negative chord ADDS the
        # segment integral again, which a bare "-=" gets wrong.
        if lower_is_flat:
            area -= lo_z * (v - u)
        else:
            area += _segment_primitive(v, radius) - _segment_primitive(u, radius)
    return float(max(area, 0.0))


def _gl_panel(f, u: float, v: float) -> float:
    nodes = 0.5 * (v - u) * _GAUSS_X + 0.5 * (v + u)
    weights = 0.5 * (v - u) * _GAUSS_W
    return float(np.dot(weights, [f(x) for x in nodes]))


def _gauss_on(f, u: float, v: float, scale: float, depth: int = 0) -> float:
    """Adaptive Gauss-Legendre on ``[u, v]``.

    Plain 16-node GL leaves ~4e-7 relative residue per cut cell (``sqrt(R^2-x^2)``
    has an infinite derivative at the poles); refining only where the two-panel
    estimate disagrees removes it.
    """
    mid = 0.5 * (u + v)
    whole = _gl_panel(f, u, v)
    halves = _gl_panel(f, u, mid) + _gl_panel(f, mid, v)
    if depth >= 6 or abs(halves - whole) <= 1.0e-15 * scale:
        return halves
    return _gauss_on(f, u, mid, scale, depth + 1) + _gauss_on(f, mid, v, scale, depth + 1)


def _sphere_box_volume(box: np.ndarray, center: np.ndarray, radius: float) -> float:
    """Volume of a sphere clipped to one Cartesian cell.

    ``box`` is ``[x0, y0, z0, x1, y1, z1]``, ``center`` the sphere center;
    ``V = int A(x) dx`` with ``A`` the analytic disc/box overlap of the slice.
    """
    x0, y0, z0, x1, y1, z1 = (float(value) for value in box)
    cx, cy, cz = (float(value) for value in center)
    lo_x, hi_x = max(x0, cx - radius), min(x1, cx + radius)
    if hi_x <= lo_x:
        return 0.0
    rel_y = (y0 - cy, y1 - cy)
    rel_z = (z0 - cz, z1 - cz)
    edge = [abs(rel_y[0]), abs(rel_y[1]), abs(rel_z[0]), abs(rel_z[1])]
    far = np.hypot(max(edge[0], edge[1]), max(edge[2], edge[3]))
    near_y = 0.0 if rel_y[0] <= 0.0 <= rel_y[1] else min(edge[0], edge[1])
    near_z = 0.0 if rel_z[0] <= 0.0 <= rel_z[1] else min(edge[2], edge[3])
    near = np.hypot(near_y, near_z)

    cuts = [lo_x, cx, hi_x]
    for threshold in (*edge, far, near):
        if 0.0 < threshold < radius:
            offset = np.sqrt(radius * radius - threshold * threshold)
            cuts.extend(
                value for value in (cx - offset, cx + offset) if lo_x < value < hi_x
            )
    grid = np.unique(np.clip(np.asarray(cuts, dtype=np.float64), lo_x, hi_x))

    def _slice_area(x: float) -> float:
        slice_radius = np.sqrt(max(radius * radius - (x - cx) ** 2, 0.0))
        return _disc_box_area(rel_y[0], rel_y[1], rel_z[0], rel_z[1], slice_radius)

    volume = 0.0
    box_volume = (x1 - x0) * (y1 - y0) * (z1 - z0)
    for u, v in zip(grid[:-1], grid[1:]):
        if v > u:
            volume += _gauss_on(_slice_area, u, v, box_volume)
    return float(max(volume, 0.0))


def _arc_in_rect(rho: float, rel_y: tuple[float, float], rel_z: tuple[float, float]) -> float:
    """Angular measure (rad) of ``y^2 + z^2 = rho^2`` inside a ``(y, z)`` box.

    ``rel_y``/``rel_z`` are the box bounds relative to the circle centre.  The
    circle/box intersection is a union of arcs, so clipping at every line crossing
    (``cos(phi) = y/rho`` -> ``+/- arccos``, ``sin(phi) = z/rho`` -> ``arcsin`` and
    ``pi - arcsin``) and testing each interval mid-angle is exact.
    """
    if rho <= 0.0:
        return 0.0
    y0, y1 = rel_y
    z0, z1 = rel_z
    two_pi = 2.0 * np.pi
    cuts: list[float] = []
    for bound in (y0, y1):
        if -rho < bound < rho:
            angle = float(np.arccos(bound / rho))
            cuts.extend((angle % two_pi, (two_pi - angle) % two_pi))
    for bound in (z0, z1):
        if -rho < bound < rho:
            angle = float(np.arcsin(bound / rho))
            cuts.extend((angle % two_pi, (np.pi - angle) % two_pi))
    edges = [0.0] + sorted(set(cuts))
    total = 0.0
    for index, start in enumerate(edges):
        stop = edges[index + 1] if index + 1 < len(edges) else two_pi
        if stop <= start:
            continue
        mid = 0.5 * (start + stop)
        y, z = rho * np.cos(mid), rho * np.sin(mid)
        if y0 <= y <= y1 and z0 <= z <= z1:
            total += stop - start
    return total


def _sphere_box_patch(box: np.ndarray, center: np.ndarray, radius: float) -> float:
    """Exact area of the sphere's surface inside one Cartesian cell.

    Slice at fixed ``x``: the sphere element collapses onto the angle swept on the
    circle ``rho = sqrt(R^2 - x^2)``, and ``dA = R dphi dx``, so the patch is
    ``int R * arc(rho(x)) dx``.  The arc topology only changes where ``rho`` equals a
    box bound or a box-corner radius; the integrand is analytic between those, so
    adaptive Gauss-Legendre reaches round-off.
    """
    x0, y0, z0, x1, y1, z1 = (float(value) for value in box)
    cx, cy, cz = (float(value) for value in center)
    radius = float(radius)
    lo_x = max(x0 - cx, -radius)
    hi_x = min(x1 - cx, radius)
    if hi_x <= lo_x:
        return 0.0
    rel_y = (y0 - cy, y1 - cy)
    rel_z = (z0 - cz, z1 - cz)
    critical = [abs(value) for value in (*rel_y, *rel_z)]
    critical.extend(np.hypot(dy, dz) for dy in rel_y for dz in rel_z)
    cuts = [lo_x, hi_x]
    for bound in critical:
        if 0.0 < bound < radius:
            offset = np.sqrt(radius * radius - bound * bound)
            cuts.extend((-offset, offset))
    grid = np.unique(np.clip(np.asarray(cuts, dtype=np.float64), lo_x, hi_x))

    def _integrand(x: float) -> float:
        slice_radius = np.sqrt(max(radius * radius - x * x, 0.0))
        return radius * _arc_in_rect(slice_radius, rel_y, rel_z)

    scale = 2.0 * np.pi * radius * (hi_x - lo_x)
    total = 0.0
    for u, v in zip(grid[:-1], grid[1:]):
        if v > u:
            total += _gauss_on(_integrand, u, v, scale)
    return float(max(total, 0.0))


def cartesian_sphere_patch_areas(
    shape, dx: float, center, radius: float
) -> np.ndarray:
    """Per-cell area of the analytic sphere's surface (``Sigma == 4 pi R^2``).

    The radiating surface of a cut cell is the sphere patch inside it, so the book
    is geometric -- no sampling, no nearest-cell assignment, and Archimedes'
    invariant holds row by row: any slab of thickness ``h`` between cell faces
    carries exactly ``2 pi R h``.
    """
    alpha = cartesian_sphere_occupancy(shape, dx, center, radius)
    center = np.asarray(center, dtype=np.float64)
    patch = np.zeros(tuple(int(value) for value in shape), dtype=np.float64)
    cut = np.argwhere((alpha > 0.0) & (alpha < 1.0))
    for i, j, k in cut:
        corner = np.asarray(
            (i * dx - center[0], j * dx - center[1], k * dx - center[2]),
            dtype=np.float64,
        )
        patch[i, j, k] = _sphere_box_patch(
            np.concatenate((corner, corner + dx)), np.zeros(3), radius
        )
    return patch


def cartesian_sphere_occupancy(shape, dx: float, center, radius: float) -> np.ndarray:
    """Per-cell occupancy of a sphere on a Cartesian grid (node = lower corner).

    Provably full/empty cells are snapped to exactly ``1.0``/``0.0``: closed-form
    arithmetic can land at ``1 - 1ulp`` and consumers test ``solid >= 1``.
    """
    nx, ny, nz = (int(value) for value in shape)
    center = np.asarray(center, dtype=np.float64)
    alpha = np.zeros((nx, ny, nz), dtype=np.float64)
    reach = radius + dx
    span = [
        (max(int(np.floor((center[axis] - reach) / dx)), 0),
         min(int(np.ceil((center[axis] + reach) / dx)), size))
        for axis, size in enumerate((nx, ny, nz))
    ]
    for i in range(*span[0]):
        for j in range(*span[1]):
            for k in range(*span[2]):
                corner = np.asarray((i * dx, j * dx, k * dx), dtype=np.float64)
                low = corner - center
                high = corner + dx - center
                far = np.linalg.norm(np.maximum(np.abs(low), np.abs(high)))
                if far <= radius:
                    alpha[i, j, k] = 1.0
                    continue
                near_axis = np.where(
                    np.sign(low) == np.sign(high), np.minimum(np.abs(low), np.abs(high)), 0.0
                )
                near = float(np.linalg.norm(near_axis))
                if near >= radius:
                    continue
                box = np.concatenate((corner, corner + dx))
                alpha[i, j, k] = np.clip(_sphere_box_volume(box, center, radius) / dx**3, 0.0, 1.0)
    return alpha


def axisymmetric_sphere_occupancy(
    nr: int, nz: int, dx: float, zc: float, radius: float
) -> np.ndarray:
    """Per-cell occupancy of a sphere centred on the ``r = 0`` axis (closed form).

    Revolved volume is ``pi * int (min(r_o, rho)^2 - r_i^2)^+ dz`` with
    ``rho = sqrt(R^2 - z^2)``; the integrand is piecewise polynomial, so the
    integral is exact.  Full/empty cells snap to ``1.0``/``0.0`` before arithmetic.
    """
    alpha = np.zeros((int(nr), int(nz)), dtype=np.float64)
    inner = np.arange(nr, dtype=np.float64) * dx
    outer = inner + dx
    # 轴向格 j 覆盖 [j*dx, (j+1)*dx]，与径向 [i*dx, (i+1)*dx]、cell_weights 的
    # r=(i+0.5)dx 以及 sampling 的 (k+0.5)dx 同一套格子。曾经写成 (j-0.5)*dx：
    # 那个半格偏移让球心整体漂到 zc+0.5dx（探针实测 150.5 mm vs 配置 150.0），
    # 体积守恒（平移不改体积）所以没有门能看见，但把"表面格"从 69 % 覆盖变成
    # 全满格，2D/ax 与 3D 的表面温度读数因此不是同一个量。
    z_lo = np.arange(nz, dtype=np.float64) * dx - zc
    z_hi = z_lo + dx
    for i in range(nr):
        r_in, r_out = inner[i], outer[i]
        cell_volume = np.pi * (r_out * r_out - r_in * r_in) * dx
        w_in = np.sqrt(max(radius * radius - r_in * r_in, 0.0))
        w_out = np.sqrt(max(radius * radius - r_out * r_out, 0.0))
        coeff = radius * radius - r_in * r_in

        def _partial(t: float) -> float:
            return coeff * t - t**3 / 3.0

        for j in range(nz):
            u0, u1 = z_lo[j], z_hi[j]
            mid = 0.5 * (u0 + u1)
            # farthest/nearest point of the (r, z) rectangle from the disc centre
            if np.hypot(r_out, abs(mid) + 0.5 * dx) <= radius:
                alpha[i, j] = 1.0  # provably full: exactly 1.0, not 1 - 1ulp
                continue
            if np.hypot(r_in, max(abs(mid) - 0.5 * dx, 0.0)) >= radius:
                continue  # provably empty
            volume = 0.0
            lo, hi = max(u0, -w_out), min(u1, w_out)
            if hi > lo:  # annulus fully inside the sphere at this height
                volume += (r_out * r_out - r_in * r_in) * (hi - lo)
            for side_lo, side_hi in ((max(u0, -w_in), min(u1, -w_out)), (max(u0, w_out), min(u1, w_in))):
                if side_hi > side_lo:  # partially covered annulus
                    volume += _partial(side_hi) - _partial(side_lo)
            alpha[i, j] = np.clip(volume * np.pi / cell_volume, 0.0, 1.0)
    return alpha


def analytic_sphere_occupancy(
    shape, dx: float, specs, *, axisymmetric: bool, tolerance: float = 1.0e-6
) -> tuple[np.ndarray, float, float]:
    """Occupancy for analytic spheres, strictly volume-conserving.

    ``specs`` is a sequence of ``(center, radius)`` pairs; returns
    ``(alpha, exact_volume, integrated_volume)`` with the integrated volume driven
    to the analytic one at machine precision.  The pre-correction error is checked
    against ``tolerance``, so renormalisation absorbs round-off only.  Overlapping
    specs are unsupported (the union takes ``max`` while the target sums both).
    """
    weights = cell_weights(shape, dx, axisymmetric=axisymmetric)
    alpha = np.zeros(weights.shape, dtype=np.float64)
    exact = 0.0
    for center, radius in specs:
        center = np.asarray(center, dtype=np.float64)
        radius = float(radius)
        if axisymmetric:
            if abs(center[0]) > max(dx * 1.0e-9, 1.0e-15):
                raise ValueError("axisymmetric analytic occupancy needs the center on r=0")
            one = axisymmetric_sphere_occupancy(weights.shape[0], weights.shape[1], dx, center[1], radius)
        else:
            one = cartesian_sphere_occupancy(weights.shape, dx, center, radius)
        alpha = np.maximum(alpha, one)
        exact += 4.0 / 3.0 * np.pi * radius**3
    integrated = float(np.sum(alpha * weights))
    if integrated <= 0.0:
        raise ValueError("analytic occupancy produced no solid volume")
    if abs(integrated / exact - 1.0) > tolerance:
        raise ValueError(
            f"analytic occupancy volume error {integrated / exact - 1.0:.3e} exceeds "
            f"{tolerance:.1e}; the sphere is probably clipped by the domain"
        )
    # Absorb the residue in the genuine cut cells only: cells fully inside must stay
    # at exactly 1.0 (the ``solid`` field enforces [0, 1]), so a global rescale is
    # not acceptable.  With |delta/basis| <= 10*tolerance and alpha <= 1 - 10*tolerance
    # the product cannot reach 1.
    headroom = 10.0 * tolerance
    absorbers = (alpha > 0.0) & (alpha <= 1.0 - headroom)
    best = float("inf")
    for _ in range(6):
        delta = exact - float(np.sum(alpha * weights))
        if delta == 0.0 or abs(delta) >= best:  # rounding floor reached
            break
        if not np.any(absorbers):
            if abs(delta / exact) > 1.0e-12:
                raise ValueError("volume residue with no cut cells able to absorb it")
            break
        basis = float(np.sum(alpha[absorbers] * weights[absorbers]))
        shift = delta / basis
        if abs(shift) > headroom:
            raise ValueError(f"volume residue {shift:.3e} too large to absorb safely")
        alpha[absorbers] *= 1.0 + shift
        best = min(best, abs(delta))
    integrated = float(np.sum(alpha * weights))
    if abs(integrated / exact - 1.0) > 1.0e-14:
        raise ValueError(f"volume renormalization stalled at {integrated / exact - 1.0:.3e}")
    return alpha, exact, integrated


__all__ = [
    "analytic_sphere_occupancy",
    "axisymmetric_sphere_occupancy",
    "cartesian_sphere_occupancy",
    "cell_weights",
    "occupancy_fraction",
]
