"""Strict STL cut-cell pipeline (moved verbatim from StlReader._strict_geometry).

Flow: closed-manifold check + mesh measures -> corner grid (3D / 2D planar / ax)
-> VTK implicit distance + select_enclosed_points sign + float snap -> per mixed
cell PLIC (one affine fit for volume fraction and interface area) -> aligned-face
staircase fallback -> area renormalisation -> volume measure correction.
"""

from __future__ import annotations

import numpy as np

from ._mesh_measures import (
    align_face_area,
    planar_area,
    planar_perimeter,
    triangle_measures,
)


def run_strict_geometry(
    reader,
    mesh,
    *,
    axisymmetric: bool = False,
    target_measure=None,
    metric_mesh=None,
    metric_values=None,
    target_area=None,
):
    """Build a linear cut-cell occupancy and return mesh measures.

    The signed implicit distance is sampled on cell corners; a local affine
    interface then clips each square/cube.  Only the occupancy is replaced -- the
    legacy surface and distance fields are unchanged.
    """
    # fail-closed: an unknown n_open_edges must read as "open edges exist"
    is_manifold = bool(getattr(mesh, "is_manifold", False))
    n_open_edges = int(getattr(mesh, "n_open_edges", 1))
    if not is_manifold or n_open_edges:
        raise ValueError(
            "strict STL volume fraction requires a closed manifold mesh"
        )

    import pyvista as pv

    from ._surface_area import (
        linear_axisymmetric_fraction_and_area,
        linear_cube_fraction_and_area,
        linear_square_fraction_and_length,
        renormalize_interface_area,
    )
    from ._volume_fraction import cell_weights

    is_planar_2d = reader.dimension == 2 and not axisymmetric
    metric_mesh = mesh if metric_mesh is None else metric_mesh
    if metric_values is None:
        metric_values = triangle_measures(metric_mesh)
    _mesh_volume, _mesh_area = metric_values
    if target_measure is not None:
        _mesh_volume = float(target_measure)
    if is_planar_2d:
        target = float(planar_area(metric_mesh)) if target_measure is None else float(target_measure)
    else:
        target = _mesh_volume
    if not np.isfinite(target) or target <= 0.0:
        raise ValueError("strict STL geometry produced no positive target measure")
    surface_area = _mesh_area if target_area is None else float(target_area)
    # Radiating surface target: true interface measure in this format's convention
    # (3D/ax: revolved mesh area in m²; 2D planar: z=0 perimeter → area per unit depth).
    area_target = surface_area if not is_planar_2d else float(planar_perimeter(metric_mesh))

    if reader.dimension == 3:
        nx, ny, nz = int(reader.nx), int(reader.ny), int(reader.nz)
        gx = np.arange(nx + 1, dtype=np.float64) * reader.dx
        gy = np.arange(ny + 1, dtype=np.float64) * reader.dx
        gz = np.arange(nz + 1, dtype=np.float64) * reader.dx
        xx, yy, zz = np.meshgrid(gx, gy, gz, indexing="ij")
        points = np.column_stack((xx.ravel(), yy.ravel(), zz.ravel()))
    elif is_planar_2d:
        nx, ny = int(reader.nx), int(reader.ny)
        gx = np.arange(nx + 1, dtype=np.float64) * reader.dx
        gy = np.arange(ny + 1, dtype=np.float64) * reader.dx
        xx, yy = np.meshgrid(gx, gy, indexing="ij")
        points = np.column_stack((xx.ravel(), yy.ravel(), np.zeros(xx.size)))
    else:
        nr, nz = int(reader.nx + 1), int(reader.ny)
        gx = np.arange(nr + 1, dtype=np.float64) * reader.dx
        gz = (np.arange(nz + 1, dtype=np.float64) - 0.5) * reader.dx
        rr, zz = np.meshgrid(gx, gz, indexing="ij")
        points = np.column_stack((rr.ravel(), zz.ravel(), np.zeros(rr.size)))

    cloud = pv.PolyData(points)
    signed = np.asarray(
        cloud.compute_implicit_distance(mesh, inplace=False)["implicit_distance"],
        dtype=np.float64,
    )
    selected = cloud.select_enclosed_points(
        mesh, tolerance=0.0, check_surface=True
    )
    inside = np.asarray(selected["SelectedPoints"], dtype=bool)
    signed = np.abs(signed)
    signed[inside] *= -1.0
    # Snap round-off distances to exact 0 (inside convention is ``<= 0``): STL
    # vertices are float32, so a "grid-aligned" CAD box misses the grid planes by
    # ~1e-7 relative and its boundary layer becomes fake cut cells (alpha = 1-1e-8,
    # invisible to ``solid >= 1``) with numerically undefined PLIC planes.
    # 1e-6·scale is ~10 f32 ulps (10 nm on a 10 mm domain).
    snap_tol = 1.0e-6 * max(
        float(reader.X), float(reader.Y), float(reader.Z),
        float(np.max(np.abs(np.asarray(mesh.bounds, dtype=np.float64)))),
    )
    signed[np.abs(signed) <= snap_tol] = 0.0

    if reader.dimension == 3:
        signed = signed.reshape((reader.nx + 1, reader.ny + 1, reader.nz + 1))
        alpha = np.zeros((reader.nx, reader.ny, reader.nz), dtype=np.float64)
        interface = np.zeros_like(alpha)
        values = np.stack(
            (
                signed[:-1, :-1, :-1], signed[1:, :-1, :-1],
                signed[1:, 1:, :-1], signed[:-1, 1:, :-1],
                signed[:-1, :-1, 1:], signed[1:, :-1, 1:],
                signed[1:, 1:, 1:], signed[:-1, 1:, 1:],
            ),
            axis=-1,
        )
        alpha[np.all(values <= 0.0, axis=-1)] = 1.0
        mixed = (np.min(values, axis=-1) < 0.0) & (np.max(values, axis=-1) > 0.0)
        for i, j, k in np.argwhere(mixed):
            # fused: one affine fit serves both volume fraction and patch area
            alpha[i, j, k], patch = linear_cube_fraction_and_area(values[i, j, k])
            interface[i, j, k] = patch * reader.dx**2
        align_face_area(interface, alpha, reader.dx * reader.dx)
        weights = cell_weights(alpha.shape, reader.dx, axisymmetric=False)
    elif is_planar_2d:
        signed = signed.reshape((reader.nx + 1, reader.ny + 1))
        alpha = np.zeros((reader.nx, reader.ny), dtype=np.float64)
        interface = np.zeros_like(alpha)
        for i in range(reader.nx):
            for j in range(reader.ny):
                corner_values = np.asarray(
                    (signed[i, j], signed[i + 1, j],
                     signed[i + 1, j + 1], signed[i, j + 1])
                )
                # fused: one affine fit serves both fraction and interface length
                alpha[i, j], length = linear_square_fraction_and_length(corner_values)
                # per-unit-depth: patch area = length·dx·(1 m depth)
                interface[i, j] = length * reader.dx
        align_face_area(interface, alpha, reader.dx)
        alpha = alpha[..., None]
        interface = interface[..., None]
        weights = np.full(alpha.shape, reader.dx**2, dtype=np.float64)
    else:
        signed = signed.reshape((reader.nx + 2, reader.ny + 1))
        alpha = np.zeros((reader.nx + 1, reader.ny), dtype=np.float64)
        interface = np.zeros_like(alpha)
        for i in range(reader.nx + 1):
            for j in range(reader.ny):
                corner_values = np.asarray(
                    (signed[i, j], signed[i + 1, j],
                     signed[i + 1, j + 1], signed[i, j + 1])
                )
                alpha[i, j], patch = linear_axisymmetric_fraction_and_area(
                    corner_values, i * reader.dx, reader.dx,
                )
                interface[i, j] = patch
        align_face_area(interface, alpha, reader.dx, axisymmetric=True)
        weights = cell_weights(alpha.shape, reader.dx, axisymmetric=True)

    raw_area = float(interface.sum())
    interface_total = renormalize_interface_area(interface, area_target)

    raw = float(np.sum(alpha * weights))
    domain_measure = float(np.sum(weights))
    if raw <= 0.0 or target > domain_measure * (1.0 + 1.0e-12):
        raise ValueError(
            f"strict STL cut-cell measure mismatch: raw={raw:.9e}, "
            f"target={target:.9e}, domain={domain_measure:.9e}"
        )
    active = (alpha > 0.0) & (alpha < 1.0)
    cut_count = int(np.count_nonzero(active))
    measure_tol = 1.0e-12
    for _ in range(32):
        current = float(np.sum(alpha * weights))
        delta = target - current
        if abs(delta) <= max(1.0e-15 * target, 1.0e-30):
            break
        if delta > 0.0:
            capacity = (1.0 - alpha) * weights
        else:
            capacity = alpha * weights
        usable = active & (capacity > 0.0)
        available = float(np.sum(capacity[usable]))
        if available <= 0.0:
            if abs(delta) <= 1.0e-6 * target:
                # No cut cells and the residue is float32 noise in the mesh measure
                # itself: the occupancy is the exact geometry on this grid.
                measure_tol = 1.0e-6
                break
            raise ValueError(
                f"strict STL measure correction has insufficient cut-cell capacity: "
                f"delta={delta:.9e}, capacity={available:.9e}, "
                f"raw={raw:.9e}, target={target:.9e}, "
                f"alpha=[{alpha.min():.3e},{alpha.max():.3e}], cut={int(np.count_nonzero(active))}"
            )
        if abs(delta) > available * (1.0 + 1.0e-12):
            raise ValueError(
                f"strict STL measure correction has insufficient cut-cell capacity: "
                f"delta={delta:.9e}, capacity={available:.9e}, "
                f"raw={raw:.9e}, target={target:.9e}, "
                f"alpha=[{alpha.min():.3e},{alpha.max():.3e}], cut={int(np.count_nonzero(active))}"
            )

        fraction = min(1.0, abs(delta) / available)
        if delta > 0.0:
            alpha[usable] += fraction * (1.0 - alpha[usable])
        else:
            alpha[usable] -= fraction * alpha[usable]
        active = active & (alpha > 1.0e-15) & (alpha < 1.0 - 1.0e-15)
    integrated = float(np.sum(alpha * weights))
    if abs(integrated / target - 1.0) > measure_tol:
        raise ValueError(
            f"strict STL measure correction stalled at {integrated / target - 1.0:.3e}"
        )
    return {
        "occupancy": alpha,
        "mesh_volume_m3": _mesh_volume,
        "surface_area_m2": surface_area,
        "target_measure": target,
        "raw_measure": raw,
        "integrated_measure": integrated,
        "cut_cells": cut_count,
        "occupancy_min": float(alpha.min()),
        "occupancy_max": float(alpha.max()),
        "interface_area": interface,
        "interface_area_target": float(area_target),
        "interface_area_raw": raw_area,
        "interface_area_integrated": float(interface_total),
        "interface_area_cells": int(np.count_nonzero(interface > 0.0)),
    }
