"""Mesh-level measures for closed STL surfaces (pure functions, from StlReader)."""

from __future__ import annotations

import numpy as np


def triangle_measures(mesh) -> tuple[float, float]:
    """Compute translation-invariant closed-mesh volume and triangle area."""
    faces = np.asarray(mesh.faces, dtype=np.int64).reshape(-1, 4)
    if faces.size == 0 or not np.all(faces[:, 0] == 3):
        raise ValueError("strict STL geometry requires triangular faces")
    triangles = np.asarray(mesh.points, dtype=np.float64)[faces[:, 1:]]
    edge_a = triangles[:, 1] - triangles[:, 0]
    edge_b = triangles[:, 2] - triangles[:, 0]
    cross = np.cross(edge_a, edge_b)
    area = float(0.5 * np.linalg.norm(cross, axis=1).sum())
    volume = float(abs(np.einsum("ij,ij->i", triangles[:, 0], cross).sum()) / 6.0)
    return volume, area
def planar_area(mesh, z0: float = 0.0) -> float:
    """Return the area enclosed by the mesh/``z=z0`` intersection."""
    import pyvista as pv
    from vtkmodules.vtkCommonDataModel import vtkPlane
    from vtkmodules.vtkFiltersCore import vtkCutter
    from vtkmodules.vtkFiltersGeneral import vtkContourTriangulator

    plane = vtkPlane()
    plane.SetOrigin(0.0, 0.0, z0)
    plane.SetNormal(0.0, 0.0, 1.0)
    cutter = vtkCutter()
    cutter.SetCutFunction(plane)
    cutter.SetInputData(mesh)
    cutter.Update()
    contour = cutter.GetOutput()
    if contour.GetNumberOfCells() == 0:
        return 0.0
    triangulator = vtkContourTriangulator()
    triangulator.SetInputData(contour)
    triangulator.Update()
    return float(pv.wrap(triangulator.GetOutput()).area)
def planar_perimeter(mesh, z0: float = 0.0) -> float:
    """Total length of the mesh/``z=z0`` intersection contours.

    The 2D-planar interface-area target: ``perimeter·dx`` per cell,
    ``perimeter·1 m`` in total.
    """
    import pyvista as pv
    from vtkmodules.vtkCommonDataModel import vtkPlane
    from vtkmodules.vtkFiltersCore import vtkCutter

    plane = vtkPlane()
    plane.SetOrigin(0.0, 0.0, z0)
    plane.SetNormal(0.0, 0.0, 1.0)
    cutter = vtkCutter()
    cutter.SetCutFunction(plane)
    cutter.SetInputData(mesh)
    cutter.Update()
    contour = pv.wrap(cutter.GetOutput())
    points = np.asarray(contour.points)
    lines = np.asarray(contour.lines)
    if points.size == 0 or lines.size == 0:
        return 0.0
    total = 0.0
    i = 0
    while i < lines.size:
        count = int(lines[i])
        strip = lines[i + 1: i + 1 + count]
        for a, b in zip(strip[:-1], strip[1:]):
            total += float(np.linalg.norm(points[a] - points[b]))
        i += count + 1
    return total
def align_face_area(interface, alpha, face_measure, axisymmetric=False):
    """Aligned-surface fallback: staircase face area between full/empty cells.

    A grid-aligned interface produces no mixed cells (on-surface corners snap to
    exactly 0 = inside), so the PLIC patch sum is zero there; for an axis-aligned
    box this staircase area *is* the exact area, and for smooth geometry
    full/empty face-adjacency cannot occur, so it never double-counts.
    """
    full = alpha >= 1.0
    empty = alpha <= 0.0
    if interface.ndim == 3:
        for axis in range(3):
            lead = tuple(slice(0, -1) if a == axis else slice(None) for a in range(3))
            lag = tuple(slice(1, None) if a == axis else slice(None) for a in range(3))
            interface[lead] += face_measure * (full[lead] & empty[lag])
            interface[lag] += face_measure * (full[lag] & empty[lead])
        return
    if axisymmetric:
        dx = float(face_measure)
        nr = alpha.shape[0]
        # r-faces at r=(i+1)·dx revolve to 2π·r·dx; z-faces to the cell annulus.
        r_face = 2.0 * np.pi * (np.arange(1, nr, dtype=np.float64) * dx) * dx
        interface[:-1, :] += r_face[:, None] * (full[:-1, :] & empty[1:, :])
        interface[1:, :] += r_face[:, None] * (full[1:, :] & empty[:-1, :])
        z_face = (np.pi * (2.0 * np.arange(nr, dtype=np.float64) + 1.0) * dx * dx)[:, None]
        interface[:, :-1] += z_face * (full[:, :-1] & empty[:, 1:])
        interface[:, 1:] += z_face * (full[:, 1:] & empty[:, :-1])
        return
    interface[:-1, :] += face_measure * (full[:-1, :] & empty[1:, :])
    interface[1:, :] += face_measure * (full[1:, :] & empty[:-1, :])
    interface[:, :-1] += face_measure * (full[:, :-1] & empty[:, 1:])
    interface[:, 1:] += face_measure * (full[:, 1:] & empty[:, :-1])
