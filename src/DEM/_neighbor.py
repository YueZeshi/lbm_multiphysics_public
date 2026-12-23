"""Uniform cell list for the DEM neighbour search.

Role:
    Provide the storage and the index algebra of a fixed-capacity uniform grid
    so the step kernel can enumerate candidate pairs without an O(N^2) scan.
    The build itself runs inside the single step kernel (R10 forbids a second
    launch), so this module owns only the three arrays and the cell mapping.
Callers:
    DEM._core (allocate at the first step, index inside the kernel)
"""

import numpy as np
import taichi as ti

F64 = ti.f64


def grid_shape(domain_min, domain_max, cell_size):
    """Number of cells per axis for a box and a target cell size.

    Every axis gets at least one cell, so a contact pair can only be found in
    the 3^ndim stencil around a cell.
    """
    span = np.asarray(domain_max, dtype=np.float64) - np.asarray(domain_min, dtype=np.float64)
    if np.any(span <= 0.0):
        raise ValueError(f"degenerate DEM domain: span={span.tolist()}")
    if cell_size <= 0.0:
        raise ValueError(f"cell size must be positive, got {cell_size!r}")
    return np.maximum(1, np.ceil(span / float(cell_size)).astype(np.int64))


@ti.data_oriented
class CellList:
    """Counting-sort cell list over ``max_particles`` slots.

    ``counts``/``starts`` are per cell, ``items`` holds particle indices
    grouped by cell. Rebuilt from scratch every sub-step; the capacity is the
    particle capacity, so an overfull cell list is impossible by construction.
    """

    def __init__(self, max_particles, n_cells):
        self.max_particles = int(max_particles)
        self.n_cells = int(n_cells)
        self.counts = ti.field(ti.i32, shape=(self.n_cells,))
        self.starts = ti.field(ti.i32, shape=(self.n_cells + 1,))
        self.cursor = ti.field(ti.i32, shape=(self.n_cells,))
        self.items = ti.field(ti.i32, shape=(self.max_particles,))
        self.ncx = 1
        self.ncy = 1
        self.ncz = 1
        self.lo = ti.Vector.field(3, F64, shape=())
        self.inv_cell = ti.field(F64, shape=())

    def configure(self, domain_min, domain_max, cell_size, ndim):
        """Store the box mapping and the cell counts for one grid."""
        shape = grid_shape(domain_min, domain_max, cell_size)
        self.ncx = int(shape[0])
        self.ncy = int(shape[1]) if ndim > 1 else 1
        self.ncz = int(shape[2]) if ndim > 2 else 1
        needed = self.ncx * self.ncy * self.ncz
        if needed != self.n_cells:
            raise ValueError(
                f"cell list sized for {self.n_cells} cells but the domain needs {needed}"
            )
        lo3 = [0.0, 0.0, 0.0]
        for axis in range(min(ndim, 3)):
            lo3[axis] = float(domain_min[axis])
        self.lo[None] = ti.Vector(lo3)
        self.inv_cell[None] = 1.0 / float(cell_size)

    @ti.func
    def cell_of(self, pos, ndim: ti.template()):
        """Linear cell index of a position, clamped to the grid."""
        idx = ti.Vector([0, 0, 0])
        for axis in ti.static(range(3)):
            if ti.static(axis < ndim):
                idx[axis] = ti.cast(
                    (pos[axis] - self.lo[None][axis]) * self.inv_cell[None], ti.i32
                )
        idx[0] = ti.max(0, ti.min(idx[0], self.ncx - 1))
        idx[1] = ti.max(0, ti.min(idx[1], self.ncy - 1))
        idx[2] = ti.max(0, ti.min(idx[2], self.ncz - 1))
        return (idx[2] * self.ncy + idx[1]) * self.ncx + idx[0]

    @ti.func
    def linear(self, ix, iy, iz):
        """Linear index of an already clamped cell triple."""
        return (iz * self.ncy + iy) * self.ncx + ix

    @ti.func
    def in_range(self, ix, iy, iz):
        """True when the cell triple lies inside the grid."""
        return (
            ix >= 0
            and ix < self.ncx
            and iy >= 0
            and iy < self.ncy
            and iz >= 0
            and iz < self.ncz
        )
