"""STL voxelizer (formerly STL.StlReader).

Public entry ``StlReader.voxel_stl(...)``: load + transform -> voxelize -> sample
onto a regular grid -> neighbourhood surface weights (legacy path), with the
optional strict PLIC pipeline in ``_strict_geometry.run_strict_geometry``.
"""

import logging

import numpy as np
import taichi as ti
from scipy.ndimage import distance_transform_edt

from ._mesh_measures import (
    align_face_area,
    planar_area,
    planar_perimeter,
    triangle_measures,
)
from ._strict_geometry import run_strict_geometry


class StlReader:
    """STL voxelizer and sampler.

    ``x, y, z`` are the physical domain sizes, ``dx`` the grid step and
    ``dimension`` (2 or 3) selects the surface-extraction rule.
    """

    def __init__(self, x, y, z, dx, dimension, logger: logging.Logger):
        self.X = x
        self.Y = y
        self.Z = z
        self.nx = np.round(x / dx).astype(int)
        self.ny = np.round(y / dx).astype(int)
        self.nz = np.round(z / dx).astype(int)
        self.dx = dx
        self.dimension = dimension
        self.logger = logger
        if not self.logger:
            self.logger = logging.Logger("default logger")
        self.e = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]


    # 兼容委托：实现移至 _mesh_measures / _strict_geometry

    @staticmethod
    def _triangle_measures(mesh) -> tuple[float, float]:
        return triangle_measures(mesh)

    @staticmethod
    def _planar_area(mesh, z0: float = 0.0) -> float:
        return planar_area(mesh, z0)

    @staticmethod
    def _planar_perimeter(mesh, z0: float = 0.0) -> float:
        return planar_perimeter(mesh, z0)

    @staticmethod
    def _align_face_area(interface, alpha, face_measure, axisymmetric=False):
        return align_face_area(interface, alpha, face_measure, axisymmetric)

    def _strict_geometry(
        self,
        mesh,
        *,
        axisymmetric=False,
        target_measure=None,
        metric_mesh=None,
        metric_values=None,
        target_area=None,
    ):
        return run_strict_geometry(
            self,
            mesh,
            axisymmetric=axisymmetric,
            target_measure=target_measure,
            metric_mesh=metric_mesh,
            metric_values=metric_values,
            target_area=target_area,
        )

    def voxel_stl(
        self,
        stl_path,
        scale=1.0,
        translate=None,
        rotate=None,
        strict_geometry=False,
        geometry_metrics=False,
        axisymmetric=False,
        target_measure=None,
        target_area=None,
    ):
        """Voxelize an STL and sample it onto the regular grid.

        Returns ``(voxel_array, surface_array)``: the (nx, ny, nz) occupancy and the
        approximate surface weight from the empty/solid neighbourhood rule (2D and
        3D differ).  ``scale``, ``translate`` and ``rotate`` (degrees, [rx, ry, rz])
        are applied before voxelization.  The output drops the one-cell border
        (``1:-1``).
        """
        if scale is None:
            scale = 1.0
        if translate is None:
            translate = [0, 0, 0]
        if rotate is None:
            rotate = [0, 0, 0]
        scale_vec = np.broadcast_to(np.asarray(scale, dtype=np.float64), (3,))
        translate_vec = np.asarray(translate, dtype=np.float64)
        rotate_vec = np.asarray(rotate, dtype=np.float64)
        if translate_vec.shape != (3,) or rotate_vec.shape != (3,):
            raise ValueError("strict STL transforms require 3-component translate/rotate")
        if not np.all(np.isfinite(scale_vec)) or np.any(scale_vec <= 0.0):
            raise ValueError("STL scale must contain finite positive values")
        if not np.all(np.isfinite(translate_vec)) or not np.all(np.isfinite(rotate_vec)):
            raise ValueError("STL translate/rotate must contain finite values")
        # 1. 加载STL (pyvista is optional; imported here with error handling)
        try:
            import pyvista as pv
        except ImportError:
            self.logger.error(
                "pyvista is required for STL voxelization. Install it with: pip install pyvista"
            )
            raise
        self.logger.info(f"Stl {stl_path} loading...")
        mesh = pv.read(stl_path)
        mesh.scale(scale_vec, inplace=True)
        mesh.rotate_z(float(rotate_vec[2]), inplace=True)
        mesh.rotate_y(float(rotate_vec[1]), inplace=True)
        mesh.rotate_x(float(rotate_vec[0]), inplace=True)
        metric_mesh = pv.PolyData(mesh.points.copy(), mesh.faces.copy())
        metric_values = self._triangle_measures(metric_mesh)
        mesh.translate(translate, inplace=True)
        strict_result = None
        if strict_geometry:
            strict_result = self._strict_geometry(
                mesh,
                axisymmetric=axisymmetric,
                target_measure=target_measure,
                metric_mesh=metric_mesh,
                metric_values=metric_values,
                target_area=target_area,
            )
        # 2. 创建体素网格
        #    先变换再体素化，体素化之后再变换会使得网格错位，规则网格无法正确采样。
        #    体素尺寸必须显式钉在 dx 上：pyvista>=0.46 的 voxelize() 在不给
        #    spacing 时用「输入网格单元长度的 10 分位数」估体素尺寸，于是体素尺度
        #    跟几何自身的厚度同阶 —— 实测同一个 box 几何，厚度 1 mm 时体素
        #    1.00 mm（恰好=dx，掩膜正确），厚度 24 mm 时体素 11.22 mm（4x13 的
        #    稀疏体素），在 0.5 mm 网格上采样后掩膜塌成一堆平板：z=200..235 mm
        #    整段没有壁面、锥喉口被判成实心。传 spacing=self.dx 让体素格与采样
        #    格一一对应（维度由 np.round(range/dx) 定，实际间距偏差 <0.1%）。
        voxels = pv.DataSetFilters.voxelize(mesh, spacing=float(self.dx))
        # 3. 转换为规则网格
        padded_x_min = -self.dx
        padded_x_max = self.X + self.dx
        padded_y_min = -self.dx
        padded_y_max = self.Y + self.dx
        padded_z_min = -self.dx
        padded_z_max = self.Z + self.dx

        padded_x = np.linspace(padded_x_min, padded_x_max, self.nx + 2)
        padded_y = np.linspace(padded_y_min, padded_y_max, self.ny + 2)
        padded_z = np.linspace(padded_z_min, padded_z_max, self.nz + 2)

        X, Y, Z = np.meshgrid(padded_x, padded_y, padded_z, indexing="ij")
        grid = pv.StructuredGrid(X, Y, Z)
        sampled = grid.sample(voxels)

        voxel_array = np.array(
            sampled["vtkValidPointMask"].reshape(grid.dimensions, order="F")
        ).astype(np.float32)
        voxelField = ti.field(float, shape=voxel_array.shape)
        surfaceField = ti.field(float, shape=voxel_array.shape)
        voxelField.from_numpy(voxel_array)

        @ti.kernel
        def extract_surface_2D():
            for i in ti.grouped(voxelField):
                if voxelField[i] == 0 or i[0] < 1 or i[0] > self.nx or i[1] < 1 or i[1] > self.ny:
                    surfaceField[i] = 0
                else:
                    num_solid_neighbor = 0
                    for j in ti.static(range(4)):
                        if voxelField[i + self.e[j]] > 0.0:
                            num_solid_neighbor += 1
                    if num_solid_neighbor == 4:
                        surfaceField[i] = 0
                    elif num_solid_neighbor == 3:
                        surfaceField[i] = 1.0
                    elif num_solid_neighbor == 2:
                        surfaceField[i] = 1.414
                    elif num_solid_neighbor == 1:
                        surfaceField[i] = 2.0
                    elif num_solid_neighbor == 0:
                        surfaceField[i] = 4.0

        @ti.kernel
        def extract_surface_3D():
            for i in ti.grouped(voxelField):
                if (
                    voxelField[i] == 0
                    or i[0] < 1
                    or i[0] > self.nx
                    or i[1] < 1
                    or i[1] > self.ny
                    or i[2] < 1
                    or i[2] > self.nz
                ):
                    surfaceField[i] = 0
                else:
                    num_solid_neighbor = 0
                    for j in ti.static(range(6)):
                        if voxelField[i + self.e[j]] > 0.0:
                            num_solid_neighbor += 1
                    if num_solid_neighbor == 6:
                        surfaceField[i] = 0
                    elif num_solid_neighbor == 5:
                        surfaceField[i] = 1.0
                    elif num_solid_neighbor == 4:
                        surfaceField[i] = 1.414
                    elif num_solid_neighbor == 3:
                        surfaceField[i] = 2.0
                    elif num_solid_neighbor == 2:
                        surfaceField[i] = 3.0
                    elif num_solid_neighbor == 1:
                        surfaceField[i] = 4.0
                    elif num_solid_neighbor == 0:
                        surfaceField[i] = 6.0

        if self.dimension == 3:
            extract_surface_3D()
        elif self.dimension == 2:
            extract_surface_2D()
        else:
            self.logger.warning("Stl reader dimension error.")
        surface_array = surfaceField.to_numpy()

        # Solid-side distance in cells: each SOLID cell -> distance to the nearest
        # air cell (the absorbing surface).  scipy EDT returns, for every NONZERO
        # element, the distance to the nearest zero, so the input must be the solid
        # mask (an air mask returns 0 for every solid cell and flattens the
        # radiation surface-layer profile).
        solid_mask = voxel_array != 0
        dist_grid = distance_transform_edt(solid_mask)
        distance_array = dist_grid[1:-1, 1:-1, 1:-1]
        self.logger.info(f"Stl {stl_path} loaded.")
        legacy = (voxel_array[1:-1, 1:-1, 1:-1], surface_array[1:-1, 1:-1, 1:-1], distance_array)
        if strict_result is not None or geometry_metrics:
            if strict_result is None:
                target = float(self._planar_area(mesh)) if (self.dimension == 2 and not axisymmetric) else float(mesh.volume)
                strict_result = {
                    "occupancy": None,
                    "mesh_volume_m3": float(mesh.volume),
                    "surface_area_m2": float(mesh.area),
                    "target_measure": target,
                    "raw_measure": None,
                    "integrated_measure": None,
                    "cut_cells": None,
                    "occupancy_min": None,
                    "occupancy_max": None,
                    "interface_area": None,
                    "interface_area_target": None,
                    "interface_area_raw": None,
                    "interface_area_integrated": None,
                    "interface_area_cells": None,
                }
            return (*legacy, strict_result)
        return legacy
