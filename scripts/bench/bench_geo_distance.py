"""Benchmark: solid-flag distance field — current VTK path vs a Taichi kernel.

The GEO TODO asked which is faster: the original Taichi solid-flag approach or
the current numpy/VTK pipeline (`StlReader._strict_geometry` samples the VTK
implicit distance on every cell corner, then `select_enclosed_points` for the
sign).  This script times both distance backends on the same sphere mesh and
corner grids:

  - VTK   : `PolyData.compute_implicit_distance` (serial C++, O(corners×tris))
  - Taichi: brute-force parallel point-to-triangle distance (Ericson closest
            point, per-triangle AABB reject), parallel over corners

Both are unsigned; the sign pass (VTK select_enclosed_points, also timed
separately) would need porting to Taichi for a full swap, so this measures the
dominant cost honestly.  Apples-to-apples: neither side uses an acceleration
structure.
"""
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import taichi as ti

ti.init(arch=ti.cpu)  # CPU vs CPU (VTK side is CPU-only)

import pyvista as pv


def vtk_path(mesh, points):
    cloud = pv.PolyData(points)
    t0 = time.perf_counter()
    dist = np.asarray(
        cloud.compute_implicit_distance(mesh, inplace=False)["implicit_distance"],
        dtype=np.float64,
    )
    t1 = time.perf_counter()
    cloud.select_enclosed_points(mesh, tolerance=0.0, check_surface=True)
    t2 = time.perf_counter()
    return dist, t1 - t0, t2 - t1


@ti.func
def closest_on_triangle(p: ti.template(), a: ti.template(), b: ti.template(), c: ti.template()) -> ti.template():
    """Ericson (Real-Time Collision Detection) closest point on triangle."""
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = ab.dot(ap)
    d2 = ac.dot(ap)
    result = a
    if d1 <= 0.0 and d2 <= 0.0:
        result = a
    else:
        bp = p - b
        d3 = ab.dot(bp)
        d4 = ac.dot(bp)
        if d3 >= 0.0 and d4 <= d3:
            result = b
        else:
            vc = d1 * d4 - d3 * d2
            if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
                v = d1 / (d1 - d3)
                result = a + v * ab
            else:
                cp = p - c
                d5 = ab.dot(cp)
                d6 = ac.dot(cp)
                if d6 >= 0.0 and d5 <= d6:
                    result = c
                else:
                    vb = d5 * d2 - d1 * d6
                    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
                        w = d2 / (d2 - d6)
                        result = a + w * ac
                    else:
                        va = d3 * d6 - d5 * d4
                        if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
                            w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
                            result = b + w * (c - b)
                        else:
                            denom = 1.0 / (va + vb + vc)
                            v = vb * denom
                            w = vc * denom
                            result = a + ab * v + ac * w
    return result


@ti.kernel
def taichi_distance(
    points: ti.types.ndarray(ndim=2),
    tri: ti.types.ndarray(ndim=3),
    tri_min: ti.types.ndarray(ndim=2),
    tri_max: ti.types.ndarray(ndim=2),
    out: ti.types.ndarray(ndim=1),
):
    for i in range(points.shape[0]):
        p = ti.Vector([points[i, 0], points[i, 1], points[i, 2]])
        best = 1.0e30
        for t in range(tri.shape[0]):
            # squared point-to-AABB distance as the lower bound; skip triangle
            # only when it cannot beat the current best
            dx0 = ti.max(tri_min[t, 0] - p[0], p[0] - tri_max[t, 0])
            dy0 = ti.max(tri_min[t, 1] - p[1], p[1] - tri_max[t, 1])
            dz0 = ti.max(tri_min[t, 2] - p[2], p[2] - tri_max[t, 2])
            dxb = ti.max(dx0, 0.0)
            dyb = ti.max(dy0, 0.0)
            dzb = ti.max(dz0, 0.0)
            if dxb * dxb + dyb * dyb + dzb * dzb >= best:
                continue
            a = ti.Vector([tri[t, 0, 0], tri[t, 0, 1], tri[t, 0, 2]])
            b = ti.Vector([tri[t, 1, 0], tri[t, 1, 1], tri[t, 1, 2]])
            c = ti.Vector([tri[t, 2, 0], tri[t, 2, 1], tri[t, 2, 2]])
            q = closest_on_triangle(p, a, b, c)
            d2 = (p - q).dot(p - q)
            if d2 < best:
                best = d2
        out[i] = ti.sqrt(best)


def taichi_path(mesh, points):
    faces = np.asarray(mesh.faces, dtype=np.int64).reshape(-1, 4)[:, 1:]
    tri = np.asarray(mesh.points, dtype=np.float64)[faces]  # (T, 3, 3)
    tri_min = tri.min(axis=1)
    tri_max = tri.max(axis=1)
    out = np.empty(len(points), dtype=np.float64)
    taichi_distance(points[:64], tri, tri_min, tri_max, out[:64])  # JIT warmup
    t0 = time.perf_counter()
    taichi_distance(points, tri, tri_min, tri_max, out)
    t1 = time.perf_counter()
    return out, t1 - t0


def main():
    nx_list = [48, 96]
    L = 1.0
    # one sphere mesh, ~subdivision-level moderate triangle count
    sphere = pv.Sphere(radius=0.3, center=(0.5, 0.5, 0.5), theta_resolution=48, phi_resolution=24)
    print(f"mesh: sphere r=0.3, {sphere.n_cells} triangles")
    print(f"{'grid':>10}{'corners':>10}{'tris':>7}{'VTK dist s':>12}{'VTK sign s':>12}{'Taichi s':>10}{'speedup':>9}")
    for n in nx_list:
        axis = (np.arange(n + 1, dtype=np.float64)) * (L / n)
        xx, yy, zz = np.meshgrid(axis, axis, axis, indexing="ij")
        points = np.column_stack((xx.ravel(), yy.ravel(), zz.ravel()))

        vtk_d, t_dist, t_sign = vtk_path(sphere, points)
        tai_d, t_tai = taichi_path(sphere, points)

        # correctness cross-check: max abs deviation of the unsigned distance
        dev = float(np.abs(np.abs(vtk_d) - tai_d).max())  # VTK side is signed
        speedup = t_dist / t_tai if t_tai > 0 else float("inf")
        print(f"{n:>4}^3{'':>2}{len(points):>10}{sphere.n_cells:>7}{t_dist:>12.3f}{t_sign:>12.3f}{t_tai:>10.3f}{speedup:>8.1f}x  max|Δd|={dev:.2e}")


if __name__ == "__main__":
    main()
