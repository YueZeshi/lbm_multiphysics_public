"""DPM3D — 3D Lagrangian particle model (dim specialization of the base)."""

import numpy as np

from LBM.DPM._base import DPMParticleBase
from LBM.LBM3D import LBM3DSolver  # noqa: F401  (type reference)


class DPM3D(DPMParticleBase):
    """3D DPM: as DPM2D plus six-boundary inflow injection; Python-API only (not wired
    into the YAML runner, which only reaches DPM2D via ``dpmModel``)."""

    NDIM = 3

    def __init__(self, lbm: LBM3DSolver, max_particles=10000):
        assert isinstance(lbm, LBM3DSolver)
        super().__init__(lbm, max_particles=max_particles)
        self._distribution_mode = 0

    def set_distribution_mode(self, mode):
        self._distribution_mode = int(mode)

    def set_gravity(self, gx, gy, gz):
        self.gravity[None] = [gx, gy, gz]
        self.use_gravity[None] = 1

    def inject_random(self, n, x_range, y_range, z_range, vel_mean, vel_std,
                      diameter, density, diameter_std=0.0):
        positions = np.random.uniform(
            [x_range[0], y_range[0], z_range[0]],
            [x_range[1], y_range[1], z_range[1]], (n, 3))
        vel_mean = np.array(vel_mean, dtype=np.float64)
        velocities = np.random.normal(vel_mean, vel_std, (n, 3))
        if diameter_std > 0:
            diameters = np.maximum(
                np.random.normal(diameter, diameter_std, n).astype(np.float32),
                1e-9)
        else:
            diameters = np.full(n, diameter, dtype=np.float32)
        densities = np.full(n, density, dtype=np.float32)
        self.inject_particles(positions.astype(np.float32),
                              velocities.astype(np.float32),
                              diameters, densities)

    def inject_from_boundary(self, boundary, n_particles, vel_normal,
                             vel_std, diameter, density):
        """boundary: 0=−x 1=+x 2=−y 3=+y 4=−z 5=+z (plane inflow)."""
        dx = self.dx
        plane = {
            0: ("x", 1.5 * dx),
            1: ("x", (self.nx - 2.5) * dx),
            2: ("y", 1.5 * dx),
            3: ("y", (self.ny - 2.5) * dx),
            4: ("z", 1.5 * dx),
            5: ("z", (self.nz - 2.5) * dx),
        }.get(boundary)
        if plane is None:
            return
        axis, coord = plane
        spans = {"x": np.linspace(1.5 * dx, (self.nx - 2.5) * dx, n_particles),
                 "y": np.linspace(1.5 * dx, (self.ny - 2.5) * dx, n_particles),
                 "z": np.linspace(1.5 * dx, (self.nz - 2.5) * dx, n_particles)}
        yy, zz = np.meshgrid(spans["y"], spans["z"], indexing="ij")
        xx, zz2 = np.meshgrid(spans["x"], spans["z"], indexing="ij")
        xx2, yy2 = np.meshgrid(spans["x"], spans["y"], indexing="ij")
        pos = {"x": xx.ravel(), "y": yy2.ravel(), "z": zz.ravel()}
        if axis == "x":
            pos["x"] = np.full(n_particles, coord)
        elif axis == "y":
            pos["y"] = np.full(n_particles, coord)
        else:
            pos["z"] = np.full(n_particles, coord)
        positions = np.stack([pos["x"], pos["y"], pos["z"]], axis=1)

        sign = -1.0 if boundary in (0, 2, 4) else 1.0
        normal_axis = {0: "x", 1: "x", 2: "y", 3: "y", 4: "z", 5: "z"}[boundary]
        vel = np.zeros((n_particles, 3), dtype=np.float32)
        v_idx = {"x": 0, "y": 1, "z": 2}
        vel[:, v_idx[normal_axis]] = np.abs(
            np.random.normal(vel_normal, vel_std, n_particles)).astype(np.float32) \
            * (-sign if sign < 0 else 1.0)
        for a, vi in (("x", 0), ("y", 1), ("z", 2)):
            if a != normal_axis:
                vel[:, vi] = np.random.normal(0, vel_std, n_particles).astype(np.float32)
        diameters = np.full(n_particles, diameter, dtype=np.float32)
        densities = np.full(n_particles, density, dtype=np.float32)
        self.inject_particles(positions, vel, diameters, densities)
