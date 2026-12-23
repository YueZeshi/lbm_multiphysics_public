
import numpy as np

from LBM.DPM._base import DPMParticleBase
from LBM.LBM2D import LBM2DSolver  # noqa: F401  (type reference)


class DPM2D(DPMParticleBase):
    """2D DPM: Eulerian-Lagrangian — LBM2DSolver for the fluid, individually tracked
    particles (drag / gravity / Brownian / DRW; walls reflect-escape-trap)."""

    NDIM = 2

    def __init__(self, lbm: LBM2DSolver, max_particles=10000):
        assert isinstance(lbm, LBM2DSolver)
        super().__init__(lbm, max_particles=max_particles)

    def set_gravity(self, gx, gy):
        self.gravity[None] = [gx, gy]
        self.use_gravity[None] = 1

    def inject_random(self, n, x_range, y_range, vel_mean, vel_std,
                      diameter, density, diameter_std=0.0):
        positions = np.random.uniform(
            [x_range[0], y_range[0]], [x_range[1], y_range[1]], (n, 2))
        vel_mean = np.array(vel_mean, dtype=np.float64)
        velocities = np.random.normal(vel_mean, vel_std, (n, 2))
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
        """boundary: 0=left(+x inflow) 1=right(−x) 2=down(+y) 3=up(−y)."""
        if boundary == 0:
            x = np.full(n_particles, 1.5 * self.dx, dtype=np.float32)
            y = np.linspace(1.5 * self.dx, (self.ny - 2.5) * self.dx,
                            n_particles).astype(np.float32)
            vx = np.abs(np.random.normal(vel_normal, vel_std,
                                         n_particles)).astype(np.float32)
            vy = np.random.normal(0, vel_std, n_particles).astype(np.float32)
        elif boundary == 1:
            x = np.full(n_particles, (self.nx - 2.5) * self.dx,
                        dtype=np.float32)
            y = np.linspace(1.5 * self.dx, (self.ny - 2.5) * self.dx,
                            n_particles).astype(np.float32)
            vx = -np.abs(np.random.normal(vel_normal, vel_std,
                                          n_particles)).astype(np.float32)
            vy = np.random.normal(0, vel_std, n_particles).astype(np.float32)
        elif boundary == 2:
            x = np.linspace(1.5 * self.dx, (self.nx - 2.5) * self.dx,
                            n_particles).astype(np.float32)
            y = np.full(n_particles, 1.5 * self.dx, dtype=np.float32)
            vx = np.random.normal(0, vel_std, n_particles).astype(np.float32)
            vy = np.abs(np.random.normal(vel_normal, vel_std,
                                         n_particles)).astype(np.float32)
        elif boundary == 3:
            x = np.linspace(1.5 * self.dx, (self.nx - 2.5) * self.dx,
                            n_particles).astype(np.float32)
            y = np.full(n_particles, (self.ny - 2.5) * self.dx,
                        dtype=np.float32)
            vx = np.random.normal(0, vel_std, n_particles).astype(np.float32)
            vy = -np.abs(np.random.normal(vel_normal, vel_std,
                                          n_particles)).astype(np.float32)
        else:
            return

        positions = np.stack([x, y], axis=1)
        velocities = np.stack([vx, vy], axis=1)
        diameters = np.full(n_particles, diameter, dtype=np.float32)
        densities = np.full(n_particles, density, dtype=np.float32)
        self.inject_particles(positions, velocities, diameters, densities)
