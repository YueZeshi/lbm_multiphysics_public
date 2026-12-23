"""PSC cut-cell geometry in 3D and ax, against the host analytic occupancy."""

import numpy as np
import taichi as ti

from LBM.common._psc import PSCManager
from LBM.GEO._volume_fraction import (
    axisymmetric_sphere_occupancy,
    cartesian_sphere_occupancy,
)


class _FakeLbm:
    """Minimal solver surface the PSC manager reads (geometry-only test)."""

    def __init__(self, *, nx, ny=None, nz=None, nr=None):
        self.nx = nx
        self.ny = nx if ny is None else ny
        self.nz = 1 if nz is None else nz
        self.dt = 1.0
        self.dx = 1.0
        if nr is not None:
            self.nr = nr
            self.r_field = np.zeros(nr)


def _manager(fake):
    ti.init(arch=ti.cpu, default_fp=ti.f32, log_level=ti.ERROR, random_seed=42)
    m = PSCManager(fake)
    m.enable()
    return m


class TestPsc3DGeometry:
    def test_sphere_volume_book_and_cells(self):
        n = 20
        center = np.array([10.3, 9.7, 10.2])
        radius = 4.4
        m = _manager(_FakeLbm(nx=n, ny=n, nz=n))
        m.add_body(center, radius, moving=False)
        m.initialise_b()
        b = m.b.to_numpy().astype(np.float64)
        exact = 4.0 / 3.0 * np.pi * radius**3
        assert abs(b.sum() - exact) < 1e-3 * exact, f"volume {b.sum()} vs {exact}"

        # The solid field is node-centred; the host book is lower-corner, so a
        # centre shifted by -0.5 makes host cell h the PSC node h+1.
        host = cartesian_sphere_occupancy((n, n, n), 1.0, center - 0.5, radius)
        err = np.max(np.abs(b[1:, 1:, 1:] - host[:-1, :-1, :-1]))
        assert err < 2e-3, f"per-cell 3D occupancy mismatch {err:.3e}"

    def test_ax_annulus_book_and_cells(self):
        nr, nz = 18, 20
        center = np.array([0.0, 10.2])
        radius = 4.4
        m = _manager(_FakeLbm(nx=nr, nz=nz, nr=nr))
        m.add_body(center, radius, moving=False)
        m.initialise_b()
        b = m.b.to_numpy().astype(np.float64)
        r = np.arange(nr, dtype=np.float64)
        vol = np.pi * ((r + 1.0) ** 2 - r**2)  # unit dz
        exact = 4.0 / 3.0 * np.pi * radius**3
        total = float(np.sum(b * vol[:, None]))
        assert abs(total - exact) < 1e-3 * exact, f"ax volume {total} vs {exact}"

        # The solid book is lower-corner in z ([j, j+1]) while the PSC node
        # cell is [j-0.5, j+0.5]: shifting the host centre by +0.5 makes host
        # cell j the PSC node j.
        host = axisymmetric_sphere_occupancy(nr, nz, 1.0, center[1] + 0.5, radius)
        err = np.max(np.abs(b - host))
        assert err < 2e-3, f"per-cell ax occupancy mismatch {err:.3e}"
