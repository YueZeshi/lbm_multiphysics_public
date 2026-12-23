"""Primary Rong2010 Eq.(8) porous equilibrium moments."""

import numpy as np
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver


def test_rong_eq8_equilibrium_has_only_quadratic_porosity_correction():
    s = LBM2DAxialSolver(Lx=3.0, Ly=4.0, nz=4, dx=1.0, dt=1.0,
                         isPoro=True)
    out = ti.field(dtype=ti.f32, shape=9)
    rho = 1.1
    radius = 2.5
    eps = 0.7
    u = ti.Vector([0.07, -0.04, 0.0])

    @ti.kernel
    def evaluate():
        for q in ti.static(range(9)):
            out[q] = s.flow._geq(q, rho, u, radius, eps)

    s.solid.fill(1.0 - eps)
    evaluate()
    e = s.e9.to_numpy()[:, :2].astype(np.float64)
    w = s.w9.to_numpy().astype(np.float64)
    uv = np.array([0.07, -0.04])
    eu = e @ uv
    expected = radius * w * rho * (
        1.0 + 3.0 * eu + (4.5 * eu**2 - 1.5 * (uv @ uv)) / eps
    )
    np.testing.assert_allclose(out.to_numpy(), expected, atol=2e-7, rtol=2e-6)
