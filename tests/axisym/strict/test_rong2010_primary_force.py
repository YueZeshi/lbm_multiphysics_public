"""Primary Rong2010 Eq.(8)/(9) porous equilibrium-force separation."""

import numpy as np
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver


def test_rong_eq9_force_uses_nonporous_geq_quadratic_terms():
    solver = LBM2DAxialSolver(Lx=3.0, Ly=4.0, nz=4, dx=1.0, dt=1.0,
                              isPoro=True)
    out = ti.field(dtype=ti.f32, shape=9)
    rho, radius, tau = 1.1, 2.5, 0.7
    velocity = ti.Vector([0.07, -0.04, 0.0])
    acceleration = ti.Vector([0.003, -0.002, 0.0])

    @ti.kernel
    def evaluate():
        for q in ti.static(range(9)):
            out[q] = solver.flow._source(
                q, rho, velocity, radius, tau, acceleration
            )

    evaluate()
    e = solver.e9.to_numpy()[:, :2].astype(np.float64)
    w = solver.w9.to_numpy().astype(np.float64)
    u = np.array([0.07, -0.04], dtype=np.float64)
    a_t = np.array([
        0.003 + (1.0 / 3.0) / radius * (1.0 - 2.0 * (tau + 0.5) * u[0] / radius),
        -0.002,
    ])
    eu = e @ u
    # Rong2010 Eq.(9): g_eq is ordinary Guo axisymmetric equilibrium; the
    # 1/eps quadratic correction is only in flow f_eq, Eq.(8).
    g_eq = radius * w * rho * (1.0 + 3.0 * eu + 4.5 * eu**2 - 1.5 * (u @ u))
    expected = 3.0 * ((e - u) @ a_t) * g_eq
    np.testing.assert_allclose(out.to_numpy(), expected, atol=2e-7, rtol=2e-6)
