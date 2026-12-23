"""Primary Rong2010 Eq.(5) Darcy--Forchheimer velocity recovery."""

import numpy as np
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver


def test_rong_darcy_forchheimer_macro_quadratic_solve():
    s = LBM2DAxialSolver(Lx=3.0, Ly=4.0, nz=4, dx=1.0, dt=1.0,
                          isPoro=True)
    s.solid.fill(0.2)
    s.coefDarcy.fill(0.4)
    s.coefForchheimer.fill(1.7)
    s.visco = 0.15
    s.ext_f[None] = ti.Vector([0.003, -0.002, 0.0])
    out_u = ti.Vector.field(3, dtype=ti.f32, shape=())
    out_a = ti.Vector.field(3, dtype=ti.f32, shape=())

    @ti.kernel
    def evaluate():
        # tau_paper is the relaxation the reconstruction uses, tau = 3*nu_lu.
        # It must NOT contain the local density: `visco` is the KINEMATIC
        # lattice viscosity (m2/s -> dx^2/dt), so tau = 3*0.15 and nothing more.
        # This oracle used to pass `3.0*0.15/1.1` and expect
        # `beta = eps*(0.15/1.1)*D_c` -- i.e. it copied the kernel's division of
        # the viscosity by the density, which is the category error fixed in
        # src/LBM/LBM_ax/_flow.py on.  Dimensional argument: the
        # coefficient `coefDarcy` is already in lattice units, so `nu*coefDarcy`
        # is a dimensionless rate only if `nu` is nu_lu.  rho = 1.1 is still
        # passed because IBM and the thermal-pressure term read it.
        a, u = s.flow._acceleration(
            1, 1, ti.Vector([0.04, -0.03, 0.0]), 1.1, 3.0 * 0.15
        )
        out_a[None] = a
        out_u[None] = u

    evaluate()
    eps = 0.8
    beta = eps * 0.15 * 0.4
    gamma = eps * 1.7
    v = np.array([0.04, -0.03]) + 0.5 * eps * np.array([0.003, -0.002])
    A = 1.0 + 0.5 * beta
    denom = 0.5 * (A + np.sqrt(A*A + 2.0*gamma*np.linalg.norm(v)))
    expected_u = v / denom
    expected_a = eps*np.array([0.003, -0.002]) - beta*expected_u \
        - gamma*np.linalg.norm(expected_u)*expected_u
    np.testing.assert_allclose(out_u[None].to_numpy()[:2], expected_u, rtol=2e-6, atol=2e-7)
    np.testing.assert_allclose(out_a[None].to_numpy()[:2], expected_a, rtol=3e-6, atol=2e-7)
