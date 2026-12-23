"""Paper-equation and axis-ghost regression checks."""

import numpy as np
from native_guo2009_axisym import (
    E9,
    axis_ghost,
    equilibrium_g,
    forcing_g,
    initialize,
    macro_ghat,
    step,
)


def test_nonswirling_acceleration_excludes_meridional_speed_squared():
    from native_guo2009_axisym import paper_acceleration
    u0 = np.array([[[0.0, 0.0]]])
    ux = np.array([[[0.0, 0.2]]])
    a0 = paper_acceleration(np.ones((1, 1)), u0, np.array([2.0]), tau=0.75)
    ax = paper_acceleration(np.ones((1, 1)), ux, np.array([2.0]), tau=0.75)
    np.testing.assert_allclose(ax[..., 0], a0[..., 0])


    r = np.array([1.5])
    rho = 2.0
    u = np.array([[[0.0, 0.03]]])
    g = equilibrium_g(np.array([[rho]]), u, r)
    got_rho, got_u = macro_ghat(g, r, tau=0.75)
    assert np.isclose(got_rho[0, 0], rho)
    assert np.isclose(got_u[0, 0, 1], u[0, 0, 1])


    r = np.array([0.5, 1.5])
    rho = np.ones((2, 3))
    u = np.zeros((2, 3, 2))
    u[..., 0] = 0.02
    u[..., 1] = -0.01
    g = equilibrium_g(rho, u, r)
    np.testing.assert_allclose(g.sum(axis=-1) / r[:, None], rho, atol=1e-14)
    np.testing.assert_allclose(np.einsum("qa,...q->...a", E9, g) / r[:, None, None], rho[..., None] * u, atol=1e-14)


def test_eq39_transformed_source_has_paper_axial_force_response():
    r, g = initialize(8, 5, tau=0.75)
    rho, u = macro_ghat(g, r, tau=0.75)
    G = forcing_g(g, rho, u, r, tau=0.75, acceleration=(0.0, 1e-5))
    first = np.einsum("qa,...q->...a", E9, G) / r[:, None, None]
    assert np.isfinite(G).all()
    assert np.all(first[..., 1] > 0.0)


def test_eq53_axis_ghost_mapping_is_explicit():
    # Eq. (53): ghost A populations 2,5,6 receive first-line B values 4,8,7.
    rng = np.random.default_rng(7)
    B = rng.normal(size=9)
    ghost = axis_ghost(B[None, None, :])[0, 0]
    # Native order: q1<-q3, q5<-q7, q8<-q6.
    np.testing.assert_allclose(ghost[[1, 5, 8]], B[[3, 7, 6]])


def test_paper_step_remains_finite():
    r, g = initialize(12, 8, tau=0.75)
    for _ in range(25):
        g = step(g, r, tau=0.75, acceleration=(0.0, 1e-6))
    rho, u = macro_ghat(g, r, tau=0.75, acceleration=(0.0, 1e-6))
    assert np.isfinite(g).all() and np.isfinite(rho).all() and np.isfinite(u).all()
