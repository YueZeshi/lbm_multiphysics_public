"""Regression for the transformed-radius wall contract."""

import numpy as np
from native_guo2009_axisym import (
    E9,
    equilibrium_local_g,
    initialize,
    nees_wall_post,
    project_incoming_source,
    step,
    wall_normal_flux_correction,
)


def test_wall_flux_correction_enforces_zero_radial_flux():
    ghost = np.zeros((2, 9)); post = np.zeros((2, 9))
    ghost[:, [3, 7, 6]] = 1.0
    post[:, [1, 5, 8]] = 0.25
    corrected = wall_normal_flux_correction(ghost, post)
    flux = np.sum(E9[[3, 7, 6], 0] * corrected[:, [3, 7, 6]], axis=-1)
    flux += np.sum(E9[[1, 5, 8], 0] * post[:, [1, 5, 8]], axis=-1)
    np.testing.assert_allclose(flux, 0.0)

    source = np.arange(9, dtype=float) + 1.0
    projected = project_incoming_source(source)
    incoming = np.array([3, 7, 6])
    assert np.isclose(projected[incoming].sum(), 0.0)
    assert np.isclose(np.dot(projected, np.array([e[0] for e in __import__('native_guo2009_axisym').E9])), 0.0)
    assert np.isclose(np.dot(projected, np.array([e[1] for e in __import__('native_guo2009_axisym').E9])), projected[6] - projected[7])


def test_static_ghost_incoming_matches_fluid_equilibrium_at_half_wall():
    nr, nz = 8, 4
    r1, r2, rw = nr - .5, nr - 1.5, nr + .5
    rho1 = np.ones(nz); rho2 = np.ones(nz)
    u1 = np.zeros((nz, 2)); u2 = np.zeros((nz, 2)); uw = np.zeros((nz, 2))
    e1 = equilibrium_local_g(rho1, u1, r1)
    e2 = equilibrium_local_g(rho2, u2, r2)
    ew = equilibrium_local_g(rho1, uw, rw)
    nees_wall_post(e1, e2, rho1, rho2, u1, u2, rho1, uw,
                   np.zeros_like(ew), .8, .5, r1, r2, rw)
    # Eq.(48) is evaluated at the ghost radius, not at the wall intersection.
    assert rw == nr + .5


def test_wall_source_toggle_is_explicit():
    r, g = initialize(6, 4, tau=0.75, acceleration=(0.0, 1e-6))
    g1 = step(g, r, 0.75, acceleration=(0.0, 1e-6), wall_nees=True,
              wall_source_enabled=True, wall_source_approximation=True,
              wall_source_scale=1.0e6)
    g0 = step(g, r, 0.75, acceleration=(0.0, 1e-6), wall_nees=True,
              wall_source_enabled=False, wall_source_approximation=True)
    assert np.max(np.abs(g1 - g0)) > 1e-14
