"""Eq. (47)-(50) NEES boundary helper for the Guo 2009 native model."""

import numpy as np
from native_guo2009_axisym import equilibrium_local_g


def wall_velocity(uw_boundary, u1, u2, delta):
    """Eq. (49) wall velocity extrapolation."""
    if delta < 0.75:
        return ((3.0 - delta) * uw_boundary
                + (delta * delta - 1.0) * u1
                - (1.0 - delta) ** 2 * u2) / (1.0 + delta)
    return (uw_boundary + (delta - 1.0) * u1) / delta


def nees_ghost(post1, post2, rho1, u1, u2, rho_w, u_w, source, omega, delta,
               r_wall=1.0, r1=1.0, r2=1.0, rho2=None):
    """Construct one wall ghost population from Eqs. (48)-(50)."""
    post1 = np.asarray(post1)
    post2 = np.asarray(post2)
    source = np.asarray(source)
    scalar = post1.ndim == 1
    if scalar:
        post1 = post1[None, None, :]
        post2 = post2[None, None, :]
        source = source[None, None, :]
    shape = post1.shape[:2]
    u1 = np.broadcast_to(np.asarray(u1), shape + (2,))
    u2 = np.broadcast_to(np.asarray(u2), shape + (2,))
    u_w = np.broadcast_to(np.asarray(u_w), shape + (2,))
    rho1 = np.full(shape, rho1, dtype=float)
    rho2_field = np.full(shape, rho1 if rho2 is None else rho2, dtype=float)
    rho_w = np.full(shape, rho_w, dtype=float)
    eq1 = equilibrium_local_g(rho1, u1, r1)
    eq2 = equilibrium_local_g(rho2_field, u2, r2)
    wall_u = wall_velocity(u_w, u1, u2, delta)
    eqw = equilibrium_local_g(rho_w, wall_u, r_wall)
    neq1 = post1 - eq1
    neq2 = post2 - eq2
    neqw = delta * neq1 + (1.0 - delta) * neq2 if delta < 0.75 else neq1
    result = eqw + (1.0 - omega) * neqw + 0.5 * (2.0 - omega) * source
    return result[0, 0] if scalar else result
