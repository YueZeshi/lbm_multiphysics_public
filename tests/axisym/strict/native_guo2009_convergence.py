"""Convergence measurement utilities for the Guo 2009 native pipe."""

import numpy as np


def poiseuille_exact(r, R, acceleration, tau, rt=1.0/3.0, viscosity=None, radius_offset=0.0):
    """Eq. (54) reference using the paper transport coefficient ``nu=RT*tau``.

    ``viscosity`` may override the paper value for explicitly diagnostic models.
    """
    if viscosity is None:
        viscosity = rt * tau
    if viscosity <= 0.0:
        raise ValueError("Poiseuille viscosity must be positive")
    nu = float(viscosity)
    R_eff = float(R) + float(radius_offset)
    return acceleration * R_eff * R_eff / (4.0 * nu) * (1.0 - (np.asarray(r) / R_eff) ** 2)


def relative_l2(profile, exact):
    return float(np.linalg.norm(profile - exact) / max(np.linalg.norm(exact), 1e-30))







def weighted_relative_l2(profile, exact, r):
    """Axisymmetric radial L2 error with cell-volume weight r."""
    r = np.asarray(r, dtype=float)
    return float(np.sqrt(np.sum(r * (profile - exact) ** 2) /
                         max(np.sum(r * exact ** 2), 1e-30)))


def observed_order(errors, resolutions):
    return float(np.log(errors[-2] / errors[-1]) /
                 np.log(resolutions[-1] / resolutions[-2]))
