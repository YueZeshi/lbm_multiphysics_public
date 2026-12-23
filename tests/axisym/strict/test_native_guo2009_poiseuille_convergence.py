"""Paper-level Poiseuille convergence gate for Guo et al. (2009).

Convergence-order ladder (three resolutions x two taus) = sweep lane by
AGENTS R58: it is multi-point convergence-order work, kept out of the daily
lanes but still run by `make test-sweep` and `make test-all`.
"""
import numpy as np
import pytest
from native_guo2009_axisym import initialize, macro_ghat, step
from native_guo2009_convergence import weighted_relative_l2

pytestmark = [pytest.mark.slow, pytest.mark.sweep]


def _profile(nr, tau, time_factor=120):
    rt = 1.0 / 3.0
    radius = float(nr)
    acceleration = 2.0e-4 / (nr * nr)
    r, g = initialize(nr, 8, tau=tau, acceleration=(0.0, acceleration))
    for _ in range(time_factor * nr * nr):
        g = step(g, r, tau=tau, acceleration=(0.0, acceleration), wall_nees=True)
    _, u = macro_ghat(g, r, tau=tau, acceleration=(0.0, acceleration))
    profile = u[:, 1:-1, 1].mean(axis=1)
    viscosity = rt * tau
    exact = acceleration * radius * radius / (4.0 * viscosity) * (1.0 - (r / radius) ** 2)
    return weighted_relative_l2(profile, exact, r)


@pytest.mark.parametrize("tau", [0.75, 1.25])
def test_guo2009_poiseuille_is_second_order(tau):
    resolutions = (8, 12, 16)
    errors = [_profile(n, tau) for n in resolutions]
    orders = [np.log(errors[i - 1] / errors[i]) /
              np.log(resolutions[i] / resolutions[i - 1]) for i in range(1, len(errors))]
    assert errors[2] < errors[1] < errors[0]
    assert min(orders) > 1.9
    assert errors[-1] < 0.02
