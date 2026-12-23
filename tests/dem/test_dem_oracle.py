"""Analytic oracles used by the DEM gates (pure numpy, no Taichi).

Role:
    Pin the closed-form references once, so a gate tolerance is traceable to an
    equation rather than to a previous run.
Callers:
    pytest (fast lane), tests/dem/_gates.py via the gates
"""

import numpy as np
import pytest

from tests.dem import _oracle


def test_freefall_is_the_quadratic_trajectory():
    t = 0.03
    g = np.array([0.0, 0.0, -9.81])
    x0 = np.array([0.001, 0.002, 0.01])
    v0 = np.array([0.2, 0.0, 0.5])
    x, v = _oracle.freefall(x0, v0, g, t)
    assert np.allclose(x, x0 + v0 * t + 0.5 * g * t * t, atol=1e-15)
    assert np.allclose(v, v0 + g * t, atol=1e-15)


def test_effective_mass_and_contact_time():
    assert _oracle.effective_mass(2.0, 2.0) == pytest.approx(1.0)
    assert _oracle.effective_mass(1.0, 3.0) == pytest.approx(0.75)
    t_c = _oracle.contact_time(1e5, 0.5)
    assert t_c == pytest.approx(np.pi * np.sqrt(0.5 / 1e5), rel=1e-12)
    assert _oracle.contact_time(4e5, 0.5) == pytest.approx(0.5 * t_c, rel=1e-12)


def test_restitution_pair_closes_momentum_and_energy():
    v1, v2 = _oracle.restitution_pair(1.0, 0.0, 1.0, 1.0, 0.5)
    assert (v1, v2) == (pytest.approx(0.25), pytest.approx(0.75))
    v1, v2 = _oracle.restitution_pair(1.0, 0.0, 1.0, 1.0, 1.0)
    assert (v1, v2) == (pytest.approx(0.0), pytest.approx(1.0))
    v1, v2 = _oracle.restitution_pair(1.0, 0.0, 1.0, 1.0, 0.0)
    assert (v1, v2) == (pytest.approx(0.5), pytest.approx(0.5))


def test_restitution_coefficient_inverts_the_pair():
    v1, v2 = _oracle.restitution_pair(0.4, -0.1, 2.0, 1.0, 0.7)
    assert _oracle.restitution_coefficient(0.4, -0.1, v1, v2) == pytest.approx(0.7)


def test_solid_measure_scales_with_dimension():
    radii = np.array([1e-4, 2e-4])
    area = _oracle.solid_measure(radii, 2)
    volume = _oracle.solid_measure(radii, 3)
    assert area == pytest.approx(np.pi * (1e-8 + 4e-8))
    assert volume == pytest.approx(4.0 / 3.0 * np.pi * (1e-12 + 8e-12))
    with pytest.raises(ValueError):
        _oracle.solid_measure(radii, 4)


def test_bed_top_averages_the_highest_fraction():
    centers = np.array([[0.0, 0.001], [0.0, 0.002], [0.0, 0.004], [0.0, 0.008]])
    radii = np.full(4, 1e-3)
    top = _oracle.bed_top(centers, radii, fraction=0.5)
    assert top == pytest.approx((0.005 + 0.009) / 2.0)
    with pytest.raises(ValueError):
        _oracle.bed_top(np.empty((0, 2)), np.empty(0))


def test_bed_porosity_on_a_square_lattice():
    # A square lattice of disks at spacing 2R has solid fraction pi/4.
    radii = np.full(100, 0.5)
    height = 10.0
    base = 10.0
    eps, phi, solid = _oracle.bed_porosity(radii, 2, base=base, height=height)
    assert solid == pytest.approx(100 * np.pi * 0.25)
    assert phi == pytest.approx(solid / (base * height))
    assert eps == pytest.approx(1.0 - phi)
    with pytest.raises(ValueError):
        _oracle.bed_porosity(np.full(100, 5.0), 2, base=10.0, height=10.0)


def test_stokes_drag_matches_three_pi_mu_d_u():
    drag = _oracle.stokes_drag_sphere(1.8e-5, 5e-5, 0.01)
    assert drag == pytest.approx(3.0 * np.pi * 1.8e-5 * 1e-4 * 0.01)


def test_rolling_spin_decay_is_monotone_and_dimension_dependent():
    omega_3d = _oracle.rolling_spin_decay(3, 10.0, 0.01, 9.81, 1e-3, 0.05)
    omega_2d = _oracle.rolling_spin_decay(2, 10.0, 0.01, 9.81, 1e-3, 0.05)
    assert 0.0 <= omega_3d < omega_2d < 10.0
