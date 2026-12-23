"""Run with --noconftest and PYTHONPATH=tests/reference; no LBM imports."""

import sys

import numpy as np
import pytest
from porous_fv import PorousFV1D, change_porosity, pore_diffusivity, solid_to_gas


@pytest.mark.parametrize("boundary", ["periodic", "wall"])
def test_uniform_y_variable_eps_rho_exact_zero_flux(boundary):
    eps = np.array([0.125, 0.25, 0.5, 1.0])
    rho = np.array([4.0, 1.0, 8.0, 2.0])
    solver = PorousFV1D(eps, rho, [0.1, 0.5, 0.2, 0.8], 0.3, boundary)
    c = np.array([0.25, 0.125])[:, None] * solver.r
    np.testing.assert_array_equal(solver.flux(c), 0)
    np.testing.assert_array_equal(solver.step(c, solver.stable_dt()), c)


def test_heterogeneous_steady_series_resistance():
    # Reservoirs at physical end faces; verify INTERNAL flux of sealed operator.
    # Boundary fluxes of the sealed time integrator remain zero, not reservoirs.
    eps = np.array([0.2, 0.2, 0.6, 0.6, 0.9, 0.9])
    rho = np.array([1.0, 1.0, 2.0, 2.0, 0.5, 0.5])
    dp = np.array([0.4, 0.4, 0.1, 0.1, 0.7, 0.7])
    dx = 0.2
    solver = PorousFV1D(eps, rho, dp, dx, "wall")
    a = eps * rho * dp
    resistance = dx / a
    flux_exact = (0.8 - 0.2) / resistance.sum()
    y = 0.8 - flux_exact * (np.cumsum(resistance) - resistance / 2)
    flux = solver.flux((solver.r * y)[None, :])[0]
    np.testing.assert_allclose(flux[1:-1], flux_exact, rtol=3e-15)
    np.testing.assert_array_equal(flux[[0, -1]], 0)
    np.testing.assert_allclose(solver.a_face[1:-1], 2 / (1 / a[:-1] + 1 / a[1:]))
    # H(R*D_p), not arithmetic(R)*H(D_p).
    wrong = (solver.r[:-1] + solver.r[1:]) / 2 * 2 / (1 / dp[:-1] + 1 / dp[1:])
    assert not np.allclose(solver.a_face[1:-1], wrong)
    # Recover the full reservoir flux including both half-cell resistances.
    assert a[0] * (0.8 - y[0]) / (dx / 2) == pytest.approx(flux_exact)
    assert a[-1] * (y[-1] - 0.2) / (dx / 2) == pytest.approx(flux_exact)


@pytest.mark.parametrize(
    "boundary,mass_flux",
    [
        ("periodic", 0.0),
        ("periodic", 0.025),
        ("periodic", -0.025),
        ("wall", 0.0),
    ],
)
def test_species_pulses_conserve_and_keep_inert_positive(boundary, mass_flux):
    x = np.arange(64) / 64
    eps = 0.5 + 0.2 * np.sin(2 * np.pi * x)
    rho = 1.2 + 0.3 * np.cos(2 * np.pi * x)
    base = PorousFV1D(eps, rho, 0.02 + 0.01 * x, 1 / 64, boundary)
    solver = PorousFV1D(eps, rho, base.d_p, base.dx, boundary, mass_flux / base.rho_face)
    y = np.array(
        [0.3 * np.exp(-(((x - 0.3) / 0.08) ** 2)), 0.25 * np.exp(-(((x - 0.7) / 0.1) ** 2))]
    )
    c = solver.r * y
    initial = c.sum(axis=1) * solver.dx
    dt = 0.9 * solver.stable_dt()
    for _ in range(250):
        c = solver.step(c, dt)
        assert np.min(c) >= 0
        assert np.min(solver.r - c.sum(axis=0)) >= 0
    np.testing.assert_allclose(c.sum(axis=1) * solver.dx, initial, rtol=2e-14, atol=2e-16)


@pytest.mark.parametrize("direction", [1, -1])
def test_upwind_and_constant_y_continuity(direction):
    eps, rho = np.array([0.25, 0.5, 0.75]), np.array([1.0, 2.0, 4.0])
    base = PorousFV1D(eps, rho, 0, 0.2)
    m = direction * 0.125
    solver = PorousFV1D(eps, rho, 0, 0.2, q=m / base.rho_face)
    y = np.array([[0.125, 0.25, 0.5]])
    expected = y[:, solver.left if direction > 0 else solver.right] * m
    np.testing.assert_array_equal(solver.flux(y * solver.r), expected)
    c = np.full((1, 3), 0.25) * solver.r
    np.testing.assert_array_equal(solver.step(c, 0.5 * solver.stable_dt()), c)


def test_analytic_density_porosity_gradient_identity():
    # Analytic derivatives only: no assertion of an exact discrete product rule.
    x = np.linspace(0.1, 1.4, 37)
    eps, deps = 0.4 + 0.1 * x**2, 0.2 * x
    rho, drho = np.exp(x), np.exp(x)
    y, dy = 0.2 + 0.1 * np.sin(x), 0.1 * np.cos(x)
    dp = 0.13
    r, grad_r = eps * rho, eps * drho + rho * deps
    # Independent symbolic derivative of (0.4+0.1*x^2)*exp(x).
    np.testing.assert_allclose(grad_r, np.exp(x) * (0.4 + 0.1 * x**2 + 0.2 * x), rtol=3e-16)
    grad_c = grad_r * y + r * dy
    np.testing.assert_allclose(-dp * grad_c + dp * y * grad_r, -r * dp * dy, rtol=3e-15)
    assert np.max(np.abs((-dp * grad_c + dp * y * eps * drho) - (-r * dp * dy))) > 1e-3


def test_instant_porosity_no_source_keeps_inventory_and_fixed_r_keeps_y():
    eps = np.array([0.25, 0.5])
    rho = np.array([4.0, 2.0])
    r = eps * rho
    c = np.array([[0.25, 0.125], [0.125, 0.25]])
    eps_new = np.array([0.5, 0.25])
    rn, cn, rho_new, y_new = change_porosity(r, c, eps_new)
    np.testing.assert_array_equal(rn, r)
    np.testing.assert_array_equal(cn, c)
    np.testing.assert_array_equal(rho_new, [2.0, 4.0])
    np.testing.assert_array_equal(y_new, c / r)
    # If rho is held instead, R changes; this requires bulk mass exchange.
    r_open = eps_new * rho
    y_open = c / r_open
    assert not np.array_equal(y_open, c / r)
    np.testing.assert_array_equal(r_open * y_open, c)
    assert np.any(r_open != r)


def test_solid_gas_source_updates_total_and_species_inert_unchanged():
    r = np.array([1.0, 2.0, 3.0])
    c = np.array([[0.125, 0.25, 0.5], [0.25, 0.5, 0.25]])
    omega = np.array([[0.5, 0.0, 0.25], [0.25, 0.5, 0.0]])
    rn, cn = solid_to_gas(r, c, omega, 0.5)
    np.testing.assert_array_equal(rn - cn.sum(axis=0), r - c.sum(axis=0))
    np.testing.assert_array_equal(cn - c, 0.5 * omega)
    np.testing.assert_array_equal(rn - r, 0.5 * omega.sum(axis=0))
    # Closed total solid+gas inventory with an explicit external solid ledger.
    solid = np.full(3, 2.0)
    np.testing.assert_array_equal(solid - (rn - r) + rn, solid + r)


def test_caller_solid_ledger_drives_gas_source_independently():
    # The caller advances a solid reaction ledger BEFORE calling the gas helper.
    # Extent consumes solid, not a loss inferred from the returned gas inventory.
    solid_before = np.array([2.0, 1.0, 0.5])
    reacted_fraction = np.array([0.25, 0.5, 0.0])
    consumed = solid_before * reacted_fraction
    solid_after = solid_before - consumed
    gas_yields = np.array([[0.25, 0.75, 0.5], [0.75, 0.25, 0.5]])
    np.testing.assert_array_equal(gas_yields.sum(axis=0), 1.0)
    dt, dx = 0.25, 0.125
    omega = gas_yields * consumed / dt
    r_before = np.array([1.0, 2.0, 1.0])
    c_before = np.array([[0.125, 0.25, 0.125], [0.25, 0.125, 0.25]])
    r_after, c_after = solid_to_gas(r_before, c_before, omega, dt)
    solid_loss = solid_before - solid_after
    gas_gain = r_after - r_before
    assert np.all(solid_after >= 0)
    np.testing.assert_array_equal(solid_loss, [0.5, 0.5, 0.0])
    np.testing.assert_array_equal(gas_gain, solid_loss)
    assert float(dx * gas_gain.sum()) == float(dx * solid_loss.sum())
    np.testing.assert_array_equal(c_after - c_before, gas_yields * solid_loss)
    np.testing.assert_array_equal(solid_after + r_after, solid_before + r_before)
    np.testing.assert_array_equal(r_after - c_after.sum(axis=0), r_before - c_before.sum(axis=0))


def test_diffusivity_convention_and_blocked_face():
    eps, rho = np.array([0.25, 0.5, 1.0]), np.array([2.0, 4.0, 1.0])
    deff = np.array([0.1, 0.2, 0.3])
    dp = pore_diffusivity(eps, deff)
    np.testing.assert_allclose(eps * rho * dp, rho * deff)
    a = PorousFV1D(eps, rho, dp, 1.0)
    b = PorousFV1D(eps, rho, deff / eps, 1.0)
    np.testing.assert_array_equal(a.a_face, b.a_face)
    blocked = PorousFV1D(eps, rho, [0.1, 0, 0.2], 1.0, "wall")
    np.testing.assert_array_equal(blocked.a_face, 0)
    assert blocked.stable_dt() == np.inf


def test_dt_gate_and_positive_update_matrix():
    solver = PorousFV1D(np.array([0.25, 0.5, 1.0]), np.ones(3), 0.1, 0.2)
    dt = solver.stable_dt()
    basis = np.eye(3) * 0.1
    matrix_columns = solver.step(basis, dt) / 0.1
    assert matrix_columns.min() >= 0
    np.testing.assert_allclose(matrix_columns.sum(axis=1), 1.0, atol=2e-16)
    with pytest.raises(ValueError, match="stability"):
        solver.step(basis, np.nextafter(dt, np.inf))
    with pytest.raises(ValueError, match="inert"):
        solver.step(np.ones((2, 3)), dt / 2)
    for bad_dt in [0, -1, np.nan, np.inf, [0.01]]:
        with pytest.raises(ValueError):
            solver.step(basis, bad_dt)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"eps": [0, 0.5]},
        {"eps": [1.1, 0.5]},
        {"rho_g": [-1, 1]},
        {"d_p": -1},
        {"d_p": np.nan},
        {"dx": [1, 2]},
        {"boundary": "open"},
        {"q": [0, 1, 0]},
        {"q": [1, 1, 2]},
        {"q": [1, 1, 1], "boundary": "wall"},
    ],
)
def test_invalid_coefficients_or_continuity_are_rejected(kwargs):
    params = dict(eps=[0.5, 0.5], rho_g=[1, 1], d_p=0.1, dx=1)
    params.update(kwargs)
    with pytest.raises(ValueError):
        PorousFV1D(**params)


def test_external_q_mutation_does_not_change_operator():
    q = np.full(4, 0.125)
    solver = PorousFV1D(np.full(3, 0.5), np.ones(3), 0.1, 0.2, q=q)
    c = np.array([[0.0625, 0.125, 0.25]])
    mass_flux_before = solver.mass_flux.copy()
    flux_before = solver.flux(c).copy()
    dt_before = solver.stable_dt()
    assert not np.shares_memory(q, solver.mass_flux)
    q[:] = np.nan
    np.testing.assert_array_equal(solver.mass_flux, mass_flux_before)
    np.testing.assert_array_equal(solver.flux(c), flux_before)
    assert solver.stable_dt() == dt_before


def test_no_taichi_or_lbm_loaded(request):
    # 见 test_porous_darcy_moments.py 同名腿：判据是「独立模式」，不是「conftest
    # 顶层 import taichi」——后者在 taichi 改成延迟初始化后就不再成立。
    if not request.config.getoption("noconftest"):
        pytest.skip("仓库 conftest 的 session 初始化会 import taichi；独立模式检查用 "
                    "`pytest --noconftest <file>`")
    assert not any(
        k == "taichi" or k.startswith("taichi.") or k == "LBM" or k.startswith("LBM.")
        for k in sys.modules
    )
