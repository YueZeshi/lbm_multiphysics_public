"""Analytic gate for the 1D spherical conduction solver (``LBM.particle1d``).

The reference is the classical series solution of a sphere at uniform ``T_init`` whose
surface is stepped to ``T_surface`` at ``t = 0``::

    u(xi, Fo) = (2 / (pi xi)) * sum_{k>=1} (-1)^(k+1) / k * sin(k pi xi) * exp(-k^2 pi^2 Fo)

with ``xi = r / R``, ``Fo = alpha t / R^2`` and ``u = (T - T_surface) / (T_init - T_surface)``.
The finite-volume cells carry *averages*, so the numerical temperature is compared with
the volume-weighted cell average of the series (Gauss-Legendre quadrature per cell); a
pointwise comparison would charge the half-cell boundary layer as a scheme error.
"""

from __future__ import annotations

import numpy as np
import pytest

from LBM.particle1d import KineticsScheme, Particle1D, Particle1DConfig

RADIUS_M = 0.0127
T_INIT_K = 305.0
T_SURFACE_K = 688.0
K_S = 0.25
CP_S = 2400.0
RHO_S = 630.0
ALPHA = K_S / (RHO_S * CP_S)  # m2/s

INERT = {"species": {"inert": {"type": "solid", "molemass": 100.0}}, "reactions": {}}

_GAUSS_X, _GAUSS_W = np.polynomial.legendre.leggauss(48)


def _u_point(xi: np.ndarray, fo: float, n_terms: int = 400) -> np.ndarray:
    """Pointwise series solution ``u(xi, Fo)`` (surface step, uniform initial state)."""
    xi = np.asarray(xi, dtype=float)
    k = np.arange(1, n_terms + 1, dtype=float)[:, None]
    amp = (-1.0) ** (k + 1) / k * np.exp(-(k**2) * np.pi**2 * float(fo))
    return (2.0 / (np.pi * xi)) * np.sum(amp * np.sin(k * np.pi * xi), axis=0)


def _cell_average(xi_lo: float, xi_hi: float, fo: float) -> float:
    """Volume-weighted average of ``u`` over ``[xi_lo, xi_hi]``."""
    xi = 0.5 * (xi_hi - xi_lo) * _GAUSS_X + 0.5 * (xi_hi + xi_lo)
    w = 0.5 * (xi_hi - xi_lo) * _GAUSS_W
    return float(np.sum(_u_point(xi, fo) * xi**2 * w) / np.sum(xi**2 * w))


def _exact_cell_temperatures(n_cells: int, fo: float) -> np.ndarray:
    edges = np.linspace(0.0, 1.0, n_cells + 1)
    u = np.array([_cell_average(a, b, fo) for a, b in zip(edges[:-1], edges[1:])])
    return T_SURFACE_K + (T_INIT_K - T_SURFACE_K) * u


def _solve(n_cells: int, fo: float, dt_s: float) -> np.ndarray:
    scheme = KineticsScheme.from_chemical_properties(INERT)
    cfg = Particle1DConfig(
        k_s_W_mK=K_S,
        cp_s_J_kgK=CP_S,
        rho_s_kg_m3=RHO_S,
        n_cells=n_cells,
        emissivity=0.0,
        T_init_K=T_INIT_K,
    )
    particle = Particle1D(cfg, scheme, RADIUS_M)
    t_end = fo * RADIUS_M**2 / ALPHA
    n_steps = int(round(t_end / dt_s))
    assert n_steps > 0
    for _ in range(n_steps):
        # h = 1e6 W/m2K is a Dirichlet surface to within the half-cell resistance.
        particle.step(dt_s, T_SURFACE_K, 1.0e6)
    return particle.state().T_K


@pytest.mark.parametrize("fo,dt_s", [(0.1, 0.5), (0.5, 0.5)])
def test_sphere_step_analytic_within_one_percent(fo: float, dt_s: float) -> None:
    """Design criterion: ``max |T - T_exact| <= 1 % Delta T0`` at ``N = 40``.

    Measured on 2026-11-30: ``dt = 0.05`` gives 0.048 % at ``Fo = 0.1`` and 0.005 % at
    ``Fo = 0.5``; ``dt = 0.5`` (used here to keep the gate in the fast lane) gives
    0.177 % and 0.025 %, still well inside the 1 % band.
    """
    n_cells = 40
    numerical = _solve(n_cells, fo, dt_s)
    exact = _exact_cell_temperatures(n_cells, fo)
    error = np.abs(numerical - exact)
    delta_t0 = abs(T_SURFACE_K - T_INIT_K)
    assert error.max() <= 0.01 * delta_t0, (
        f"Fo={fo} dt={dt_s}: max |dT|={error.max():.2f} K "
        f"({100.0 * error.max() / delta_t0:.2f} % of {delta_t0:.0f} K)"
    )


def test_refinement_reduces_the_error_below_the_design_band() -> None:
    """Refining 40 -> 80 cells must shrink the error and stay inside 0.5 % of ``Delta T0``.

    Measured on 2026-11-30: the residual at these grids is dominated by the backward-Euler
    time error, not by the radial stencil, so the *observed* log-log slope of the total
    error is 0.2..1.1 (``dt = 0.5..0.05``) rather than 2 -- refinement still has to help,
    which is what this gate asserts, and the 1 % design band is checked above.
    """
    fo, dt_s = 0.1, 0.5
    e_coarse = np.abs(_solve(40, fo, dt_s) - _exact_cell_temperatures(40, fo)).max()
    e_fine = np.abs(_solve(80, fo, dt_s) - _exact_cell_temperatures(80, fo)).max()
    assert e_fine < 0.9 * e_coarse, f"refinement did not help: {e_coarse:.3e} -> {e_fine:.3e}"
    assert e_fine <= 0.005 * abs(T_SURFACE_K - T_INIT_K), f"refined error {e_fine:.3e} K"


def test_energy_identity_holds_for_conduction_only() -> None:
    """With one-way Dirichlet heating, ``sum cap dT == Q_surface`` to round-off."""
    scheme = KineticsScheme.from_chemical_properties(INERT)
    cfg = Particle1DConfig(
        k_s_W_mK=K_S,
        cp_s_J_kgK=CP_S,
        rho_s_kg_m3=RHO_S,
        n_cells=40,
        emissivity=0.0,
        T_init_K=T_INIT_K,
    )
    particle = Particle1D(cfg, scheme, RADIUS_M)
    dt_s = 0.05
    for _ in range(200):
        particle.step(dt_s, T_SURFACE_K, 1.0e6)
    ledger = particle.energy_ledger()
    residual = (
        ledger["internal_energy_J"]
        - CP_S * ledger["initial_mass_kg"] * T_INIT_K
        - ledger["surface_heat_J"]
    )
    assert abs(residual) <= 1.0e-9 * abs(ledger["surface_heat_J"]), (
        f"conduction energy residual {residual:.3e} J"
    )
