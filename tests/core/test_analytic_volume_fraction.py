"""Analytic cut-cell occupancy (VOF-style volume fraction) regression tests.

The contract under test is that the discrete solid volume of an analytic sphere
is *grid invariant* — ``sum(alpha * cell_volume) == 4/3 pi R^3`` to machine
precision — because solid mass, heat capacity and the wood initial condition are
all volume weighted.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from LBM.app import _apply_analytic_volume_fraction
from LBM.common._shared_io import _occupancy_fraction
from LBM.GEO._volume_fraction import (
    analytic_sphere_occupancy,
    axisymmetric_sphere_occupancy,
    cell_weights,
)

R = 3.0e-3
ZC = 8.0e-3
V_EXACT = 4.0 / 3.0 * np.pi * R**3
DOMAIN = 16.0e-3

AX_DX = (1.0e-3, 5.0e-4, 2.5e-4, 2.0e-4)
CART_DX = (1.0e-3, 5.0e-4, 2.5e-4)


def _axis_lb(dx: float) -> SimpleNamespace:
    """Minimal LBM_ax stand-in (nr matches the padded solver grid)."""
    return SimpleNamespace(dx=dx, nr=int(round(DOMAIN / dx)) + 1, nz=int(round(DOMAIN / dx)),
                           r_field=object(), Lx=DOMAIN, Ly=DOMAIN, Lr=DOMAIN, Lz=DOMAIN)


def _cart_lb(dx: float) -> SimpleNamespace:
    n = int(round(DOMAIN / dx))
    return SimpleNamespace(dx=dx, nx=n, ny=n, nz=n, X=DOMAIN, Y=DOMAIN, Z=DOMAIN)


class _Logger:
    def __init__(self):
        self.lines = []

    def info(self, message):
        self.lines.append(message)


def _band_volume(u0: float, u1: float, radius: float) -> float:
    """Exact revolved volume of the spherical band between two axial offsets."""
    return float(np.pi * (radius * radius * (u1 - u0) - (u1**3 - u0**3) / 3.0))


@pytest.mark.parametrize("dx", AX_DX)
def test_axis_occupancy_volume_is_grid_independent(dx):
    lb = _axis_lb(dx)
    alpha, exact, integrated = analytic_sphere_occupancy(
        (lb.nr, lb.nz), dx, [([0.0, ZC, 0.0], R)], axisymmetric=True
    )
    assert exact == pytest.approx(V_EXACT, rel=1e-15)
    assert integrated == pytest.approx(exact, rel=1e-15)
    assert alpha.min() >= 0.0 and alpha.max() <= 1.0


@pytest.mark.parametrize("dx", CART_DX)
def test_cartesian_occupancy_volume_is_grid_independent(dx):
    n = int(round(DOMAIN / dx))
    alpha, exact, integrated = analytic_sphere_occupancy(
        (n, n, n), dx, [(np.full(3, ZC), R)], axisymmetric=False
    )
    assert exact == pytest.approx(V_EXACT, rel=1e-15)
    assert integrated == pytest.approx(exact, rel=1e-14)
    assert alpha.min() >= 0.0 and alpha.max() <= 1.0


@pytest.mark.parametrize("dx", AX_DX)
def test_interior_cells_stay_exactly_one(dx):
    """Renormalization must never push a fully covered cell off 1.0."""
    lb = _axis_lb(dx)
    alpha, _, _ = analytic_sphere_occupancy(
        (lb.nr, lb.nz), dx, [([0.0, ZC, 0.0], R)], axisymmetric=True
    )
    radius_center = (np.arange(lb.nr) + 0.5) * dx
    z = np.arange(lb.nz) * dx
    r_grid, z_grid = np.meshgrid(radius_center, z, indexing="ij")
    far_corner = np.sqrt(
        (r_grid + 0.5 * dx) ** 2 + (np.abs(z_grid - ZC) + 0.5 * dx) ** 2
    )
    deep_inside = far_corner < R - 1e-12
    assert np.count_nonzero(deep_inside) > 0
    assert np.array_equal(alpha[deep_inside], np.ones(int(np.count_nonzero(deep_inside))))


@pytest.mark.parametrize("dx", AX_DX)
def test_axis_row_sum_equals_analytic_band_volume(dx):
    """Independent invariant: each axial row must carry its exact spherical band."""
    lb = _axis_lb(dx)
    raw = axisymmetric_sphere_occupancy(lb.nr, lb.nz, dx, ZC, R)
    weights = cell_weights((lb.nr, lb.nz), dx, axisymmetric=True)
    checked = 0
    for j in range(lb.nz):
        row = float(np.sum(raw[:, j] * weights[:, j]))
        if row <= 0.0:
            continue
        lo, hi = max((j - 0.5) * dx - ZC, -R), min((j + 0.5) * dx - ZC, R)
        assert row == pytest.approx(_band_volume(lo, hi, R), rel=1e-12)
        checked += 1
    assert checked >= 4


@pytest.mark.parametrize("dx", AX_DX)
def test_volume_fraction_beats_binary_voxelization(dx):
    """The node-sampled binary mask is the error source; alpha removes it."""
    lb = _axis_lb(dx)
    z = np.arange(lb.nz) * dx
    r_sample, z_sample = np.meshgrid(np.arange(lb.nr) * dx, z, indexing="ij")
    binary = ((r_sample**2 + (z_sample - ZC) ** 2) <= R**2).astype(np.float64)
    weights = cell_weights((lb.nr, lb.nz), dx, axisymmetric=True)
    binary_error = abs(float(np.sum(binary * weights)) / V_EXACT - 1.0)
    alpha, exact, integrated = analytic_sphere_occupancy(
        (lb.nr, lb.nz), dx, [([0.0, ZC, 0.0], R)], axisymmetric=True
    )
    assert binary_error > 5.0e-2  # O(DX) voxelization bias, tens of percent here
    assert abs(integrated / exact - 1.0) < 1.0e-14


def test_float32_storage_keeps_conservation():
    """Solver fields are float32; the stored occupancy still conserves volume."""
    lb = _axis_lb(5.0e-4)
    alpha, exact, _ = analytic_sphere_occupancy(
        (lb.nr, lb.nz), lb.dx, [([0.0, ZC, 0.0], R)], axisymmetric=True
    )
    weights = cell_weights((lb.nr, lb.nz), lb.dx, axisymmetric=True)
    stored = float(np.sum(alpha.astype(np.float32) * weights))
    assert abs(stored / exact - 1.0) < 1.0e-9


def test_geometry_hook_is_off_by_default_and_validates():
    lb = _axis_lb(5.0e-4)
    logger = _Logger()
    info = {"type": "sphere", "center": [0.0, ZC, 0.0], "radius": R}
    assert _apply_analytic_volume_fraction("particle", info, lb, logger) is None
    assert logger.lines == []

    enabled = dict(info, volumeFraction=True)
    alpha = _apply_analytic_volume_fraction("particle", enabled, lb, logger)
    assert alpha is not None
    weights = cell_weights((lb.nr, lb.nz), lb.dx, axisymmetric=True)
    assert float(np.sum(alpha * weights)) == pytest.approx(V_EXACT, rel=1e-14)
    assert "analytic volume fraction" in logger.lines[0]

    # Non-sphere zones are handled by the generic strict PLIC path in
    # StlReader; the analytic helper is intentionally a no-op.
    assert _apply_analytic_volume_fraction(
        "block", {"type": "box", "volumeFraction": True}, lb, logger
    ) is None

    clipped = {"type": "sphere", "center": [0.0, 1.0e-4, 0.0], "radius": R, "volumeFraction": "true"}
    with pytest.raises(ValueError, match="truncated by the axial domain"):
        _apply_analytic_volume_fraction("particle", clipped, lb, logger)


def test_occupancy_helper_keeps_fractions():
    mask = np.asarray([[0.0, 0.25, 1.0], [1.0, 0.75, 0.0]])
    assert np.array_equal(_occupancy_fraction(mask), mask)
    assert np.array_equal(_occupancy_fraction(mask * 3.0), np.clip(mask * 3.0, 0.0, 1.0))
    assert _occupancy_fraction(np.asarray([[0.4, 0.6]])).dtype == np.float64


def test_geometry_hook_covers_cartesian_and_generic_plic_fallback():
    """Production entry point: 3D works, 2D / non-sphere / off-axis are refused."""
    logger = _Logger()
    cart = _cart_lb(5.0e-4)
    sphere = {"type": "sphere", "center": [ZC, ZC, ZC], "radius": R, "volumeFraction": True}
    alpha = _apply_analytic_volume_fraction("particle", sphere, cart, logger)
    weights = cell_weights((cart.nx, cart.ny, cart.nz), cart.dx, axisymmetric=False)
    assert float(np.sum(alpha * weights)) == pytest.approx(V_EXACT, rel=1e-13)

    flat = SimpleNamespace(dx=5.0e-4, nx=32, ny=32, nz=1, Lx=DOMAIN, Ly=DOMAIN)
    assert _apply_analytic_volume_fraction("particle", sphere, flat, logger) is None

    assert _apply_analytic_volume_fraction(
        "rod", {"type": "cylinder", "volumeFraction": True}, cart, logger
    ) is None

    off_axis = {"type": "sphere", "center": [0.002, ZC, 0.0], "radius": R,
                "volumeFraction": True}
    with pytest.raises(ValueError, match="r=0|axis"):
        _apply_analytic_volume_fraction("particle", off_axis, _axis_lb(5.0e-4), logger)
