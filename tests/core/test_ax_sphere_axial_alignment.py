"""The axisymmetric sphere fill must sit on the same z lattice as everything else.

Why this gate exists: `axisymmetric_sphere_occupancy` used to build its axial cells at
``(j - 0.5) * dx`` while the radial cells, ``cell_weights`` (``r = (i + 0.5) * dx``) and
the sampler (``z = (k + 0.5) * dx``) all use ``[j*dx, (j+1)*dx]``.  A pure translation
conserves volume, so no conservation gate could see it; what it moved was the *surface*:
on the park6 caliper the pellet's centroid landed at 150.5 mm instead of the configured
150.0 mm, the top surface fell in cell 163 instead of 162, and the cell the sampler calls
"surface" (162) came out fully covered on ax while 3D reports a 69 % cut cell.  The two
formats' `TS_surface` were therefore not the same physical quantity.

Teeth: the centroid leg is exact -- before the fix it reads 150.5000 mm.
"""

from __future__ import annotations

import numpy as np
import pytest

from LBM.GEO._volume_fraction import (
    axisymmetric_sphere_occupancy,
    cartesian_sphere_occupancy,
    cell_weights,
)

pytestmark = [pytest.mark.flow, pytest.mark.regression]

DX = 1.0e-3
R = 12.7e-3
ZC = 150.0e-3
NR, NZ = 27, 300
SPHERE = ("ax", "3d")  # parametrization tag, both formats built below


def _ax_alpha() -> np.ndarray:
    return axisymmetric_sphere_occupancy(NR, NZ, DX, ZC, R)


def _centroid(alpha: np.ndarray, *, axisymmetric: bool) -> float:
    dx = DX
    z = (np.arange(alpha.shape[-1]) + 0.5) * dx
    weights = cell_weights(alpha.shape, dx, axisymmetric=axisymmetric)
    return float((alpha * weights * z[None, :]).sum() / (alpha * weights).sum())


def test_ax_sphere_centroid_sits_at_the_configured_centre() -> None:
    alpha = _ax_alpha()
    assert alpha.sum() > 0.0, "NO TEETH: empty occupancy"
    centroid = _centroid(alpha, axisymmetric=True)
    assert centroid == pytest.approx(ZC, abs=1.0e-9), (
        f"ax sphere centroid {centroid * 1e3:.4f} mm, expected {ZC * 1e3:.4f} mm; "
        "a half-cell offset means the axial fill lattice disagrees with the sampler"
    )


def test_ax_sphere_volume_matches_the_analytic_one() -> None:
    alpha = _ax_alpha()
    weights = cell_weights(alpha.shape, DX, axisymmetric=True)
    volume = float((alpha * weights).sum())
    analytic = 4.0 / 3.0 * np.pi * R**3
    assert volume == pytest.approx(analytic, rel=2.0e-3), f"{volume:.6e} vs {analytic:.6e}"


def test_ax_and_3d_agree_on_which_cell_holds_the_pole_surface() -> None:
    """The pole column must run solid up to the same cell in both formats."""
    ax = _ax_alpha()[0, :]
    threed = cartesian_sphere_occupancy((53, 53, NZ), DX, (26.5e-3, 26.5e-3, ZC), R)[26, 26, :]
    ax_cov = np.where(ax > 0.0)[0]
    td_cov = np.where(threed > 0.0)[0]
    assert ax_cov.size and td_cov.size, "NO TEETH: empty pole column"
    assert ax_cov[-1] == td_cov[-1], (
        f"last covered cell ax={ax_cov[-1]} vs 3D={td_cov[-1]}; "
        "off by one cell means the two z lattices are shifted by half a cell"
    )
    # Annulus vs Cartesian cell shape makes the numbers differ slightly, not by a cell.
    assert ax[162] == pytest.approx(float(threed[162]), abs=0.02)


def test_ax_sphere_occupancy_is_monotone_along_the_pole() -> None:
    """Guards the fill itself: coverage must not grow away from the centre."""
    pole = _ax_alpha()[0, :]
    i_centre = int(round(ZC / DX))  # 150
    below = pole[:i_centre][::-1]
    above = pole[i_centre:]
    for column in (below, above):
        drops = np.where(np.diff(column) > 1.0e-12)[0]
        assert drops.size == 0, f"coverage increases away from the centre at {drops[:5]}"
