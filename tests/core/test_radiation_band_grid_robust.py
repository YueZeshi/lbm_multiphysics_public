"""Gate: the 3-D continuous band book's depth profile is grid robust.

Why this gate exists
--------------------
Commit ``d8ab3cc2`` attributed the coarse-mesh (>= 2 mm) non-monotone conversion to
the band book collapsing into one or two cell layers.  A sub-cell volume integral was
prototyped and measured instead of shipped: the shipped cell-centre book already puts
86.75 %-analytic-close power shares in the outermost 1.25 mm at every mesh, and the
prototype moved the profile away.  This gate pins that property so a future "fix"
cannot silently degrade it, and so the coarse-mesh anomaly keeps being booked on the
solid side (see ``docs/devlog/2026-11/2026-11-04.md`` e-2026-11-04-04).

The numbers are the analytic sphere used by the park6 twins: R = 12.7 mm,
``a_s = 180 1/m``, ``lambda = 1.5 mm``.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from LBM.GEO.sdf import continuous_band_weights, sphere_sdf_3d

RADIUS = 12.7e-3
A_S = 180.0
BAND = 1.5e-3
OUTER = 1.25e-3
BOX = 0.053
Z_LEN = 0.300
VOLUME_TRUE = (4.0 / 3.0) * math.pi * RADIUS ** 3


def _analytic_outer_share() -> float:
    r = np.linspace(RADIUS - BAND, RADIUS, 200001)
    depth = RADIUS - r
    integrand = A_S * np.exp(-A_S * depth) * 4.0 * math.pi * r * r
    total = float(np.trapezoid(integrand, r))
    part = float(np.trapezoid(np.where(depth <= OUTER, integrand, 0.0), r))
    return part / total


def _grid(dx: float):
    nx = int(round(BOX / dx))
    nz = int(round(Z_LEN / dx))
    sdf = sphere_sdf_3d(nx, nx, nz, dx, RADIUS, (0.5 * BOX, 0.5 * BOX, 0.150))
    solid = sdf > 0.0
    return sdf, solid, dx


@pytest.mark.parametrize("dx_mm", [2.0, 1.0, 0.6625])
def test_outer_band_share_is_grid_independent_and_close_to_analytic(dx_mm: float):
    sdf, solid, dx = _grid(dx_mm * 1e-3)
    w, gain = continuous_band_weights(
        sdf, solid, dx, A_S, BAND,
        solid_fraction=np.where(solid, 1.0, 0.0), support="shell")
    assert abs(gain - (1.0 - math.exp(-A_S * BAND))) < 1e-12
    assert abs(float(w.sum()) - 1.0) < 1e-12
    target = _analytic_outer_share()
    outer = solid & (sdf <= OUTER)
    share = float(w[outer].sum())
    # 2 mm is the coarsest mesh any park6 comparison uses; it must stay inside
    # 2 percentage points of the analytic Beer-Lambert share.
    assert abs(share - target) < 0.02, (
        f"outer-band share {100 * share:.2f} % at dx={dx_mm} mm deviates from the "
        f"analytic {100 * target:.2f} % by more than 2 pp — the book stopped being "
        "grid robust; do not fix the coarse-mesh anomaly by re-weighting the band"
    )


@pytest.mark.parametrize("dx_mm", [2.0, 1.0])
def test_discrete_sphere_volume_conserves(dx_mm: float):
    sdf, solid, dx = _grid(dx_mm * 1e-3)
    vol = float(solid.sum()) * (dx ** 3)
    assert abs(vol - VOLUME_TRUE) / VOLUME_TRUE < 0.02
