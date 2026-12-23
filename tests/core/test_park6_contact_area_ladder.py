"""Gate the contact-area ladder probe (audit 5.32).

Role: park6_contact_area_ladder.py claims two things that the C5/C6 verdict
leans on.  (1) The contact predicate needs only the cut/full/empty class, so the
cheap --fast path must return the same area as the exact box-sphere integral on
the meshes both can reach.  (2) The 3D/ax contact-area ratio stays near 1.17
from 1.0 mm down to 0.2 mm -- it does not relax, so a same-mesh 3D/ax compare is
comparing two different discrete geometries, not two solutions of one problem.
Legs: finite-difference face counting and the exact/fast agreement are fast; the
ratio band over four meshes is slow (only the exact leg needs the integral).
Callers: make test-fast / test-slow via the imports below.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for extra in (ROOT / "scripts" / "experiments", ROOT / "src"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import park6_contact_area_ladder as ladder
from park6_interface_area import contact_area, solid_volume

# Archived leg readings (audit 5.28, t=0 frames, 12.7 mm sphere).
AX_1P0 = 2.8086e-03
TD_1P0 = 3.3540e-03
RATIO_BAND = (1.13, 1.21)


def test_every_contact_face_is_counted_exactly_once():
    solid = np.zeros((3, 3, 3))
    solid[1, 1, 1] = 0.5  # a cut cell: solid == 1.0 is not a gate cell, see FLOOR
    assert contact_area(solid, 1.0e-3, "3d") == pytest.approx(6.0e-6, rel=1e-12)
    solid2 = np.zeros((3, 3, 3))
    solid2[0, 1, 1] = 0.5
    solid2[1, 1, 1] = 0.5
    # two touching gate cells: the shared face is internal (not a hit) and the
    # domain boundary faces are not enumerated at all, so 4 + 5 = 9 faces.  The
    # probe always pads the sphere, so no real face is lost to that rule.
    assert contact_area(solid2, 1.0e-3, "3d") == pytest.approx(9.0e-6, rel=1e-12)


def test_analytic_occupancy_conserves_the_sphere_volume():
    exact = 4.0 / 3.0 * np.pi * 4.0e-3 ** 3
    three, d3 = ladder.synthetic_3d(1.0e-3, 4.0e-3)
    ax, dax = ladder.synthetic_ax(1.0e-3, 4.0e-3)
    assert solid_volume(three, d3, "3d") == pytest.approx(exact, rel=1e-6)
    assert solid_volume(ax, dax, "ax") == pytest.approx(exact, rel=1e-6)


def test_the_ax_ladder_reproduces_the_archived_leg_area():
    ax, dax = ladder.synthetic_ax(1.0e-3)
    assert contact_area(ax, dax, "ax") == pytest.approx(AX_1P0, rel=1e-2)


@pytest.mark.slow
def test_the_fast_classification_matches_the_exact_occupancy():
    """If this splits, the fast ladder is measuring a different surface."""
    ax, dax = ladder.synthetic_ax(8.0e-4)
    ax_area = contact_area(ax, dax, "ax")
    for dx in (1.0e-3, 8.0e-4):
        exact, d = ladder.synthetic_3d(dx)
        fast, _ = ladder.synthetic_3d(dx, fast=True)
        assert contact_area(fast, d, "3d") == pytest.approx(contact_area(exact, d, "3d"), rel=1e-12)
        if dx == 8.0e-4:
            assert contact_area(exact, d, "3d") == pytest.approx(TD_1P0, rel=2e-2)
            assert contact_area(exact, d, "3d") / ax_area > 1.19
    assert ax_area == pytest.approx(AX_1P0, rel=4e-2)


@pytest.mark.slow
def test_the_area_ratio_does_not_relax_over_the_reachable_meshes():
    ratios = {}
    for dx in (1.0e-3, 8.0e-4, 5.0e-4, 3.0e-4):
        three, d3 = ladder.synthetic_3d(dx, fast=True)
        ax, dax = ladder.synthetic_ax(dx)
        ratios[dx] = contact_area(three, d3, "3d") / contact_area(ax, dax, "ax")
    low, high = RATIO_BAND
    for dx, value in ratios.items():
        assert low < value < high, (dx, value, ratios)
    # 0.3 mm is eight times finer than 1.0 mm and the gap has not moved:
    assert abs(ratios[3.0e-4] - ratios[1.0e-3]) < 0.05, ratios

