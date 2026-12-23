"""Gates for scripts/experiments/park6_wall_gas_profile.py.

Role: the wall-distance profile is only comparable across the two formats if three things hold -- the
3D distance is the nearest of the four side walls (not the flow faces), the ax wall sits at the outer
cell face r = NR*dx (R29), and the bin mean is volume weighted.  A bin one leg does not reach must
print as a hole, not as a zero.
Callers: pytest, fast lane (numpy only, no Taichi, no solver).
"""
from __future__ import annotations

import numpy as np
import pytest

from tests.harness import add_path

add_path("scripts", "experiments")

import park6_wall_gas_profile as wall  # noqa: E402


def test_3d_distance_is_the_nearest_of_the_four_side_walls():
    dw, band = wall.wall_distance("3d", (4, 6, 10), 1e-3, (0.35, 0.65))
    x = (0.0 + 0.5) * 1e-3
    assert dw[0, 0, 0] == pytest.approx(x)          # nearest is the x face
    assert dw[3, 5, 0] == pytest.approx(x)          # symmetric on the far face
    assert dw[0, 0, 0] == dw[3, 0, 0]
    assert band[0, 0].sum() == 4                    # z = 3.5, 4.5, 5.5, 6.5 mm inside 3.5-6.5 mm


def test_ax_wall_is_the_outer_cell_face():
    dw, band = wall.wall_distance("ax", (10, 20), 1e-3, (0.0, 1.0))
    assert dw[-1, 0] == pytest.approx(0.5e-3)       # centre r = 9.5 mm, wall at 10 mm
    assert dw[0, 0] == pytest.approx(9.5e-3)
    assert band.all()


def test_ax_ring_volume_ratio_is_the_radius_ratio():
    vol = wall.volume("ax", (4, 2), 1e-3)
    assert vol[1, 0] / vol[0, 0] == pytest.approx(1.5 / 0.5)   # r = 1.5 mm over r = 0.5 mm
    assert wall.volume("3d", (2, 2, 2), 1e-3)[0, 0, 0] == pytest.approx(1e-9)


def test_profile_weights_by_volume_and_leaves_a_hole_when_a_leg_misses_a_bin():
    ax = (np.array([0.0005, 0.0006]), np.array([700.0, 800.0]), np.array([1.0, 3.0]))
    td = (np.array([0.0005]), np.array([900.0]), np.array([1.0]))
    rows = wall.profile(ax, td)
    lo, na, ta, n3, t3 = rows[0]
    assert (na, n3) == (2, 1)
    assert ta == pytest.approx(775.0)
    assert t3 == pytest.approx(900.0)
    assert np.isnan(rows[5][2]) and rows[5][1] == 0


def test_load_keeps_gas_cells_inside_the_axial_band(tmp_path):
    tf = np.full((2, 2, 10), (783.0 - 250.0) / 2050.0, dtype=np.float32)
    solid = np.zeros((2, 2, 10), dtype=np.float32)
    solid[1, 1, :] = 0.9
    np.savez(tmp_path / "step_0000000.npz", TF_S=tf, solid=solid, tLattice=np.float64(0.0))
    dist, tg, vol = wall.load(tmp_path / "step_0000000.npz", "3d", 1e-3, (0.3, 0.7))
    assert dist.size == 4 * 3              # 4 z cells in band x 3 gas cells per slice
    assert np.allclose(tg, 783.0)
    assert np.allclose(vol, 1e-9)
