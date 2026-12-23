"""The depth-of-conversion probe must be able to say where the wood went, and must not
count gas noise as conversion (R62)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.experiments import park6_reaction_depth as depth  # noqa: E402


def _frames(root, masses, dt=1.0, shape=(4, 4, 4)):
    """Write one checkpoint per mass scale, with tLattice spaced so that t = index * dt."""
    paths = []
    for k, scale in enumerate(masses):
        path = root / f"step_{k:07d}.npz"
        np.savez(path, tLattice=np.array(float(k) * dt / dt),
                 specie_wood_S=np.full(shape, scale, dtype=np.float32))
        paths.append(path)
    return paths


def test_bin_fractions_normalize_and_report_the_burn_fraction():
    """Shares must sum to one, the burn fraction is local, and the radius is volume weighted."""
    dist = np.array([0.5e-3, 2.5e-3, 2.5e-3])
    vol = np.ones(3)
    consumed = np.array([3.0, 1.0, 1.0])
    s0 = np.full(3, 10.0)
    mask = np.ones(3, dtype=bool)
    rows, mean_r, total = depth.bin_fractions(dist, vol, consumed, s0, mask)
    assert total == pytest.approx(5.0)
    shares = {round(lo * 1e3): share for lo, hi, share, cells, burn in rows}
    burns = {round(lo * 1e3): burn for lo, hi, share, cells, burn in rows}
    assert shares[0] == pytest.approx(3.0 / 5.0)
    assert shares[2] == pytest.approx(2.0 / 5.0)
    assert sum(s for _lo, _hi, s, _c, _b in rows) == pytest.approx(1.0)
    assert burns[0] == pytest.approx(0.3)
    assert burns[2] == pytest.approx(0.1)
    assert mean_r == pytest.approx((3.0 * 0.5e-3 + 2.0 * 2.5e-3) / 5.0)


def test_mask_keeps_gas_noise_out_of_the_table():
    """Cells with no wood at t=0 are excluded: their S0-S_t is float noise, not conversion.

    Without the mask a whole far field of 1e-10 residuals sums to more than the real consumed
    wood -- that is exactly how the first version of this probe reported 4 % of the conversion
    sitting outside the particle.
    """
    dist = np.array([0.5e-3, 12.5e-3, 12.5e-3])
    vol = np.ones(3)
    consumed = np.array([1.0, 1e-9, 1e-9])
    s0 = np.array([10.0, 0.0, 0.0])
    mask = s0 > depth.WOOD_FLOOR * s0.max()
    rows, mean_r, total = depth.bin_fractions(dist, vol, consumed, s0, mask)
    assert total == pytest.approx(1.0)
    outer = [row for row in rows if row[0] >= 12.0e-3][0]
    assert outer[2] == pytest.approx(0.0)
    assert mean_r == pytest.approx(0.5e-3)


def test_ax_centroid_stays_on_the_axis():
    """An ax particle is axisymmetric: only its z centroid is estimated, r stays 0."""
    s0 = np.zeros((6, 8))
    s0[:, 4] = 1.0
    cx, cy, cz = depth.centroid("ax", s0, 1.0e-3)
    assert (cx, cy) == (0.0, 0.0)
    assert cz == pytest.approx(4.5e-3)


def test_interval_is_the_one_that_brackets_the_target(tmp_path):
    """With X at 0 / 0.5 / 1.5 / 3.0 %, a 1.0 % target must pick the 0.5-1.5 % window."""
    masses = [1.0, 0.995, 0.985, 0.97]
    _frames(tmp_path, masses)
    s0, win = depth.choose_interval(tmp_path, "3d", 1.0, 1.0, 1.0)
    _d, _p1, t1, x1, _p2, t2, x2 = win
    assert (t1, t2) == pytest.approx((1.0, 2.0))
    # The fixture writes float32, so the batch masses carry ~1e-7 relative error.
    assert x1 == pytest.approx(0.5, abs=1e-4)
    assert x2 == pytest.approx(1.5, abs=1e-4)
    assert s0.shape == (4, 4, 4)


def test_interval_refuses_when_no_frame_is_near_the_target(tmp_path):
    """A target the leg never reaches must be refused, not answered with the last frame."""
    _frames(tmp_path, [1.0, 0.995, 0.985, 0.97])
    with pytest.raises(SystemExit) as exc:
        depth.choose_interval(tmp_path, "3d", 1.0, 20.0, 1.0)
    assert "within" in str(exc.value)
