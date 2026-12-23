"""Gates for scripts/experiments/park6_gas_column_flux.py.

Role: the axial flux proxy is only comparable if three things hold -- the axial velocity is read from the
right component (3D stores u, v, w; ax stores u_r, u_z, 0, so a hard-coded index 2 silently reads zero on
ax), the plane is snapped to the nearest cell layer (a half-cell window returns 0 for every round plane
because 0.0495 m - 0.05 m is 5.000000000000004e-4 > 5e-4), and only gas cells contribute.
Callers: pytest, fast lane (numpy only, no Taichi, no solver).
"""
from __future__ import annotations

import numpy as np
import pytest

from tests.harness import add_path

add_path("scripts", "experiments")

import park6_gas_column_flux as flux  # noqa: E402


def _frame(path, fmt, tg_k, uz, solid, tl=0.0):
    shape = tg_k.shape
    s = (np.asarray(tg_k, dtype=np.float64) - 250.0) / 2050.0
    v = np.zeros(shape + (3,), dtype=np.float32)
    v[..., flux.AXIAL_COMPONENT[fmt]] = np.asarray(uz, dtype=np.float32)
    np.savez(path, TF_S=s.astype(np.float32), rho=np.ones(shape, dtype=np.float32),
             v=v, solid=np.asarray(solid, dtype=np.float32), tLattice=np.float64(tl))


def test_the_axial_component_differs_between_the_two_storage_orders():
    assert flux.AXIAL_COMPONENT["3d"] == 2
    assert flux.AXIAL_COMPONENT["ax"] == 1


def test_ax_axial_speed_is_read_from_component_one(tmp_path):
    path = tmp_path / "ax.npz"
    tg = np.full((2, 4), 600.0)
    uz = np.full((2, 4), 0.03)
    _frame(path, "ax", tg, uz, np.zeros((2, 4)))
    f = flux.load(path, "ax", 1e-3, [0.0265, 0.0265, 0.15])
    assert f[2].shape == (2, 4)
    assert np.allclose(f[2], 0.03)


def test_plane_flux_snaps_to_the_nearest_layer_instead_of_missing_both(tmp_path):
    path = tmp_path / "td.npz"
    tg = np.full((1, 1, 10), 700.0)
    uz = np.full((1, 1, 10), 0.02)
    _frame(path, "3d", tg, uz, np.zeros((1, 1, 10)))
    f = flux.load(path, "3d", 1e-3, [0.0005, 0.0005, 0.15])
    val, k, zk = flux.plane_flux(f, 0.005)
    assert (k, zk) == (4, pytest.approx(0.0045))
    assert val == pytest.approx(700.0 * 0.02 * 1e-6)


def test_plane_flux_ignores_solid_cells(tmp_path):
    path = tmp_path / "td.npz"
    tg = np.full((2, 1, 4), 700.0)
    uz = np.full((2, 1, 4), 0.02)
    solid = np.zeros((2, 1, 4))
    solid[0, 0, :] = 0.9
    _frame(path, "3d", tg, uz, solid)
    f = flux.load(path, "3d", 1e-3, [0.0005, 0.0005, 0.15])
    val, _, _ = flux.plane_flux(f, 0.0015)
    assert val == pytest.approx(700.0 * 0.02 * 1e-6)


def test_annulus_speed_keeps_only_rings_inside_the_shell(tmp_path):
    path = tmp_path / "ax.npz"
    tg = np.zeros((5, 1)) + 600.0
    uz = np.array([0.001, 0.002, 0.003, 0.004, 0.005]).reshape(5, 1)
    _frame(path, "ax", tg, uz, np.zeros((5, 1)))
    f = flux.load(path, "ax", 1e-3, [0.0265, 0.0265, 0.15])
    u, t, n = flux.annulus_speed(f, 0.0025, 0.0045, 0.0, 0.01)
    assert n == 2
    assert u == pytest.approx((0.003 * 2.5 + 0.004 * 3.5) / (2.5 + 3.5))
    assert t == pytest.approx(600.0)


def test_main_refuses_a_time_no_leg_reaches(tmp_path):
    for name, fmt, shape in (("ax", "ax", (2, 4)), ("td", "3d", (2, 2, 4))):
        d = tmp_path / name
        d.mkdir()
        _frame(d / "step_0000000.npz", fmt, np.full(shape, 600.0), np.full(shape, 0.02), np.zeros(shape))
    with pytest.raises(SystemExit, match="NO TEETH"):
        flux.main(["--ax-ckpt", str(tmp_path / "ax"), "--td-ckpt", str(tmp_path / "td"),
                   "--dt", "0.0025", "--dx", "0.001", "--t", "25"])
