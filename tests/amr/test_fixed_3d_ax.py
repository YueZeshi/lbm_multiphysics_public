"""Gates for the multi-format fixed-grid AMR drivers (3D and axisymmetric).

Role:
    Verify that static coarse/fine coupling conserves mass, stays finite and
    honours each format's own field convention (D3Q19 f, ax G = r_cell f).
Callers:
    pytest fast lane via ``tests/amr``.
"""

import numpy as np
import pytest

from LBM.amr import AxialRegion, FixedAMR3D, FixedAMRAxial, Region3D
from LBM.amr._fixed_3d import _E19, _W19
from LBM.util.flag import BC_FLOW


def _seed_3d(solver, rho0=1.0, u=(0.01, 0.0, 0.0)):
    u = np.asarray(u, dtype=np.float64)
    eu = (np.asarray(_E19) @ u).reshape(19, 1, 1, 1)
    uu = float(u @ u)
    f = np.broadcast_to(
        np.asarray(_W19)[:, None, None, None]
        * rho0 * (1.0 + 3.0 * eu + 4.5 * eu**2 - 1.5 * uu),
        (19, solver.nx, solver.ny, solver.nz),
    )
    for q in range(19):
        arr = np.ascontiguousarray(f[q], dtype=np.float32)
        solver.f_comp[q].from_numpy(arr)
        solver.F_comp[q].from_numpy(arr)
    solver.rho.from_numpy(
        np.full((solver.nx, solver.ny, solver.nz), rho0, dtype=np.float32)
    )
    vel = np.zeros((solver.nx, solver.ny, solver.nz, 3), dtype=np.float32)
    vel[..., 0] = u[0]
    vel[..., 1] = u[1]
    vel[..., 2] = u[2]
    solver.v.from_numpy(vel)


def _make_3d(nx=16, ny=12, nz=12, r=2):
    dx = dt = 1e-3
    return FixedAMR3D(
        nx * dx, ny * dx, nz * dx, dx, dt,
        [Region3D(4, 8, 3, 9, 2, 10)], r=r, halo=1,
        bcs=[BC_FLOW.periodic] * 6, viscosity=1e-5,
    )


def _gaussian_3d(amr):
    for solver, dx in [(amr.coarse, amr.dx)] + [
        (lv["solver"], amr.dx / amr.r) for lv in amr.levels
    ]:
        x = (np.arange(solver.nx) + 0.5) * dx
        y = (np.arange(solver.ny) + 0.5) * dx
        z = (np.arange(solver.nz) + 0.5) * dx
        X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
        rho = 1.0 + 0.05 * np.exp(-((X - 0.008) ** 2 + (Y - 0.006) ** 2
                                   + (Z - 0.006) ** 2) / (2 * 0.002**2))
        u = (0.01, 0.0, 0.0)
        eu = (np.asarray(_E19) @ np.asarray(u)).reshape(19, 1, 1, 1)
        uu = float(np.asarray(u) @ np.asarray(u))
        f = (np.asarray(_W19)[:, None, None, None] * rho[None, ...]
             * (1 + 3 * eu + 4.5 * eu**2 - 1.5 * uu))
        for q in range(19):
            solver.f_comp[q].from_numpy(
                np.ascontiguousarray(f[q], dtype=np.float32)
            )
            solver.F_comp[q].from_numpy(
                np.ascontiguousarray(f[q], dtype=np.float32)
            )
        solver.rho.from_numpy(np.ascontiguousarray(rho, dtype=np.float32))
        vel = np.zeros(rho.shape + (3,), dtype=np.float32)
        vel[..., 0] = u[0]
        solver.v.from_numpy(vel)


def test_fixed_amr_3d_config_validation():
    with pytest.raises(ValueError):
        FixedAMR3D(0.02, 0.02, 0.02, 1e-3, 1e-3,
                   [Region3D(0, 8, 3, 9, 2, 10)], r=2, halo=1)
    with pytest.raises(ValueError):
        FixedAMR3D(0.02, 0.02, 0.02, 1e-3, 1e-3,
                   [Region3D(4, 8, 3, 9, 2, 10)], r=5, halo=1)
    amr = _make_3d()
    assert amr.coarse.streaming_model.name == "AB"
    assert all(lv["solver"].streaming_model.name == "AB" for lv in amr.levels)


def test_fixed_amr_3d_uniform_flow_is_conservative():
    amr = _make_3d()
    for solver in [amr.coarse] + [lv["solver"] for lv in amr.levels]:
        _seed_3d(solver)
    amr.init_simulation()
    m0 = amr.mass()
    for _ in range(8):
        amr.step()
    assert np.isfinite(m0)
    assert abs(amr.mass() / m0 - 1.0) < 1e-6


def test_fixed_amr_3d_gaussian_stays_finite():
    amr = _make_3d()
    _gaussian_3d(amr)
    amr.init_simulation()
    m0 = amr.mass()
    for _ in range(6):
        amr.step()
    assert np.isfinite(amr.mass())
    assert abs(amr.mass() / m0 - 1.0) < 2e-4


def test_fixed_amr_3d_r3():
    amr = _make_3d(r=3)
    for solver in [amr.coarse] + [lv["solver"] for lv in amr.levels]:
        _seed_3d(solver)
    amr.init_simulation()
    m0 = amr.mass()
    for _ in range(4):
        amr.step()
    assert abs(amr.mass() / m0 - 1.0) < 1e-6


def _make_ax(nr=20, nz=16, r=2):
    dx = dt = 1e-3
    return FixedAMRAxial(
        nr * dx, 0.02, nz, dx, dt,
        [AxialRegion(4, 10, 3, 12)], r=r, halo=1,
        bcs=[BC_FLOW.periodic] * 4, viscosity=1e-5,
    )


def test_fixed_amr_ax_config_validation():
    with pytest.raises(ValueError):
        FixedAMRAxial(0.02, 0.02, 16, 1e-3, 1e-3,
                      [AxialRegion(0, 9, 3, 12)], r=2, halo=1)
    with pytest.raises(ValueError):
        FixedAMRAxial(0.02, 0.02, 16, 1e-3, 1e-3,
                      [AxialRegion(4, 9, 3, 12)], r=5, halo=1)


def test_fixed_amr_axial_uniform_flow_is_conservative():
    amr = _make_ax()
    amr.init_simulation()
    m0 = amr.mass()
    for _ in range(10):
        amr.step()
    assert np.isfinite(m0)
    # Radial periodic faces of an interior patch break the G=r*f ring-weight
    # book (documented limitation); 1e-3 is a deliberately loose canary here.
    assert abs(amr.mass() / m0 - 1.0) < 1e-3


def test_fixed_amr_axial_respects_cell_centred_radius():
    amr = _make_ax()
    amr.init_simulation()
    coarse_r = np.asarray(amr.coarse.r_field.to_numpy())
    assert abs(coarse_r[0] - 0.5e-3) < 1e-12
    for lv in amr.levels:
        fine_r = np.asarray(lv["solver"].r_field.to_numpy())
        # Fine radial centres are cell-centred: r=(i0*r + (a-halo) + .5)*dx/r.
        expected = (4 * amr.r + 1 + 0.5) * amr.dx / amr.r
        assert abs(fine_r[amr.halo + 1] - expected) < 1e-12
