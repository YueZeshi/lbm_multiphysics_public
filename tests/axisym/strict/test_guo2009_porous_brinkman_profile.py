"""Quantitative Darcy--Brinkman pipe benchmark for strict porous Guo flow."""

import numpy as np
import pytest
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

pytestmark = pytest.mark.slow


def _run_ab_bgk(nr: int, steps: int = 500, superficial: bool = False):
    nz = 8
    eps = 0.8
    nu = 0.2
    darcy = 0.3
    acceleration = 2.0e-5
    solver = LBM2DAxialSolver(
        Lx=float(nr - 1), Ly=float(nz), nz=nz, dx=1.0, dt=1.0,
        isPoro=True, streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK,
    )
    solver.eos = 1
    solver.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    solver.visco = nu
    solver.ext_f[None] = ti.Vector([0.0, acceleration, 0.0])
    solver.rho.fill(1.0)
    solver.v.fill(0.0)
    solver.v_raw.fill(0.0)
    solver.solid.fill(1.0 - eps)
    solver.coefDarcy.fill(darcy)
    solver.coefForchheimer.fill(0.0)
    if superficial:
        # superficial-velocity porous equilibrium (no 1/eps amplification,
        #): the V&V question is whether the Brinkman bound above
        # transfers to the new momentum constitutive law.
        solver.porous_eq_superficial = True
    solver.flow.init_flow_strict()
    solver.set_time_lattice(1.0)
    for _ in range(steps):
        solver.step()
    return solver, eps, nu, darcy, acceleration


def _brinkman_profile(nr, eps, nu, darcy, acceleration):
    """Steady cylindrical Brinkman solution with the code's drag beta*u.

    nu*(u'' + u'/r) - beta*u + eps*acceleration = 0,
    beta = eps*nu*darcy, regular at r=0 and no-slip at the NEES wall radius.
    """
    beta = eps * nu * darcy
    lam = np.sqrt(beta / nu)
    r = np.arange(nr, dtype=np.float64) + 0.5
    wall_radius = nr + 0.5
    return eps * acceleration / beta * (
        1.0 - np.i0(lam * r) / np.i0(lam * wall_radius)
    )


def test_porous_ab_bgk_converges_to_cylindrical_brinkman_profile():
    errors = []
    density_ranges = []
    for nr in (8, 12, 16):
        solver, eps, nu, darcy, acceleration = _run_ab_bgk(nr)
        numerical = solver.v_raw.to_numpy()[:, :, 1].mean(axis=1)
        exact = _brinkman_profile(nr, eps, nu, darcy, acceleration)
        errors.append(float(np.linalg.norm(numerical - exact) / np.linalg.norm(exact)))
        rho = solver.rho.to_numpy()
        density_ranges.append((float(rho.min()), float(rho.max())))

    # Quantitative velocity acceptance, not merely a finite-value smoke test.
    assert errors[2] < errors[1] < errors[0]
    assert errors[2] < 0.055

    # Keep the known compressibility/pressure defect visible as a diagnostic.
    # Production-grade acceptance will tighten this after the exact Rong et al.
    # axisymmetric porous pressure/source equations are implemented.
    assert min(lo for lo, _ in density_ranges) > 0.90
    assert max(hi for _, hi in density_ranges) < 1.01


def test_porous_ab_bgk_brinkman_profile_superficial():
    """同 Brinkman 界在 superficial 平衡（去 1/ε）下的迁移验收（）。

    稳态管流的主平衡 u = ε·a/β·[1 − I0(λr)/I0(λR)] 不依赖平衡态二阶项的
    ε 标定（那一项只进 Brinkman 边界层修形的 λ）；因此 superficial 形式
    应满足同一解析界与同一收敛序。若此测试失败，说明「去掉 1/ε」改变了
    达西主导平衡——修 1/ε 移植的人必须先修这里，而不是放松容差。
    """
    errors = []
    for nr in (8, 12, 16):
        solver, eps, nu, darcy, acceleration = _run_ab_bgk(nr, superficial=True)
        numerical = solver.v_raw.to_numpy()[:, :, 1].mean(axis=1)
        exact = _brinkman_profile(nr, eps, nu, darcy, acceleration)
        errors.append(float(np.linalg.norm(numerical - exact) / np.linalg.norm(exact)))
    assert errors[2] < errors[1] < errors[0]
    assert errors[2] < 0.055
