"""Gates for static multi-level (nested) fixed-grid AMR.

Role:
    Verify nested patch validation, level seeding, r-subcycling conservation,
    interface consistency and the compatibility surface of ``NestedAMR2D``.
Callers:
    Pytest (fast lane).
"""
from __future__ import annotations

import numpy as np
import pytest

from LBM.amr import NestedAMR2D, RefinementRegion
from LBM.amr._fixed_2d import _read_scalar
from LBM.util.flag import COLLISION_MODEL


def _rho(solver):
    return _read_scalar(solver.rho)


def _tree(r: int = 2):
    child = RefinementRegion(8, 24, 5, 17)
    outer = RefinementRegion(10, 30, 4, 16, children=(child,))
    amr = NestedAMR2D(
        X=0.04, Y=0.02, dx=0.001, dt=0.001,
        regions=(outer,), r=r, halo=1, viscosity=1e-5,
        collision_model=COLLISION_MODEL.BGK,
    )
    amr.init_simulation()
    return amr


def _gaussian(GI, GJ):
    rho = 1.0 + 0.01 * np.exp(-(((GI - 0.02) / 0.005) ** 2 + ((GJ - 0.01) / 0.005) ** 2))
    return rho, np.zeros_like(rho), np.zeros_like(rho)


def test_nested_config_rejects_bad_geometry():
    with pytest.raises(ValueError, match="margin"):
        NestedAMR2D(0.04, 0.02, 0.001, 0.001,
                    (RefinementRegion(0, 20, 4, 16),))
    inner = RefinementRegion(8, 24, 5, 17)
    outer = RefinementRegion(10, 30, 4, 16, children=(inner,))
    with pytest.raises(ValueError, match="margin"):
        NestedAMR2D(0.04, 0.02, 0.001, 0.001,
                    (RefinementRegion(10, 30, 4, 16, children=(RefinementRegion(1, 20, 5, 17),)),))
    with pytest.raises(ValueError, match="overlap"):
        NestedAMR2D(0.04, 0.02, 0.001, 0.001,
                    (RefinementRegion(10, 20, 4, 16), RefinementRegion(15, 25, 6, 18)))
    with pytest.raises(ValueError, match="r must"):
        NestedAMR2D(0.04, 0.02, 0.001, 0.001, (outer,), r=1)
    assert outer.children == (inner,)


def test_nested_init_seeds_all_three_levels():
    amr = _tree()
    assert len(list(amr._levels())) == 3
    assert amr.level_solver(2).nx == 34
    assert amr.level_solver(2).ny == 26
    amr.set_uniform_flow(rho=1.0, ux=0.02, uy=0.005)
    for lv in amr._levels():
        rho = _rho(lv.solver)
        assert rho.shape == (int(lv.solver.nx), int(lv.solver.ny))
        assert np.allclose(rho, 1.0, atol=1e-6)
    amr.set_equilibrium(_gaussian)
    for lv in amr._levels():
        assert np.all(np.isfinite(_rho(lv.solver)))
        assert np.isfinite(lv.solver.v.to_numpy()).all()


def test_nested_uniform_flow_conserves_mass_and_momentum():
    amr = _tree()
    amr.set_uniform_flow(rho=1.0, ux=0.02, uy=0.005)
    m0, p0 = amr.mass(), amr.x_momentum()
    assert m0 > 0.0 and p0 > 0.0
    for _ in range(40):
        amr.step()
    assert abs(amr.mass() - m0) / m0 < 1e-5
    assert abs(amr.x_momentum() - p0) / p0 < 1e-4


def test_nested_gaussian_stays_finite_and_conservative():
    amr = _tree()
    amr.set_equilibrium(_gaussian)
    m0 = amr.mass()
    for _ in range(30):
        amr.step()
    assert abs(amr.mass() - m0) / m0 < 5e-5
    for lv in amr._levels():
        assert np.isfinite(_rho(lv.solver)).all()
        assert np.isfinite(lv.solver.v.to_numpy()).all()


def test_nested_level2_is_active_and_coupled_to_grandparent():
    amr = _tree()
    amr.set_uniform_flow(rho=1.0, ux=0.01, uy=0.0)
    fine2 = amr.level_solver(2)
    before = _rho(fine2).copy()
    amr.step(12)
    assert float(np.max(np.abs(_rho(fine2) - before))) > 1e-8
    assert np.isfinite(_rho(fine2)).all()


def test_nested_r3_conserves():
    amr = _tree(r=3)
    amr.set_uniform_flow(rho=1.0, ux=0.02, uy=0.0)
    m0 = amr.mass()
    for _ in range(20):
        amr.step()
    assert abs(amr.mass() - m0) / m0 < 1e-5


def test_nested_compatible_surface_exposes_level_one():
    amr = _tree()
    assert amr.coarse is amr.root.solver
    assert amr.fine_solver() is amr.level_solver(1)
    assert len(amr.levels) == 1
    assert amr.levels[0]["solver"] is amr.level_solver(1)
