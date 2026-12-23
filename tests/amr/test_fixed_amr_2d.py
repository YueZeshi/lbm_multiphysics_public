"""Gates for the static (fixed-grid) two-level AMR orchestrator in 2D.

Scope: r=2, D2Q9 BGK/AB, rectangular patches with coarse-index coordinates.
The refinement pattern never moves; dynamic regridding is intentionally out of
scope. These gates check the coupling algebra (conservative fine->coarse
restriction, coarse->fine halo injection, mass/momentum bookkeeping) rather
than re-testing the single-grid LBM kernel itself.
"""

from __future__ import annotations

import numpy as np
import pytest

from LBM.amr import FixedAMR2D, RefinementRegion
from LBM.amr._fixed_2d import (
    _D2Q9_E,
    _D2Q9_W,
    _read_scalar,
    _read_vector,
    _write_scalar,
    _write_vector,
)
from LBM.util.flag import BC_FLOW, COLLISION_MODEL

REGION = RefinementRegion(10, 20, 4, 12)
DOMAIN = dict(X=0.04, Y=0.02, dx=0.001, dt=0.001)


def _make_amr(regions=(REGION,), viscosity=1e-3, **kwargs):
    return FixedAMR2D(
        regions=regions,
        bcs=(BC_FLOW.periodic,) * 4,
        viscosity=viscosity,
        **DOMAIN,
        **kwargs,
    )


def _set_equilibrium(solver, rho, ux, uy) -> None:
    """Write a spatially varying D2Q9 incompressible equilibrium into a solver."""
    nx, ny = int(solver.nx), int(solver.ny)
    rho = np.broadcast_to(np.asarray(rho, dtype=np.float64), (nx, ny))
    ux = np.broadcast_to(np.asarray(ux, dtype=np.float64), (nx, ny))
    uy = np.broadcast_to(np.asarray(uy, dtype=np.float64), (nx, ny))
    eu = _D2Q9_E[:, 0, None, None] * ux[None, ...] + _D2Q9_E[:, 1, None, None] * uy[None, ...]
    uu = ux ** 2 + uy ** 2
    feq = _D2Q9_W[:, None, None] * (
        rho[None, ...]
        + 3.0 * eu
        + 4.5 * eu ** 2
        - 1.5 * uu[None, ...]
    )
    for q in range(9):
        solver.f_comp[q].from_numpy(np.ascontiguousarray(feq[q], dtype=np.float32))
        solver.F_comp[q].from_numpy(np.zeros((nx, ny), dtype=np.float32))
    _write_scalar(solver.rho, rho.astype(np.float32))
    v = np.zeros((nx, ny, 3), dtype=np.float32)
    v[..., 0] = ux
    v[..., 1] = uy
    _write_vector(solver.v, v)


def _mass(amr) -> float:
    return amr.mass()


def _momentum_x(amr) -> float:
    total = 0.0
    coarse = amr.coarse
    rc, vc = _read_scalar(coarse.rho), _read_vector(coarse.v)
    mask = amr._coarse_active_mask()
    total += float(np.sum((rc * vc[..., 0])[mask])) * coarse.dx ** 2
    for lv in amr.levels:
        fine = lv["solver"]
        rf, vf = _read_scalar(fine.rho), _read_vector(fine.v)
        h = amr.halo
        sl = (slice(h, h + lv["active_nx"]), slice(h, h + lv["active_ny"]))
        total += float(np.sum((rf * vf[..., 0])[sl])) * (coarse.dx / amr.r) ** 2
    return total


def test_region_validation():
    with pytest.raises(ValueError, match="i1>i0"):
        RefinementRegion(10, 10, 4, 12)
    with pytest.raises(ValueError, match=r"r must be an integer in \[2, 4\]"):
        _make_amr(r=5)
    with pytest.raises(ValueError, match="at least one refinement region"):
        _make_amr(regions=())
    with pytest.raises(ValueError, match="overlapping"):
        _make_amr(regions=(REGION, RefinementRegion(15, 25, 6, 14)))
    with pytest.raises(ValueError, match="margin"):
        _make_amr(regions=(RefinementRegion(0, 8, 4, 12),))


def test_uniform_flow_is_conserved():
    amr = _make_amr()
    amr.init_simulation()
    amr.set_uniform_flow(rho=1.0, ux=0.02, uy=0.005)
    m0, p0 = _mass(amr), _momentum_x(amr)
    amr.step(60)
    assert amr.mass() == pytest.approx(m0, rel=1e-6)
    assert _momentum_x(amr) == pytest.approx(p0, rel=1e-5)
    assert np.isfinite(_read_scalar(amr.fine_solver().rho)).all()


def test_localized_perturbation_stays_finite_and_conservative():
    amr = _make_amr()
    amr.init_simulation()
    # Smooth Gaussian bump on both levels, plus a small uniform drift.
    def bump(nx, ny):
        x = (np.arange(nx)[:, None] + 0.5) / nx
        y = (np.arange(ny)[None, :] + 0.5) / ny
        return np.exp(-((x - 0.45) ** 2 + (y - 0.55) ** 2) / (2 * 0.12 ** 2))

    for solver in [amr.coarse] + [lv["solver"] for lv in amr.levels]:
        b = bump(int(solver.nx), int(solver.ny))
        _set_equilibrium(solver, 1.0 + 0.03 * b, 0.01 + 0.02 * b, 0.005 * b)
    amr._coarse_f_pre = amr._read_coarse_f()
    m0 = _mass(amr)
    for _ in range(40):
        amr.step(1)
        assert np.isfinite(_read_scalar(amr.fine_solver().rho)).all()
        assert np.isfinite(_read_scalar(amr.coarse.rho)).all()
    assert amr.mass() == pytest.approx(m0, rel=2e-4)


@pytest.mark.parametrize(
    "regions,r,collision_model",
    [
        ((REGION,), 4, COLLISION_MODEL.BGK),
        (
            (RefinementRegion(6, 12, 4, 10), RefinementRegion(22, 30, 8, 16)),
            2,
            COLLISION_MODEL.BGK,
        ),
        ((REGION,), 2, COLLISION_MODEL.MRT),
    ],
    ids=["r4", "two-patches", "mrt"],
)
def test_refinement_ratio_patches_and_collision_models(regions, r, collision_model):
    amr = _make_amr(
        regions=regions, r=r, collision_model=collision_model
    )
    amr.init_simulation()
    amr.set_uniform_flow(ux=0.02)
    m0 = _mass(amr)
    amr.step(30)
    assert len(amr.levels) == len(regions)
    assert amr.mass() == pytest.approx(m0, rel=1e-5)
    for lv in amr.levels:
        assert np.isfinite(_read_scalar(lv["solver"].rho)).all()


def test_fine_seed_matches_coarse_at_initialization():
    amr = _make_amr()
    amr.init_simulation()
    lv = amr.levels[0]
    f_coarse = amr._read_coarse_f()
    f_fine = np.stack([np.asarray(k.to_numpy()) for k in lv["solver"].f_comp], axis=0)
    h = amr.halo
    for ci in range(REGION.i0, REGION.i1):
        for cj in range(REGION.j0, REGION.j1):
            sub = f_fine[
                :,
                h + 2 * (ci - REGION.i0):h + 2 * (ci - REGION.i0) + 2,
                h + 2 * (cj - REGION.j0):h + 2 * (cj - REGION.j0) + 2,
            ]
            assert sub.mean(axis=(1, 2)) == pytest.approx(f_coarse[:, ci, cj], abs=1e-6)


def test_set_equilibrium_keeps_levels_consistent_and_finite():
    amr = _make_amr()
    amr.init_simulation()

    def pulse(gi, gj):
        rho = 1.0 + 0.02 * np.exp(-(((gi - 12.0) ** 2 + (gj - 8.0) ** 2) / 8.0))
        return rho, np.full_like(rho, 0.02), np.zeros_like(rho)

    amr.set_equilibrium(pulse)
    f_coarse = amr._read_coarse_f()
    lv = amr.levels[0]
    f_fine = np.stack([np.asarray(k.to_numpy()) for k in lv["solver"].f_comp], axis=0)
    h = amr.halo

    def analytic(gi, gj):
        rho, ux, uy = pulse(gi, gj)
        eu = _D2Q9_E[:, 0, None, None] * ux[None, ...] + _D2Q9_E[:, 1, None, None] * uy[None, ...]
        uu = ux * ux + uy * uy
        return _D2Q9_W[:, None, None] * (rho + 3.0 * eu + 4.5 * eu ** 2 - 1.5 * uu[None, ...])

    gi, gj = np.meshgrid(np.arange(int(amr.coarse.nx)), np.arange(int(amr.coarse.ny)),
                         indexing="ij")
    assert f_coarse == pytest.approx(analytic(gi.astype(float), gj.astype(float)), abs=1e-6)

    # Fine cell centres sample the SAME smooth field at offsets ±dx/(2r) from
    # the coarse centre, so their r^2-mean legitimately differs from the coarse
    # value by O(dx^2); checking the analytic values avoids a false alarm.
    ax = REGION.i0 + (np.arange(lv["nfx"]) - h + 0.5) / 2.0 - 0.5
    by = REGION.j0 + (np.arange(lv["nfy"]) - h + 0.5) / 2.0 - 0.5
    GI, GJ = np.meshgrid(ax, by, indexing="ij")
    expected_fine = analytic(GI, GJ)
    assert f_fine == pytest.approx(expected_fine, abs=1e-6)
    for ci in range(REGION.i0, REGION.i1):
        for cj in range(REGION.j0, REGION.j1):
            a0, b0 = h + 2 * (ci - REGION.i0), h + 2 * (cj - REGION.j0)
            sub = f_fine[:, a0:a0 + 2, b0:b0 + 2].mean(axis=(1, 2))
            assert sub == pytest.approx(f_coarse[:, ci, cj], abs=3e-4)

    m0 = amr.mass()
    amr.step(20)
    assert amr.mass() == pytest.approx(m0, rel=1e-3)
    assert np.isfinite(_read_scalar(amr.fine_solver().rho)).all()
    with pytest.raises(ValueError, match="non-finite"):
        amr.set_equilibrium(lambda gi, gj: (np.full_like(gi, np.nan), 0.0, 0.0))


def test_restriction_averages_all_fine_children():
    amr = _make_amr()
    amr.init_simulation()
    lv = amr.levels[0]
    f_fine = np.stack([np.asarray(k.to_numpy()) for k in lv["solver"].f_comp], axis=0)
    # Give each child a distinct label; the coarse cell must get their mean.
    h = amr.halo
    for a in range(lv["nfx"]):
        for b in range(lv["nfy"]):
            f_fine[:, a, b] = a + 100.0 * b
    for q in range(9):
        lv["solver"].f_comp[q].from_numpy(np.ascontiguousarray(f_fine[q], dtype=np.float32))
    f_pre = amr._read_coarse_f()
    amr._fine_to_coarse(f_pre)
    for ci in range(REGION.i0, REGION.i1):
        for cj in range(REGION.j0, REGION.j1):
            a0, b0 = h + 2 * (ci - REGION.i0), h + 2 * (cj - REGION.j0)
            expected = f_fine[:, a0:a0 + 2, b0:b0 + 2].mean(axis=(1, 2))
            assert f_pre[:, ci, cj] == pytest.approx(expected, abs=1e-4)
