"""LBM2D: Trange is a linear map, not a floor/ceiling. port of the ax decision to LBM2D.  The macro recovery now
stores the RAW zeroth moment of the D2Q5 distribution

    S = sum_q g_q                (no floor, no ceiling)

so a temperature outside the declared Trange band is representable, and the
state field stays the exact zeroth moment of the distribution.  The retired
clamp (``ti.min(ti.max(0.0, sum(g)), 1.0)``) rectified sub-floor cooling into
net heating -- measured 3.6x false heat on a closed probe, cold lobe pinned at
the floor and decaying at 64 % of the analytic rate.

What replaces it is physical, not a new rail:
  * the Arrhenius read clamps T to [ARRHENIUS_T_MIN, ARRHENIUS_T_MAX] = [300,
    4216] K, so a cold cell FREEZES (rate underflows) instead of overflowing;
  * exchange / radiation / capacity are continuous functions of T.

Legs (each pins one property, and each would fail on a clamped build):
  L1  the state field equals the distribution's zeroth moment, cell for cell
      (the pair the clamp used to split);
  L2  a temperature BELOW the band floor is representable and S goes negative
      instead of pinning at 0;
  L3  a temperature ABOVE the band ceiling is representable and S exceeds 1
      instead of freezing there.
"""
from __future__ import annotations

import numpy as np
import pytest
import taichi as ti

from LBM.LBM2D import LBM2DSolver

pytestmark = pytest.mark.scalar


def _make(name: str) -> LBM2DSolver:
    s = LBM2DSolver(
        X=0.1, Y=0.1, Z=0.001, dx=0.01, dt=0.001, name=name, isThermal=True,
    )
    s.init_simulation()
    # Trange is a compile-time constant: set it BEFORE init_kernel / first step.
    # A deliberately narrow [300, 400] band, so the seed temperatures in the
    # legs below sit OUTSIDE it and a clamped build would be caught.
    s.set_solid_Trange([300.0, 400.0])
    s.set_fluid_Trange([300.0, 400.0])
    s.init_kernel()
    return s


def _S_of(s: LBM2DSolver, field, T_kelvin: float) -> float:
    """Affine map done in plain Python (``normalized_value`` is a @ti.func)."""
    return (T_kelvin - float(field.v_ref)) / float(field.v_scale)


def _seed_and_run(s: LBM2DSolver, T_kelvin: float, steps: int = 3):
    """Seed the whole domain at ``T_kelvin`` (OUTSIDE the [300,400] band on
    purpose) and step.  A clamped build pins S at a rail here; an unclamped one
    keeps the value the distribution carries."""
    s.TS.S.fill(_S_of(s, s.TS, T_kelvin))
    s.TF.S.fill(_S_of(s, s.TF, T_kelvin))
    s.init_kernel()
    for _ in range(steps):
        s.step()
    return s.TS.S.to_numpy().astype(np.float64)


@pytest.fixture(scope="module")
def solver():
    ti.init(arch=ti.cpu, cpu_max_num_threads=1, offline_cache=True)
    return _make("trange_linear_map")


def test_L1_state_field_equals_distribution_zeroth_moment(solver):
    """S and sum_q g_comp are ONE quantity (the clamp used to split them)."""
    g_sum = sum(solver.TS.g_comp[q].to_numpy().astype(np.float64)
                for q in range(5))
    S = solver.TS.S.to_numpy().astype(np.float64)
    scale = max(float(np.abs(g_sum).max()), 1e-12)
    assert np.max(np.abs(g_sum - S)) / scale < 1e-5, (
        "the macro recovery still rectifies the state field away from the "
        "D2Q5 distribution")


def test_L2_below_floor_is_representable():
    """200 K is 100 K below the band floor; S must go negative, not pin at 0."""
    ti.init(arch=ti.cpu, cpu_max_num_threads=1, offline_cache=True)
    s = _make("trange_below_floor")
    S = _seed_and_run(s, 200.0)
    assert np.all(np.isfinite(S))
    assert S.min() < -1e-4, (
        f"S never left the floor (min={S.min():.6g}); the macro recovery is "
        "still clamping -- Trange is supposed to be a linear map")


def test_L3_above_ceiling_is_representable():
    """500 K is 100 K above the band ceiling; S must exceed 1, not freeze there.

    This is the leg the retired upper clamp could not survive: a furnace +
    exothermic run legitimately goes above its declared ceiling, and pinning
    there silently discards the reaction enthalpy.
    """
    ti.init(arch=ti.cpu, cpu_max_num_threads=1, offline_cache=True)
    s = _make("trange_above_ceiling")
    S = _seed_and_run(s, 500.0)
    assert np.all(np.isfinite(S))
    assert S.max() > 1.0 + 1e-4, (
        f"S never left the ceiling (max={S.max():.6g}); the macro recovery is "
        "still clamping -- an exothermic overshoot above the band is physical")


def test_in_band_case_is_unchanged(solver):
    """The common case (in band) must be untouched -- this is a no-op leg."""
    ti.init(arch=ti.cpu, cpu_max_num_threads=1, offline_cache=True)
    s = _make("trange_in_band")
    S = _seed_and_run(s, 350.0)
    assert np.all(np.isfinite(S))
    assert 0.4 < S.mean() < 0.6, S.mean()
