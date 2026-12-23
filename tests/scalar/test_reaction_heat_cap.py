"""test_reaction_heat_cap.py — A4 regression: per-phase accumulate-then-cap
reaction-heat routing (LBM2D shared common/_reaction_base.py).

Semantic under test (see the cap discussion at the top of
common/_reaction_base.py):

  * All reactions of the same phase accumulate their heat FIRST (dH_solid /
    dH_gas), then the TOTAL per-phase temperature update is clamped
    symmetrically to |ΔT| ≤ 5 K per step.
  * Per-reaction clamping is the LEGACY behavior and must NOT be restored:
    with it, two reactions each contributing 4 K would produce 8 K/step.

Setup: a solid 4×4 block (solid=1, wood=400 kg/m³, rhos=400) in a 10×10 2D
domain with two species (Wood FIX, Gas non-FIX) and first-order
"Wood => Gas" reactions.  With A=1.0, Ea=0 the rate is exactly k=1 s⁻¹, so
per step: consumed = 400·(1−exp(−k·dt)) ≈ 0.3998 kg/m³ (dt=1e-3), and with
deltaH = ±4e6 J/kg the uncapped per-step temperature change is
|ΔT| = 4e6·0.3998/(1000·400) ≈ 4.0 K — under the cap.  The routed heat is
read from TS.dS at the reaction cell right after one step (the AB macro
kernel zeroes dS, computes reaction heat fresh, then the step returns).
"""

from __future__ import annotations

import numpy as np
import pytest

from LBM.LBM2D import LBM2DSolver

pytestmark = pytest.mark.scalar

_V_SCALE = 1000.0  # Trange [300, 1300] → v_scale = 1000 K
_CELL = (5, 5, 0)  # inside the solid block (3..7)²


def _make_solver(deltaH_list, name="a4_heat", cap_k=5.0):
    """Solid block + first-order Wood→Gas reactions with the given enthalpies.

    ``cap_k`` = per-phase per-step reaction-temperature cap (K); 0 disables
    (energy-conserving).  The A4 ±5 K/step cap is now OPT-IN (default 0 in the
    production code); the A4 tests pass cap_k=5.0 to pin the legacy semantic,
    and the uncapped-conservation tests pass cap_k=0.
    """
    s = LBM2DSolver(
        X=0.1, Y=0.1, Z=0.001, dx=0.01, dt=0.001,
        name=name, isThermal=True, isChemical=True, isPoro=True,
    )
    s.visco[None] = 0.01
    s.set_specie("Wood", Fix=True, molemass=0.1)
    s.set_specie("Gas", Fix=False, molemass=0.028)

    solid_arr = np.zeros((s.nx, s.ny, s.nz))
    solid_arr[3:7, 3:7, :] = 1.0
    wood = s.species[s.specieName.index("Wood")]
    gas = s.species[s.specieName.index("Gas")]
    # Solid block, rhos and the FIX wood field must be in place BEFORE
    # init_simulation: its init_kernel recomputes rhos = Σ FIX species S and
    # rho1 = rhos/solid from these fields (poro path).  Setting wood.S after
    # init leaves rhos=0, so the reaction-heat routing divides by rhos=0 →
    # every dT clamps to exactly ±5 K and the conservation assertions fail.
    s.solid.from_numpy(solid_arr)
    s.rhos.from_numpy(400.0 * solid_arr)
    wood.S.from_numpy(400.0 * solid_arr)
    s.init_simulation()

    s.set_solid_Trange([300.0, 1300.0])
    s.set_fluid_Trange([300.0, 1300.0])
    s.TS.S.fill(0.0)  # 300 K
    s.TF.S.fill(0.0)
    gas.S.fill(0.0)
    for i, dh in enumerate(deltaH_list):
        s.add_reaction("Wood => 1.0 Gas", A=1.0, Ea=0.0, deltaH=dh, name=f"R{i}")
    if hasattr(s.reactions, "set_heat_cap_k"):
        s.reactions.set_heat_cap_k(cap_k)
    return s


def _read_heat_k(s):
    """Per-step TS reaction heat at the solid cell, in physical K."""
    return float(s.TS.dS[_CELL]) * _V_SCALE


class TestReactionHeatRouting:
    """A4: reaction heat direction, magnitude and the ±5 K/step phase cap."""

    @pytest.mark.slow
    def test_single_exothermic_heat_magnitude_and_direction(self):
        """Exothermic (deltaH<0): TS heats by ~4 K/step, matching −dH/(ρ·cp)."""
        s = _make_solver([-4e6])
        s.step()
        dT = _read_heat_k(s)
        assert dT > 0.0, "exothermic reaction must heat the solid phase"
        # consumed ≈ 400·(1−exp(−1e-3)) = 0.3998; dH = −4e6·0.3998 = −1.599e6
        # ΔT = 1.599e6 / (capacity 1000 · rhos 400) = 3.998 K
        assert dT == pytest.approx(3.998, rel=0.02), f"dT={dT:.4f} K"
        assert dT <= 5.0 + 1e-6

    @pytest.mark.slow
    def test_single_endothermic_heat_direction(self):
        """Endothermic (deltaH>0): TS cools by ~4 K/step (bounded by the cap)."""
        s = _make_solver([4e6])
        s.step()
        dT = _read_heat_k(s)
        assert dT < 0.0, "endothermic reaction must cool the solid phase"
        assert dT == pytest.approx(-3.998, rel=0.02), f"dT={dT:.4f} K"
        assert dT >= -(5.0 + 1e-6)

    @pytest.mark.slow
    def test_heat_cap_single_reaction(self):
        """Huge exothermic dH must clamp to ≤ 5 K/step (not ~40 K)."""
        s = _make_solver([-4e7])
        s.step()
        dT = _read_heat_k(s)
        # Uncapped it would be ~40 K; the per-phase cap pins it to exactly 5 K.
        assert dT == pytest.approx(5.0, rel=1e-3), f"dT={dT:.4f} K"
        assert dT <= 5.0 + 1e-4

    @pytest.mark.slow
    def test_heat_cap_accumulated_across_reactions(self):
        """Two reactions (4 K + 4 K uncapped) must cap at 5 K TOTAL — the A4
        accumulate-then-cap semantic; per-reaction clamping would give ~8 K."""
        s = _make_solver([-4e6, -4e6])
        s.step()
        dT = _read_heat_k(s)
        assert dT == pytest.approx(5.0, rel=1e-3), (
            f"per-phase accumulate-then-cap violated: dT={dT:.3f} K "
            "(per-reaction clamping would give ~8 K)"
        )
        assert dT < 6.0


class TestReactionHeatUncapped:
    """: the ±5 K/step cap is retired — default is UNCAPPED so every
    joule of reaction enthalpy enters the phase (energy conservation)."""

    @pytest.mark.slow
    def test_uncapped_exothermic_full_enthalpy(self):
        """Huge exothermic dH (would cap at 5 K under A4) now injects the FULL
        temperature rise — ~40 K/step, conserving reaction enthalpy."""
        s = _make_solver([-4e7], cap_k=0.0)
        s.step()
        dT = _read_heat_k(s)
        # consumed ≈ 400·(1−exp(−1e-3)) = 0.3998; dH = −4e7·0.3998 = −1.599e7
        # ΔT = 1.599e7 / (capacity 1000 · rhos 400) = 39.98 K (uncapped)
        assert dT == pytest.approx(39.98, rel=0.02), f"dT={dT:.4f} K (must be uncapped)"
        assert dT > 5.0, "energy-conserving default must NOT clamp at 5 K"

    @pytest.mark.slow
    def test_uncapped_endothermic_full_enthalpy(self):
        """Huge endothermic dH cools by the full amount (no 5 K floor)."""
        s = _make_solver([4e7], cap_k=0.0)
        s.step()
        dT = _read_heat_k(s)
        assert dT == pytest.approx(-39.98, rel=0.02), f"dT={dT:.4f} K"
        assert dT < -5.0
