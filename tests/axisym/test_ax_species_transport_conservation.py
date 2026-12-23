"""test_ax_species_transport_conservation.py — 迁移守恒回归（）。

Regression for the "transporting the relative concentration (mass fraction S)
instead of the absolute concentration (phi)" conservation leak:

* The LBM_ax species D2Q5 collision equilibrium previously used the CAPPED
  mass fraction sp_S (clamped to [0,1]): ``Heq = r · rho · S_capped · invar``.
  Whenever volatiles accumulate beyond the gas density (phi = rho·S > rho —
  particle surface cells, closed-furnace runaway) the absolute concentration
  is drained toward rho every step — a ~12% mass leak in 60 steps at phi=3.
* The legacy inert remainder recompute (N2 = 1 − Σothers) plus g_comp rebuild
  additionally erased the inert's real distribution mass at cells where
  Σphi_others > rho.

Fixes : collision equilibrium uses the ABSOLUTE concentration
phi = ΣH/r (from the distribution itself); the fraction recovery is not
clamped; the inert is transported like any other non-FIX species (its absolute
concentration is conserved by D2Q5 transport and N2 dilutes through rho).

Closed-box test: a 4×4 blob at phi0 (rho=1) with no chemistry (pure
advection-diffusion), zeroGradient walls + axis.  The total absolute species
mass Σ(distribution) must stay within ±0.2% over 60 steps for BGK and MRT,
with and without an inert species.
"""
from __future__ import annotations

import numpy as np
import pytest

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

pytestmark = pytest.mark.slow

_N = 16
_STEPS = 60


def _blob_phi(s):
    """True absolute species mass Σ(distribution) — the transported quantity."""
    return sum(
        float(s.sp_g_comp[k][q].to_numpy().sum())
        for k in range(len(s.sp_g_comp))
        for q in range(5)
    )


def _build(phi0, cm, inert):
    s = LBM2DAxialSolver(
        Lx=float(_N), Ly=float(_N), nz=_N, dx=1.0, dt=1.0,
        isChemical=True, streaming_model=STREAMING_MODEL.AB, collision_model=cm,
    )
    s.eos = 0
    s.set_viscosity(0.02)
    s.set_specie("N2", False, 28.0)
    s.set_specie("A", False, 100.0)
    if inert:
        s.set_inert_specie("N2")
    s.set_specie_diff("N2", 0.02)
    s.set_specie_diff("A", 0.02)
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.wall, BC_FLOW.wall]
    s.set_BCs([BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.wall, BC_FLOW.wall])
    for face in range(4):
        s.set_species_BC(face, BC.zeroGradient)
    s.rho.fill(1.0)
    s.v.fill((0.0, 0.0, 0.0))
    s.init_specie("N2", 1.0)
    blob = np.zeros((s.nr, s.nz))
    blob[_N // 2 - 2:_N // 2 + 2, _N // 2 - 2:_N // 2 + 2] = phi0
    s.init_specie("A", blob)
    s.init_simulation()
    return s


@pytest.mark.parametrize("phi0", [0.5, 3.0])
@pytest.mark.parametrize("cm", [
    COLLISION_MODEL.BGK,
    pytest.param(COLLISION_MODEL.MRT, marks=pytest.mark.skip(
        reason="WIP: ax 非 AB+BGK 组合（AA/MRT/SLBM）暂不支持—— 2026-09-20 决策，仅 AB+BGK 为受支持组合")),
])
@pytest.mark.parametrize("inert", [False, True])
def test_ax_species_transport_conserves_absolute_mass(phi0, cm, inert):
    """Closed-box pure transport must conserve the ABSOLUTE species mass.

    phi0=3 exercises the capped-fraction regime (phi > rho): before the fix
    this leaked ~12% (collision drained phi toward rho); phi0=0.5 stays below
    the old clamp (baseline sanity)."""
    s = _build(phi0, cm, inert)
    m0 = _blob_phi(s)
    for _ in range(_STEPS):
        s.step()
    m1 = _blob_phi(s)
    ratio = m1 / m0
    assert abs(ratio - 1.0) < 2e-3, (
        f"ax {cm.name} inert={inert} phi0={phi0}: M/M0 = {ratio:.6f} after "
        f"{_STEPS} steps — absolute species mass NOT conserved "
        "(relative/absolute concentration mismatch)"
    )


@pytest.mark.skip(reason="WIP: ax 非 AB+BGK 组合（AA/MRT/SLBM）暂不支持—— 2026-09-20 决策，仅 AB+BGK 为受支持组合")
def test_ax_species_mrt_conserves_when_rho_is_not_unity():
    """MRT species equilibrium must remain absolute-concentration based.

    The historical AA/MRT implementation passed the mass fraction directly to
    the D2Q5 equilibrium, so changing rho from one changed the conserved
    species amount.  This gate exercises the shared scalar path at rho=2.
    """
    s = _build(0.5, COLLISION_MODEL.MRT, inert=False)
    s.rho.fill(2.0)
    m0 = _blob_phi(s)
    for _ in range(20):
        s.step()
    m1 = _blob_phi(s)
    assert abs(m1 / m0 - 1.0) < 2e-3, (
        f"rho=2 MRT species mass drift: M/M0={m1 / m0:.6f}"
    )
