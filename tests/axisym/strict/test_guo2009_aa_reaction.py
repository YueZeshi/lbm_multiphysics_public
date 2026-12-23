"""Reactive coupling acceptance for strict Guo2009 AB/AA flow."""

import numpy as np
import pytest
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

pytestmark = pytest.mark.slow


def _solver(streaming):
    s = LBM2DAxialSolver(Lx=7.0, Ly=8.0, nz=8, dx=1.0, dt=0.1,
                         isThermal=True, isChemical=True,
                         streaming_model=streaming,
                         collision_model=COLLISION_MODEL.BGK)
    s.eos = 1; s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.wall, BC_FLOW.wall]
    for f in range(4):
        s.set_TF_BC(f, BC.zeroGradient); s.set_TS_BC(f, BC.zeroGradient)
    s.set_specie("A", True, 1.0); s.set_specie("B", False, 1.0)
    for f in range(4): s.set_species_BC(f, BC.zeroGradient)
    s.reactions.add_reaction("A => 1 B", A=0.15, Ea=0.0, Tmin=0.0,
                             deltaH=0.0, name="A-to-B")
    s.rho.fill(1); s.v.fill(0); s.v_raw.fill(0); s.ext_f[None] = ti.Vector([0.,0.,0.])
    s.TF_S.fill(.3); s.TS_S.fill(.3); s.sp_FIX_S[0].fill(.4); s.sp_S[0].fill(0)
    s.init_simulation()
    return s


def _inventory(s):
    r = np.arange(s.nr, dtype=np.float64)[:, None] + .5
    a = float(np.sum(s.sp_FIX_S[0].to_numpy() * r))
    # Transported absolute concentration is H/r, where H=sum_q g_q.
    b = sum(float(np.sum(s.sp_g_comp[0][q].to_numpy())) for q in range(5))
    # Chemistry computes dS after scalar collision; the D2Q5 product source and the
    # FIX inventory consume the SAME pending dS, both on the next transaction.
    # Count both pending inventories so the pipeline is audited without changing
    # its timing (R89).
    pending_b = float(np.sum(s.sp_dS[0].to_numpy() * r))
    pending_a = float(np.sum(s.sp_FIX_dS[0].to_numpy() * r))
    return a + pending_a, b + pending_b


@pytest.mark.parametrize("streaming", [STREAMING_MODEL.AB,
    STREAMING_MODEL.AA])
def test_reaction_consumes_fix_and_produces_transport_species(streaming):
    s = _solver(streaming)
    a0, b0 = _inventory(s)
    for _ in range(20): s.step()
    a1, b1 = _inventory(s)
    assert a1 < a0 and b1 > b0
    assert np.isfinite(s.sp_S[0].to_numpy()).all()
    # Boundary exclusion and scalar transport introduce only discretisation-level
    # inventory differences; reject double source or parity-dependent loss.
    assert abs((a1 + b1) / (a0 + b0) - 1.0) < 2e-4
