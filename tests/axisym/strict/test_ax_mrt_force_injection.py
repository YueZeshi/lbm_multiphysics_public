"""The ax MRT force channel must inject the WHOLE force -- a CE-derived gate.

WHY THIS GATE
    The ax strict solver builds its equilibrium on the HALF-SHIFTED velocity
    (Guo's convention: ``_acceleration`` returns ``u = u0 + 0.5*a``).  That
    choice is a contract, not a detail:

    * BGK gets ``omega/2`` of the force from its own relaxation term, because
      ``-omega (m - meq) = -omega (rho u* - rho(u* + a/2)) = +omega/2 rho a``.
      The source then only has to carry ``(1 - omega/2)``.
    * MRT relaxes the conserved moments at rate 0, so that channel is OFF.  The
      source therefore has to carry the FULL force, i.e. weight ``(1 - s/2)``
      with ``s = 0`` on m0/m3/m5 (Lallemand-Luo / Guo MRT forcing; the same
      matrix for the relaxation and for the source:
      ``m+ = m - S (m - meq) + (I - S/2) Phi``).

    Doing the relaxation in moment space and the forcing in velocity space mixes
    the two contracts and drops ``omega/2`` of the force.  Measured before the fix: the per-step axial momentum increment was 0.52 of the
    correct value at omega = 0.8 (Wang ghost rates, rate-0 conserved modes).

    The only reason the degenerate all-omega rate set survived is that it
    secretly restores the missing channel: with ``s_3 = s_5 = omega`` the
    relaxation term is BGK-shaped again.  That is MRT turned back into BGK, so
    the independent ghost rates -- the whole point of MRT -- were unusable.

    CAVEAT, AND IT IS A DELIBERATE ONE ( afternoon).  This file pins
    the FORCE only, and it does so with rate-0 conserved modes because that is
    the harshest stress case for the force channel.  Rate 0 is still NOT a
    runnable lane: the CE requirement is that ONE matrix appear in the relaxation
    and in the source, not that the conserved rows be zero, and in this
    volumetric axisymmetric formulation ``m3 - meq3 = -Phi3/2`` is a structural
    geometric offset whose damping comes from the relaxation term -- rate 0
    removes it and the axis-row mode diverges for nu > 1/6.  See
    ``tests/axisym/strict/test_ax_mrt_ghost_rate_stability.py`` for that half,
    and ``LBM_ax._io._sync_mrt_shear_rates`` for the derivation.

WHAT IS PINNED HERE
    1. Every rate set -- including rate-0 conserved modes with independent
       ghosts -- injects the same per-step momentum as BGK (the physical
       statement, measured on the running solver).
    2. All-omega MRT is still the BGK branch, so every archived all-omega leg
       is untouched (the archive-inert statement).
    3. Structurally, the source is applied with the SAME rate the relaxation
       uses -- no second, BGK-shaped weight survives in the MRT kernels (AST).

ASCII-only prints.
"""
import ast
import inspect

import numpy as np
import pytest
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.LBM_ax import _flow as ax_flow
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

NU = 0.75 / 3.0                      # tau_paper = 0.75 -> omega = 0.8
OMEGA = 1.0 / (3.0 * NU + 0.5)
AZ = 2.0e-6                          # axial body acceleration (LU)

# Wang-Guo-Zheng (2010) published ghost rates, conserved modes at 0.
WANG = (0.0, 1.1, 1.0, 0.0, 1.2, 0.0, 1.2, OMEGA, OMEGA)
ALL_OMEGA = (OMEGA,) * 9


def _build(collision):
    s = LBM2DAxialSolver(Lx=7.0, Ly=8.0, nz=8, dx=1.0, dt=1.0,
                         streaming_model=STREAMING_MODEL.AB,
                         collision_model=collision)
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.visco = NU
    return s


def _reset(s):
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.flow.init_flow_strict()
    s.set_time_lattice(1.0)


def _z_momentum(s):
    """sum_k e_z G_k / r  ==  rho * u_z*  (the RAW axial momentum)."""
    G = s.G_comp.to_numpy()                       # (nr, nz, 9)
    r = s.r_field.to_numpy()                      # (nr,)
    ez = s.e9.to_numpy()[:, 1].astype(np.float64)
    return np.einsum("ijk,k->ij", G, ez) / r[:, None]


def _one_step_ratio(s, rates=None):
    """Per-step axial momentum increment, normalised by rho * a_z (== 1 if the
    force channel is intact)."""
    _reset(s)
    if rates is not None:
        for q in range(9):
            s.s_mrt[q] = rates[q]
    s.step()                       # warm-up at ext_f = 0; also runs the rate sync
    if rates is not None:          # re-apply AFTER the sync, which is cached on visco
        for q in range(9):
            s.s_mrt[q] = rates[q]
    before = _z_momentum(s)
    s.ext_f[None] = ti.Vector([0.0, AZ, 0.0])
    s.step()
    after = _z_momentum(s)
    rho = float(np.mean(s.rho.to_numpy()))
    return float(np.mean(after - before)) / (rho * AZ)


def test_every_rate_set_injects_the_whole_force():
    """The physical gate: the momentum increment must not depend on the rates.

    A rate-0 conserved moment with velocity-space ``(1 - omega/2)`` forcing
    reads 0.52 here (omega = 0.8) against BGK's ~1.0 -- the missing ``omega/2``
    is ~48 % of the force, so the tolerances below (0.5 % / 1 %) carry a ~50x
    tooth.  BGK itself reads 0.997 rather than exactly 1.0: the population
    source's own first moment is ``rho a + O(u^2 a)`` and the driven row is not
    perfectly uniform, so the absolute leg is a 1 % band, not a bit check.
    """
    bgk = _build(COLLISION_MODEL.BGK)
    r_bgk = _one_step_ratio(bgk)

    mrt = _build(COLLISION_MODEL.MRT)
    r_uniform = _one_step_ratio(mrt, ALL_OMEGA)
    r_wang = _one_step_ratio(mrt, WANG)

    print(f"  per-step force injection: BGK {r_bgk:.4f} | "
          f"all-omega {r_uniform:.4f} | Wang ghosts {r_wang:.4f}")

    assert r_bgk == pytest.approx(1.0, abs=1.0e-2), (
        f"BGK injects {r_bgk:.4f} of the force; the Guo half-shift contract is "
        f"broken (|u*| read back is not rho*a per step)")
    assert r_uniform == pytest.approx(r_bgk, rel=5.0e-3), (
        f"all-omega MRT injects {r_uniform:.4f} vs BGK {r_bgk:.4f}")
    assert r_wang == pytest.approx(r_bgk, rel=1.0e-2), (
        f"MRT with rate-0 conserved moments + Wang ghosts injects {r_wang:.4f} "
        f"vs BGK {r_bgk:.4f} -- the moment-space force channel is not carrying "
        f"(I - S/2); the relaxation and the source must share ONE matrix")


class TestTheSourceCarriesTheRelaxationRate:
    """Structural leg: no BGK-shaped weight may survive in the MRT kernels."""

    @staticmethod
    def _body(name):
        src = inspect.getsource(ax_flow)
        tree = ast.parse(src)
        for fn in ast.walk(tree):
            if isinstance(fn, ast.FunctionDef) and fn.name == name:
                return ast.unparse(fn)
        raise AssertionError(f"{name} disappeared from LBM_ax/_flow.py")

    @pytest.mark.parametrize("name", ["_collide_mrt", "_wall_mrt"])
    def test_no_second_omega_weight(self, name):
        body = self._body(name)
        assert "OMEGA_BGK_MAX" not in body, (
            f"{name} clamps a BGK omega: the MRT force weight is (1 - s/2) with "
            f"s from s_mrt, so there is no BGK omega here to clamp")
        assert body.count("(1.0 - 0.5 * rate)") >= 1, (
            f"{name} no longer applies the source with the relaxation rate "
            f"(1 - 0.5*rate); a velocity-space (1 - 0.5*omega) reintroduces the "
            f"missing omega/2")

    @pytest.mark.parametrize("name", ["_collide_mrt", "_wall_mrt"])
    def test_the_relaxation_still_reads_s_mrt(self, name):
        assert "self.LBM.s_mrt[q]" in self._body(name), (
            f"{name} stopped reading s_mrt -- the relaxation rates are the only "
            f"legal source of both halves of the MRT step")
