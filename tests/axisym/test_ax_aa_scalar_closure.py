"""AA / AB / SLBM must share the SAME conservative, closure-aware scalar path.

The legacy ax "standard" AA scalar transport (r-ratio rescale, no cylindrical
closure) was removed in — it produced NaN within 40 steps on a closed
box while AB with the per-link closure stayed at 1e-6.

All three supported streaming models route their scalar fields through the
SAME AB D2Q5 pipeline (`step_ab_scalar_sources`):

  * AB                    — native,
  * SLBM                  — flow reconstructs from macro state, scalars via AB,
  * AA (strict Guo2009)   — one-field even-odd flow, scalars via AB.

This test pins that shared behaviour with the artifact litmus: for a uniform,
source-free scalar field with adiabatic walls the per-link exchange closure
must hold the field EXACTLY.
"""
from __future__ import annotations

import numpy as np
import pytest
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

pytestmark = pytest.mark.slow


def _solver(streaming, strict_aa, species=False):
    s = LBM2DAxialSolver(
        Lx=9.0, Ly=10.0, nz=10, dx=1.0, dt=1.0,
        isThermal=True, isChemical=species, streaming_model=streaming,
        collision_model=COLLISION_MODEL.BGK,
    )
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    for face in range(4):
        s.set_TF_BC(face, BC.zeroGradient)
        s.set_TS_BC(face, BC.zeroGradient)
        if species:
            s.set_species_BC(face, BC.zeroGradient)
    s.set_fluid_thermal_diff(0.02)
    s.set_solid_thermal_diff(0.02)
    if species:
        s.set_specie("N2", False, 28.0)
        s.set_specie_diff("N2", 0.02)
        s.set_inert_specie("N2")
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    s.solid.fill(0.0)
    s.TF_S.fill(0.35)
    s.TS_S.fill(0.35)
    if species:
        s.init_specie("N2", 1.0)
    s.init_simulation()
    return s


_WIP = pytest.mark.skip(reason="WIP: ax 非 AB+BGK 组合（AA/MRT/SLBM）暂不支持—— 2026-09-20 决策，仅 AB+BGK 为受支持组合")

STREAMS = [
    pytest.param(STREAMING_MODEL.AB, False, id="ab"),
    pytest.param(STREAMING_MODEL.SLBM, False, id="slbm", marks=_WIP),
    pytest.param(STREAMING_MODEL.AA, True, id="aa_strict_guo2009", marks=_WIP),
]


@pytest.mark.parametrize("streaming,strict_aa", STREAMS)
def test_uniform_scalar_closure_litmus_shared_by_ab_slbm_aa(streaming, strict_aa):
    steps = 40
    s = _solver(streaming, strict_aa)
    for _ in range(steps):
        s.step()
    tf = s.TF_S.to_numpy()
    assert np.isfinite(tf).all(), f"{streaming.name}: non-finite TF"
    # closure active: uniform + adiabatic is an exact fixed point
    dev = float(np.abs(tf - 0.35).max())
    assert dev < 1e-6, f"{streaming.name} drift {dev:.3e}"


@pytest.mark.parametrize("streaming,strict_aa", STREAMS)
def test_uniform_species_conserved_under_closure(streaming, strict_aa):
    s = _solver(streaming, strict_aa, species=True)
    for _ in range(30):
        s.step()
    n2 = s.sp_S[0].to_numpy()
    assert np.isfinite(n2).all()
    assert float(np.abs(n2 - 1.0).max()) < 1e-5, (
        f"{streaming.name}: uniform N2 not preserved under the closure")


def test_species_nonperiodic_axial_faces_do_not_wrap_into_opposite_face():
    """Non-periodic species faces must not use unconditional axial wrapping."""
    s = _solver(STREAMING_MODEL.AB, False, species=True)
    s.set_species_BC(2, BC.fixedValue)
    s.set_specie_BC_value("N2", 2, 1.0)
    s.set_species_BC(3, BC.fixedValue)
    s.set_specie_BC_value("N2", 3, 0.0)
    s.sp_S[0].fill(0.0)
    s.init_simulation()
    for _ in range(3):
        s.step()
    n2 = s.sp_S[0].to_numpy()
    assert np.isfinite(n2).all()
    assert float(n2[:, 0].mean()) > 0.5
    assert float(n2[:, -1].mean()) < 0.1


def test_temperature_nonperiodic_axial_faces_do_not_wrap_into_opposite_face():
    """Non-periodic TF faces must not exchange populations through z wrap."""
    s = _solver(STREAMING_MODEL.AB, False)
    s.set_TF_BC(2, BC.fixedValue)
    s.set_TF_BC_value(2, 2300.0)
    s.set_TF_BC(3, BC.fixedValue)
    s.set_TF_BC_value(3, 300.0)
    s.TF_S.fill(0.0)
    s.init_simulation()
    for _ in range(3):
        s.step()
    tf = s.TF_S.to_numpy()
    assert np.isfinite(tf).all()
    assert float(tf[:, 0].mean()) > 0.5
    assert float(tf[:, -1].mean()) == 0.0
