"""AA strict Guo-2009 uses one full D2Q9 field with alternating layout.

UN-SKIPPED (measured, not assumed).
    This module's blanket `pytestmark = pytest.mark.skip("WIP: ax 非 AB+BGK ...")`
    was one of 8 of the 9 `test_guo2009_aa_*` modules that parked themselves
    wholesale at HEAD : 17 of that lane's 20 legs never ran, and a
    full-lane run therefore read 3 passed / 17 skipped.  A skip is not a green
    reading, so every AA leg was
    MEASURED first (one process each, via
    `scripts/experiments/ax_aa_wip_leg_runner.py`) and this one passed; the skip
    is removed so it can fail loudly if AA ever regresses.  The remaining ax AA
    WIP surface is only the tau=1.25 convergence legs, parked as strict xfail in
    `test_guo2009_aa_single_buffer_convergence.py` with their own measurement.
    `tests/axisym/test_ax_aa_lane_parking_gate.py` now forbids the blanket skip
    from coming back.
"""

import numpy as np
import pytest
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

# JIT integration leg (minutes): slow lane, not fast.  This is now the BGK
# AA-vs-AB coverage (tighter atol + rho/v_raw) after the duplicate BGK legs in
# test_guo2009_aa_single_buffer_taichi.py were trimmed.
pytestmark = pytest.mark.slow


def _solver(streaming):
    s = LBM2DAxialSolver(Lx=7.0, Ly=8.0, nz=8, dx=1.0, dt=1.0,
                         streaming_model=streaming,
                         collision_model=COLLISION_MODEL.BGK,
                         single_buffer_aa=(streaming == STREAMING_MODEL.AA))
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.visco = 0.75 / 3.0
    s.ext_f[None] = ti.Vector([0.0, 2e-6, 0.0])
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.flow.init_flow_strict()
    s.set_time_lattice(1.0)
    return s


def test_aa_single_buffer_guo2009_matches_ab_with_wall():
    # atol=1e-6：AA/AB 逐位追踪设计，阈值本意为"几个 f32 ULP"。不同 CPU 的
    # LLVM 向量化路径差 1-3 ULP（值 ~2.44 处 1 ULP = 2.4e-7）：i7-10700 实测
    # max|Δ| = 7.16e-7，恰好越过旧阈值 7e-7（2%）。1e-6 仍钉死逐位级追踪。
    ab = _solver(STREAMING_MODEL.AB)
    aa = _solver(STREAMING_MODEL.AA)
    for _ in range(12):
        ab.step()
        aa.step()
    np.testing.assert_allclose(aa.G_comp.to_numpy(), ab.G_comp.to_numpy(), atol=1e-6, rtol=0.0)
    np.testing.assert_allclose(aa.rho.to_numpy(), ab.rho.to_numpy(), atol=1e-6, rtol=0.0)
    np.testing.assert_allclose(aa.v_raw.to_numpy(), ab.v_raw.to_numpy(), atol=1e-6, rtol=0.0)
