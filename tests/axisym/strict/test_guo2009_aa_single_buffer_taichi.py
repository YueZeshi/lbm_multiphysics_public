"""Alternating one-field strict AA comparisons against AB physical macros.

UN-SKIPPED.  These two legs carried a module-level

    pytestmark = pytest.mark.skip("WIP: ax 非 AB+BGK 组合（AA/MRT/SLBM）暂不支持
                                  —— 决策")

was one of 8 of the 9 `test_guo2009_aa_*` modules that parked themselves wholesale
at HEAD : 17 of that lane's 20 legs never ran, and a full-lane run
therefore read 3 passed / 17 skipped.  A skip is not a green reading.  The blanket
skip is now forbidden by tests/axisym/test_ax_aa_lane_parking_gate.py.

The ruling has since been superseded: the user directed that ax AA+BGK
be developed and verified.  Both legs here were MEASURED before removal (one leg
per process, via scripts/experiments/ax_aa_wip_leg_runner.py):

    test_one_field_aa_populations_track_ab_on_both_parities[BGK]  PASS
    test_one_field_aa_populations_track_ab_on_both_parities[MRT]  PASS
    test_one_field_aa_macros_track_ab[BGK]                        PASS
    test_one_field_aa_macros_track_ab[MRT]                        PASS

i.e. AA reproduces AB's populations (both parities, atol 3e-6) and macros.  The
remaining ax AA WIP surface is now only the tau=1.25 convergence legs, which are
parked individually in test_guo2009_aa_single_buffer_convergence.py with their
own measurement.

COVERAGE TRIMMING (2026-12-07, user ruling "删减物理覆盖"):
    * BGK legs were dropped: test_guo2009_aa_dual_buffer.py already compares the
      same fixture (7x8x8, 12 steps, BGK) at the TIGHTER atol=1e-6 and over MORE
      fields (G_comp + rho + v_raw), so the BGK parity legs here were the weaker
      half of a duplicated measurement.  MRT stays: it is the only place the
      canonical-parity transform is checked under MRT.
    * The module is slow-marked: several minutes of JIT integration belongs in
      the slow lane, not in `make test-fast`.
"""

import numpy as np
import pytest
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

pytestmark = pytest.mark.slow


def _solver(streaming, collision):
    s = LBM2DAxialSolver(Lx=7.0, Ly=8.0, nz=8, dx=1.0, dt=1.0,
                         streaming_model=streaming, collision_model=collision,
                         single_buffer_aa=(streaming == STREAMING_MODEL.AA))
    s.eos = 1; s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.visco = .75 / 3; s.ext_f[None] = ti.Vector([0.0, 2e-6, 0.0])
    s.rho.fill(1); s.v.fill(0); s.v_raw.fill(0)
    s.flow.init_flow_strict(); s.set_time_lattice(1.0)
    return s


def _canonical_populations(s):
    if s.streaming_model != STREAMING_MODEL.AA or s.even_step[None] == 0:
        return s.G_comp.to_numpy()
    raw = s.G_comp.to_numpy()
    out = np.empty_like(raw)
    e = np.array([[0,0],[1,0],[0,1],[-1,0],[0,-1],[1,1],[-1,1],[-1,-1],[1,-1]])
    opp = np.array([0,3,4,1,2,7,8,5,6])
    nr, nz, _ = raw.shape
    for i in range(nr):
        for j in range(nz):
            for q, (di, dj) in enumerate(e):
                si, sj = i-di, (j-dj) % nz
                if si < 0:
                    spec = np.array([0,3,2,1,4,6,5,8,7])
                    out[i,j,q] = raw[0,sj,opp[spec[q]]]
                elif si >= nr:
                    out[i,j,q] = s._aa_wall_post.to_numpy()[sj,q]
                else:
                    out[i,j,q] = raw[si,sj,opp[q]]
    return out


@pytest.mark.parametrize("collision", [COLLISION_MODEL.MRT])
def test_one_field_aa_populations_track_ab_on_both_parities(collision):
    ab = _solver(STREAMING_MODEL.AB, collision)
    aa = _solver(STREAMING_MODEL.AA, collision)
    for _ in range(11):
        ab.step(); aa.step()
    assert aa.even_step[None] == 1
    np.testing.assert_allclose(_canonical_populations(aa), ab.G_comp.to_numpy(), atol=3e-6, rtol=0)
    ab.step(); aa.step()
    assert aa.even_step[None] == 0
    np.testing.assert_allclose(_canonical_populations(aa), ab.G_comp.to_numpy(), atol=3e-6, rtol=0)


@pytest.mark.parametrize("collision", [COLLISION_MODEL.MRT])
def test_one_field_aa_macros_track_ab(collision):
    ab = _solver(STREAMING_MODEL.AB, collision)
    aa = _solver(STREAMING_MODEL.AA, collision)
    for _ in range(12):
        ab.step(); aa.step()
    np.testing.assert_allclose(aa.rho.to_numpy(), ab.rho.to_numpy(), atol=2e-6, rtol=0)
    np.testing.assert_allclose(aa.v_raw.to_numpy(), ab.v_raw.to_numpy(), atol=2e-6, rtol=0)
    assert aa.even_step[None] == 0
    assert aa.G_comp.shape == (8, 8)
    assert aa.G_buffer.shape == (1, 1)
    assert aa.G_buffer2.shape == (1, 1)
