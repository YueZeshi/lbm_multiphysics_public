"""The AB and AA z-face closures must stay the same algebra.

``open_z_missing_pop_bc`` (AB, writes ``G_buffer``) and
``_aa_z_face_closure`` (AA, pure 9-vector) are two copies on purpose: routing
AB through a shared function perturbs AB's compiled FP contraction and moves
validated fields by ulps (measured, 2026-12-09).  This gate is the price of the
duplication -- it feeds the SAME H into both and requires the same numbers, so
an edit to one copy cannot drift unnoticed.

Coverage: both faces x both directed roles (inlet, outlet), i.e. all four
branches of the closure, on one solver whose low face is the inlet and high
face the outlet, then the mirrored arrangement.
"""
from __future__ import annotations

import numpy as np
import pytest
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

pytestmark = pytest.mark.slow

_NR, _NZ = 9, 8


@ti.data_oriented
class _ClosureProbe:
    """Calls both closures on identical inputs and stores the returned rows."""

    def __init__(self, solver):
        self.s = solver
        self.H = ti.Vector.field(9, ti.f32, shape=(_NR,))
        self.U = ti.Vector.field(3, ti.f32, shape=(_NR,))
        self.out_ab = ti.Vector.field(9, ti.f32, shape=(_NR, 2))
        self.out_aa = ti.Vector.field(9, ti.f32, shape=(_NR, 2))
        rng = np.random.default_rng(20261209)
        h = rng.uniform(-0.2, 0.4, size=(_NR, 9)).astype(np.float32)
        u = rng.uniform(-0.01, 0.01, size=(_NR, 3)).astype(np.float32)
        u[:, 2] = 0.0
        self.H.from_numpy(h)
        self.U.from_numpy(u)

    @ti.kernel
    def run(self):
        s = self.s
        for i in range(_NR):
            Hv = self.H[i]
            Uv = self.U[i]
            # low face (2): AB writes H into the streaming buffer and closes it.
            for q in ti.static(range(9)):
                s.G_buffer[i, 0][q] = Hv[q]
            s.rho[i, 0] = 1.0
            s.v[i, 0] = Uv
            s.flow.open_z_missing_pop_bc(2, i, Uv)
            self.out_ab[i, 0] = s.G_buffer[i, 0]
            Ha, _rho_a, _u_a = s.flow._aa_z_face_closure(2, i, Hv, Uv)
            self.out_aa[i, 0] = Ha
            # high face (3)
            for q in ti.static(range(9)):
                s.G_buffer[i, s.nz - 1][q] = Hv[q]
            s.rho[i, s.nz - 1] = 1.0
            s.v[i, s.nz - 1] = Uv
            s.flow.open_z_missing_pop_bc(3, i, Uv)
            self.out_ab[i, 1] = s.G_buffer[i, s.nz - 1]
            Hb, _rho_b, _u_b = s.flow._aa_z_face_closure(3, i, Hv, Uv)
            self.out_aa[i, 1] = Hb


def _compare(probe):
    ab = probe.out_ab.to_numpy().astype(np.float64)
    aa = probe.out_aa.to_numpy().astype(np.float64)
    np.testing.assert_allclose(aa, ab, rtol=1e-6, atol=1e-7,
                               err_msg="AA z-face closure drifted from the AB one")


def _solver(left, right):
    s = LBM2DAxialSolver(Lx=float(_NR - 1), Ly=float(_NZ), nz=_NZ,
                         dx=1.0, dt=1.0,
                         streaming_model=STREAMING_MODEL.AB,
                         collision_model=COLLISION_MODEL.BGK)
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, left, right]
    s.set_v_BC_value(2, [0.0, 0.01, 0.0])
    s.set_rho_BC_value(2, 1.0)
    s.set_rho_BC_value(3, 1.0)
    s.visco = 0.03
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    s.flow.init_flow_strict()
    s.set_time_lattice(1.0)
    return s


def test_inlet_at_low_face_outlet_at_high_face():
    ti.init(arch=ti.cpu, offline_cache=True)
    probe = _ClosureProbe(_solver(BC_FLOW.inlet, BC_FLOW.outlet))
    probe.run()
    _compare(probe)


def test_outlet_at_low_face_inlet_at_high_face():
    ti.init(arch=ti.cpu, offline_cache=True)
    probe = _ClosureProbe(_solver(BC_FLOW.outlet, BC_FLOW.inlet))
    probe.run()
    _compare(probe)
