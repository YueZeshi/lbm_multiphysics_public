"""Strict AX convective outlet needs a post-step macro extrapolation.

AB streaming and macro recovery happen before apply_flow_BC. The experimental
outlet_convective branch previously set rho/u only in _z_flow_bc_point, after
macro recovery, and did not update populations; thus it did not implement a
zero-gradient open outlet in the observable macro state. Pin that known
behavior without using it as a pressure-outlet replacement.
"""
import numpy as np
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL


def _solver():
    nr, nz = 9, 24
    s = LBM2DAxialSolver(Lx=float(nr - 1), Ly=float(nz), nz=nz, dx=1.0, dt=1.0,
                         streaming_model=STREAMING_MODEL.AB,
                         collision_model=COLLISION_MODEL.BGK)
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.inlet, BC_FLOW.outlet_convective]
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


def test_convective_macro_outlet_is_extrapolated_but_not_pressure_anchored():
    ti.init(arch=ti.cpu, offline_cache=True)
    s = _solver()
    for _ in range(1200):
        s.step()
    rho = s.rho.to_numpy()
    v = s.v.to_numpy()
    assert np.isfinite(rho).all() and np.isfinite(v).all()
    # This implementation extrapolates macro fields from the interior, but
    # does not constrain rho to the configured reference value of 1.
    assert float(np.max(np.abs(rho[:-1, -1] - rho[:-1, -2]))) > 1e-4
    assert float(np.mean(rho[:-1, -1])) > 1.02
