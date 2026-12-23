"""Post-stream drho delivery probe: per-row one-step coverage + ring-mass budget.

Reads out the numbers behind the #25 repair (pre-fix: axis 4/3, wall 0.82,
unweighted row mean 97.5 %).
"""
import sys

import numpy as np
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, FLUID_STATE_EQUATION, STREAMING_MODEL

_NR, _NZ = 12, 8
_DRHO = 0.05


def solver():
    ti.init(arch=ti.cpu, offline_cache=True, default_fp=ti.f32)
    s = LBM2DAxialSolver(Lx=float(_NR), Ly=float(_NZ), nz=_NZ, dx=1.0, dt=1.0,
                         streaming_model=STREAMING_MODEL.AB,
                         collision_model=COLLISION_MODEL.BGK)
    s.eos = FLUID_STATE_EQUATION.COMPRESSIBLE
    s.visco = 0.05
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.set_pyro_mass_source(True)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    s.flow.init_flow_strict()
    s.set_time_lattice(1.0)
    return s


def gains(s):
    for _ in range(3):
        s.drho.fill(0.0)
        s.step()
    before = s.rho.to_numpy().copy()
    nr = before.shape[0]
    w = (np.arange(nr) + 0.5)[:, None]
    ring_before = float((before * w).sum())
    s.drho.fill(_DRHO)
    s.step()
    d = s.rho.to_numpy() - before
    ring_after = float((s.rho.to_numpy() * w).sum())
    nominal = _DRHO * w.repeat(_NZ, 1).sum()
    return d, (ring_after - ring_before) / nominal


if __name__ == "__main__":
    np.set_printoptions(precision=6, suppress=True, linewidth=160)
    s = solver()
    d, budget = gains(s)
    print("post-stream  axis row  :", d[0] / _DRHO)
    print("post-stream  wall row  :", d[-1] / _DRHO)
    print("post-stream  interior  : min %.6f max %.6f" % (
        (d[1:-1] / _DRHO).min(), (d[1:-1] / _DRHO).max()))
    print("unweighted row-mean    : %.6f  (pre-fix 0.975)" % (d.mean() / _DRHO))
    print("ring-weighted delivery : %.6f  (nominal 1.0)" % budget)
    print("max |gain-1| all rows  : %.3e" % np.abs(d / _DRHO - 1.0).max())
