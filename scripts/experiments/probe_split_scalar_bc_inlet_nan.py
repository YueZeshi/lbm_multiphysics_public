"""Probe: characterise the 2D SPLIT scalar inlet-T NaN
(tests/core/test_taichi_kernels.py::TestSplitScalarBCAccuracy::
test_split_temperature_boundary_endpoint -- pre-existing on gitee/develop,
see  §3).

Same fixture, swept over dt / inlet velocity, to show that the divergence
REQUIRES inlet flow (u=0 is stable) and is not a dt or velocity-magnitude
artefact.  Run from a tree whose `src` is on PYTHONPATH:

    set PYTHONPATH=src
    .venv/Scripts/python.exe scripts/experiments/probe_split_scalar_bc_inlet_nan.py
"""
import numpy as np
import taichi as ti

ti.init(arch=ti.cpu)

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import BC_FLOW


def run(dt, u_inlet, t_inlet=0.3, t_init=0.1, n=60):
    s = LBM2DSolver(X=0.02, Y=0.01, Z=0.001, dx=0.001, dt=dt,
                    name="probe_split_scalar_bc", isThermal=True,
                    isChemical=False, isPoro=False)
    s.init_simulation()
    s.set_BC(0, BC_FLOW.inlet)
    s.set_BC(1, BC_FLOW.outlet)
    s.set_BC(2, BC_FLOW.wall)
    s.set_BC(3, BC_FLOW.wall)
    s.set_v_BC_value(0, [u_inlet, 0.0, 0.0])
    s.set_solid_Trange([300, 1300])
    s.set_fluid_Trange([300, 1300])
    s.set_T_BC_value(0, t_inlet)
    s.TF.S.fill(t_init)
    s.TS.S.fill(t_init)
    s.solid.fill(0.0)
    s.init_kernel()
    first_nan = None
    peak = -1e9
    for k in range(1, n + 1):
        s.step()
        tf = s.TF.S.to_numpy()
        if not np.isfinite(tf).all() and first_nan is None:
            first_nan = k
            break
        peak = max(peak, float(np.nanmax(tf)))
    return first_nan, peak


CASES = [
    ("dt=1e-5 u=0.1  (the failing fixture)", dict(dt=1e-5, u_inlet=0.1)),
    ("dt=5e-6 u=0.1  (sibling's dt)", dict(dt=5e-6, u_inlet=0.1)),
    ("dt=1e-5 u=0.0  (no inlet flow)", dict(dt=1e-5, u_inlet=0.0)),
    ("dt=1e-5 u=0.01", dict(dt=1e-5, u_inlet=0.01)),
    ("dt=5e-6 u=0.01", dict(dt=5e-6, u_inlet=0.01)),
]

for label, kw in CASES:
    nan, peak = run(**kw)
    print("%-42s first_NaN_step=%s  peak_TF=%.4f" % (label, nan, peak), flush=True)
