"""Probe: AA y-face scalar BC never reaches corner columns (i=0, nx-1).

Same fixture as tests/scalar/test_lbm2d_scalar_fixes.py S2 (hot bottom 800 K,
cold top 300 K, x-periodic). With x periodic the corner columns are ordinary
points — the Dirichlet stamp must cover them (AB does; AA skips i=0/nx-1).
"""
import sys

import numpy as np
import taichi as ti

sys.path.insert(0, "src")

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import BC, BC_FLOW, STREAMING_MODEL

NX, NY = 30, 20
DX, DT = 1e-3, 1e-5
T_REF, T_SCALE = 300.0, 1000.0


def run(streaming, steps=5000):
    ti.init(arch=ti.cpu, cpu_max_num_threads=1, default_fp=ti.f64, log_level=ti.ERROR)
    s = LBM2DSolver(
        X=NX * DX, Y=NY * DX, Z=1e-4, dx=DX, dt=DT,
        name=f"probe_corner_{streaming.name}",
        isThermal=True, isChemical=False,
        streaming_model=streaming,
    )
    s.set_fluid_Trange([T_REF, T_REF + T_SCALE])
    s.set_solid_Trange([T_REF, T_REF + T_SCALE])
    s.set_fluid_thermal_diff(3e-3)
    s.set_solid_thermal_diff(3e-3)
    s.TF._D_phys = 3e-3
    s.TS._D_phys = 3e-3
    s.set_BC(0, BC_FLOW.periodic)
    s.set_BC(1, BC_FLOW.periodic)
    s.set_BC(2, BC_FLOW.wall)
    s.set_BC(3, BC_FLOW.wall)
    s.TF.set_BC(2, BC.fixedValue)
    s.TF.set_BC(3, BC.fixedValue)
    s.TF.set_BC(0, BC.periodic)
    s.TF.set_BC(1, BC.periodic)
    s.TF.set_s_BC_value(2, 800.0)
    s.TF.set_s_BC_value(3, 300.0)
    s.init_simulation()
    for _ in range(steps):
        s.step()
    return s.TF.S.to_numpy()[..., 0]


models = [STREAMING_MODEL.AB, STREAMING_MODEL.AA]
if len(sys.argv) > 1:
    models = [m for m in models if m.name == sys.argv[1]]
for model in models:
    tf = run(model)
    mid = NX // 2
    print(f"\n=== {model.name} ===")
    print(f"bottom row  : interior col {mid}: {tf[mid, 0]*T_SCALE+T_REF:.3f} K | "
          f"corner i=0: {tf[0, 0]*T_SCALE+T_REF:.3f} K | corner i={NX-1}: {tf[NX-1, 0]*T_SCALE+T_REF:.3f} K")
    print(f"top row     : interior col {mid}: {tf[mid, NY-1]*T_SCALE+T_REF:.3f} K | "
          f"corner i=0: {tf[0, NY-1]*T_SCALE+T_REF:.3f} K | corner i={NX-1}: {tf[NX-1, NY-1]*T_SCALE+T_REF:.3f} K")
    bot = tf[:, 0] * T_SCALE + T_REF
    print(f"bottom row min/max: {bot.min():.3f} / {bot.max():.3f} K (expect all = 800)")
