"""Why does TS not diffuse inward from the heated wall?

Probes the solid-temperature book at the biomass band (z=188.5mm):
  * TS_diff_model / TS_thermal_diff as the solver actually holds them
  * TS at the outer radial cells (i = nr-6 .. nr-1) for the first N steps
  * the same cells' solid / rhos / rhos_ref
  * the diffusion number D*dt/dx^2 that the per-link closure will use
"""
import logging
import numpy as np
from LBM.config import load_config
from LBM.run.runner import SimulationRunner

CFG = "configs/ax_qz350_full_physics.yaml"
DX = 5e-4
STEPS = int(__import__("os").environ.get("LBM_QZ_STEPS", "600"))
CHK = 100

logging.disable(logging.CRITICAL)
cfg = load_config(CFG)
cfg["basic"]["arch"] = "cpu"
cfg["module"]["chemistry"] = False
cfg["module"]["radiation"] = False
cfg["module"]["temperature"] = True
cfg["boundaryCondition"]["right"]["thermalFluid"] = {"type": "fixedValue", "value": 800.0}
cfg["timeControl"]["endTime"] = STEPS * 5e-4
cfg["outputControl"]["log"]["interval"] = 1e9

runner = SimulationRunner(cfg, logging.getLogger("d"))
runner.mode = "verify"; runner.restart_path = None
runner._load_all(); lb = runner.lb
runner._load_initial(); lb.init_simulation()

nr, nz = np.asarray(lb.solid.to_numpy()).shape
print(f"nr={nr} nz={nz}")
print(f"TS_diff_model={lb.TS_diff_model}  TS_thermal_diff={lb.TS_thermal_diff:.4e}")
print(f"TS_cond_model={lb.TS_cond_model}  TS_conductivity={lb.TS_conductivity:.5e}")
print(f"TF_diff_model={lb.TF_diff_model}  TF_thermal_diff={lb.TF_thermal_diff:.4e}")
print(f"TS_v_ref={lb.TS_v_ref} TS_v_scale={lb.TS_v_scale}")
print(f"scalar_substeps_TS={np.asarray(lb._scalar_substeps_TS.to_numpy()).ravel()[:4]}")
D = lb.TS_thermal_diff
print(f"solid diffusion number D*dt/dx^2 = {D*5e-4/DX**2:.4e}")

solid = np.asarray(lb.solid.to_numpy())
rhos = np.asarray(lb.rhos.to_numpy())
ref = np.asarray(lb.rhos_ref.to_numpy()) if hasattr(lb, "rhos_ref") else np.zeros_like(rhos)
jb = int(188.5e-3 / DX)
print(f"\nbed column j={jb}, z={(jb+0.5)*DX*1e3:.1f}mm")
for i in range(nr - 6, nr):
    print(f"  i={i} r={(i+0.5)*DX*1e3:6.2f}mm  solid={solid[i,jb]:.3f} "
          f"rhos={rhos[i,jb]:8.2f} rhos_ref={ref[i,jb]:8.2f}")

cols = list(range(nr - 5, nr))
print("\nstep   " + "  ".join(f"i={i}" for i in cols))
for k in range(1, STEPS + 1):
    lb.step()
    if k % CHK == 0 or k == STEPS:
        ts = np.asarray(lb.TS_S.to_numpy())
        vals = lb.TS_v_ref + ts[:, jb] * lb.TS_v_scale
        print(f"{k:5d}  " + "  ".join(f"{vals[i]:6.1f}" for i in cols))

print("\nAlso probe well inside the annulus (z=250mm, solid=0 -> TS not transported):")
jc = int(250e-3 / DX)
ts = np.asarray(lb.TS_S.to_numpy())
vals = lb.TS_v_ref + ts[:, jc] * lb.TS_v_scale
print("  TS(r) at z=250mm:", np.round(vals[::8], 1))
