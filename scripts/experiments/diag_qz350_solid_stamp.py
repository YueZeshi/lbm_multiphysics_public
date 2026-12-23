"""Probe: is the `solidTemperature: wallBC` stamp actually firing?

Loads the ifc config in full-physics mode, runs a few steps, then reports
  * the three compile-time flags on the solver,
  * TS_S statistics inside solid>=1 cells before and after an explicit
    apply_solid_zone_temperature() call (isolates "kernel broken" from
    "kernel never launched").
"""
import logging
import os

import numpy as np

from LBM.config import load_config
from LBM.run.runner import SimulationRunner

CFG = os.environ.get("LBM_QZ_CFG", "configs/ax_qz350_ifc.yaml")
STEPS = int(os.environ.get("LBM_QZ_STEPS", "20"))

logging.disable(logging.CRITICAL)
cfg = load_config(CFG)
cfg["basic"]["arch"] = "cpu"
_ramp = os.environ.get("LBM_QZ_RAMP")
if _ramp:
    _s, _r, _e = (float(x) for x in _ramp.split(","))
    cfg["boundaryCondition"]["right"]["thermalFluid"] = {
        "type": "ramp", "start": _s, "rate": _r, "end": _e, "unit": "K/s"}
else:
    cfg["boundaryCondition"]["right"]["thermalFluid"] = {
        "type": "fixedValue", "value": 1000.0}
cfg["timeControl"]["endTime"] = STEPS * float(cfg["timeControl"]["DT"])
cell = cfg["outputControl"].setdefault("snapshot", {})
cell["interval"] = 1e9
cfg["outputControl"]["log"]["interval"] = 1e9
cfg["outputControl"]["vtk"]["interval"] = 1e9

runner = SimulationRunner(cfg, logging.getLogger("d"))
runner.mode = "verify"
runner.restart_path = None
runner._load_all()
lb = runner.lb
runner._load_initial()
lb.init_simulation()

# 2026-11-15: wall/flux 两个 `solidInterfaceBC` 臂退役成无条件行为，所以这里不再有
# 开关可读；剩下的两个量才是真正的判据（内部固相温度口径、界面换热系数覆盖）。
# 界面是否生效现在由掩膜决定，所以把 solid>=1 的格数一并打出来。
print("solid/gas interface: wall+flux are STANDARD (no switch)",
      "| _solid_gas_h =", getattr(lb, "_solid_gas_h", "MISSING"),
      "| _solid_gas_ts_from_wall =", getattr(lb, "_solid_gas_ts_from_wall", "MISSING"))
print("scalar module sees:",
      "ts_from_wall =", getattr(lb.scalar, "_solid_gas_ts_from_wall", "MISSING"))
print("bc_TF[1] =", int(lb.bc_TF[1]), " bc_TF_val[1] =", float(lb.bc_TF_val[1]),
      " TF_v_ref/scale =", float(lb.TF_v_ref), float(lb.TF_v_scale),
      " TS_v_ref/scale =", float(lb.TS_v_ref), float(lb.TS_v_scale))

solid = np.asarray(lb.solid.to_numpy())
s_mask = solid >= 1.0
print("solid>=1 cells:", int(s_mask.sum()))


def report(tag):
    ts = np.asarray(lb.TS_S.to_numpy())
    vals = ts[s_mask]
    print(f"  {tag:28s} TS_solid min/mean/max = "
          f"{vals.min():.4f} / {vals.mean():.4f} / {vals.max():.4f}"
          f"   (= {lb.TS_v_ref + vals.mean()*lb.TS_v_scale:.1f} K mean)")


report("after init")
DT = float(cfg["timeControl"]["DT"])
for k in range(1, STEPS + 1):
    lb.step()
    if runner.ramps:
        runner._apply_ramps(lb)
report(f"after {STEPS} steps")
print("  (ramps active:", bool(runner.ramps), " bc_TF_val[1] =",
      float(lb.bc_TF_val[1]), ")")

lb.scalar.apply_solid_zone_temperature()
report("after manual stamp")

# the same probe on the gas-side mirror: TF_S inside solid (should equal TS since
# `wall` mirrors TF_S from TS_S each step)
tf = np.asarray(lb.TF_S.to_numpy())
print(f"  TF_S inside solid: {tf[s_mask].min():.4f} / {tf[s_mask].max():.4f}")
