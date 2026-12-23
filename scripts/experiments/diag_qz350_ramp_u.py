"""Probe: does `LBM_QZ_RAMP_U` actually move the inlet velocity?

Why a probe is needed: ax reads `bc_v[face]` through `ti.static` inside
`_z_flow_bc_point`, so it is a COMPILE-TIME constant -- assigning to it at
runtime is inert.  The only runtime channel is `v_bc_profile[face]`, a
ti.field the kernel re-reads every step.  This script therefore checks the
solver's own reconstructed axial velocity in the first fluid rows against the
analytic target v(t) = min(v0 + rate*t, end).

Usage:
  LBM_QZ_RAMP_U="0,4e-4,1e-3" python scripts/experiments/diag_qz350_ramp_u.py [STEPS]
"""
import logging
import os
import sys

import numpy as np

from LBM.config import load_config
from LBM.run.runner import SimulationRunner

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
CFG = os.environ.get("LBM_QZ_CFG", "configs/ax_qz350_ifc.yaml")
RAMPU = os.environ.get("LBM_QZ_RAMP_U", "0,4e-4,1e-3")
_v0, _vr, _ve = (float(x) for x in RAMPU.split(","))

logging.disable(logging.CRITICAL)
cfg = load_config(CFG)
cfg["basic"]["arch"] = "cpu"
cfg["module"]["chemistry"] = False
cfg["module"]["radiation"] = False
cfg["basic"]["pyroMassSource"] = False
cfg["basic"]["pyroMassSourceEnthalpy"] = False
cfg["boundaryCondition"]["right"]["thermalFluid"] = {
    "type": "fixedValue", "value": 800.0}
cfg["timeControl"]["endTime"] = STEPS * float(cfg["timeControl"]["DT"])
cfg["outputControl"]["vtk"]["interval"] = 1e9
cfg["outputControl"]["snapshot"]["interval"] = 1e9
cfg["outputControl"]["log"]["interval"] = 1e9

runner = SimulationRunner(cfg, logging.getLogger("d"))
runner.mode = "verify"
runner.restart_path = None
runner._load_all()
lb = runner.lb
runner._load_initial()
lb.init_simulation()

DT = float(cfg["timeControl"]["DT"])
NR = int(lb.nr)
prof = np.zeros((NR, 3), dtype=np.float32)
prof[:, 1] = _v0
lb.set_v_bc_profile(2, prof)
print(f"installed uniform velocityProfile on face 2 (nr={NR}), v(0) = {_v0*1e3:.3f} mm/s")
print(f"analytic target v(t) = min({_v0*1e3:.3f} + {_vr*1e3:g}*t, {_ve*1e3:.3f}) mm/s")
print(f"bc_v[2] (compile-time, must stay inert) = {list(lb.bc_v[2])}")

# axial velocity component of lb.v for the ax layout
v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
print("lb.v shape", v.shape)

rows = [1, 2, 3]
hdr = "".join(f"{'vz[j=%d]' % j:>12s}" for j in rows)
print(f"\n{'step':>6s}{'t[s]':>8s}{'target':>10s}{hdr}{'dev%':>9s}")
n = 0
report = max(1, STEPS // 10)
for k in range(1, STEPS + 1):
    lb.step()
    t = k * DT
    vn = min(_v0 + _vr * t, _ve)
    prof[:, 1] = vn
    lb.v_bc_profile[2].from_numpy(prof)
    if k % report == 0 or k == STEPS:
        a = np.asarray(lb.v.to_numpy(), dtype=np.float64)
        # ax stores v as (dim, nr, nz) or (nr, nz, dim)
        if a.shape[0] in (2, 3):
            vz = a[1]
        elif a.shape[-1] in (2, 3):
            vz = a[..., 1]
        else:
            vz = a
        # radial average over the open part of each row (skip solids)
        row_vals = []
        for j in rows:
            m = np.asarray(lb.solid.to_numpy())[:, j] < 0.01
            row_vals.append(vz[m, j].mean() if m.any() else np.nan)
        dev = 100.0 * (row_vals[0] - vn) / vn if vn else 0.0
        print(f"{k:6d}{t:8.3f}{vn*1e3:10.4f}"
              + "".join(f"{rv*1e3:12.4f}" for rv in row_vals)
              + f"{dev:9.2f}")
        n += 1
print("\n(vz in mm/s; target in mm/s; dev% = row j=1 vs target)")
