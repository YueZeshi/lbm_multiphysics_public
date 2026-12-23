"""Verify the full-physics 350mm config initializes and steps without error,
and that the coupled fields stay finite for a short window.

Usage:
  python scripts/experiments/run_qz350_full_verify.py [config] [steps]
The full config is the default.  Steps default to 30 (verify-mode cap 10000).
"""
import logging
import sys
import numpy as np

from LBM.config import load_config
from LBM.app import run_case

CFG = "configs/ax_qz350_full_physics.yaml"
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 30
if len(sys.argv) > 1:
    CFG = sys.argv[1]

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger("verify")

config = load_config(CFG)
config.setdefault("timeControl", {})["endTime"] = STEPS * float(config["timeControl"]["DT"])
config["outputControl"]["vtk"]["interval"] = 1e9
config["outputControl"]["snapshot"]["interval"] = 1e9
config["outputControl"]["log"]["interval"] = 1e9

lb = run_case(config, steps=STEPS, mode="verify", logger=logger)

# field sanity
def fin(name, arr):
    a = np.asarray(arr, dtype=np.float64)
    return f"{name:>10s} min={a.min():.4g} max={a.max():.4g} finite={bool(np.isfinite(a).all())}"

print(f"\n=== {CFG} stepped {STEPS} ===")
print(fin("solid", lb.solid.to_numpy()))
print(fin("rho", lb.rho.to_numpy()))
print(fin("v", lb.v.to_numpy()))
if hasattr(lb, "TF_S"):
    print(fin("TF_S", lb.TF_S.to_numpy()))
    print(fin("TS_S", lb.TS_S.to_numpy()))
for i, sp in enumerate(getattr(lb, "species", [])):
    raw = getattr(sp, "raw_S", None)
    arr = raw.to_numpy() if raw is not None else sp.S.to_numpy()
    print(f"  species[{i}] {sp.name:>12s} fix={getattr(sp,'fix',False)} -> "
          f"min={np.asarray(arr).min():.4g} max={np.asarray(arr).max():.4g}")

# physical solid T range
if hasattr(lb, "TS_S"):
    ts = np.asarray(lb.TS_S.to_numpy())
    print(f"  TS [K] ~ {300+ts.min()*2000:.1f} .. {300+ts.max()*2000:.1f}")
print("OK")
