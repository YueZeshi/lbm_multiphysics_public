
import sys, os
sys.path.insert(0, r"D:/YZS/lbm_multiphysics/src")
os.chdir(r"D:/YZS/lbm_multiphysics")
from LBM.config import load_config
for p in ["configs/studies/packed_bed_biomass_flow_only.yaml",
          "configs/studies/packed_bed_biomass_heat_ramp.yaml",
          "configs/studies/packed_bed_biomass_full_pyrolysis.yaml"]:
    try:
        c = load_config(p, plain=True)
        b = c.get("basic", {}); sp = c.get("spaceControl", {})
        print("OK   %-45s dim=%s axisym=%s DX=%s DT=%s endTime=%s"%(os.path.basename(p),
            b.get("dimension"), b.get("axisym"), sp.get("DX"),
            c.get("timeControl",{}).get("DT"), c.get("timeControl",{}).get("endTime")))
    except Exception as e:
        print("FAIL %-45s %s: %s"%(os.path.basename(p), type(e).__name__, str(e)[:400]))
