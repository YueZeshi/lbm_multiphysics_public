"""Diagnose where the ax solid band at z=300-350 comes from.
Variants:
  A: original config (cone present)        -> expect band if cone
  B: cone removed (bed layers only)        -> band should vanish if cone
  C: cone ONLY, rotate=[0,0,0]             -> see how non-rotated ax box voxelizes
  D: cone ONLY, original rotate            -> isolated cone footprint
"""
import copy
import logging
import numpy as np

from LBM.config import load_config
from LBM.app import run_case

CFG = "configs/ax_qz_biomass_qz_350mm_schematic_REBUILT.yaml"
DX = 0.5e-3

def build(variant):
    config = load_config(CFG)
    config.setdefault("timeControl", {})["endTime"] = 0.005
    for k in ("vtk", "snapshot", "log"):
        config["outputControl"][k]["interval"] = 1e9
    geo = config["geometry"]
    if variant == "B":
        geo.pop("outlet_cone", None)
        config["initialCondition"]["solid"].pop("cone", None)
    if variant in ("C", "D"):
        # keep only outlet_cone geometry + cone solid
        for g in list(geo.keys()):
            if g != "outlet_cone":
                geo.pop(g)
        for s in list(config["initialCondition"]["solid"].keys()):
            if s != "cone":
                config["initialCondition"]["solid"].pop(s)
        if variant == "C":
            geo["outlet_cone"]["rotate"] = [0, 0, 0]
    lb = run_case(config, steps=10, mode="verify", logger=logging.getLogger("diag"))
    solid = np.asarray(lb.solid.to_numpy(), dtype=np.float64)
    return solid

def report(name, solid, nz):
    wall = solid >= 0.95
    print(f"\n=== {name} ===  total wall cells={wall.sum()}")
    js = np.where(wall.any(axis=0))[0]
    if js.size == 0:
        print("  no wall cells anywhere")
        return
    zmin = (js.min() + 0.5) * DX * 1e3
    zmax = (js.max() + 0.5) * DX * 1e3
    # r extents across all wall cells
    rmin = (np.where(wall.any(axis=1))[0].min() + 0.5) * DX * 1e3
    rmax = (np.where(wall.any(axis=1))[0].max() + 0.5) * DX * 1e3
    print(f"  wall z-range: {zmin:.1f}-{zmax:.1f} mm")
    print(f"  wall r-range: {rmin:.2f}-{rmax:.2f} mm")

for v in ("A", "B", "C", "D"):
    s = build(v)
    report(v, s, s.shape[1])
