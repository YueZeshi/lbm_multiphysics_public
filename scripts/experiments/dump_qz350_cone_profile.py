"""Dump the ACTUAL solver-rasterized solid field in the cone region of the
REBUILT 350mm ax reactor, z = 300..352 mm, to see the real shape of the
rotated-rectangle outlet cone mask (does it track 24mm->4mm, or not?)."""
import logging
import numpy as np

from LBM.config import load_config
from LBM.app import run_case

CFG = "configs/ax_qz_biomass_qz_350mm_schematic_REBUILT.yaml"
DX = 0.5e-3

def r_of(idx):
    return (idx + 0.5) * DX * 1e3  # mm

print(f"== loading {CFG} ==")
config = load_config(CFG)
config.setdefault("timeControl", {})["endTime"] = 0.005
config["outputControl"]["vtk"]["interval"] = 1e9
config["outputControl"]["snapshot"]["interval"] = 1e9
config["outputControl"]["log"]["interval"] = 1e9

print("== building + running (verify, 10 steps) ==")
lb = run_case(config, steps=10, mode="verify", logger=logging.getLogger("qz350"))
solid = np.asarray(lb.solid.to_numpy(), dtype=np.float64)
wall = solid >= 0.95

print("\nz (mm) | rmin_wall  rmax_wall | nWallRows")
print("-------+-----------+-----------")
nz = solid.shape[1]
for j in range(int(300e-3/DX), min(int(352e-3/DX), nz)):
    col = wall[:, j]
    zc = r_of(j)   # same indexing as r
    if col.any():
        rmin = r_of(np.argmax(col))
        rmax = r_of(len(col) - 1 - np.argmax(col[::-1]))
        print(f"{zc:6.1f}  | {rmin:7.2f}  {rmax:7.2f}  | {col.sum()}")
    else:
        print(f"{zc:6.1f}  |   (open flow)        | 0")
