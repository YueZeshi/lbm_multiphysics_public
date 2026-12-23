"""Validate the FIXED ax rotated-rectangle loader (LBM_ax/_io.py rotate remap).

Loads the REBUILT 350mm config, replaces the 8-step staircase cone with a SINGLE
rotated rectangle using the USER-facing convention `rotate:[0, -63.435, 0]`
("rotate about the axial direction", following the cylinder/cone convention).
The fixed ax loader remaps this to an in-plane (r,z) rotate_z = -63.435, which
the single-slice voxelizer can represent as a converging 24->4mm shell.

If this produces a converging shell, the ax geo bug is fixed and the user's
`rotate:[0,63.435,0]` style works end-to-end through app.py -> load_stl.
"""
import logging
import numpy as np

from LBM.config import load_config
from LBM.app import run_case

CFG = "configs/ax_qz_biomass_qz_350mm_schematic_REBUILT.yaml"
DX = 0.5e-3

config = load_config(CFG)
config.setdefault("timeControl", {})["endTime"] = 0.005
for k in ("vtk", "snapshot", "log"):
    config["outputControl"][k]["interval"] = 1e9

geo = config["geometry"]
for g in list(geo.keys()):
    if g.startswith("cone_s"):
        geo.pop(g)
geo["cone"] = dict(
    type="box",
    center=[0.01534, 0.33067, 0.0],
    size=[0.045, 0.003, 0.010],
    rotate=[0, -63.435, 0],         # user-facing "rotate about axial" -> ax loader remaps to in-plane rotate_z = -63.435
)
sol = config["initialCondition"]["solid"]
for s in list(sol.keys()):
    if s.startswith("cone_s"):
        sol.pop(s)
sol["cone"] = dict(zone="cone", type="poro", rho=2200, porosity=0.0,
                   porousModel="darcy", darcy=1.0e8)

lb = run_case(config, steps=10, mode="verify", logger=logging.getLogger("rz"))
solid = np.asarray(lb.solid.to_numpy(), dtype=np.float64)
nr, nz = solid.shape
wall = solid >= 0.95
print(f"solid {solid.shape}; wall cells={wall.sum()}")
print("z (mm) | rmin_wall rmax_wall | rows")
nz_ = solid.shape[1]
for j in range(int(300e-3/DX), min(int(352e-3/DX), nz_)):
    col = wall[:, j]
    if col.any():
        rmin = (np.argmax(col) + 0.5) * DX * 1e3
        rmax = (len(col) - 1 - np.argmax(col[::-1]) + 0.5) * DX * 1e3
        print(f"  {((j+0.5)*DX*1e3):6.1f}  |  {rmin:6.2f}  {rmax:6.2f}  | {col.sum()}")
