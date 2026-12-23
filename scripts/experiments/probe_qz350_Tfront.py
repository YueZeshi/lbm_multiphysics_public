"""Is the gas thermal transport diffusive or advective?  Track TF(z) at r=10mm
through the snapshot series and fit the front position against t and sqrt(t)."""
import glob
import os
import numpy as np

DX = 5e-4
snaps = sorted(glob.glob("runs/qz350_full/full_snap_*.npz"))
nr_ = None
print("   t(s)   TF(z=25)  TF(z=50)  TF(z=100)  TF(z=190,axis)  TFmax")
for p in snaps:
    d = np.load(p)
    TF = 300.0 + d["TF"] * 1000.0
    t = float(d["t_phys"])
    j = [int(z * 1e-3 / DX) for z in (25, 50, 100, 190)]
    print(f"  {t:6.1f}  {TF[20, j[0]]:9.1f} {TF[20, j[1]]:9.1f} "
          f"{TF[20, j[2]]:10.1f} {TF[0, j[3]]:14.1f} {TF.max():8.1f}")
