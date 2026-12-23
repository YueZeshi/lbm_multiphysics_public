"""Where is the gas heat coming from?  Print TF on a coarse (z,r) grid plus the
axial/radial profiles, in physical kelvin (T = 300 + raw*1000)."""
import sys
import numpy as np

p = sys.argv[1] if len(sys.argv) > 1 else "runs/qz350_full/full_snap_final.npz"
DX = 5e-4
d = np.load(p)
TF = 300.0 + d["TF"] * 1000.0
TS = 300.0 + d["TS"] * 1000.0
solid = d["solid"]
nr, nz = solid.shape
print(f"t={float(d['t_phys']):.1f}s  TF [{TF.min():.0f},{TF.max():.0f}]  "
      f"TS [{TS.min():.0f},{TS.max():.0f}]")
print("\nTF(z) at r=10.0mm and r=20.0mm:")
print("   z     TF(r=10)  solid  TF(r=20)  solid")
for z in range(0, 351, 25):
    j = min(int(z * 1e-3 / DX), nz - 1)
    i1, i2 = int(10e-3 / DX), int(20e-3 / DX)
    print(f"  {z:4d}  {TF[i1, j]:9.1f}  {solid[i1, j]:5.2f}  {TF[i2, j]:9.1f}  {solid[i2, j]:5.2f}")
print("\nTF(r) at z=50, 150, 190mm:")
for z in (50, 150, 190):
    j = int(z * 1e-3 / DX)
    s = "  ".join(f"{TF[i, j]:6.0f}" for i in range(0, nr, 3))
    print(f"  z={z:3d}: " + s)
    print(f"         solid " + "  ".join(f"{solid[i, j]:6.2f}" for i in range(0, nr, 3)))
print("\nTS(r) at z=190 (bed):")
j = int(190e-3 / DX)
print("  " + "  ".join(f"{TS[i, j]:6.0f}" for i in range(0, nr, 2)))
