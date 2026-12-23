"""Velocity structure diagnostics on the long-cone case: |v| along z at fixed r,
and along r at fixed z, to see whether the gas actually moves +z everywhere."""
import sys
import numpy as np

p = sys.argv[1] if len(sys.argv) > 1 else "runs/qz350_full/full_snap_final.npz"
DX = 5e-4
d = np.load(p)
v = d["vmag"]
TF = 300.0 + d["TF"] * 1000.0
solid = d["solid"]
nr, nz = solid.shape
print(f"t={float(d['t_phys']):.1f}s  vmag max={v.max():.5g}")
print("\nvmag(z) at r=1.5, 6, 12, 20 mm:")
print("   z       r1.5        r6       r12       r20")
for z in range(0, 351, 20):
    j = min(int(z * 1e-3 / DX), nz - 1)
    ii = [int(x * 1e-3 / DX) for x in (1.5, 6, 12, 20)]
    print(f"  {z:4d}  " + "  ".join(f"{v[i, j]:9.2e}" for i in ii))
print("\nvmag(r) at z=50, 150, 190, 210, 340 mm:")
for z in (50, 150, 190, 210, 340):
    j = int(z * 1e-3 / DX)
    print(f"  z={z:3d}: " + "  ".join(f"{v[i, j]:8.2e}" for i in range(0, nr, 3)))
