"""VTS 帧热点定位：找出固相最热的格子在哪、以及中截面/壁面的径向剖面与 solid 掩码。

用途：判定「表面探针冷 47 K」是探针位置问题、沉积位置问题，还是真·输运问题。
用法：python scripts/experiments/ax_vts_hotspot.py <file.vts> [probe_col_z]
"""
import sys

import numpy as np
import pyvista as pv

DX = 5e-4


def main():
    g = pv.read(sys.argv[1])
    nr, nz, _ = g.dimensions
    a = lambda k: np.asarray(g.point_data[k]).reshape((nr, nz), order="F")
    Ts, sol, Tf = a("Ts"), a("solid"), a("Tf")
    rad = a("radiation_surface") if "radiation_surface" in g.point_data else None
    dS = a("dTs") if "dTs" in g.point_data else None
    print(f"{nr}x{nz}  solid>0.5 cells = {int((sol > 0.5).sum())}  "
          f"max Ts(solid) = {float(Ts[sol > 0.5].max()):.1f}  "
          f"max Tf(solid) = {float(Tf[sol > 0.5].max()):.1f}")
    hot = np.unravel_index(np.argmax(np.where(sol > 0.5, Ts, -1e9)), Ts.shape)
    print(f"最热固格: i={hot[0]} j={hot[1]}  r={(hot[0]+0.5)*DX*1000:.2f}mm "
          f"z={hot[1]*DX*1000:.1f}mm  Ts={Ts[hot]:.1f}")
    order = np.argsort(np.where(sol > 0.5, Ts, -1e9).ravel())[::-1][:10]
    print("Ts 前十的固格：")
    for f in order:
        i, j = np.unravel_index(f, Ts.shape)
        print(f"  i={i:3d} j={j:3d} r={(i+0.5)*DX*1000:5.2f}mm z={j*DX*1000:5.1f}mm "
              f"solid={sol[i,j]:.2f} Ts={Ts[i,j]:7.1f} Tf={Tf[i,j]:7.1f}"
              + (f" rad={rad[i,j]:.3g}" if rad is not None else "")
              + (f" dS={dS[i,j]:.3g}" if dS is not None else ""))
    jm = int(sys.argv[2]) if len(sys.argv) > 2 else nz // 2
    print(f"\n中截面 z={jm*DX*1000:.1f}mm 径向剖面 (i, r_mm, solid, Ts, Tf"
          + (", rad" if rad is not None else "") + (", dS" if dS is not None else "") + "):")
    for i in range(nr):
        if sol[i, jm] > 0.02:
            print(f"  {i:3d} {(i+0.5)*DX*1000:6.2f} {sol[i,jm]:5.2f} {Ts[i,jm]:7.1f} {Tf[i,jm]:7.1f}"
                  + (f" {rad[i,jm]:9.3g}" if rad is not None else "")
                  + (f" {dS[i,jm]:9.3g}" if dS is not None else ""))
    if rad is not None:
        s = sol > 0.5
        print(f"\n辐射表面格数 = {int((rad[s] > 0).sum())}  Σrad·V = "
              f"{float((rad * s * 2*np.pi*((np.arange(nr)+0.5)*DX)[:,None] * DX*DX).sum()):.4f} m²")


if __name__ == "__main__":
    main()
