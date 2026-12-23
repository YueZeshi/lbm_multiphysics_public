"""VTS 帧速度场读数：多孔颗粒内部是否真的被 Darcy 阻力堵住（u≈0）。

动机：688 K 诊断腿的固相最热点不在受辐射的赤道表面，而在**底部极点轴线附近**
（i=0..3, j=10, Ts=611 K > 赤道表面 562 K）。若颗粒内部仍有贯通气流，则入口 688 K
热空气直接对流入孔隙气→经换热打进固相，等价于在颗粒内部体积放热——与
「中心探针比 OF 早到 +1.5× 时间尺度」的读数一致。

用法：python scripts/experiments/ax_vts_flow_probe.py <file.vts> [z_center_mm]
"""
import sys

import numpy as np
import pyvista as pv

DX = 5e-4
R_PART = 0.0127
Z_C = 0.017


def main():
    path = sys.argv[1]
    z_c = (float(sys.argv[2]) if len(sys.argv) > 2 else Z_C * 1000) / 1000.0
    g = pv.read(path)
    nr, nz, _ = g.dimensions
    npts = nr * nz

    def a(k, nc=1):
        v = np.asarray(g.point_data[k]).reshape(npts, nc)  # 行=点序，列=分量
        grids = [v[:, c].reshape((nr, nz), order="F") for c in range(nc)]
        return grids[0] if nc == 1 else np.stack(grids, axis=-1)

    u = a("velocity", 3)
    sol = a("solid")
    Tf = a("Tf")
    spd = np.sqrt((u ** 2).sum(axis=-1))
    jm = int(round(z_c / DX))
    zmid = 0.0
    print(f"{path}\n{nr}x{nz}  |u| 场：全域最大 {spd.max():.4f} LU")
    inside = sol > 0.5
    print(f"  颗粒内 (solid>0.5, {int(inside.sum())} 格): |u| 均值 {spd[inside].mean():.5f}  "
          f"最大 {spd[inside].max():.5f}")
    print(f"  颗粒外 ({int((~inside).sum())} 格): |u| 均值 {spd[~inside].mean():.5f}  "
          f"最大 {spd[~inside].max():.5f}")
    ur = u[..., 0]
    uz = u[..., 1]  # vts 的 (x,y) = (r, z_ax)，第三分量恒 0（回转体截面）
    print(f"\n中截面 z={jm*DX*1000:.1f}mm  (i, r_mm, solid, |u|, u_r, u_z, Tf):")
    for i in range(0, nr, 2):
        rr = (i + 0.5) * DX
        print(f"  {i:3d} {rr*1000:6.2f} {sol[i,jm]:.2f} {spd[i,jm]:.5f} "
              f"{ur[i,jm]:+.5f} {uz[i,jm]:+.5f} {Tf[i,jm]:7.1f}")
    print("\n轴线列 i=0  (j, z_mm, solid, |u|, u_z, Tf):")
    for j in range(0, nz, 4):
        print(f"  {j:3d} {j*DX*1000:6.1f} {sol[0,j]:.2f} {spd[0,j]:.5f} {uz[0,j]:+.5f} {Tf[0,j]:7.1f}")
    # 极点/赤道对比：沿 z 穿过颗粒中心的 |u| 与沿赤道面的 |u|
    print("\n颗粒内部沿 z（i=0 与 i=10）|u| 的分层均值：")
    for lo, hi in ((0, 9), (9, 18), (18, 27), (27, 36), (36, 46), (46, 58), (58, nz)):
        sel = inside[:, lo:hi]
        if sel.any():
            print(f"  j∈[{lo:2d},{hi:2d}) z∈[{lo*DX*1000:5.1f},{hi*DX*1000:5.1f})mm  "
                  f"|u|_in = {spd[:, lo:hi][sel].mean():.5f}  Tf_in = {Tf[:, lo:hi][sel].mean():6.1f}")


if __name__ == "__main__":
    main()
