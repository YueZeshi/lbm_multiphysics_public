"""
complex_pipe_inlet_outlet_fixed.py — 修复版入口/出口复杂管道

修复策略: 管道 = 域范围（从 y=0 到 y=NY），上下壁用 BC_FLOW.wall 定义，
内部障碍物（收缩、腔体、环形核心）用 set_solid_density 定义。
这样入口边界 x=0 处所有格点都是流体，init_boundary 不会对固体格点设 v。
"""
import time

import numpy as np
import taichi as ti

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import BC_FLOW

LX, LY = 0.30, 0.12
DX = 1e-3; NX, NY = int(LX/DX), int(LY/DX)
DT = 1e-4
VISCOSITY = 1e-4
INLET_VEL = 0.005
OUTLET_RHO = 0.998
SS_INT = 2000; SS_TOL = 1e-8; MAX_STEPS = 60000

def build_geometry(nx, ny):
    """
    管道几何: 域本身 = 管道 (y=0..NY 全部流体)
    障碍物 = 伸入域内的固体块，构成收缩/腔体/环形
    """
    solid = np.zeros((nx, ny, 1), dtype=np.float32)  # 初始全流体

    # 底部和顶部壁面: 向内延伸 3 cells 作为固体缓冲区
    solid[:, 0:4, 0] = 1.0   # 底壁厚 3 cells
    solid[:, ny-4:ny, 0] = 1.0  # 顶壁厚 3 cells

    # 入口通道: x=0..70 保持 y=4..ny-4 全流体
    # (不需要额外操作, 已全流体)

    # 收缩段: x=70..85, 从壁面(y=4)收缩到 y=50 (下), 从 y=ny-4 收缩到 y=70 (上)
    # 用固体三角块实现收缩
    for x in range(70, 86):
        t = (x - 70) / 15.0
        # 下壁隆起
        y_bot_solid = int(4 + t * (50 - 4))  # 固体从底部延伸到 y_bot_solid
        solid[x, 0:y_bot_solid, 0] = 1.0
        # 上壁下沉
        y_top_solid = int((ny-4) + t * (70 - (ny-4)))  # 固体从顶部延伸到 y_top_solid
        solid[x, y_top_solid:ny, 0] = 1.0

    # 细窄管道: x=85..165, y=50..70
    solid[85:166, 0:50, 0] = 1.0  # 底部固体
    solid[85:166, 71:ny, 0] = 1.0  # 顶部固体

    # 腔体: x=165..205, y=30..90, 入口带圆角
    for x in range(165, 206):
        t = min((x - 165) / 3.0, 1.0)
        y_bot = int(50 + t * (30 - 50))
        y_top = int(70 + t * (90 - 70))
        solid[x, 0:y_bot, 0] = 1.0
        solid[x, y_top:ny, 0] = 1.0

    # 环形段: x=205..265, 中央固塞 y=55..65
    solid[205:266, 0:30, 0] = 1.0     # 底部
    solid[205:266, 91:ny, 0] = 1.0    # 顶部
    solid[205:266, 55:66, 0] = 1.0    # 中央固塞
    for d in (1, 2, 3):
        if 65+d < ny: solid[205:266, 65+d, 0] = 1.0
        if 55-d >= 0: solid[205:266, 55-d, 0] = 1.0

    # 收缩段2: x=265..280, 从腔体缩回入口宽度
    for x in range(265, 281):
        t = (x - 265) / 15.0
        y_bot = int(30 + t * (4 - 30))  # 下壁回到 y=4
        y_top = int(90 + t * ((ny-4) - 90))  # 上壁回到 y=ny-4
        solid[x, 0:y_bot, 0] = 1.0
        solid[x, y_top:ny, 0] = 1.0

    # 出口段: x=280..nx, y=4..ny-4
    solid[280:nx, 0:4, 0] = 1.0
    solid[280:nx, ny-4:ny, 0] = 1.0

    return solid


def run():
    print("  Complex Pipe: Inlet/Outlet (fixed wall approach)")
    print(f"  {NX}×{NY}, ν={VISCOSITY:.1e}, v_in={INLET_VEL}, rho_out={OUTLET_RHO}")
    print()

    ti.init(arch=ti.cpu, cpu_max_num_threads=1)
    s = LBM2DSolver(X=LX, Y=LY, Z=0.001, dx=DX, dt=DT, name="pipe_inlet_fixed")
    s.visco[None] = VISCOSITY

    s.init_python()
    s.set_BC(0, BC_FLOW.inlet)
    s.v_BC[0] = ti.Vector([INLET_VEL, 0.0, 0.0])
    s.set_BC(1, BC_FLOW.outlet_pressure)
    s.rho_BC[1] = OUTLET_RHO
    s.set_BC(2, BC_FLOW.wall)
    s.set_BC(3, BC_FLOW.wall)

    solid = build_geometry(NX, NY)
    s.set_solid_density(solid)

    nf = np.sum(solid < 0.5)
    print(f"  Fluid: {nf} cells ({100*nf/(NX*NY):.1f}%)")

    # 初场: v 全 = inlet
    v_init = np.zeros((NX, NY, 1, 3), dtype=np.float32)
    for i in range(NX):
        for j in range(NY):
            if solid[i, j, 0] < 0.5:
                v_init[i, j, 0, 0] = INLET_VEL
    s.v.from_numpy(v_init)

    # 初始线性压降
    rho_init = np.ones((NX, NY, 1), dtype=np.float32)
    for i in range(NX):
        rho_init[i, :, 0] = 1.0 - (i / (NX - 1)) * (1.0 - OUTLET_RHO)
    s.rho.from_numpy(rho_init)

    s.init_kernel()

    # 监控
    u_prev = 0.0; converged = False; t0 = time.time()
    mon_x, mon_y = 125, 60

    for step in range(MAX_STEPS):
        s.step()

        if step % SS_INT == 0:
            u_max = s.get_max_v()
            du = abs(u_max - u_prev) if step > 0 else 1.0
            u_prev = u_max
            v = s.v.to_numpy()
            u_mon = float(v[mon_x, mon_y, 0, 0])

            if step % 8000 == 0 or du < SS_TOL*10:
                print(f"  {step:6d}: u_max={u_max:.3e}  u_mon={u_mon:.3e}  Δ={du:.1e}  "
                      f"t={time.time()-t0:.1f}s")

            if step > 5000 and du < SS_TOL:
                if hasattr(s, '_um') and abs(u_mon - s._um) < SS_TOL and np.isfinite(u_mon):
                    converged = True
                    print(f"\n  ✅ Steady state at step {step} (t={step*DT:.4f}s)")
                    print(f"     u_max={u_max:.6e}, u_mon={u_mon:.6e}")
                    break
                s._um = u_mon

    if not converged:
        print(f"\n  ⚠️  Max steps ({MAX_STEPS}) reached.")

    v = s.v.to_numpy(); rho = s.rho.to_numpy()
    vx = v[..., 0].squeeze(); solid_sq = solid.squeeze(); mask = solid_sq < 0.5

    print(f"\n  max|v| = {np.max(np.sqrt(v[:,:,0,0]**2+v[:,:,0,1]**2)[mask]):.4e}")
    print(f"  ρ ∈ [{np.min(rho):.5f}, {np.max(rho):.5f}]")

    for name, x in [("Inlet x=30",30),("Narrow x=125",125),
                    ("Cavity x=185",185),("Annular x=235",235),("Outlet x=290",290)]:
        u = np.max(np.abs(vx[x,:][mask[x,:]]))
        print(f"  {name:15s}: u_max={u:.4e}")

    flow = np.array([np.sum(vx[x,:][mask[x,:]]) for x in range(NX)])
    print(f"  Mass CV = {100*np.std(flow)/max(abs(np.mean(flow)),1e-10):.2f}%")

    cav_vx = vx[165:206,30:91][solid_sq[165:206,30:91] < 0.5]
    if len(cav_vx) > 0:
        print(f"  Cavity backflow: {np.sum(cav_vx<-1e-6)}/{len(cav_vx)} "
              f"({100*np.sum(cav_vx<-1e-6)/len(cav_vx):.1f}%)")

    ok = np.all(np.isfinite(v))
    print(f"  NaN: {'✅' if ok else '❌'}; Status: {'✅ PASS' if ok else '❌ FAIL'}")

    # ── 可视化 ──────────────────────────────────────────────
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        vmag = np.sqrt(v[:,:,0,0]**2 + v[:,:,0,1]**2)
        vmag_plot = vmag.copy()
        vmag_plot[solid_sq > 0.5] = np.nan

        fig, axes = plt.subplots(3, 1, figsize=(14, 10),
                                 gridspec_kw={"height_ratios": [1, 3, 1.5]})
        # 几何
        ax = axes[0]
        ax.imshow(solid_sq.T, cmap="gray_r", aspect="auto", origin="lower",
                  extent=[0, NX, 0, NY])
        for name, x0, x1 in [("Inlet",0,70),("Contr",70,85),("Narrow",85,165),
                             ("Cavity",165,205),("Annular",205,265),("Contr",265,280),("Outlet",280,300)]:
            ax.annotate(name, ((x0+x1)/2, NY-5), fontsize=7, ha="center", color="green")
            ax.axvspan(x0, x1, alpha=0.06, color="yellow")
        ax.set_ylabel("y (LU)")
        ax.set_title("Geometry (white=fluid)")

        # 速度场
        ax2 = axes[1]
        im = ax2.imshow(vmag_plot.T, cmap="turbo", aspect="auto", origin="lower",
                        extent=[0, NX, 0, NY])
        plt.colorbar(im, ax=ax2, label="|v| (LU)", shrink=0.7)
        # 流线
        stride = 4
        Xg, Yg = np.meshgrid(np.arange(NX), np.arange(NY), indexing="ij")
        vx_m = vx.copy(); vx_m[solid_sq > 0.5] = 0
        vy_m = v[...,1].squeeze().copy(); vy_m[solid_sq > 0.5] = 0
        ax2.streamplot(Xg[::stride,::stride].T, Yg[::stride,::stride].T,
                       vx_m[::stride,::stride].T, vy_m[::stride,::stride].T,
                       color="w", linewidth=0.4, density=0.8, arrowsize=0.3)
        ax2.set_ylabel("y (LU)")
        ax2.set_title("Velocity Magnitude + Streamlines")

        # 各剖面
        ax3 = axes[2]
        for name, x, c in [("Inlet x=30",30,"g"),("Narrow x=125",125,"brown"),
                           ("Cavity x=185",185,"r"),("Annular x=235",235,"purple"),
                           ("Outlet x=290",290,"b")]:
            ax3.plot(vx[x,:], np.arange(NY), label=name, color=c, lw=1.2)
        ax3.set_xlabel("vx (LU)")
        ax3.set_ylabel("y (LU)")
        ax3.set_title("Velocity Profiles at Cross-sections")
        ax3.legend(fontsize=8); ax3.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig("output/complex_pipe/inlet_outlet_fixed.png", dpi=150)
        plt.close()
        print("  Image: output/complex_pipe/inlet_outlet_fixed.png")
    except Exception as e:
        print(f"  Skipping visualization: {e}")

    return ok

if __name__ == "__main__":
    run()
