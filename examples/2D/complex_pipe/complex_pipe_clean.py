"""
complex_pipe_clean.py — 复杂管道最终版: 周期边界 + 体积力驱动

BC: left/right = periodic, down/up = wall
Driving: Guo body force F=5e-5

几何 (v2 改进版):
  入口缓冲  | 收缩  | 细管(80cell) | 腔体 | 环形 | 收缩  | 出口缓冲
  x=10..70  | 70..85| 85..165     |165..205|205..265|265..280|280..300

这是适合此 benchmark 的 BC — 模拟无限长周期管道的流动。
"""

import time

import numpy as np
import taichi as ti

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import BC_FLOW, ForceModel

LX, LY = 0.30, 0.12
DX = 1e-3; NX, NY = int(LX/DX), int(LY/DX)
DT = 1e-4
VISCOSITY = 1e-4
BODY_FORCE = 5e-5
SS_INT = 500; SS_TOL = 1e-7; MAX_STEPS = 60000

def build_geometry(nx, ny):
    solid = np.ones((nx, ny, 1), dtype=np.float32)
    # 入口段: x=0..70, y=45..75 (周期边界需要 x=0 有流体)
    solid[0:71, 45:76, 0] = 0.0
    for x in range(70, 86):
        t = (x - 70) / 15.0
        solid[x, int(45+t*(50-45)):int(75+t*(70-75))+1, 0] = 0.0
    solid[85:166, 50:71, 0] = 0.0
    for x in range(165, 206):
        yb = int(50 + min((x-165)/3.0, 1.0)*(30-50))
        yt = int(70 + min((x-165)/3.0, 1.0)*(90-70))
        solid[x, yb:yt+1, 0] = 0.0
    solid[205:266, 30:91, 0] = 0.0
    solid[205:266, 55:66, 0] = 1.0
    for d in range(1, 4):
        if 65+d < ny: solid[205:266, 65+d, 0] = 1.0
        if 55-d >= 0: solid[205:266, 55-d, 0] = 1.0
    for x in range(265, 281):
        t = (x - 265) / 15.0
        solid[x, int(30+t*(45-30)):int(90+t*(75-90))+1, 0] = 0.0
    # 出口段: 延伸至 nx-1 (周期边界)
    solid[280:nx, 45:76, 0] = 0.0
    return solid

def run():
    print("  Periodic BC + body force — Complex pipe flow")
    print(f"  {NX}×{NY}, ν={VISCOSITY:.1e}, F={BODY_FORCE:.1e}")
    print()

    ti.init(arch=ti.cpu, cpu_max_num_threads=1)
    s = LBM2DSolver(X=LX, Y=LY, Z=0.001, dx=DX, dt=DT, name="pipe_final")
    s.visco[None] = VISCOSITY
    s.ext_f[None] = ti.Vector([BODY_FORCE, 0.0, 0.0])
    s.force_term_model = ForceModel.GUO

    s.init_python()
    s.set_BC(0, BC_FLOW.periodic)
    s.set_BC(1, BC_FLOW.periodic)
    s.set_BC(2, BC_FLOW.wall)
    s.set_BC(3, BC_FLOW.wall)

    solid = build_geometry(NX, NY)
    s.set_solid_density(solid)
    s.init_simulation()

    nf = np.sum(solid < 0.5)
    print(f"  Fluid cells: {nf} ({100*nf/(NX*NY):.1f}%)")

    # 收敛监控
    u_prev = 0.0
    converged = False
    t0 = time.time()

    for step in range(MAX_STEPS):
        s.step()

        if step % SS_INT == 0:
            u_max = s.get_max_v()
            du = abs(u_max - u_prev) if step > 0 else 1.0
            u_prev = u_max

            if step % 4000 == 0 or du < SS_TOL:
                v = s.v.to_numpy()
                vx = v[..., 0].squeeze()
                flow = np.sum(vx[solid.squeeze() < 0.5])
                print(f"  {step:6d}: u_max={u_max:.3e}  Δ={du:.1e}  "
                      f"Q={flow:.2e}  t={time.time()-t0:.1f}s")

            if step > 2000 and du < SS_TOL:
                converged = True
                print(f"\n  ✅ Steady state at step {step} (t={step*DT:.4f}s)")
                print(f"     u_max = {u_max:.6e}")
                break

    if not converged:
        print(f"\n  ⚠️ Max steps ({MAX_STEPS}) without convergence.")
        print(f"     Final Δ = {du:.1e}")

    v = s.v.to_numpy()
    rho = s.rho.to_numpy()
    vx, solid_sq = v[..., 0].squeeze(), solid.squeeze()
    mask = solid_sq < 0.5

    print("\n  Final:")
    print(f"  max|v| = {np.max(np.sqrt(v[...,0]**2+v[...,1]**2)[mask]):.4e}")
    print(f"  ρ ∈ [{np.min(rho):.4f}, {np.max(rho):.4f}]")

    # 入口剖面
    prof = vx[12, :][mask[12, :]]
    if len(prof) > 0:
        print(f"  Inlet x=12: u_avg={np.mean(prof):.4e}, u_max={np.max(prof):.4e}")

    # 各段最大速度
    for name, x in [("Inlet",30),("Narrow entry",85),("Narrow mid",125),
                    ("Narrow exit",165),("Cavity",185),("Annular",235),("Outlet",290)]:
        u = np.max(np.abs(vx[x, :][mask[x, :]]))
        print(f"  {name:15s} x={x}: u_max={u:.4e}")

    # 流量守恒
    flow = np.array([np.sum(vx[x,:][mask[x,:]]) for x in range(NX)])
    print(f"  Mass CV = {100*np.std(flow)/max(abs(np.mean(flow)),1e-10):.2f}%")

    # 腔体回流
    cav_vx_neg = np.sum(vx[165:206,30:91][solid_sq[165:206,30:91] < 0.5] < -1e-6)
    cav_fluid = np.sum(solid_sq[165:206,30:91] < 0.5)
    print(f"  Cavity backflow: {cav_vx_neg}/{cav_fluid} cells ({100*cav_vx_neg/cav_fluid:.1f}%)")

    ok = np.all(np.isfinite(v))
    print(f"  NaN: {'✅ none' if ok else '❌ FOUND'}")
    print(f"  Status: {'✅ PASS' if ok else '❌ FAIL'}")
    print()

    # Save
    np.savez("output/complex_pipe/results_periodic.npz",
             v=v, rho=rho, solid=solid, nx=NX, ny=NY, step=s.tLattice)

if __name__ == "__main__":
    run()
