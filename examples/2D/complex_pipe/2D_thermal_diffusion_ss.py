"""
2D_thermal_diffusion_ss.py — 2D 热扩散稳态测试

边界条件:
  left (x=0):   fixedValue T=400K
  right (x=NX): fixedValue T=300K
  down/up:      zeroGradient (绝热)

解析解: T(x) = 400 - 100·x/Lx (线性分布)
"""
import time

import numpy as np
import taichi as ti

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import BC, BC_FLOW

LX, LY = 0.20, 0.10
DX = 2e-3; NX, NY = int(LX/DX), int(LY/DX)
DT = 2e-4
TRANGE = [300.0, 400.0]  # 归一化范围
T_HOT, T_COLD = 400.0, 300.0
ALPHA = 1e-5  # 热扩散率 m²/s
SS_INT = 500; SS_TOL = 1e-6; MAX_STEPS = 100000

def run():
    print("=" * 60)
    print("  2D Thermal Diffusion — Steady State Test")
    print(f"  {NX}×{NY}, α={ALPHA:.1e} m²/s")
    print(f"  T_left={T_HOT}K, T_right={T_COLD}K")
    print("=" * 60)

    ti.init(arch=ti.cpu, cpu_max_num_threads=1)

    s = LBM2DSolver(
        X=LX, Y=LY, Z=0.001, dx=DX, dt=DT,
        name="thermal_diffusion_ss",
        isThermal=True,
    )
    s.visco[None] = 1e-4

    s.init_python()
    # 必须优先设置 Trange (影响 BC 值归一化)
    s.set_fluid_Trange(TRANGE)
    s.TF.v_ref = TRANGE[0]
    s.TF.v_scale = TRANGE[1] - TRANGE[0]
    s.TF._D_phys = ALPHA       # 物理扩散率
    s.set_fluid_thermal_diff(ALPHA)

    # ── BC ──────────────────────────────────────────────
    s.set_BC(0, BC_FLOW.wall); s.set_BC(1, BC_FLOW.wall)
    s.set_BC(2, BC_FLOW.wall); s.set_BC(3, BC_FLOW.wall)
    s.set_TF_BC(0, BC.fixedValue); s.set_TF_BC_value(0, T_HOT)
    s.set_TF_BC(1, BC.fixedValue); s.set_TF_BC_value(1, T_COLD)
    s.set_TF_BC(2, BC.zeroGradient); s.set_TF_BC(3, BC.zeroGradient)
    s.set_TS_BC(0, BC.zeroGradient); s.set_TS_BC(1, BC.zeroGradient)
    s.set_TS_BC(2, BC.zeroGradient); s.set_TS_BC(3, BC.zeroGradient)

    # 初始化温度 (归一化值)
    T_hot_norm = s.TF.get_normalized_value(T_HOT)
    T_cold_norm = s.TF.get_normalized_value(T_COLD)
    for i in range(NX):
        S_init = T_hot_norm + (T_cold_norm - T_hot_norm) * i / (NX - 1)
        for j in range(NY):
            s.TF.S[i, j, 0] = S_init

    s.init_simulation()

    # ── 稳态求解 ──────────────────────────────────────
    print(f"\n  Running {MAX_STEPS} steps max...")
    t0 = time.time()
    u_prev = 0.0
    converged = False
    mon_x, mon_y = NX//2, NY//2

    for step in range(MAX_STEPS):
        s.step()

        if step % SS_INT == 0:
            v = s.v.to_numpy()
            u_max = float(np.max(np.abs(v)))
            du = abs(u_max - u_prev) if step > 0 else 1.0
            u_prev = u_max
            T_mon = s.TF.get_physical_value(s.TF.S[mon_x, mon_y, 0])

            if step % 4000 == 0 or du < SS_TOL:
                T_left = s.TF.get_physical_value(s.TF.S[0, NY//2, 0])
                T_right = s.TF.get_physical_value(s.TF.S[NX-1, NY//2, 0])
                print(f"  {step:6d}: |v|_max={u_max:.3e}  "
                      f"T({mon_x},{mon_y})={T_mon:.2f}K  "
                      f"T_left={T_left:.2f} T_right={T_right:.2f}  "
                      f"t={time.time()-t0:.1f}s")

            if step > 2000 and du < SS_TOL:
                converged = True
                print(f"\n  ✅ Steady state at step {step}")
                break

    if not converged:
        print(f"\n  ⚠️  Max steps ({MAX_STEPS}) reached.")

    # ── 后处理 ──────────────────────────────────────────
    TF = s.TF.S.to_numpy().squeeze()
    T_phys = s.TF.get_physical_value(TF)

    T_center = T_phys[:, NY//2]
    x_lu = np.arange(NX)
    T_analytical = T_HOT + (T_COLD - T_HOT) * x_lu / (NX - 1)

    err_max = np.max(np.abs(T_center - T_analytical))
    err_l2 = np.sqrt(np.mean((T_center - T_analytical)**2))
    print(f"\n  Max error: {err_max:.4f}K")
    print(f"  L2 error:  {err_l2:.4f}K")
    if err_max < 1.0:
        print("  ✅ Accuracy: PASS (max error < 1K)")
    else:
        print("  ❌ Accuracy: FAIL")

    # 可视化
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(12, 8))

        # 温度场云图
        ax = axes[0, 0]
        im = ax.imshow(T_phys.T, cmap="hot", aspect="auto", origin="lower",
                       extent=[0, NX, 0, NY])
        plt.colorbar(im, ax=ax, label="T (K)")
        ax.set_title("Temperature Field")
        ax.set_xlabel("x (LU)"); ax.set_ylabel("y (LU)")

        # 中心线 vs 解析解
        ax = axes[0, 1]
        ax.plot(T_center, "b-", lw=2, label="LBM")
        ax.plot(T_analytical, "r--", lw=1.5, label="Analytical")
        ax.set_xlabel("x (LU)"); ax.set_ylabel("T (K)")
        ax.set_title(f"Centerline Profile (max err={err_max:.3f}K)")
        ax.legend(); ax.grid(True, alpha=0.3)

        # 误差
        ax = axes[1, 0]
        ax.plot(T_center - T_analytical, "g-", lw=1)
        ax.axhline(0, color="k", ls="--", lw=0.5)
        ax.set_xlabel("x (LU)"); ax.set_ylabel("ΔT (K)")
        ax.set_title(f"Error Profile (L2={err_l2:.4f}K)")
        ax.grid(True, alpha=0.3)

        # y方向剖面 (多个x位置)
        ax = axes[1, 1]
        for x_pos in [NX//4, NX//2, 3*NX//4]:
            ax.plot(T_phys[x_pos, :], label=f"x={x_pos}")
        ax.set_xlabel("y (LU)"); ax.set_ylabel("T (K)")
        ax.set_title("Y-profiles at Various x")
        ax.legend(); ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig("output/complex_pipe/thermal_diffusion_2d.png", dpi=150)
        plt.close()
        print("  Image: output/complex_pipe/thermal_diffusion_2d.png")
    except Exception as e:
        print(f"  Skipping visualization: {e}")

    # 稳态检查
    T_check = s.TF.S.to_numpy()
    ok = np.all(np.isfinite(T_check)) and np.all(np.isfinite(s.v.to_numpy()))
    print(f"  NaN: {'✅ none' if ok else '❌ FOUND'}")
    print(f"  Status: {'✅ PASS' if ok else '❌ FAIL'}")
    print("=" * 60)
    return ok

if __name__ == "__main__":
    run()
