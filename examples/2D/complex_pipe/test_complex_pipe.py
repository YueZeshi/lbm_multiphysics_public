"""
test_complex_pipe.py — 复杂管道 LBM 稳态测试

测试几何：
  1. 入口段 (w=30)
  2. 收缩段 (w=30→20)
  3. 细窄管道 (w=20)
  4. 腔体/膨胀段 (w=20→60) — 急扩腔
  5. 环形截面 (w=60, 中心固塞 10) — 环腔
  6. 第二次收缩 (w=60→30)
  7. 出口段 (w=30)

共：变直径 + 腔体 + 环形 = 三种复杂特征同管
"""

import time

import numpy as np
import taichi as ti

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import BC_FLOW, ForceModel

# ═══════════════════════════════════════════════════════════════════
# 物理参数
# ═══════════════════════════════════════════════════════════════════
LX, LY = 0.30, 0.12   # 物理尺寸 (m)
DX = 1e-3              # 网格间距
NX, NY = int(LX / DX), int(LY / DX)  # 300 × 120
DT = 1e-4              # 时间步长 (s)

# 流动参数
VISCOSITY = 1e-4       # 运动粘度 (m²/s)
BODY_FORCE = 5e-5      # 体积力 (GPA 格式)

# 稳态检测
SS_CHECK_INTERVAL = 200  # 每隔多少步检查
SS_VEL_TOL = 1e-6       # 速度稳态容差 (LU)
SS_MAX_STEPS = 30000    # 最大步数

# ═══════════════════════════════════════════════════════════════════
# 几何定义 (所有坐标单位为格点数)
# ═══════════════════════════════════════════════════════════════════

def build_pipe_geometry(nx, ny):
    """
    构建复杂管道固体mask (v2 — 改进版).

    几何布局:
    - 1. 入口段:     x=[0,   50],  y=[45, 75]   (w=31, 50 cells)
    - 2. 收缩段:     x=[50,  65],  y=45→50, 75→70  (线性, 15 cells)
    - 3. 细窄管道:   x=[65, 145],  y=[50, 70]   (w=21, **80 cells** — 原40)
    - 4. 腔体:       x=[145,185],  y=[30, 90]   (w=61, 入口3-cell圆角)
    - 5. 环形段:     x=[185,245],  y=[30, 90],  中央固塞 y=[55,65] (60 cells)
    - 6. 收缩2:      x=[245,260],  y=30→45, 90→75  (线性, 15 cells)
    - 7. 出口段:     x=[260,300],  y=[45, 75]   (w=31, 40 cells)
    """
    solid = np.ones((nx, ny, 1), dtype=np.float32)

    # 1) 入口段
    solid[0:51, 45:76, 0] = 0.0

    # 2) 收缩段 (线性过渡, 15 cells)
    for x in range(50, 66):
        t = (x - 50) / 15.0
        y_bot = int(45 + t * (50 - 45))
        y_top = int(75 + t * (70 - 75))
        solid[x, y_bot: y_top + 1, 0] = 0.0

    # 3) 细窄管道 (80 cells)
    solid[65:146, 50:71, 0] = 0.0

    # 4) 腔体 — 入口处加 3-cell 圆角 (避免 90° 锐边)
    for x in range(145, 186):
        if x < 148:
            t = (x - 145) / 3.0
            y_bot = int(50 + t * (30 - 50))
            y_top = int(70 + t * (90 - 70))
        else:
            y_bot, y_top = 30, 90
        solid[x, y_bot: y_top + 1, 0] = 0.0

    # 5) 环形段 + 中央固塞 (60 cells)
    solid[185:246, 30:91, 0] = 0.0
    solid[185:246, 55:66, 0] = 1.0
    # 固塞端部加圆角
    for dx_off in range(1, 4):
        y_up = 65 + dx_off
        y_down = 55 - dx_off
        if y_up < ny and y_down >= 0:
            solid[185:246, y_up, 0] = 1.0
            solid[185:246, y_down, 0] = 1.0

    # 6) 收缩段2 (线性过渡, 15 cells)
    for x in range(245, 261):
        t = (x - 245) / 15.0
        y_bot = int(30 + t * (45 - 30))
        y_top = int(90 + t * (75 - 90))
        solid[x, y_bot: y_top + 1, 0] = 0.0

    # 7) 出口段
    solid[260:nx, 45:76, 0] = 0.0

    return solid


# ═══════════════════════════════════════════════════════════════════
# 可视化辅助
# ═══════════════════════════════════════════════════════════════════
def plot_geometry(solid, path="complex_pipe_geometry.png"):
    """绘制几何和速度场."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), gridspec_kw={"height_ratios": [1, 3]})

    # 上图: 几何示意图
    ax = axes[0]
    ax.imshow(solid.T, cmap="gray_r", aspect="auto", origin="lower",
              extent=[0, NX, 0, NY])
    ax.set_xlabel("x (lattice)")
    ax.set_ylabel("y (lattice)")
    ax.set_title("Complex Pipe Geometry (white = fluid, black = solid)")
    ax.set_xlim(0, NX)
    ax.set_ylim(0, NY)

    # 标注各个区域
    labels = [
        (30, 90, "Inlet\nw=30", "green"),
        (70, 110, "Contr.", "orange"),
        (100, 110, "Narrow\nw=20", "orange"),
        (160, 105, "Cavity\nw=60", "red"),
        (220, 105, "Annular\ncore Ø10", "purple"),
        (250, 110, "Contr.", "orange"),
        (280, 90, "Outlet\nw=30", "green"),
    ]
    for x, y, text, color in labels:
        ax.annotate(text, (x, y), fontsize=7, ha="center", color=color,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=color, alpha=0.7))

    # 下图: 留待速度场
    ax2 = axes[1]
    ax2.set_xlabel("x (lattice)")
    ax2.set_ylabel("y (lattice)")
    ax2.set_title("Velocity Magnitude (lattice units)")
    ax2.set_xlim(0, NX)
    ax2.set_ylim(0, NY)

    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Geometry saved to {path}")


def plot_velocity_field(v_np, solid, path="complex_pipe_velocity.png"):
    """绘制速度场."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    vmag = np.sqrt(v_np[..., 0]**2 + v_np[..., 1]**2 + v_np[..., 2]**2).squeeze()
    # 固态区域设为 NaN (白色)
    vmag_plot = vmag.copy()
    mask = solid.squeeze() > 0.5
    vmag_plot[mask] = np.nan

    fig, axes = plt.subplots(3, 1, figsize=(14, 10),
                             gridspec_kw={"height_ratios": [1, 3, 1]})

    # 上图: 几何
    ax = axes[0]
    ax.imshow(solid.squeeze().T, cmap="gray_r", aspect="auto", origin="lower",
              extent=[0, NX, 0, NY])
    ax.set_title("Geometry (white = fluid)")
    ax.set_ylabel("y")

    # 中图: 速度幅值
    ax2 = axes[1]
    im = ax2.imshow(vmag_plot.T, cmap="viridis", aspect="auto", origin="lower",
                    extent=[0, NX, 0, NY])
    plt.colorbar(im, ax=ax2, label="|v| (LU)")
    ax2.set_title("Velocity Magnitude")
    ax2.set_ylabel("y")

    # 下: 轴线速度剖面 (y=NY//2)
    ax3 = axes[2]
    center_vx = v_np[:, NY // 2, 0, 0]
    ax3.plot(center_vx, "b-", label="vx at y=mid")
    ax3.set_xlabel("x (lattice)")
    ax3.set_ylabel("vx (LU)")
    ax3.set_title("Centerline Velocity Profile")
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Velocity field saved to {path}")


def plot_velocity_profiles(v_np, solid, path="complex_pipe_profiles.png"):
    """绘制多个截面的速度剖面."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sections = {
        "Inlet (x=30)": 30,
        "Contraction (x=70)": 70,
        "Narrow (x=100)": 100,
        "Cavity (x=160)": 160,
        "Annular (x=220)": 220,
        "Outlet (x=280)": 280,
    }

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()

    for ax, (name, x) in zip(axes, sections.items()):
        vx_profile = v_np[x, :, 0, 0]
        solid_profile = solid[x, :, 0]

        # 绘制速度剖面
        ax.plot(vx_profile, np.arange(NY), "b-", label="vx")
        # 标记固体区域
        y_solid = np.where(solid_profile > 0.5)[0]
        if len(y_solid) > 0:
            ax.axvspan(-0.001, 0.001, 0, 0, alpha=0)
            for ys in y_solid:
                ax.axhspan(ys - 0.5, ys + 0.5, alpha=0.3, color="gray")
        ax.set_xlabel("vx (LU)")
        ax.set_ylabel("y")
        ax.set_title(f"{name} (x={x})")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Profiles saved to {path}")


# ═══════════════════════════════════════════════════════════════════
# 主测试
# ═══════════════════════════════════════════════════════════════════
def test_complex_pipe():
    """复杂管道稳态 LBM 模拟."""
    print("=" * 60)
    print("  复杂管道 LBM 稳态测试")
    print(f"  域: {LX:.2f}m × {LY:.2f}m  ({NX}×{NY} 格点)")
    print(f"  dx={DX:.1e}m, dt={DT:.1e}s")
    print(f"  ν={VISCOSITY:.1e} m²/s, F={BODY_FORCE:.1e}")
    print("=" * 60)

    # ── 1. 创建求解器 ──────────────────────────────────────────────
    ti.init(arch=ti.cpu, cpu_max_num_threads=1)

    s = LBM2DSolver(
        X=LX, Y=LY, Z=0.001,
        dx=DX, dt=DT,
        name="complex_pipe",
    )
    s.visco[None] = VISCOSITY
    s.ext_f[None] = ti.Vector([BODY_FORCE, 0.0, 0.0])
    s.force_term_model = ForceModel.GUO

    print("\n[1/5] Setting boundary conditions...")
    s.init_python()
    s.set_BC(0, BC_FLOW.periodic)  # left
    s.set_BC(1, BC_FLOW.periodic)  # right
    s.set_BC(2, BC_FLOW.wall)      # down
    s.set_BC(3, BC_FLOW.wall)      # up

    # ── 2. 设置固体几何 ────────────────────────────────────────────
    print("[2/5] Building complex pipe geometry...")
    solid = build_pipe_geometry(NX, NY)
    s.set_solid_density(solid)

    n_fluid = int(np.sum(solid < 0.5))
    n_solid = int(np.sum(solid > 0.5))
    total = NX * NY
    print(f"   流体格点: {n_fluid} ({100*n_fluid/total:.1f}%)")
    print(f"   固体格点: {n_solid} ({100*n_solid/total:.1f}%)")

    # ── 3. 初始化 ──────────────────────────────────────────────────
    print("[3/5] Initializing simulation...")
    s.init_simulation()
    s.init_kernel()

    # ── 4. 稳态模拟 ────────────────────────────────────────────────
    print("[4/5] Running steady-state simulation...")
    print(f"   容差: velocity Δ < {SS_VEL_TOL:.0e}")
    print(f"   最大步数: {SS_MAX_STEPS}")
    print()

    t_start = time.time()
    u_max_prev = 0.0
    converged = False
    step_info_interval = 1000

    for step in range(SS_MAX_STEPS):
        s.step()

        # 稳态检测
        if step % SS_CHECK_INTERVAL == 0:
            u_max = s.get_max_v()
            delta_u = abs(u_max - u_max_prev) if step > 0 else 1.0
            u_max_prev = u_max

            if step % step_info_interval == 0 or delta_u < SS_VEL_TOL * 10:
                elapsed = time.time() - t_start
                v_np = s.v.to_numpy()
                vx_center = float(v_np[NX // 2, NY // 2, 0, 0])
                print(f"  step={step:6d}  |v|_max={u_max:.3e}  "
                      f"Δv={delta_u:.1e}  "
                      f"vx_center={vx_center:.3e}  "
                      f"t={elapsed:.1f}s")

            if step > 0 and delta_u < SS_VEL_TOL:
                converged = True
                elapsed = time.time() - t_start
                print(f"\n  ✅ Steady state reached at step {step} "
                      f"(t={step * DT:.4f}s)")
                print(f"     u_max = {u_max:.6e}")
                print(f"     Δu    = {delta_u:.1e}")
                print(f"     Wall time: {elapsed:.1f}s")
                break

    if not converged:
        elapsed = time.time() - t_start
        print(f"\n  ⚠️ Max steps ({SS_MAX_STEPS}) reached without convergence.")
        print(f"     Final u_max = {u_max_prev:.6e}")
        print(f"     Wall time: {elapsed:.1f}s")

    # ── 5. 后处理和可视化 ─────────────────────────────────────────
    print("\n[5/5] Post-processing and visualization...")

    v_np = s.v.to_numpy()

    # 计算全场最大速度
    vmag = np.sqrt(v_np[..., 0]**2 + v_np[..., 1]**2 + v_np[..., 2]**2)
    # 屏蔽固体
    mask_solid = solid.squeeze() > 0.5
    vmag_fluid = vmag.copy().squeeze()
    vmag_fluid[mask_solid] = 0.0

    u_max_global = np.max(vmag_fluid)
    vx_max = np.max(np.abs(v_np[..., 0]))
    print(f"  max |v|     = {u_max_global:.6e}")
    print(f"  max |vx|    = {vx_max:.6e}")

    # 各截面流量
    print("\n  ── 各截面流量 (∫ vx dy) ──")
    sections = {"Inlet x=30": 30, "Contr x=70": 70, "Narrow x=100": 100,
                "Cavity x=160": 160, "Annular x=220": 220, "Outlet x=280": 280}
    flow_rates = {}
    for name, x in sections.items():
        vx_slice = v_np[x, :, 0, 0]
        solid_slice = solid[x, :, 0]
        flow = np.sum(vx_slice[solid_slice < 0.5]) * DX
        flow_rates[name] = flow
        print(f"    {name:20s}: Q = {flow:.4e}")

    if len(set(flow_rates.values())) > 1:
        flows = list(flow_rates.values())
        max_q, min_q = max(flows), min(flows)
        print(f"\n  📊 流量守恒: Q_max/Q_min = {max_q/min_q if min_q > 0 else np.inf:.3f}")
        var = np.std(flows) / np.mean(flows) if np.mean(flows) > 0 else np.inf
        print(f"              CV = {var:.3f} (理想=0)")

    # 绘图
    plot_velocity_field(v_np, solid, "complex_pipe_velocity.png")
    plot_velocity_profiles(v_np, solid, "complex_pipe_profiles.png")

    # 稳定性检查
    print("\n  ── 稳定性检查 ──")
    if np.all(np.isfinite(v_np)):
        print("  ✅ 速度场无 NaN")
    else:
        n_nan = np.sum(~np.isfinite(v_np))
        print(f"  ❌ 速度场发现 {n_nan} 个 NaN/Inf!")

    if np.all(v_np[..., 0] < 1.0):
        print(f"  ✅ 速度 < 1.0 (最大 vx = {np.max(np.abs(v_np[..., 0])):.4e})")
    else:
        print(f"  ⚠️ 存在超音速区域 (vx = {np.max(np.abs(v_np[..., 0])):.4e})")

    rho_np = s.rho.to_numpy()
    rho_min, rho_max = np.min(rho_np), np.max(rho_np)
    print(f"  ρ range: [{rho_min:.4f}, {rho_max:.4f}]")
    if rho_min > 0 and rho_max < 2.0:
        print("  ✅ 密度在合理范围 (0 < ρ < 2)")
    else:
        print("  ⚠️ 密度范围异常!")

    Re = u_max_global * LX / VISCOSITY
    print(f"\n  Re ≈ {Re:.1f} (基于 max|v| × Lx/ν)")

    print("\n" + "=" * 60)
    print("  测试完成")
    print("=" * 60)

    return converged


if __name__ == "__main__":
    test_complex_pipe()
