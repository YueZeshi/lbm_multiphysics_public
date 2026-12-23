"""2D 体积力幅值残余归因（，v2）。

前置结论（`2d_force_momentum_gold.py`，牛顿第二定律黄金判据）：
`guo_shift=True`（ 起默认，教科书完整 Guo）下**动量注入精确等于 g**
（斜率/g = 1.00000，5 位有效数字）。⇒ Poiseuille 稳态幅值残余的 2.1% **不可能**
来自力注入，只可能来自三者之一：

  A. 收敛不足      —— 既有基准用 tol=1e-5/window=2000，可能根本没到稳态
  B. 网格离散      —— 二阶离散误差应随 H 加密按 4× 衰减
  C. Ma² 可压缩    —— 应随 g 递减按 g² 衰减

v1 用「相对变化 < tol」判稳，在 f32 噪声底附近不可靠（tol=1e-7 触发不了，
会跑满 max_steps）。v2 改为**固定步数**：按 τ_relax = H²/(νπ²) 的倍数走，
并回报「最后一段窗口的相对漂移」作为是否真到稳态的证据。

运行：
    .venv/Scripts/python.exe scripts/experiments/2d_force_residual_attribution.py conv
    .venv/Scripts/python.exe scripts/experiments/2d_force_residual_attribution.py ma
    .venv/Scripts/python.exe scripts/experiments/2d_force_residual_attribution.py h
    .venv/Scripts/python.exe scripts/experiments/2d_force_residual_attribution.py all
"""

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import taichi as ti

# f32 下观察到幅值比以 ~1.15e-7/步 线性漂移，恰近 f32 机器 eps(1.19e-7)，
# 疑为舍入偏置累积。ATTR_FP=64 换 f64 跑同一组实验做判别。
FP = int(os.environ.get("ATTR_FP", "32"))
ti.init(arch=ti.cpu, default_fp=ti.f64 if FP == 64 else ti.f32)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import BC_FLOW

NX = 4  # 流动沿 x 均匀；x 方向只需够周期回卷，取 4 把成本降到最低


def build(ny, nu, gx):
    s = LBM2DSolver(X=NX, Y=ny, Z=1.0, dx=1.0, dt=1.0, name="attr2d")
    s.visco[None] = nu
    if gx:
        s.ext_f[None] = ti.Vector([gx, 0.0, 0.0])
    s.init_python()
    s.set_BC(0, BC_FLOW.periodic)
    s.set_BC(1, BC_FLOW.periodic)
    s.set_BC(2, BC_FLOW.wall)
    s.set_BC(3, BC_FLOW.wall)
    s.init_kernel()
    return s


def tau_relax(ny, nu):
    H = ny - 1
    return H * H / (nu * np.pi**2)


def amplitude_ratio(ny, nu, gx, steps=0, trace_every=0):
    """跑到固定步数，返回 (幅值比, 轨迹, 末段相对漂移)。"""
    H = ny - 1
    s = build(ny, nu, gx)
    trace = []
    u_last = None
    u_prev = None
    for t in range(1, steps + 1):
        s.step()
        if trace_every and t % trace_every == 0:
            umax = float(np.abs(s.v.to_numpy()[1:-1, 1:-1, 0, 0]).max())
            trace.append((t, umax))
            u_prev = u_last
            u_last = umax
    umax = float(np.abs(s.v.to_numpy()[1:-1, 1:-1, 0, 0]).max())
    u_th = gx * H * H / (8.0 * nu)
    drift = (abs(u_last - u_prev) / u_prev) if (u_prev and u_prev > 0) else float("nan")
    return umax / u_th, trace, drift


def scan_conv():
    print("\n" + "=" * 100)
    print("A. 收敛轨迹：H=24, nu=0.05, g=3e-5, 全权重默认 —— u_max 是否还在往上爬？")
    print(f"   (tau_relax = {tau_relax(25, 0.05):.0f} 步；跑到 120×tau_relax)")
    print("=" * 100)
    ratio, trace, _ = amplitude_ratio(25, 0.05, 3e-5, steps=140000,
                                       trace_every=2000)
    print(f"{'步数':>9}{'步数/tau_relax':>16}{'u_max':>14}{'幅值比':>12}")
    for t, u in trace:
        if t % 10000 == 0 or t <= 20000:
            print(f"{t:>9}{t / tau_relax(25, 0.05):>16.1f}{u:>14.6e}"
                  f"{u / (3e-5 * 24 * 24 / (8 * 0.05)):>12.5f}", flush=True)
    print(f"\n末值幅值比 = {ratio:.5f}")
    return ratio


def scan_ma():
    print("\n" + "=" * 100)
    print("B. Ma 扫描：H=24, nu=0.05, 全权重默认，g 递减 10× —— Ma² 项应 ∝ g²")
    print(f"   步数固定 60×tau_relax = {60 * tau_relax(25, 0.05):.0f}")
    print("=" * 100)
    steps = int(60 * tau_relax(25, 0.05))
    print(f"{'g':>12}{'u_max_th':>13}{'幅值比':>12}{'deficit':>12}"
          f"{'deficit/g²':>14}{'末段漂移':>12}")
    for gx in (3.0e-5, 3.0e-6, 3.0e-7):
        ratio, _, drift = amplitude_ratio(25, 0.05, gx, steps)
        u_th = gx * 576 / (8 * 0.05)
        print(f"{gx:>12.1e}{u_th:>13.6e}{ratio:>12.5f}{1 - ratio:>+12.5f}"
              f"{(1 - ratio) / gx**2:>14.4e}{drift:>12.2e}", flush=True)
    return None


def scan_h():
    print("\n" + "=" * 100)
    print("C. H 扫描：nu=0.05, g ∝ 1/H²（u_max/Ma 恒定），全权重默认")
    print("   步数固定 60×tau_relax")
    print("=" * 100)
    print(f"{'H':>5}{'g':>12}{'步数':>10}{'幅值比':>12}{'deficit':>12}"
          f"{'末段漂移':>12}")
    rows = []
    for ny in (25, 49, 97):
        H = ny - 1
        gx = 3.0e-5 * (24.0 / H) ** 2
        steps = int(60 * tau_relax(ny, 0.05))
        ratio, _, drift = amplitude_ratio(ny, 0.05, gx, steps)
        rows.append((H, ratio))
        print(f"{H:>5}{gx:>12.3e}{steps:>10}{ratio:>12.5f}"
              f"{1 - ratio:>+12.5f}{drift:>12.2e}", flush=True)
    print("\n收敛阶（deficit 比值，二阶离散应 ≈ 4）")
    for (h1, r1), (h2, r2) in zip(rows, rows[1:]):
        d1, d2 = 1 - r1, 1 - r2
        p = np.log(abs(d1) / abs(d2)) / np.log(2.0) if d2 else float("nan")
        print(f"  H={h1}→{h2}: {d1:+.5f} → {d2:+.5f}   p={p:.2f}")
    return rows


MODES = {"conv": scan_conv, "ma": scan_ma, "h": scan_h}


def main():
    mode = (sys.argv[1] if len(sys.argv) > 1 else "all").lower()
    print("=" * 100)
    print(f"2D 体积力幅值残余归因 v2（LU, dx=dt=1, default_fp=f{FP}, on-grid 壁面, 固定步数）")
    print("=" * 100)
    for name, fn in MODES.items():
        if mode in ("all", name):
            fn()
    print("\nDONE")


if __name__ == "__main__":
    main()
