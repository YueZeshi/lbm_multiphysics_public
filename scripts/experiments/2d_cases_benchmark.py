"""2D 经典算例对标集（）：圆柱绕流 / 顶盖驱动 / 扩散 / 多孔渗流 / 热解冒烟。

用法（每个子命令独立跑，避免单进程 Tichi 状态串扰）：
    .venv/Scripts/python.exe scripts/experiments/2d_cases_benchmark.py diffusion
    .venv/Scripts/python.exe scripts/experiments/2d_cases_benchmark.py darcy
    .venv/Scripts/python.exe scripts/experiments/2d_cases_benchmark.py cavity    # ~15 min
    .venv/Scripts/python.exe scripts/experiments/2d_cases_benchmark.py cylinder  # ~20 min
    .venv/Scripts/python.exe scripts/experiments/2d_cases_benchmark.py pyrolysis # 冒烟
"""

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import taichi as ti

ti.init(arch=ti.cpu, default_fp=ti.f32)

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import BC_FLOW


# ── 1. 扩散：高斯斑方差增长 vs σ²(t) = σ0² + 2Dt ────────────────────
def case_diffusion(n=48, D=0.01, steps=1500):
    s = LBM2DSolver(X=n, Y=n, Z=1.0, dx=1.0, dt=1.0, name="case_diff", isThermal=True)
    s.init_python()
    for b in range(4):
        s.set_BC(b, BC_FLOW.periodic)
    s.set_fluid_thermal_diff(D)
    # 初值必须在 init_kernel 之前写入：_init_fluid_scalar_g 从当时的 TF.S
    # 播种 g_comp，之后 macro 恢复会覆盖 TF.S（晚写会被抹掉）
    x = np.arange(n, dtype=np.float64) + 0.5
    X, Y = np.meshgrid(x, x, indexing="ij")
    sigma0 = 3.0
    blob = np.exp(-((X - n / 2) ** 2 + (Y - n / 2) ** 2) / (2 * sigma0**2))
    s.init_field(s.TF.S, blob.astype(np.float32)[..., None])
    s.init_kernel()

    cx, cy = n / 2.0, n / 2.0
    t_arr, sig2 = [0], [sigma0**2]
    for t in range(1, steps + 1):
        s.step()
        if t % 100 == 0:
            f = s.TF.S.to_numpy().astype(np.float64)[..., 0]
            m = f.sum()
            xx = (X - cx) ** 2 + (Y - cy) ** 2
            sig2.append(float((f * xx).sum() / m))
            t_arr.append(t)
    t_arr = np.array(t_arr, dtype=np.float64)
    sig2 = np.array(sig2, dtype=np.float64)
    slope = np.polyfit(t_arr, sig2, 1)[0]  # σ²(t) = σ0² + 2D·t
    D_meas = slope / 4.0  # 追踪量为 σx²+σy²（二维和方差），斜率 = 4D
    print(f"[扩散] D设定={D:.5f}  D实测(σ²斜率/4)={D_meas:.5f}  比值={D_meas / D:.4f}")
    return D_meas / D


# ── 2. 多孔 Darcy 渗流：终端速度 vs u = g/(ε·ν·dc) ──────────────────
def case_darcy(nx=8, ny=25, nu=0.05, dc=1.0, s_frac=0.5, gx=1.0e-4, steps=8000):
    s = LBM2DSolver(X=nx, Y=ny, Z=1.0, dx=1.0, dt=1.0, name="case_darcy", isPoro=True)
    s.visco[None] = nu
    s.ext_f[None] = ti.Vector([gx, 0.0, 0.0])
    solid = np.full((nx, ny, 1), s_frac, dtype=np.float32)  # 0<solid<1 → 多孔格
    s.init_python()
    s.init_field(s.solid, solid)
    for b in (0, 1):
        s.set_BC(b, BC_FLOW.periodic)
    for b in (2, 3):
        s.set_BC(b, BC_FLOW.wall)
    s.set_poro_Darcy(solid, dc)  # coefDarcy 场 = dc·dx²·s
    s.init_kernel()

    for _ in range(steps):
        s.step()
    u = s.v.to_numpy()[:, :, 0, 0]
    u_meas = float(u[1:-1, 1:-1].mean())
    # 稳态动量平衡: g = eps·ν·(dc·s_frac)·u  （eps = 1 − solid = s_frac）
    u_th = gx / (s_frac * nu * dc * s_frac)
    print(f"[Darcy] u实测={u_meas:.3e}  u理论=g/(eps·ν·dc·s)={u_th:.3e}  比值={u_meas / u_th:.4f}")
    return u_meas / u_th


# ── 3. 顶盖驱动腔（Re=100，Ghia et al. 1982 基准表）──────────────────
# Ghia, Ghia & Shin (1982), JCP 48(3), Table I：u 沿竖直几何中线，Re=100 列。
# （ 勘误：旧表为打乱损坏版——中点 u 写成 0（真值 −0.20581）、
#   多行 y/u 错位；据此算出的 max|Δu| 无效。权威源：原文 Table I，
#   转录自 gist.github.com/ivan-pi/3e9326d18a366ffe6a8e5bfda6353219）
GHIA_RE100 = (  # (y, u) 沿竖直中线，y 自下壁起，u 以顶盖速度归一
    [(0.0000, 0.00000), (0.0547, -0.03717), (0.0625, -0.04192), (0.0703, -0.04775),
     (0.1016, -0.06434), (0.1719, -0.10150), (0.2813, -0.15662), (0.4531, -0.21090),
     (0.5000, -0.20581), (0.6172, -0.13641), (0.7344, 0.00332), (0.8516, 0.23151),
     (0.9531, 0.68717), (0.9609, 0.73722), (0.9688, 0.78871), (0.9766, 0.84123),
     (1.0000, 1.00000)]
)


def case_cavity(n=101, U=0.1, steps=100000):
    """Re = U·L/ν = 100；方腔边长 n LU（dx=1），顶盖拖动。"""
    nu = U * n / 100.0  # L = n LU
    s = LBM2DSolver(X=n, Y=n, Z=1.0, dx=1.0, dt=1.0, name="case_cavity")
    s.visco[None] = nu
    s.init_python()
    s.set_BC(0, BC_FLOW.wall)
    s.set_BC(1, BC_FLOW.wall)
    s.set_BC(2, BC_FLOW.wall)
    s.set_BC(3, BC_FLOW.wall)
    s.set_v_BC_value(3, [U, 0.0, 0.0])  # 顶盖
    s.init_kernel()
    snap = None
    for t in range(1, steps + 1):
        s.step()
        if t == steps // 2:
            snap = s.v.to_numpy()[:, :, 0, 0].copy()
    v = s.v.to_numpy()[:, :, 0, :2]
    if snap is not None:
        d = float(np.abs(s.v.to_numpy()[:, :, 0, 0] - snap).max())
        print(f"  发展检查：后半程 u 绝对变化 max={d:.2e}（<1e-3 视为稳态）")
    u_prof = v[n // 2, :, 0] / U          # 竖直中线 u(y)/U，y 从下壁起
    ys = (np.arange(n) + 0.5) / n         # 格点 → [0,1] 归一坐标
    ghia_y = np.array([p[0] for p in GHIA_RE100])
    ghia_u = np.array([p[1] for p in GHIA_RE100])
    interp = np.interp(ghia_y, ys, u_prof)
    err = np.abs(interp - ghia_u)
    print(f"[顶盖驱动 Re=100, {n}²] 竖直中线 u(y) 对 Ghia 表：max|Δu|={err.max():.4f}  "
          f"mean|Δu|={err.mean():.4f}  （粗网格容差内应 <0.05）")
    print("  profile:", np.array2string(u_prof[::10], precision=3))
    return float(err.max())


# ── 4. 圆柱绕流（Re=100，Strouhal FFT）──────────────────────────────
def case_cylinder(nx=400, ny=200, D=20, U=0.1, steps=22000, t_dev=10000):
    nu = U * D / 100.0  # Re=100；阻塞比 D/ny = 10%
    s = LBM2DSolver(X=nx, Y=ny, Z=1.0, dx=1.0, dt=1.0, name="case_cyl")
    s.visco[None] = nu
    s.init_python()
    s.set_BC(0, BC_FLOW.inlet)
    s.set_v_BC_value(0, [U, 0.0, 0.0])
    s.set_BC(1, BC_FLOW.outlet)
    s.set_rho_BC_value(1, 1.0)
    for b in (2, 3):
        s.set_BC(b, BC_FLOW.periodic)
    # 圆柱掩膜（二值圆盘，圆心距入口 4D，y 居中）
    cx, cy = 4 * D + 2.0, ny / 2.0
    xx = np.arange(nx, dtype=np.float64) + 0.5
    yy = np.arange(ny, dtype=np.float64) + 0.5
    X, Y = np.meshgrid(xx, yy, indexing="ij")
    solid = ((X - cx) ** 2 + (Y - cy) ** 2 <= (D / 2.0) ** 2).astype(np.float32)[..., None]
    s.init_field(s.solid, solid)
    s.init_kernel()

    probe = (4 * D + 2 + 2 * D, ny // 2)  # 圆柱下游 2D 处
    vy_t = []
    for t in range(1, steps + 1):
        s.step()
        if t > t_dev:
            vy_t.append(float(s.v.to_numpy()[probe[0], probe[1], 0, 1]))
    sig = np.asarray(vy_t)
    # 去趋势：减去滑动均值（窗口 ~ 一个预期涡脱周期），抑制发展期漂移
    win = max(2, int(0.165 * D / U * 2))
    kernel = np.ones(win) / win
    trend = np.convolve(sig, kernel, mode="same")
    sig = sig - trend
    fft = np.abs(np.fft.rfft(sig))
    freqs = np.fft.rfftfreq(len(sig), d=1.0)
    st_all = freqs * D / U
    band = (st_all >= 0.10) & (st_all <= 0.30)
    order = np.argsort(fft[1:])[::-1][:5] + 1
    print("  top-5 spectral peaks (f, St, |A|):")
    for o in order:
        print(f"    f={freqs[o]:.5f}  St={st_all[o]:.4f}  |A|={fft[o]:.3e}")
    if not np.any(band) or fft[band].max() <= 0:
        print("[圆柱绕流] St 频带 [0.10, 0.30] 内无显著峰——涡脱未建立或被掩盖")
        return 0.0
    peak = freqs[band][np.argmax(fft[band])]
    st = peak * D / U
    print(f"[圆柱绕流 Re=100, {nx}×{ny}, D={D}] St(频带内主峰)={st:.4f}  "
          f"文献 0.164-0.166（Re=100）")
    return st


# ── 5. 热解冒烟（化学场有限性 + 组分方向）────────────────────────────
def case_pyrolysis(steps=100):
    s = LBM2DSolver(
        X=0.003, Y=0.003, Z=0.001, dx=0.001, dt=1e-5,
        name="case_pyro", isThermal=True, isChemical=True, isPoro=True,
    )
    s.visco[None] = 0.01
    s.set_specie("Wood", Fix=True, molemass=1.0)
    s.set_specie("Char", Fix=True, molemass=1.0)
    s.set_specie("N2", Fix=False, molemass=1.0)
    s.set_inert_specie("N2")
    s.init_simulation()
    s.init_kernel()
    for _ in range(steps):
        s.step()
    wood = s.species[0].S.to_numpy()
    char = s.species[1].S.to_numpy()
    ok = np.all(np.isfinite(wood)) and np.all(np.isfinite(char))
    decayed = wood.mean() < 1.0  # Wood 初始 S=1（归一），反应启动后应下降
    print(f"[热解冒烟 {steps} 步] finite={ok}  Wood均值={wood.mean():.5f} (衰减中: {decayed})  "
          f"Char均值={char.mean():.5f}")
    print("       完整验证见 park_v6_calibration_report / pyrolysis_thick_particle_2d_ax_3d_2026-10")


if __name__ == "__main__":
    case = sys.argv[1] if len(sys.argv) > 1 else "all"
    if case in ("diffusion", "all"):
        case_diffusion()
    if case in ("darcy", "all"):
        case_darcy()
    if case in ("cavity", "all"):
        case_cavity()
    if case in ("cylinder", "all"):
        case_cylinder()
    if case in ("pyrolysis", "all"):
        case_pyrolysis()
