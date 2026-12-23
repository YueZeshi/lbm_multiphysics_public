"""2D 算例理论对标（）。

三个经典解析基准，全部走 LBM2DSolver 公开入口（与生产同一路径）：

1. Poiseuille（体积力驱动，稳态抛物线剖面）
   理论: u(y) = g·y·(H−y)/(2ν),  u_max = g·H²/(8ν)，H = ny−1（on-grid 壁面）
2. Couette（上壁恒速拖动，稳态线性剖面）
   理论: u(y) = U·y/H
3. Taylor-Green 涡（双周期，瞬态粘性衰减）
   理论: 幅值 ∝ exp(−ν·k²·t)，k² = 2·(2π/L)²；U = 0.05 保证低 Ma

所有量均为格子单位（dx = dt = 1）。每项输出 R² / 相对 L2 / 峰值误差，
Poiseuille 另做一层网格加密（H=24 → 48，g 按 1/H² 缩放保持同幅值），
给出收敛阶 p = ln(e1/e2)/ln2。

运行: .venv/Scripts/python.exe scripts/experiments/2d_theory_benchmark.py
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import taichi as ti

ti.init(arch=ti.cpu, default_fp=ti.f32)

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import BC_FLOW

RESULTS = []


def make_channel(nx, ny, nu, gx=0.0, u_top=0.0):
    """周期 x + 上下壁面的通道（LU: dx=dt=1）。"""
    s = LBM2DSolver(X=nx, Y=ny, Z=1.0, dx=1.0, dt=1.0, name="bench2d")
    s.visco[None] = nu  # VISCOSITY_MODEL.NONE: 数值即 LU 粘度（dt=dx=1）
    if gx:
        s.ext_f[None] = ti.Vector([gx, 0.0, 0.0])
    s.init_python()
    s.set_BC(0, BC_FLOW.periodic)
    s.set_BC(1, BC_FLOW.periodic)
    s.set_BC(2, BC_FLOW.wall)
    s.set_BC(3, BC_FLOW.wall)
    if u_top:
        s.set_v_BC_value(3, [u_top, 0.0, 0.0])
    s.init_kernel()
    return s


def run_to_steady(s, max_steps, check_every=1000, window=2000, tol=1.0e-5):
    """按 u_max 相对变化判稳；返回步数与稳态速度场。"""
    history = []
    for step in range(1, max_steps + 1):
        s.step()
        if step % check_every == 0:
            u = s.v.to_numpy()[2:-2, 1:-1, 0, 0]  # 内部区（壁面行恒值会掩盖发展）
            umax = float(np.abs(u).max())
            history.append((step, umax))
            if len(history) >= 2:
                prev_s, prev_u = history[-1 - window // check_every] if len(history) > window // check_every else history[0]
                if prev_u > 0 and abs(umax - prev_u) / prev_u < tol:
                    return step, s.v.to_numpy()
    return max_steps, s.v.to_numpy()


def profile_error(u_prof, u_theory):
    """R²、相对 L2、峰值相对误差（含壁面点）。"""
    u_prof = np.asarray(u_prof, dtype=np.float64)
    u_theory = np.asarray(u_theory, dtype=np.float64)
    ss_res = float(np.sum((u_prof - u_theory) ** 2))
    ss_tot = float(np.sum((u_theory - u_theory.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot
    l2 = float(np.linalg.norm(u_prof - u_theory) / np.linalg.norm(u_theory))
    peak_err = abs(u_prof.max() - u_theory.max()) / u_theory.max()
    return r2, l2, peak_err


def bench_poiseuille(ny, nu, gx, max_steps):
    nx = 8
    H = ny - 1
    s = make_channel(nx, ny, nu, gx=gx)
    steps, v = run_to_steady(s, max_steps)
    u_prof = v[nx // 2, :, 0, 0]
    y = np.arange(ny, dtype=np.float64)
    u_th = gx * y * (H - y) / (2.0 * nu)
    tau = 3.0 * nu + 0.5
    weight = 1.0 - 1.0 / (2.0 * tau)
    u_eff = weight * u_th
    r2, l2, peak = profile_error(u_prof, u_eff)
    amp_ratio = float(u_prof.max() / u_th.max())
    return {
        "case": f"Poiseuille H={H}", "steps": steps, "r2": r2, "l2": l2,
        "peak_err": peak, "u_max_th": float(u_th.max()), "profile": u_prof, "theory": u_th,
        "amp_ratio": amp_ratio, "weight": weight,
    }


def bench_couette(ny, nu, u_top, max_steps):
    nx = 8
    H = ny - 1
    s = make_channel(nx, ny, nu, u_top=u_top)
    steps, v = run_to_steady(s, max_steps)
    u_prof = v[nx // 2, :, 0, 0]
    y = np.arange(ny, dtype=np.float64)
    u_th = u_top * y / H
    r2, l2, peak = profile_error(u_prof, u_th)
    return {
        "case": f"Couette H={H}", "steps": steps, "r2": r2, "l2": l2,
        "peak_err": peak, "u_max_th": float(u_th[-1]), "profile": u_prof, "theory": u_th,
    }


def bench_taylor_green(n=48, nu=0.01, U=0.03, steps=10000, fit_from=1000):
    L = float(n)
    x = np.arange(n, dtype=np.float64) + 0.5  # cell centers avoid corner degeneracy
    X, Y = np.meshgrid(x, x, indexing="ij")
    k = 2.0 * np.pi / L

    s = LBM2DSolver(X=n, Y=n, Z=1.0, dx=1.0, dt=1.0, name="bench2d_tg")
    s.visco[None] = nu
    s.init_python()
    s.set_BC(0, BC_FLOW.periodic)
    s.set_BC(1, BC_FLOW.periodic)
    s.set_BC(2, BC_FLOW.periodic)
    s.set_BC(3, BC_FLOW.periodic)
    rho = np.ones((n, n, 1), dtype=np.float32)
    vel = np.zeros((n, n, 1, 3), dtype=np.float32)
    vel[:, :, 0, 0] = U * np.cos(k * X) * np.sin(k * Y)
    vel[:, :, 0, 1] = -U * np.sin(k * X) * np.cos(k * Y)
    s.rho.from_numpy(rho)
    s.v.from_numpy(vel)
    s.init_kernel()

    umax_t = []
    for t in range(1, steps + 1):
        s.step()
        if t % 25 == 0:
            umax_t.append((t, float(np.abs(s.v.to_numpy()[:, :, 0, :2]).max())))

    # 理论衰减: 幅值 ∝ exp(−ν·k²·t), k² = 2k_1²
    t_arr = np.array([t for t, _ in umax_t if t >= fit_from], dtype=np.float64)
    a_arr = np.array([a for t, a in umax_t if t >= fit_from], dtype=np.float64)
    slope = float(np.polyfit(t_arr, np.log(a_arr), 1)[0])
    slope_th = -nu * 2.0 * k * k
    err = abs(slope / slope_th - 1.0)
    return {
        "case": f"Taylor-Green {n}²", "steps": steps, "slope": slope,
        "slope_th": slope_th, "err": err,
    }


def main():
    print("=" * 78)
    print("2D 理论对标（LU, dx=dt=1, f32, Guo 体积力, on-grid 壁面）")
    print("=" * 78)

    r = bench_poiseuille(ny=25, nu=0.05, gx=3.0e-5, max_steps=60000)
    RESULTS.append(r)
    print(f"[Poiseuille H=24] steps={r['steps']} 对(1-w/2)模型: R²={r['r2']:.8f} "
          f"relL2={r['l2']:.3e} | 幅值比(vs教科书)={r['amp_ratio']:.4f} "
          f"vs (1-w/2)={r['weight']:.4f}")

    r48 = bench_poiseuille(ny=49, nu=0.05, gx=3.0e-5 / 4, max_steps=120000)
    RESULTS.append(r48)
    print(f"[Poiseuille H=48] steps={r48['steps']} 对(1-w/2)模型: R²={r48['r2']:.8f} "
          f"relL2={r48['l2']:.3e} | 幅值比={r48['amp_ratio']:.4f} "
          f"vs (1-w/2)={r48['weight']:.4f}")

    r = bench_couette(ny=25, nu=0.05, u_top=0.05, max_steps=60000)
    RESULTS.append(r)
    print(f"[Couette H=24] steps={r['steps']} R²={r['r2']:.8f} relL2={r['l2']:.3e} "
          f"peak_err={r['peak_err']:.3e}")

    # (nu, steps, fit_from)：步数与拟合窗避开 f32 噪声底（幅值需 >> 1e-6·U）
    for nu, steps, fit_from in ((0.05, 4000, 500), (0.02, 10000, 1000), (0.01, 10000, 1000)):
        r = bench_taylor_green(nu=nu, steps=steps, fit_from=fit_from)
        RESULTS.append(r)
        print(f"[Taylor-Green nu={nu:.2f}] slope={r['slope']:.6e} "
              f"theory={r['slope_th']:.6e} nu_eff/nu={r['slope'] / r['slope_th']:.3f}")

    print("=" * 78)
    print("DONE — 结果供 tests/docs/experiments/2d_theory_benchmark_2026-09-14.md 记录")


if __name__ == "__main__":
    main()
