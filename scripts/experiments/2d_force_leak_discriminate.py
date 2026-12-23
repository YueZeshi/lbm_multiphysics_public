"""质量泄漏 + x-调制判别探针（）。

`2d_force_nx_drift_probe.py` 的发现：
  1. u_max 慢下漂 = **全局质量线性流失**（⟨ρ⟩ −1.2e-7/步，与幅值下漂率精确
     匹配——Guo 源项 ∝ ρ_local，幅值 ∝ ρ̄）。
  2. 固定 16k 步的 NX 依赖与力方案无关（新旧默认逐点一致），且 x-非均匀度
     随 NX 增长（NX=4: 1.3e-4 → NX=32: 1.3e-2）。

本脚本做三个判别实验：
  A. **全周期 + 均匀力（无壁面）**：质量照不照漏？
     漏 → 泄漏在力/碰撞/流送内部；不漏 → 泄漏在壁面 BC（NEE 首要嫌疑）。
  B. NX=32 通道的 x-剖面结构：u_x(x)、ρ(x) 在 y=中部的波形（波长/形状/
     时间定常性）。
  C. 壁面 BC 模型对照（NEE vs NEBB vs REGULARIZED）：质量泄漏率与 x-调制
     是否随模型消失。

运行：
    .venv/Scripts/python.exe scripts/experiments/2d_force_leak_discriminate.py [A|B|C|all]
"""

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import taichi as ti

ti.init(arch=ti.cpu, default_fp=ti.f32)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import BC_FLOW, BC_MODEL

NU, GX = 0.05, 3.0e-5
U_TH = GX * 24 * 24 / (8.0 * NU)


def build(nx, ny=25, all_periodic=False, bc_model=None):
    s = LBM2DSolver(X=nx, Y=ny, Z=1.0, dx=1.0, dt=1.0, name="leak")
    s.visco[None] = NU
    s.ext_f[None] = ti.Vector([GX, 0.0, 0.0])
    if bc_model is not None:
        s.boundary_condition_model = bc_model
    s.init_python()
    for b in (0, 1):
        s.set_BC(b, BC_FLOW.periodic)
    if all_periodic:
        s.set_BC(2, BC_FLOW.periodic)
        s.set_BC(3, BC_FLOW.periodic)
    else:
        s.set_BC(2, BC_FLOW.wall)
        s.set_BC(3, BC_FLOW.wall)
    s.init_kernel()
    return s


def exp_a():
    print("\n" + "=" * 96)
    print("A. 全周期 + 均匀力（无壁面）质量守恒：NX=4, NY=25, 40k 步")
    print("   （对照：有壁面通道的 ⟨ρ⟩ 漂移 ≈ −1.2e-7/步）")
    print("=" * 96)
    s = build(4, all_periodic=True)
    for t in range(1, 40001):
        s.step()
        if t % 5000 == 0:
            rho = s.rho.to_numpy()
            v = s.v.to_numpy()[:, :, 0, 0]
            print(f"{t:>8}  ⟨ρ⟩-1 = {rho.mean() - 1:+.4e}  "
                  f"max|ρ-1| = {np.abs(rho - 1).max():.3e}  "
                  f"⟨u_x⟩ = {v[1:-1, 1:-1].mean():+.4e}  "
                  f"(应 = g·t = {GX * t:.4e})", flush=True)


def exp_b():
    print("\n" + "=" * 96)
    print("B. NX=32 通道 x-剖面（y=12 中部）：波形 / 时间定常性（16k 与 40k 步）")
    print("=" * 96)
    s = build(32)
    for target in (16000, 40000):
        while True:
            t = getattr(s, "_probe_t", 0)
            if t >= target:
                break
            s.step()
            s._probe_t = t + 1
        v = s.v.to_numpy()[:, :, 0, 0]
        rho = s.rho.to_numpy()
        if rho.ndim == 3:
            rho = rho[:, :, 0]
        umid = v[1:-1, 12]
        rmid = rho[1:-1, 12]
        print(f"\n--- t = {target} 步（幅值比 u_max/U_th = "
              f"{np.abs(v[1:-1, 1:-1]).max() / U_TH:.5f}）---")
        print("x : " + " ".join(f"{x + 1:>7}" for x in range(31)))
        print("u : " + " ".join(f"{val:7.4f}" for val in umid * 1e3))  # mLU
        print("ρ : " + " ".join(f"{val - 1:+7.2f}" for val in rmid * 1e3))


def exp_c():
    print("\n" + "=" * 96)
    print("C. 壁面 BC 模型对照（NX=8, H=24, 16k 步）：质量泄漏 + x-调制 + 幅值比")
    print("=" * 96)
    models = [("NEE (默认)", BC_MODEL.NEE), ("NEBB", BC_MODEL.NEBB),
              ("REGULARIZED", BC_MODEL.REGULARIZED)]
    for label, model in models:
        s = build(8, bc_model=model)
        rho0 = float(s.rho.to_numpy().mean())
        for t in range(1, 16001):
            s.step()
        rho = s.rho.to_numpy()
        v = s.v.to_numpy()[:, :, 0, 0]
        ui = v[1:-1, 1:-1]
        u_max = float(np.abs(ui).max())
        x_dev = float(np.abs(ui - ui.mean(axis=0, keepdims=True)).max())
        leak = (float(rho.mean()) - rho0) / 16000
        finite = bool(np.all(np.isfinite(v)))
        print(f"{label:<14} 幅值比 = {u_max / U_TH:.5f}  "
              f"⟨ρ⟩漂移/步 = {leak:+.3e}  x-非均匀/u_max = {x_dev / u_max:.3e}  "
              f"finite = {finite}", flush=True)


def main():
    mode = (sys.argv[1] if len(sys.argv) > 1 else "all").upper()
    fns = {"A": exp_a, "B": exp_b, "C": exp_c}
    print("=" * 96)
    print("质量泄漏 + x-调制判别探针（LU, f32, guo_shift 默认）")
    print("=" * 96)
    for name, fn in fns.items():
        if mode in ("ALL", name):
            fn()
    print("\nDONE")


if __name__ == "__main__":
    main()
