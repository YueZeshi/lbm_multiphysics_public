"""NEE 壁面幅值残差的 H 收敛阶探针（）。

`` 的残留：NEE 壁面通道幅值比 0.99524
（NEBB 1.00007 精确）。假设：残差来自 NEE 的一阶非平衡外推（fneq 取自邻居
一格），壁面剪切带 O(Δx) 偏差 ⇒ 幅值亏损应随 H 加密按 ~2× 衰减。
若证实，则 Guo 式二阶外推（2·fneq₁ − fneq₂）是优化路线。

跑 H=24 与 H=48（g ∝ 1/H² 保持 u_max/Ma 不变），各到 14×τ_relax，
NEE 与 NEBB 双腿对照。

运行：
    .venv/Scripts/python.exe scripts/experiments/2d_nee_wall_h_convergence.py
"""

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import taichi as ti

ti.init(arch=ti.cpu, default_fp=ti.f32)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import BC_FLOW, BC_MODEL

NU, GX0 = 0.05, 3.0e-5


def run(ny, model, steps, second_order=False):
    nx = 4
    g = GX0 * (24.0 / (ny - 1)) ** 2
    s = LBM2DSolver(X=nx, Y=ny, Z=1.0, dx=1.0, dt=1.0, name="hconv")
    s.visco[None] = NU
    s.ext_f[None] = ti.Vector([g, 0.0, 0.0])
    s.boundary_condition_model = model
    if second_order:
        s.set_nee_wall_second_order(True)
    s.init_python()
    s.set_BC(0, BC_FLOW.periodic)
    s.set_BC(1, BC_FLOW.periodic)
    s.set_BC(2, BC_FLOW.wall)
    s.set_BC(3, BC_FLOW.wall)
    s.init_kernel()
    for _ in range(steps):
        s.step()
    v = s.v.to_numpy()[:, :, 0, 0]
    u_max = float(np.abs(v[1:-1, 1:-1]).max())
    u_th = g * (ny - 1) ** 2 / (8.0 * NU)
    rho = s.rho.to_numpy()
    leak = float(rho.mean() - 1.0)
    return u_max / u_th, leak


print("=" * 84)
print("NEE 壁面幅值残差 H 收敛阶（ν=0.05, 14×τ_relax, f32）")
print("=" * 84)
print(f"{'H':>5}{'模型':>22}{'步数':>9}{'幅值比':>12}{'deficit':>12}{'⟨ρ⟩-1':>12}")
for ny in (25, 49):
    H = ny - 1
    tau_relax = H * H / (NU * np.pi**2)
    steps = int(14 * tau_relax)
    for label, model, so in (("NEE", BC_MODEL.NEE, False),
                             ("NEE 二阶外推", BC_MODEL.NEE, True),
                             ("NEBB", BC_MODEL.NEBB, False)):
        ratio, leak = run(ny, model, steps, so)
        print(f"{H:>5}{label:>22}{steps:>9}{ratio:>12.5f}"
              f"{1 - ratio:>+12.5f}{leak:>+12.3e}", flush=True)
print("\n判读：二阶外推若把 H=24 的 deficit 从 −4.8e-3 压到机器级 ⇒ 一阶闭合误差")
print("      证实、二阶为 NEE 壁面优化路线；NEBB 为对照。")
