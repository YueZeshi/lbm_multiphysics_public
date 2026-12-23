"""vdW 静水柱 NEE 壁面修复后收敛轨迹（）。

`_bchandler.apply_NEE_flow_face*` 的壁面 ρ 踩踏修复（墙格密度不再被邻居覆盖）
改变了静水柱的壁面行为：20k 步 u_max 0.0115（修复前 <5e-3）。本脚本量化
20k/60k/120k 的 u_max 与 ratio 轨迹，判断是「变慢的瞬态」还是「新的平台」。

运行：
    .venv/Scripts/python.exe scripts/experiments/2d_vdw_hydrostatic_trace.py
"""

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import taichi as ti

ti.init(arch=ti.cpu, default_fp=ti.f32)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import BC_FLOW, FLUID_STATE_EQUATION

G = 1.0e-3
A_LU, B_LU = 0.02, 0.05
NX, NY = 5, 64
NU = 8.0e-2


def ref_profile(r):
    def f(_y, rr):
        return -rr * G / (1.0 / (3.0 * (1.0 - B_LU * rr) ** 2) - 2.0 * A_LU * rr)
    out, y, cur = [r], 0.0, r
    for _ in range(NY - 1):
        k1 = f(y, cur)
        k2 = f(y + 0.5, cur + 0.5 * k1)
        k3 = f(y + 0.5, cur + 0.5 * k2)
        k4 = f(y + 1.0, cur + k3)
        cur += (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
        y += 1.0
        out.append(cur)
    return np.array(out)


s = LBM2DSolver(X=NX, Y=NY, dx=1.0, dt=1.0, name="vdwtrace")
s.set_viscosity(NU)
s.eos = FLUID_STATE_EQUATION.VANDERWAALS
s.set_vdw_parameters(A_LU, B_LU)
s.ext_f[None] = [0.0, -G, 0.0]
s.init_python()
s.set_BC(0, BC_FLOW.periodic)
s.set_BC(1, BC_FLOW.periodic)
s.set_BC(2, BC_FLOW.wall)
s.set_BC(3, BC_FLOW.wall)
s.init_simulation()

print(f"{'步数':>8}{'u_max':>12}{'ratio-1':>11}{'ρ_top':>10}{'ρ_bot':>10}")
for t in range(1, 120001):
    s.step()
    if t in (2000, 5000) or t % 20000 == 0:
        rho = s.rho.to_numpy()[:, :, 0]
        col = rho[NX // 2, :]
        umax = float(np.abs(s.v.to_numpy()[:NX, :, 0]).max())
        rho_mid = float(col[NY // 2])
        ref = ref_profile(rho_mid)
        y_ax = np.arange(NY, dtype=np.float64)
        half = slice(NY // 2 - 8, NY // 2 + 8)
        ratio = float(np.polyfit(y_ax[half], col[half], 1)[0]
                      / np.polyfit(y_ax[half], ref[half], 1)[0])
        print(f"{t:>8}{umax:>12.4e}{ratio - 1:>+11.4f}{col[0]:>10.5f}"
              f"{col[-1]:>10.5f}", flush=True)
print("DONE")
