"""格点级 NEE 质量恒等式审计（）。

验证 NEE 壁面重写的实数质量恒等式到底在哪一环破裂：
  写入质量 = Σ_q [feq(ρ_b, u_b)(q) + f_comp[q][nb] − feq(ρ_n, u_n)(q)]
           = ρ_b + (m_n − ρ_n)      ← 理论上 ≡ ρ_b = m_b（同缓冲同和）
跑 500 步后，对底壁行 (i,0) 与顶壁行 (i,ny−1) 逐格打印：
  m_b = Σ f_comp[wall]，ρ_b = rho[wall]，m_n = Σ f_comp[nb]，ρ_n = rho[nb]
再人工执行一次 NEE 公式，比较写入质量 vs m_b。

运行：
    .venv/Scripts/python.exe scripts/experiments/2d_force_nee_identity.py [32|64]
"""

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import taichi as ti

FP = int(sys.argv[1]) if len(sys.argv) > 1 else 64
ti.init(arch=ti.cpu, default_fp=ti.f64 if FP == 64 else ti.f32)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import BC_FLOW

NX, NY, NU, GX = 8, 25, 0.05, 3.0e-5

s = LBM2DSolver(X=NX, Y=NY, Z=1.0, dx=1.0, dt=1.0, name="ident")
s.visco[None] = NU
s.ext_f[None] = ti.Vector([GX, 0.0, 0.0])
s.init_python()
s.set_BC(0, BC_FLOW.periodic)
s.set_BC(1, BC_FLOW.periodic)
s.set_BC(2, BC_FLOW.wall)
s.set_BC(3, BC_FLOW.wall)
s.init_kernel()

for _ in range(500):
    s.step()

# 取出 NEE 生效后的状态（step 已含 NEE）
def _f2d(a):
    arr = a.to_numpy()
    return arr[:, :, 0] if arr.ndim == 3 else arr

f = np.stack([_f2d(s.f_comp[q]) for q in range(9)])   # (9, nx, ny)
rho = _f2d(s.rho)
v = s.v.to_numpy()[:, :, 0, :]
w = np.array([4/9] + [1/9]*4 + [1/36]*4)
e = np.array([[0,0],[1,0],[0,1],[-1,0],[0,-1],[1,1],[-1,1],[1,-1],[-1,-1]])

print(f"f{FP}  500 步后（NEE 已应用、sync 已跑）")
print(f"{'(i,row)':>10}{'m_b':>16}{'rho_b':>16}{'m_b-rho_b':>14}"
      f"{'m_n-rho_n':>14}{'NEE写入质量-m_b':>18}")
tot = 0.0
for row, nb in ((0, 1), (NY - 1, NY - 2)):
    for i in range(NX):
        m_b = f[:, i, row].sum()
        r_b = rho[i, row]
        m_n = f[:, i, nb].sum()
        r_n = rho[i, nb]
        # 手工 NEE：feq(ρ_b, u_b=墙上宏速度) + f_n − feq(ρ_n, u_n)
        ub = v[i, row][:2]
        un = v[i, nb][:2]
        eu_b = e @ ub
        eu_n = e @ un
        feq_b = w * r_b * (1 + 3*eu_b + 4.5*eu_b**2 - 1.5*ub@ub)
        feq_n = w * r_n * (1 + 3*eu_n + 4.5*eu_n**2 - 1.5*un@un)
        m_write = (feq_b + f[:, i, nb] - feq_n).sum()
        tot += m_write - m_b
        if i < 3 or m_write - m_b > 1e-12:
            print(f"({i},{row:>2}) {m_b:>16.12f}{r_b:>16.12f}{m_b - r_b:>14.3e}"
                  f"{m_n - r_n:>14.3e}{m_write - m_b:>18.3e}")
print(f"\nΣ(NEE写入质量 − m_b) 全部 16 个壁面格 = {tot:+.3e}")
print("注意：这是 sync 后的状态（f_comp 已是 NEE 输出）；m_b − rho_b 应≈0。")
