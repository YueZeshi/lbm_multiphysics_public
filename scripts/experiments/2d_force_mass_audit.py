"""分步质量审计：一个 time step 内质量在哪一子步丢失（）。

前序判别（`2d_force_leak_discriminate.py`）：质量泄漏是 NEE 壁面专属
（NEBB/无壁面均只有 +7e-9/步本底，NEE 壁面 −1.2~-1.6e-7/步），且 f64 同样
泄漏（确定性、非舍入）。但静态分析显示 NEE 壁面重写实数质量守恒
（ρ_b + (m_n − ρ_n) ≡ ρ_b，m_n 与 ρ_n 是同一缓冲的同一个和）。

本脚本在子步级埋点（stream → macro → BC → sync 后各测一次总质量），
f32/f64 各跑一遍，直接看质量在哪一步掉。

运行：
    .venv/Scripts/python.exe scripts/experiments/2d_force_mass_audit.py [32|64]
"""

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import taichi as ti

FP = int(sys.argv[1]) if len(sys.argv) > 1 else 32
ti.init(arch=ti.cpu, default_fp=ti.f64 if FP == 64 else ti.f32)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import BC_FLOW

NX, NY, NU, GX = 8, 25, 0.05, 3.0e-5


def build():
    s = LBM2DSolver(X=NX, Y=NY, Z=1.0, dx=1.0, dt=1.0, name="audit")
    s.visco[None] = NU
    s.ext_f[None] = ti.Vector([GX, 0.0, 0.0])
    s.init_python()
    s.set_BC(0, BC_FLOW.periodic)
    s.set_BC(1, BC_FLOW.periodic)
    s.set_BC(2, BC_FLOW.wall)
    s.set_BC(3, BC_FLOW.wall)
    s.init_kernel()
    return s


def total_mass(s):
    return float(np.sum(s.rho.to_numpy(), dtype=np.float64))


def main():
    print("=" * 88)
    print(f"分步质量审计（f{FP}）：NEE 壁面通道 NX={NX} NY={NY}，每 500 步打印")
    print("=" * 88)
    s = build()
    m0 = total_mass(s)
    print(f"初始总质量 = {m0:.10e}")
    prev = m0
    for t in range(1, 5001):
        # 手动展开 _step_ab 的流场部分（isothermal 无标量分支）
        s._update_step_bcs()
        if True:
            s.flow.ab_step_fluid()
            # F_comp 是输出缓冲，rho 还是旧值——流送子步无独立质量读数，跳过
        s.flow.ab_macro_flow()
        m_macro = total_mass(s)
        # 拆开 apply_boundary_model 的两半
        (s.flow.LBM if hasattr(s.flow.LBM, "_apply_boundary_NEE") else s.flow)._apply_boundary_NEE(
            s.flow.LBM._buf_f, s.flow.LBM._buf_f)
        m_bc = total_mass(s)
        s.flow.sync_macro_from_f(s.flow.LBM._buf_f)
        m_sync = total_mass(s)
        # 剩余步骤：无温度/化学/IBM → 只有时间推进
        d_macro = m_macro - prev
        d_bc = m_bc - m_macro
        d_sync = m_sync - m_bc
        if t % 500 == 0 or t <= 3:
            print(f"t={t:>5}  Δ(stream→macro) = {d_macro:+.3e}  "
                  f"Δ(NEE) = {d_bc:+.3e}  Δ(sync) = {d_sync:+.3e}  "
                  f"总质量 = {m_sync:.10e}  (Δ/步累计 {float((m_sync - m0) / t):+.3e})",
                  flush=True)
        prev = m_sync
        # 时间推进（等价 step() 的尾段）
        s.t[None] += s.dt
        s.tLattice += 1
    print("\nDONE")


if __name__ == "__main__":
    main()
