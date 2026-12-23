"""负布居钳制 = 3D 标量质量虚增的机理判决探针（§28 / 台账 A11）。

已测：AB 物种 blob +7.9988 %、**AB 热标量 TF blob +6.325 %**（同一条 D3Q7
管线）⇒ 缺陷通用、不限物种路径。共同签名：step1/2 精确守恒、step3 起长、
~8 步饱和；均匀初值 0 %；D=0（ω→1.8 钳）+17.5 %；SLBM 不长。

假说：D3Q7 松弛率 ω = 1/(4D_lu+0.5) 在 D_lu<0.125 时 >1（过松弛），陡峭
梯度下某些格的**零阶矩 Σ_q g_q 变负**；碰撞的平衡幅值被钳非负
（物种 `S_raw_eq = ti.max(raw_S, 0.0)`，_evolution.py:1327；热
`TF.S = ti.min(ti.max(Tf,0),1)`，:874/1703）⇒ 每步把这些负质量**抬回 0**
= 向域内注入质量。饱和 = 场平滑到再无负零阶矩。

判据（假说成立则满足）：
  ΔM_step ≈ ω · (该步 Σ_q g<0 的格的负质量总量) 的累计，且
  负格只在前 ~8 步出现（与饱和同步）。
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TI_CPU_MULTI_THREAD", "0")

import numpy as np
import taichi as ti

from LBM.LBM3D import LBM3DSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

N = 12
D_LU = 0.05
OMEGA = 1.0 / (4.0 * D_LU + 0.5)


def _maps(scalar):
    return sum(g.to_numpy().astype(np.float64) for g in scalar.g_comp)


def _report(tag, scalar, m_prev, m_now):
    tot = _maps(scalar)
    neg = tot[tot < 0.0]
    print(f"[{tag}] Σg={tot.sum():.9f} ΔM={tot.sum() - m_prev:+.9f} "
          f"negcells={neg.size:4d} negmass={neg.sum():+.9f} "
          f"ω·|neg|={OMEGA * abs(neg.sum()):.9f} "
          f"min={tot.min():+.6f} max={tot.max():.6f}")


def _tf_leg():
    ti.init(arch=ti.cpu, default_fp=ti.f64, log_level=ti.ERROR)
    s = LBM3DSolver(float(N), float(N), float(N), 1.0, 1.0, "negclamp_tf",
                    isThermal=True, isChemical=False,
                    streaming_model=STREAMING_MODEL.AB,
                    collision_model=COLLISION_MODEL.BGK)
    for face in range(6):
        s.set_BC(face, BC_FLOW.periodic)
    s.visco[None] = 0.05
    s.set_fluid_thermal_diff(D_LU)
    s.set_fluid_Trange([0.0, 1.0])
    s.init_simulation()
    s.rho.fill(1.0)
    s.v.fill([0.0, 0.0, 0.0])
    phi = np.zeros((N, N, N), dtype=np.float64)
    phi[2:6, 2:6, 2:6] = 1.0
    s.TF.S.from_numpy(phi)
    s.init_kernel()
    print(f"[TF] ω = {OMEGA:.6f} (D_lu={D_LU})")
    m = _maps(s.TF)
    _report("TF  step0", s.TF, m.sum(), m.sum())
    for step in range(1, 13):
        s.step()
        _report(f"TF  step{step:2d}", s.TF, m.sum(), None)
        m = _maps(s.TF)


def _species_leg():
    ti.init(arch=ti.cpu, default_fp=ti.f64, log_level=ti.ERROR)
    s = LBM3DSolver(float(N), float(N), float(N), 1.0, 1.0, "negclamp_sp",
                    isThermal=False, isChemical=True,
                    streaming_model=STREAMING_MODEL.AB,
                    collision_model=COLLISION_MODEL.BGK)
    for face in range(6):
        s.set_BC(face, BC_FLOW.periodic)
    s.visco[None] = 0.05
    s.add_species("A", fixed=False, molar_mass=100.0)
    s.add_species("N2", fixed=False, molar_mass=28.0)
    s.set_specie_diff("A", D_LU)
    s.set_specie_diff("N2", D_LU)
    s.init_simulation()
    s.rho.fill(1.0)
    s.v.fill([0.0, 0.0, 0.0])
    a = [sp for sp in s.species if sp.name == "A"][0]
    n2 = [sp for sp in s.species if sp.name == "N2"][0]
    phi = np.zeros((N, N, N), dtype=np.float64)
    phi[2:6, 2:6, 2:6] = 1.0
    a.S.from_numpy(phi)
    n2.S.from_numpy(1.0 - phi)
    s.init_kernel()
    m = _maps(a)
    _report("SP-A  step0", a, m.sum(), m.sum())
    for step in range(1, 13):
        s.step()
        _report(f"SP-A step{step:2d}", a, m.sum(), None)
        m = _maps(a)


if __name__ == "__main__":
    _tf_leg()
    _species_leg()
