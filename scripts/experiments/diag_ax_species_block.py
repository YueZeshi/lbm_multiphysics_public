"""Probe: how does species N2 behave in a solid>=1 block?

Prints the block-interior N2 at several step counts so the unit-test thresholds
can be set from data instead of guesswork.

2026-11-15：`wall=` 这一臂已不存在 —— 内边界气固界面（solid>=1 不收气相分布）
是**标准路径**，`set_solid_gas_interface` 已随之删除。本脚本保留单臂，用来回答
「N2 会不会渗进实心块」这一个问题；原先的 wall=False 对照读的是「没有界面」这个
非模型状态，已随开关一起退役。
"""

import numpy as np
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

NR, NZ = 16, 10
BLOCK = [(i, j) for i in (8, 9) for j in range(2, 8)]
BI = [i for i, _ in BLOCK]
BJ = [j for _, j in BLOCK]
GAS = np.ones((NR, NZ), dtype=bool)
GAS[BI, BJ] = False

ti.init(arch=ti.cpu)


def build():
    s = LBM2DAxialSolver(
        Lx=float(NR - 1), Ly=float(NZ), nz=NZ, dx=1.0, dt=1.0,
        isThermal=True, isChemical=True,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK,
    )
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.wall, BC_FLOW.wall]
    for face in range(4):
        s.set_TF_BC(face, BC.zeroGradient)
        s.set_TS_BC(face, BC.zeroGradient)
        s.set_species_BC(face, BC.zeroGradient)
    s.set_fluid_thermal_diff(0.05)
    s.set_solid_thermal_diff(0.005)
    s.set_fluid_capacity(1.0)
    s.set_solid_capacity(1.0)
    # 界面无需布防：solid>=1 的分布不进/不出由标准内核保证。
    s.set_specie("N2", False, 28.0)
    s.set_specie_diff("N2", 0.05)
    s.set_inert_specie("N2")
    m = np.zeros((NR, NZ), dtype=np.float32)
    m[BI, BJ] = 1.0
    s.solid.from_numpy(m)
    s.rhos.from_numpy(np.where(m > 0.0, 1.0, 0.0).astype(np.float32))
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    s.TF_S.fill(1.0)
    s.TS_S.fill(0.0)
    s.init_specie("N2", 1.0)
    s.init_simulation()
    return s


for _ in (0,):
    sp = build()
    n2 = np.array(sp.sp_S[0].to_numpy())
    print(f"\n初始: block {n2[BI, BJ].min():.4f}..{n2[BI, BJ].max():.4f}"
          f"   gas {n2[GAS].min():.4f}..{n2[GAS].max():.4f}")
    done = 0
    for target in (1, 2, 5, 20, 50, 150, 400):
        for _ in range(target - done):
            sp.step()
        done = target
        n2 = np.array(sp.sp_S[0].to_numpy())
        print(f"  step {target:4d}  block min/max {n2[BI, BJ].min():.3e}/{n2[BI, BJ].max():.3e}"
              f"   gas min/max {n2[GAS].min():.6f}/{n2[GAS].max():.6f}")
