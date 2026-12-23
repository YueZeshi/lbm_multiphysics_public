"""test_f01_outlet_species_outflow.py — F01 开放出口真出流回归。

static_multiphysics_review F01：3D AB 非周期越界物种 population 此前
一律反弹回存——"出口名义开放，但该物种输运路径不实际删除出界质量"，
采样按浓度×速度报出流 → 假收支。修复 = flow outlet 面的越界物种
population 删除（真出流）；zeroGradient 振幅 pin 用流送后的 raw_S，
与删除自洽。

验收：
1. 出口算例：物种总质量单调下降（开放边界放气）；
2. 对照（同夹具 outlet→wall）：质量恒定（反弹语义未破坏）；
3. 无 NaN。
"""

import numpy as np
import pytest
import taichi as ti

from LBM.LBM3D import LBM3DSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL

NX, NY, NZ = 12, 6, 6
DT = 1e-5


def _case(x_plus):
    ti.init(arch=ti.cpu)
    s = LBM3DSolver(
        NX * 0.001, NY * 0.001, NZ * 0.001, 0.001, DT, "f01_outlet",
        isThermal=False, isChemical=True, isPoro=False,
        isRadiation=False, streaming_model=__import__(
            "LBM.util.flag", fromlist=["STREAMING_MODEL"]).STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK,
    )
    s.set_specie("A", Fix=False, molemass=1.0)
    s.set_species_diffusion_form("concentration")
    s.set_BC(0, BC_FLOW.wall)
    s.set_BC(1, BC_FLOW.outlet if x_plus == "outlet" else BC_FLOW.wall)
    s.set_BC(2, BC_FLOW.periodic)
    s.set_BC(3, BC_FLOW.periodic)
    s.set_BC(4, BC_FLOW.periodic)
    s.set_BC(5, BC_FLOW.periodic)
    s.init_simulation()
    for sp in s.species:
        if sp.name == "A":
            sp.S.fill(0.5)
    s.init_kernel()
    return s


def _total(s):
    # raw_S = 绝对浓度 (kg/m³·cell)——物理量。sp.S 是 Yall 归一化分数
    # （单物种无惰性时被归一到 1，不是质量），F02 口径下采样/账本用 raw_S。
    return float(sum(sp.raw_S.to_numpy().sum() for sp in s.species))


@pytest.mark.slow
def test_outlet_species_mass_decreases():
    """开放出口：物种总质量单调下降（真出流删除）。"""
    ti.init(arch=ti.cpu)
    s = _case("outlet")
    m0 = _total(s)
    masses = [m0]
    for _ in range(50):
        s.step()
        masses.append(_total(s))
    arr = np.asarray(masses)
    assert np.all(np.isfinite(arr))
    assert arr[-1] < m0, f"出口算例质量未减少: {m0:.4f} → {arr[-1]:.4f}"
    # 单调不增（反弹残留会产生回灌）
    assert np.all(np.diff(arr) <= 1e-6), f"质量非单调: {arr[::10]}"


@pytest.mark.slow
def test_wall_species_mass_conserved():
    """对照：同夹具 x+ 改 wall（反弹语义）→ 质量恒定。"""
    ti.init(arch=ti.cpu)
    s = _case("wall")
    m0 = _total(s)
    for _ in range(50):
        s.step()
    m1 = _total(s)
    assert np.isfinite(m1)
    assert m1 == pytest.approx(m0, rel=1e-5), f"wall 对照质量漂移: {m0:.4f} → {m1:.4f}"
