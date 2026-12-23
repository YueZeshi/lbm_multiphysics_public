"""test_molemass_guard.py — 化学量纲审计 [隐式假设] molemass 守卫回归。

molemass<=0 会让焓换算 enthalpy/M 与摩尔化学计量除以 1e-12 防护值
→ 反应热虚增 ~1e12 倍的静默错误。修复 = add_species 显式拒绝。
（纯 Python：构造期校验，无 JIT。）"""

import pytest

from LBM.LBM2D import LBM2DSolver


def test_add_species_rejects_nonpositive_molemass():
    s = LBM2DSolver(
        0.004, 0.004, 0.001, 0.001, 1e-4, "molemass_guard",
        isThermal=False, isChemical=True,
    )
    with pytest.raises(ValueError, match="molar_mass"):
        s.add_species("A", fixed=False, molar_mass=0.0)
    with pytest.raises(ValueError, match="molar_mass"):
        s.add_species("B", fixed=False, molar_mass=-1.0)


def ti_init():
    import taichi as ti

    ti.init(arch=ti.cpu)
