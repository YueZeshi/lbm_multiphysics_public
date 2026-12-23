"""test_constants.py — 物理常数单元测试。"""

from __future__ import annotations

import math

from LBM.util import constant


class TestPhysicalConstants:
    """验证物理常数数值合理性。"""

    def test_R_gas(self):
        """气体常数 R = 8.314441 J/(mol·K)（CODATA 2018 约定值）。"""
        assert math.isclose(constant.R, 8.314441, rel_tol=1e-6)

    def test_avogadro(self):
        """阿伏加德罗常数 NA = 6.0221367×10²³ mol⁻¹。"""
        assert math.isclose(constant.NA, 6.0221367e23, rel_tol=1e-6)

    def test_boltzmann(self):
        """玻尔兹曼常数 kB = 1.380658×10⁻²³ J/K。"""
        assert math.isclose(constant.kB, 1.380658e-23, rel_tol=1e-6)

    def test_planck(self):
        """普朗克常数 h = 6.62606957×10⁻³⁴ J·s。"""
        assert math.isclose(constant.h, 6.62606957e-34, rel_tol=1e-6)

    def test_speed_of_light(self):
        """光速 c = 299792458 m/s（精确定义值）。"""
        assert constant.c == 299792458

    def test_stefan_boltzmann(self):
        """斯特藩-玻尔兹曼常数 σ = 5.670374419×10⁻⁸ W/(m²·K⁴)。"""
        assert math.isclose(constant.SIGMA, 5.670374419e-8, rel_tol=1e-6)

    def test_R_from_kB_and_NA(self):
        """验证 R = kB × NA（热力学自洽性）。"""
        assert math.isclose(constant.R, constant.kB * constant.NA, rel_tol=1e-4)


class TestMolarMass:
    """元素摩尔质量表存在性与合理性。"""

    def test_molemass_is_dict(self):
        assert isinstance(constant.MOLEMASS, dict)

    def test_molemass_common_elements(self):
        """常见元素摩尔质量范围验证（H, C, O, N）。"""
        assert 1.0 <= constant.MOLEMASS["H"] <= 1.1
        assert 12.0 <= constant.MOLEMASS["C"] <= 13.0
        assert 15.9 <= constant.MOLEMASS["O"] <= 16.1
        assert 14.0 <= constant.MOLEMASS["N"] <= 14.1

    def test_molemass_keys_uppercase(self):
        """所有键为大写字母。"""
        for key in constant.MOLEMASS:
            assert key.isupper(), f"键 {key!r} 不是大写"

    def test_molemass_no_negative(self):
        """所有摩尔质量为正数。"""
        for mass in constant.MOLEMASS.values():
            assert mass > 0, f"发现非正摩尔质量: {mass}"
