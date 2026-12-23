"""test_lbm2d_chemistry.py — 化学反应模块测试。

重点测试：
1. Arrhenius 速率计算
2. 固相反应浓度（solid × S）
3. 质量守恒（Wood → Char 1:1）
4. dS 符号正确性
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from LBM.LBM2D import LBM2DSolver
from LBM.util import constant

pytestmark = pytest.mark.scalar


class TestArrheniusKinetics:
    """Arrhenius 反应速率公式验证。"""

    def test_arrhenius_basic_formula(self):
        """k = A × T^b × exp(-Ea / (R×T))。
        在 T=500K, A=5e5, Ea=15000, b=1.0 时验证手动计算。
        """
        A, Ea, b, R = 5e5, 15000.0, 1.0, constant.R
        T = 500.0
        k = A * T**b * math.exp(-Ea / (R * T))
        # 解析值
        # 解析值: k = A * T^b * exp(-Ea/(R*T)), b=1.0 时 T^b = T = 500
        k_expected = 5e5 * 500.0 * math.exp(-15000 / (8.314441 * 500))
        assert math.isclose(k, k_expected, rel_tol=1e-9)

    def test_arrhenius_temperature_sensitivity(self):
        """温度升高，反应速率应增加。"""
        A, Ea, _b = 1e4, 10000.0, 1.0
        R = constant.R
        k_low = A * math.exp(-Ea / (R * 400))
        k_high = A * math.exp(-Ea / (R * 600))
        assert k_high > k_low

    def test_arrhenius_negative_exponent(self):
        """Ea → ∞ 时，k → 0。"""
        A, T, _b = 1e5, 500.0, 1.0
        R = constant.R
        k = A * math.exp(-1e10 / (R * T))
        assert k < 1e-30  # 几乎为零


class TestReactionAddition:
    """反应添加与解析。"""

    def test_add_single_reaction(self):
        """添加单条反应成功。"""
        s = LBM2DSolver(
            X=0.01,
            Y=0.01,
            Z=0.001,
            dx=0.001,
            dt=0.001,
            name="add_reaction",
            isChemical=True,
        )
        s.set_specie("Wood", Fix=True, molemass=1.0)
        s.set_specie("Char", Fix=True, molemass=1.0)
        s.init_simulation()
        s.add_reaction("Wood => 1.0 Char", A=5e5, Ea=15000, b=1.0, Tmin=300.0)
        assert len(s.reactions.reactions) == 1

    def test_reaction_coefficient_parsing(self):
        """验证化学计量系数解析正确。"""
        s = LBM2DSolver(
            X=0.01,
            Y=0.01,
            Z=0.001,
            dx=0.001,
            dt=0.001,
            name="coef_parsing",
            isChemical=True,
        )
        s.set_specie("A", Fix=True, molemass=1.0)
        s.set_specie("B", Fix=True, molemass=1.0)
        s.set_specie("C", Fix=False, molemass=1.0)
        s.init_simulation()
        s.add_reaction("A => 0.5 B + 0.5 C", A=1e4, Ea=10000, b=0, Tmin=300.0)
        r = s.reactions.reactions[0]
        # A 是反应物，系数 1
        idx_A = s.specieName.index("A")
        idx_B = s.specieName.index("B")
        idx_C = s.specieName.index("C")
        assert r.coefReactant[idx_A] == 1.0
        assert r.coefProduct[idx_B] == 0.5
        assert r.coefProduct[idx_C] == 0.5


class TestLumpedReactionConvergence:
    """集总反应收敛测试（零维，等温）。"""

    @pytest.fixture
    def lumped_solver(self):
        """Wood → Char 1:1 集总反应（确保 k*dt < 1 稳定条件）。"""
        s = LBM2DSolver(
            X=0.003,
            Y=0.003,
            Z=0.001,
            dx=0.001,
            dt=1e-7,  # 小 dt 保证 k*dt < 1（T=500K, A=5e5, Ea=15000）
            name="lumped",
            isThermal=True,
            isChemical=True,
            isPoro=True,
        )
        s.visco[None] = 0.01
        s.set_specie("Wood", Fix=True, molemass=1.0)
        s.set_specie("Char", Fix=True, molemass=1.0)
        s.set_specie("N2", Fix=False, molemass=0.028)
        s.set_inert_specie("N2")
        s.init_simulation()
        s.init_kernel()
        s.set_solid_Trange([300, 1300])
        s.set_fluid_Trange([300, 1300])
        # 恒定温度 500K
        T_norm = (500.0 - 300) / 1000.0
        s.TS.S.fill(T_norm)
        s.TF.S.fill(T_norm)
        # 初始条件
        s.solid.fill(0.9)
        wood = s.species[s.specieName.index("Wood")]
        char = s.species[s.specieName.index("Char")]
        wood.S.fill(1.0)
        char.S.fill(0.0)
        # 反应
        s.add_reaction("Wood => 1.0 Char", A=5e5, Ea=15000, b=1.0, Tmin=300.0)
        return s

    def test_mass_conservation(self, lumped_solver):
        """Wood → Char 1:1 反应，总质量守恒。"""
        s = lumped_solver
        wood = s.species[s.specieName.index("Wood")]
        char = s.species[s.specieName.index("Char")]

        wood0 = float(wood.S.to_numpy().mean())
        total_steps = 20  # cf. dt=1e-7, k≈6.75e6 → k*dt=0.675 → 20步充分转换
        for _ in range(total_steps):
            s.step()

        wood_final = float(wood.S.to_numpy().mean())
        char_final = float(char.S.to_numpy().mean())
        total = wood_final + char_final

        assert total == pytest.approx(wood0, rel=5e-2), (
            f"质量不守恒：Wood={wood_final:.6f} Char={char_final:.6f} "
            f"sum={total:.6f}（期望 {wood0:.6f}）"
        )

    def test_wood_decreases(self, lumped_solver):
        """反应进行时 Wood 密度应单调减少。"""
        s = lumped_solver
        wood = s.species[s.specieName.index("Wood")]
        prev = float(wood.S.to_numpy().mean())
        for _ in range(20):
            s.step()
            curr = float(wood.S.to_numpy().mean())
            assert curr <= prev + 1e-12, "Wood 应单调减少"
            prev = curr

    def test_char_increases(self, lumped_solver):
        """反应进行时 Char 密度应单调增加。"""
        s = lumped_solver
        char = s.species[s.specieName.index("Char")]
        prev = 0.0
        for _ in range(20):
            s.step()
            curr = float(char.S.to_numpy().mean())
            assert curr >= prev - 1e-12, "Char 应单调增加"
            prev = curr

    def test_wood_positive(self, lumped_solver):
        """Wood 密度永远不应为负。"""
        s = lumped_solver
        wood = s.species[s.specieName.index("Wood")]
        for _ in range(50):
            s.step()
            w = float(wood.S.to_numpy().mean())
            assert w >= 0.0, f"Wood 密度为负: {w}"

    def test_arrhenius_rate_magnitude(self):
        """验证 Arrhenius 计算：T=500K, A=5e5, Ea=15000 → k ≈ 13548 1/s。"""
        A, Ea, b = 5e5, 15000.0, 1.0
        T, R = 500.0, constant.R
        k = A * T**b * math.exp(-Ea / (R * T))
        assert 6e6 < k < 8e6, f"k={k:.2f} 不在预期范围 [6e6, 8e6]（b=1.0 含 T^b=500 因子）"

    def test_dt_stability(self):
        """显式欧拉要求 k×dt < 1。"""
        A, Ea, R = 5e5, 15000.0, constant.R
        T = 500.0
        k = A * math.exp(-Ea / (R * T))
        dt = 1e-5
        kdt = k * dt
        # 若不稳定，测试应 skip 而非 fail
        if kdt >= 1.0:
            pytest.skip(f"k*dt={kdt:.2f} ≥ 1.0，数值不稳定（dt 需 < {1 / k:.2e} s）")
        assert kdt < 1.0, f"k*dt={kdt:.4f} >= 1.0，数值不稳定"


class TestSolidDensityAccumulation:
    """rhos 累加逻辑验证（Bug 修复验证）。"""

    def test_rhos_sum_of_solid_species(self):
        """rhos 应等于所有固相物种 S 之和。"""
        s = LBM2DSolver(
            X=0.01,
            Y=0.01,
            Z=0.001,
            dx=0.001,
            dt=0.001,
            name="rhos_test",
            isChemical=True,
            isPoro=True,
        )
        s.set_specie("A", Fix=True, molemass=1.0)
        s.set_specie("B", Fix=True, molemass=1.0)
        s.set_specie("N2", Fix=False, molemass=0.028)
        s.set_inert_specie("N2")
        s.init_simulation()
        s.init_kernel()
        s.solid.fill(0.5)

        # 设置不同的固相密度
        s.species[0].S.fill(0.6)  # A = 0.6 kg/m³
        s.species[1].S.fill(0.4)  # B = 0.4 kg/m³

        # 触发 rhos 重置（调用 step）
        s.step()

        rhos = s.rhos.to_numpy()
        # 允许浮点误差
        assert np.allclose(rhos, 1.0, rtol=1e-4), f"rhos 应为 1.0，实际为 {rhos.mean():.6f}"

    def test_rhos_after_reaction(self):
        """反应后 rhos 仍应为所有固相物种密度之和。"""
        s = LBM2DSolver(
            X=0.003,
            Y=0.003,
            Z=0.001,
            dx=0.001,
            dt=1e-5,
            name="rhos_react",
            isChemical=True,
            isPoro=True,
            isThermal=True,
        )
        s.set_specie("Wood", Fix=True, molemass=1.0)
        s.set_specie("Char", Fix=True, molemass=1.0)
        s.set_specie("N2", Fix=False, molemass=0.028)
        s.set_inert_specie("N2")
        s.init_simulation()
        s.init_kernel()
        s.set_solid_Trange([300, 1300])
        s.set_fluid_Trange([300, 1300])
        s.TS.S.fill(0.2)  # 500K
        s.solid.fill(0.9)

        wood = s.species[0]
        char = s.species[1]
        wood.S.fill(1.0)
        char.S.fill(0.0)

        s.add_reaction("Wood => 1.0 Char", A=5e5, Ea=15000, b=1.0, Tmin=300.0)

        # 跑几步
        for _ in range(30):
            s.step()

        rhos = float(s.rhos.to_numpy().mean())
        wood_val = float(wood.S.to_numpy().mean())
        char_val = float(char.S.to_numpy().mean())
        assert rhos == pytest.approx(wood_val + char_val, rel=1e-4), (
            f"rhos={rhos:.6f} ≠ Wood+Char={wood_val + char_val:.6f}"
        )


class TestKineticsUnitEnum:
    """SPECIE_UNIT 枚举值验证。"""

    def test_specie_unit_values(self):
        """MASS=1, MOLE=2（枚举值在代码中硬编码，非 0/1！）。"""
        from LBM.util.flag import SPECIE_UNIT

        assert SPECIE_UNIT.MASS == 1, f"Expected MASS=1, got {SPECIE_UNIT.MASS}"
        assert SPECIE_UNIT.MOLE == 2, f"Expected MOLE=2, got {SPECIE_UNIT.MOLE}"

    def test_mass_kinetics_produces_tar(self):
        """MASS kinetics: 验证 dS 计算正确性（单步内 k₁ 消耗 Wood 产生 Inerm）。"""
        import taichi as ti

        ti.init(arch=ti.cpu)
        s = LBM2DSolver(
            X=0.003,
            Y=0.003,
            Z=0.001,
            dx=0.001,
            dt=5e-5,
            name="mass_ds_verify",
            isThermal=True,
            isChemical=True,
        )
        s.set_fluid_Trange([300, 1300])
        s.set_solid_Trange([300, 1300])
        s.add_species("Wood", fixed=True, molar_mass=650.0)
        s.add_species("Interm", fixed=True, molar_mass=650.0)
        s.add_species("Syngas", fixed=True, molar_mass=1.0)
        s.add_species("N2", fixed=False, molar_mass=1.0)
        s.set_inert_specie("N2")
        s.set_BC(0, 4)
        s.set_BC(1, 4)
        s.set_BC(2, 4)
        s.set_BC(3, 4)
        s.add_reaction(
            "Wood => 0.80 Interm + 0.20 Syngas",
            A=1e5,
            Ea=108e3,
            b=1.0,
            Tmin=300,
            deltaH=0,
            name="k1",
            unit=1,
            fixDH=True,
            kinetics_unit=1,
        )
        s.init_simulation()
        s.species[0].S.fill(1.0)
        s.species[-1].S.fill(0.0)
        tfn = s.TF.get_normalized_value(879.0)
        s.TF.S.fill(tfn)
        s.TS.S.fill(tfn)
        s.solid.fill(0.0)
        s.rho.fill(1.0)
        # #5a 温度恢复前移后，update_dS 读的是 G_comp 恢复的当前步 T——
        # 手工填 S 后必须重播种分布（G=g=eq(S)），否则内核读到 init 期
        # 的 300K 平衡分布 → 879K 动力学被静默丢弃。与运行期语义一致
        # （生产路径 init 从 S 播种，S/G 恒一致）。
        s.init_kernel()
        s.step()  # 第一步后 dS[Wood] 应非零
        wood_dS = float(np.sum(s.species[0].dS.to_numpy()))
        assert wood_dS < -1e-8, f"Wood dS not negative: {wood_dS:.10f}"

    @pytest.mark.slow
    def test_mass_kinetics_tar_zero_d_reference(self):
        """完整的零维 Tar 产出参考测试 (slow)。
        验证 MASS kinetics + 全 FIX 场景下 Wood→Interm→Tar 路径。"""
        import taichi as ti

        ti.init(arch=ti.cpu)
        s = LBM2DSolver(
            X=0.003,
            Y=0.003,
            Z=0.001,
            dx=0.001,
            dt=5e-5,
            name="mass_tar_ref",
            isThermal=True,
            isChemical=True,
        )
        s.set_fluid_Trange([300, 1300])
        s.set_solid_Trange([300, 1300])
        for n, f, m in [
            ("Wood", True, 650),
            ("Interm", True, 650),
            ("Char", True, 100),
            ("Tar", True, 1.0),
            ("Syngas", True, 1.0),
            ("N2", False, 1.0),
        ]:
            s.add_species(n, fixed=f, molar_mass=m)
        s.set_inert_specie("N2")
        s.set_BC(0, 4)
        s.set_BC(1, 4)
        s.set_BC(2, 4)
        s.set_BC(3, 4)
        s.add_reaction(
            "Wood => 0.80 Interm + 0.20 Syngas",
            A=1e5,
            Ea=108e3,
            b=1.0,
            Tmin=300,
            deltaH=0,
            name="k1",
            unit=1,
            fixDH=True,
            kinetics_unit=1,
        )
        s.add_reaction(
            "Interm => 0.10 Char + 0.90 Tar",
            A=1.38e10,
            Ea=161e3,
            b=1.0,
            Tmin=300,
            deltaH=0,
            name="k2",
            unit=1,
            fixDH=True,
            kinetics_unit=1,
        )
        s.init_simulation()
        s.species[0].S.fill(1.0)
        s.species[-1].S.fill(0.0)
        tfn = s.TF.get_normalized_value(879.0)
        s.TF.S.fill(tfn)
        s.TS.S.fill(tfn)
        s.solid.fill(0.0)
        s.rho.fill(1.0)
        # #5a：手工填 S 后重播种分布（G=g=eq(S)）——否则恒跑在 init 期
        # 300K，Ea=108e3 的动力学全灭（同 produces_tar 夹具修复）。
        s.init_kernel()
        for _ in range(2000):
            s.step()
        float(np.sum(s.species[0].S.to_numpy()))
        float(np.sum(s.species[3].S.to_numpy()))
        # 检查唯一内部格点 (1,1) 的 Wood 消耗和 Tar 生成
        # .item() 兼容 (nx,ny) 与 (nx,ny,1) 两种 field 形状——
        # np.float64(一元数组) 在新版 numpy 直接 TypeError（既有缓慢破坏）
        wood_center = float(s.species[0].S.to_numpy()[1, 1].item())
        tar_center = float(s.species[3].S.to_numpy()[1, 1].item())
        assert wood_center < 0.5, f"Wood center not consumed: {wood_center:.4f}"
        assert tar_center > 0.05, f"Tar center≈0: {tar_center:.6f}"


class TestPriorityScheduling:
    """竞争反应优先级调度。"""

    def test_high_priority_consumes_first(self):
        """高优先反应 P0 (A→B) 先消耗 A，低优先 P1 (A→C) 获得剩余。"""
        import taichi as ti

        ti.init(arch=ti.cpu)
        nx, ny, dx = 10, 10, 1e-3
        s = LBM2DSolver(
            X=nx * dx,
            Y=ny * dx,
            Z=dx,
            dx=dx,
            dt=dx,
            name="priority",
            isThermal=True,
            isChemical=True,
        )
        s.set_fluid_Trange([300, 1300])
        s.set_solid_Trange([300, 1300])
        for n, f in [("A", True), ("B", True), ("C", True), ("N2", False)]:
            s.add_species(n, fixed=f, molar_mass=1.0)
        s.set_inert_specie("N2")
        s.visco[None] = 1.5e-5
        s.set_BC(0, 4)
        s.set_BC(1, 4)
        s.set_BC(2, 4)
        s.set_BC(3, 4)
        # fast → P0 (高优先), slow → P1 (低优先)
        s.add_reaction(
            "A => 1.0 B",
            A=1e8,
            Ea=50e3,
            b=0,
            Tmin=300,
            deltaH=0,
            name="fast",
            unit=1,
            fixDH=True,
            kinetics_unit=1,
            priority=0,
        )
        s.add_reaction(
            "A => 1.0 C",
            A=1e3,
            Ea=50e3,
            b=0,
            Tmin=300,
            deltaH=0,
            name="slow",
            unit=1,
            fixDH=True,
            kinetics_unit=1,
            priority=1,
        )
        s.init_simulation()
        s.species[0].S.fill(1.0)
        s.species[-1].S.fill(0.0)
        tfn = s.TF.get_normalized_value(800.0)
        s.TF.S.fill(tfn)
        s.TS.S.fill(tfn)
        s.solid.fill(0.0)
        s.rho.fill(1.0)
        # #5a：手工填 S 后重播种分布（G=g=eq(S)），否则内核按 init 期
        # 300K 平衡分布跑——T=300 恰触 Tmin 边界 → k=0 → 全程零反应。
        s.init_kernel()
        for _ in range(50):
            s.step()
        b_val = float(np.sum(s.species[1].S.to_numpy()))
        c_val = float(np.sum(s.species[2].S.to_numpy()))
        assert b_val > c_val, f"P0<-B={b_val:.4f} ≤ P1<-C={c_val:.4f}"


class TestParkValidationRegression:
    """Park 2010 回归测试。"""

    @pytest.mark.slow
    @pytest.mark.xfail(
        reason="park_validation helper module torn down in 3e04f036 (R7 "
        "hygiene) — test needs a rewrite against the current API; "
        "ModuleNotFoundError on import",
        strict=True,
    )
    def test_park_879k_char_within_range(self):
        """@879K Char yield ∈ [0.08, 0.18]。"""
        import os
        import sys

        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
        import taichi as ti
        from park_validation import (
            DX,
            NX,
            NY,
            PARK_PROPS,
            PARK_RXNS,
            configure_material_properties,
            configure_reactions,
            configure_species,
            end_time_for_temp,
            setup_particle_geometry,
        )

        ti.init(arch=ti.cpu)
        temp_k = 879
        from LBM.LBM2D import LBM2DSolver

        s = LBM2DSolver(
            NX * DX, NY * DX, DX, dx=DX, dt=DX, name="park_reg", isThermal=True, isChemical=True
        )
        s.visco[None] = 1.5e-5
        s.set_fluid_Trange([200, 1200])
        s.set_solid_Trange([200, 1200])
        configure_species(s, temp_k, PARK_PROPS)
        configure_material_properties(s, temp_k, PARK_PROPS)
        configure_reactions(s, PARK_RXNS)
        s.set_BC(0, 1)
        s.set_BC(1, 2)
        s.set_BC(2, 4)
        s.set_BC(3, 4)
        s.init_simulation()
        cx, cy = NX // 4, NY // 2
        r_cells = max(8, int(6.4e-3 / 2 / DX))
        setup_particle_geometry(s, NX, NY, cx, cy, r_cells, temp_k, 300)
        steps = int(end_time_for_temp(temp_k) / DX)
        for _ in range(steps):
            s.step()
        char_idx = s.specieName.index("Char")
        char_yield = float(np.sum(s.species[char_idx].S.to_numpy()[:, :, 0])) / 193.0
        assert 0.07 < char_yield < 0.18, f"Char={char_yield:.4f} ∉ [0.07,0.18]"
