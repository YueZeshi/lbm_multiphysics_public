"""test_lbm3d_audit_regressions.py — LBM3D 审计遗留项回归（C1/H1/H9）。

对照  的三项经当前代码复核仍存活的缺陷：

- C1: ``_aa_ts_point`` 的 MRT 分支漏传 ``TS.tau(idx)``——参数整体错位且少一个
  实参，AA+MRT+thermal 首次 JIT 直接失败。修复后该组合可正常推进。
- H1: ``Specie(ScalarField, SpecieMixin)`` 的 MRO 让 ScalarField 硬编码 0.1
  遮蔽 SpecieMixin 的配置模型——``set_specie_diff`` 对 3D 物种完全失效。
  翻转为 mixin 在前后，tau = 4·D·dt/dx² + 0.5 真正反映配置。
- H9: 3D 从未移植 2D 的化学隔步调度——``chem_subcycle_interval=N`` 时每步都
  施加 N·dt 的反应量（放大 N 倍）。修复后 interval=1 与 interval=2 在相同
  步数下消耗一致（一阶反应 + 恒温下解析等价）。
"""

from __future__ import annotations

import numpy as np
import pytest
import taichi as ti

from LBM.LBM3D import LBM3DSolver
from LBM.util import constant
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, RADIATION_MODEL, STREAMING_MODEL


def _make_aa_mrt_thermal_solver():
    s = LBM3DSolver(
        X=0.006, Y=0.004, Z=0.004, dx=0.001, dt=1e-5,
        name="aa_mrt_ts", isThermal=True, isChemical=False,
        streaming_model=STREAMING_MODEL.AA, collision_model=COLLISION_MODEL.MRT,
    )
    s.set_fluid_Trange([300.0, 1300.0])
    s.set_solid_Trange([300.0, 1300.0])
    s.set_fluid_thermal_diff(3e-3)
    s.set_solid_thermal_diff(3e-3)
    s.init_simulation()
    s.set_BCs([BC_FLOW.periodic] * 6)
    s.solid.fill(0.9)
    s.TS.S.fill(0.2)
    s.TF.S.fill(0.2)
    s.init_kernel()
    return s


@pytest.mark.slow
class TestC1AAMrtThermal:
    """C1: AA+MRT+thermal 曾在首次 JIT 时因 TS 碰撞漏传 tau 直接失败。"""

    def test_aa_mrt_thermal_runs_finite(self):
        s = _make_aa_mrt_thermal_solver()
        for _ in range(3):
            s.step()
        assert np.all(np.isfinite(s.TS.S.to_numpy())), "TS has NaN/inf after AA+MRT steps"
        assert np.all(np.isfinite(s.TF.S.to_numpy())), "TF has NaN/inf after AA+MRT steps"
        assert np.all(np.isfinite(s.v.to_numpy()))


class TestH1SpecieDiffusivity:
    """H1: Specie 的 MRO 必须让 SpecieMixin.diff_coefficient（配置模型）胜出。

    旧顺序 (ScalarField, SpecieMixin) 被 ScalarField 硬编码 0.1 遮蔽——
    set_specie_diff/Schmidt 对 3D 物种完全失效。运行时 tau 由
    ScalarField.tau → self.diff_coefficient 动态分派，因此 MRO 顺序即
    完全决定行为；结构断言足以钉住回归（且无需 JIT）。
    """

    def test_specie_mro_resolves_config_model(self):
        from LBM.common._specie_base import SpecieMixin
        from LBM.LBM3D._chemical import Specie
        from LBM.LBM3D._scalarField import ScalarField

        assert Specie.__mro__[1] is SpecieMixin, (
            "SpecieMixin must precede ScalarField in the MRO, "
            "otherwise the hardcoded 0.1 diff_coefficient shadows the config model"
        )
        assert Specie.diff_coefficient is SpecieMixin.diff_coefficient
        assert Specie.diff_coefficient is not ScalarField.diff_coefficient
        # tau 仍由 ScalarField 提供（4·D+0.5 关系不变）
        assert Specie.tau is ScalarField.tau


def _make_chem_solver(streaming):
    s = LBM3DSolver(
        X=0.006, Y=0.004, Z=0.004, dx=0.001, dt=1e-5,
        name=f"subcycle_{streaming.name}", isThermal=True, isChemical=True,
        streaming_model=streaming, collision_model=COLLISION_MODEL.BGK,
    )
    s.set_fluid_Trange([300.0, 1300.0])
    s.set_solid_Trange([300.0, 1300.0])
    s.set_fluid_thermal_diff(3e-3)
    s.set_solid_thermal_diff(3e-3)
    s.set_specie("Wood", Fix=True, molemass=1.0)
    s.set_specie("Char", Fix=True, molemass=1.0)
    s.set_specie("N2", Fix=False, molemass=0.028)
    s.set_inert_specie("N2")
    s.init_simulation()
    s.set_BCs([BC_FLOW.periodic] * 6)
    s.solid.fill(0.9)
    s.TS.S.fill(0.2)
    s.TF.S.fill(0.2)
    s.init_kernel()
    s.add_reaction("Wood => 1.0 Char", A=1e5, Ea=15000, b=0.0, Tmin=300.0)
    # 激活反应：Wood 存量 1.0，恒温 500 K（deltaH=0 → T 不变）
    s.species[s.specieName.index("Wood")].S.fill(1.0)
    s.species[s.specieName.index("Char")].S.fill(0.0)
    return s


@ti.data_oriented
class _CapacityProbe:
    """在 LBM3DSolver 子类上定义探针 kernel（kernel 只能收 self，不能收
    ti.template()），把 TS.capacity_m 暴露为可断言的场值。"""

    def __init__(self, **solver_kwargs):
        base = solver_kwargs.pop("base_cls")

        class Probed(base):
            @ti.kernel
            def probe_capacity_m(self):
                self.cap_out[None] = self.TS.capacity_m(ti.Vector([0, 0, 0]))

        self.solver = Probed(**solver_kwargs)
        self.out = ti.field(float, shape=())
        self.solver.cap_out = self.out

    def __getattr__(self, name):
        return getattr(self.solver, name)

    def probe(self):
        self.solver.probe_capacity_m()
        return float(self.out[None])


class TestM3Nasa7SolidCapacity:
    """M3: 固体 NASA7 容量必须补乘气体常数 R（系数为 Cp/R 无量纲）。

    修复前 solid_capacity_m 直接返回多项式值（= Cp/R），热容小 8.314 倍、
    dT = dH/(cp·ρ) 放大 8.314 倍；fluid/specie 两版均有 ×R，唯固体遗漏。"""

    def test_solid_nasa7_capacity_has_R(self):
        coeffs = [[4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                  [5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]
        trange = [300.0, 1000.0, 0.0]
        probe = _CapacityProbe(
            base_cls=LBM3DSolver,
            X=4.0, Y=4.0, Z=4.0, dx=1.0, dt=1.0,
            name="m3_nasa7", isThermal=True, isChemical=False,
        )
        s = probe.solver
        s.set_fluid_Trange([300.0, 1300.0])
        s.set_solid_Trange(trange)
        s.set_solid_capacity_NASA7(trange, coeffs)
        s.set_fluid_thermal_diff(0.01)
        s.set_solid_thermal_diff(0.01)
        s.init_simulation()
        s.TS.S.fill((500.0 - 300.0) / 1000.0)  # T = 500 K < Trange[1] → 低温段
        s.init_kernel()
        cp = probe.probe()
        # a0=4 → Cp = 4·R ≈ 33.26 J/(mol·K)（修复前直接返回 4.0）
        assert cp == pytest.approx(4.0 * constant.R, rel=1e-5), (
            f"solid NASA7 capacity = {cp:.3f}, expected 4·R = "
            f"{4.0 * constant.R:.3f} — R missing (M3 regression)"
        )

    def test_solid_nasa7_capacity_branch(self):
        """高温段系数（Trange[1] 以上）同样补 R。"""
        coeffs = [[4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                  [6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]
        trange = [300.0, 400.0, 0.0]  # T=500 K 落高温段 → a0=6
        probe = _CapacityProbe(
            base_cls=LBM3DSolver,
            X=4.0, Y=4.0, Z=4.0, dx=1.0, dt=1.0,
            name="m3_nasa7_hi", isThermal=True, isChemical=False,
        )
        s = probe.solver
        s.set_fluid_Trange([300.0, 1300.0])
        s.set_solid_Trange(trange)
        s.set_solid_capacity_NASA7(trange, coeffs)
        s.set_fluid_thermal_diff(0.01)
        s.set_solid_thermal_diff(0.01)
        s.init_simulation()
        s.TS.S.fill(1.0)  # T = 300 + 1.0·(450−300) = 450 → 高温段 (Trange[1]=450)
        s.init_kernel()
        cp = probe.probe()
        assert cp == pytest.approx(6.0 * constant.R, rel=1e-5)


class TestM4FixDHFalseProgress:
    """M4: fixDH=False 时反应热必须按当步进度（消耗量）入账。

    修复前 dH += coef·h_mole(i) 与 dt_eff/消耗量无关且缺摩尔→体积换算。
    闭环判据：ΔT = −(h_C−h_W)/M·Δφ/(cp·ρ)（用实测消耗量反推期望温升）。"""

    def test_fixdh_false_energy_closure(self):
        from LBM.util.flag import SPECIE_UNIT

        n = 6
        # M ≠ 1 是这条门的**判别力所在**：2D/3D 的 molemass（config 与 add_species
        # 两条路都走 `_init_specie_defaults` 的 ÷1000）⇒ 2000.0 = 2 kg/mol。
        # 曾用 1000.0（M≡1.0）时，求解器账本里的 ÷M 与本判据里省略的 ÷M 数值上
        # 恒等 ⇒ 「漏掉/多做一次摩尔→质量换算」这类缺陷完全不可见。
        # 一级反应（Wood 系数 1）⇒ 速率与 M 无关，改 M 只改热量入账。
        m_kg_per_mol = 2.0
        s = LBM3DSolver(float(n), float(n), float(n), 1.0, 1.0, "m4_fixdh",
                        isThermal=True, isChemical=True, isPoro=True,
                        streaming_model=STREAMING_MODEL.AB,
                        collision_model=COLLISION_MODEL.BGK)
        s.visco[None] = 0.02
        s.set_specie("Wood", Fix=True, molemass=1000.0 * m_kg_per_mol)
        s.set_specie("Char", Fix=True, molemass=1000.0 * m_kg_per_mol)
        s.set_specie("N2", Fix=False, molemass=0.028)
        s.set_inert_specie("N2")
        s.init_simulation()
        s.add_reaction("Wood => 1.0 Char", A=1.0, Ea=15000.0, b=0.0, Tmin=300.0,
                       fixDH=False)
        # h_W=+1e5, h_C=−2e5 J/mol → Δh=−3e5 J/mol（放热）
        s.set_specie_enthalpy("Wood", 1.0e5, unit=SPECIE_UNIT.MOLE)
        s.set_specie_enthalpy("Char", -2.0e5, unit=SPECIE_UNIT.MOLE)
        s.set_solid_Trange([300.0, 2000.0])
        s.set_fluid_Trange([300.0, 2000.0])
        s.set_solid_thermal_diff(0.01)
        s.set_fluid_thermal_diff(0.01)
        s.set_solid_capacity(1500.0)
        s.set_fluid_capacity(1500.0)
        s.TS.S.fill((500.0 - 300.0) / 1700.0)
        s.TF.S.fill((500.0 - 300.0) / 1700.0)
        for face in range(6):
            s.set_BC(face, BC_FLOW.periodic)
        s.solid.fill(1.0)
        s.rhos.fill(400.0)
        wood = s.species[s.specieName.index("Wood")]
        wood.S.fill(400.0)
        s.species[s.specieName.index("Char")].S.fill(0.0)
        s.init_kernel()
        for _ in range(20):
            s.step()
        phi_f = float(wood.S.to_numpy().mean())
        ts_f = 300.0 + float(s.TS.S.to_numpy().mean()) * 1700.0
        delta_phi = 400.0 - phi_f
        assert 0.0 < delta_phi < 400.0, "fixture degenerate: no consumption"
        # 闭环：ΔT = −(h_C−h_W)·Δφ / M / (cp·ρ)
        d_t_exp = 3.0e5 * delta_phi / m_kg_per_mol / (1500.0 * 400.0)
        d_t_sim = ts_f - 500.0
        assert d_t_exp > 20.0, "fixture degenerate: heat too small"
        rel = abs(d_t_sim - d_t_exp) / d_t_exp
        assert rel < 0.10, (
            f"fixDH=False energy closure: ΔT_sim={d_t_sim:.1f} K vs "
            f"ΔT_exp={d_t_exp:.1f} K ({rel:.1%}) — progress factor missing (M4)"
        )


@pytest.mark.slow
class TestH9ChemSubcycle:
    """H9: interval=N 必须等价于把 N·dt 的反应量集中在每第 N 步施加。"""

    @pytest.mark.parametrize("streaming", [STREAMING_MODEL.AB, STREAMING_MODEL.SLBM])
    def test_interval2_matches_interval1(self, streaming):
        n_steps = 12
        s1 = _make_chem_solver(streaming)
        for _ in range(n_steps):
            s1.step()
        s2 = _make_chem_solver(streaming)
        s2.set_chemistry_subcycle(2)
        for _ in range(n_steps):
            s2.step()
        wood1 = s1.species[s1.specieName.index("Wood")].S.to_numpy().sum()
        wood2 = s2.species[s2.specieName.index("Wood")].S.to_numpy().sum()
        n_cells = s1.nx * s1.ny * s1.nz
        assert 0.0 < wood1 < n_cells, "reaction did not consume Wood as expected"
        # 修复前 interval=2 每步都施加 2·dt → 消耗约为 interval=1 的两倍。
        # 残差来自 booking(步 N)/application(步 N+1) 滞后在不同分块下的
        # O(k·dt) 离散化差异（实测 AB ~2.7%），远小于放大时的 ~30%+。
        assert wood2 <= wood1
        assert wood2 == pytest.approx(wood1, rel=0.05), (
            f"subcycle interval=2 diverged from interval=1: {wood2} vs {wood1}"
        )


class TestNonThermalAASmoke:
    """AA 纯流算例（非热/非化学）：aa_step_scalar 门控 OFF 路径冒烟
    （静态分析优化：空 kernel 启动门控，行为应逐位不变）。"""

    def test_aa_flow_only_runs_finite(self):
        s = LBM3DSolver(
            X=6.0, Y=4.0, Z=4.0, dx=1.0, dt=1.0,
            name="aa_flow_only", isThermal=False, isChemical=False,
            streaming_model=STREAMING_MODEL.AA,
        )
        s.visco[None] = 0.05
        s.init_simulation()
        for b in range(6):
            s.set_BC(b, BC_FLOW.periodic)
        s.init_kernel()
        for _ in range(3):
            s.step()
        assert np.all(np.isfinite(s.v.to_numpy()))


@pytest.mark.slow
class TestF10RosselandEpsGuard:
    """F10: 3D Rosseland 分母退化点曾无防护（9·(1−ε_bed)=0 除零）。

    修复 = ti.max(1−ε_bed, 1e-12)。必须是 max 形式：f32 + LLVM 重结合会把
    `(1-eps)+1e-12` 重排成 `(1+1e-12)-eps`，1e-12 被 f32 舍入吞掉得
    精确 0（ 实测；ax 旧 +1e-12 守卫同病，已一并改 max）。 审计 P1：分母由 emissivity 改床体固体份额 solid（=1−ε_bed），
    退化端点随之翻极性——空床（solid→0，ε_bed→1）时 conductivity 必须有限
    （分析值 = 32σ·dp·T³/(9e-12)）。emissivity 不再进分母（表面发射率只服务
    SURFACE_UNIFORM），填 1.0 也不再触发地板。"""

    def test_conductivity_finite_at_empty_bed(self):
        out = ti.field(float, shape=())

        class Probed(LBM3DSolver):
            @ti.kernel
            def probe_conductivity(self):
                self.k_out[None] = self.TS.conductivity((1, 1, 1))

        s = Probed(
            X=0.003, Y=0.003, Z=0.003, dx=0.001, dt=1e-5,
            name="f10_rosseland", isThermal=True, isRadiation=True,
        )
        s.k_out = out
        s.set_solid_Trange((300.0, 1300.0))
        s.set_fluid_Trange((300.0, 1300.0))
        s.rhos.fill(500.0)
        s.solid.fill(0.0)  # 空床：1−ε_bed → 0（审计 P1 后的退化端点）
        s.TS.S.fill(0.5)  # T = 800 K
        s.TF.S.fill(0.5)
        s.init_simulation()
        s.init_kernel()
        s.set_radiation(RADIATION_MODEL.ROSSELAND, 1e-3)
        s.probe_conductivity()
        k = float(out[None])
        assert np.isfinite(k), "Rosseland conductivity diverged at solid=0"
        k_expected = 32.0 * constant.SIGMA * 1e-3 * 800.0**3 / (9.0 * 1e-12)
        assert k == pytest.approx(k_expected, rel=1e-4)
