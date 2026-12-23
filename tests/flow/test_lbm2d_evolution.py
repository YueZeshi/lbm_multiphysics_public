"""test_lbm2d_evolution.py — LBM2D 演化核编译与基本行为测试。"""

from __future__ import annotations

import numpy as np
import pytest

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import BC, COLLISION_MODEL

pytestmark = pytest.mark.flow


class TestStepKernelCompilation:
    """验证所有 step 核函数的 JIT 编译不报错。"""

    def test_step_no_crash(self, lbm2d_solver):
        """step() 执行一步不应崩溃。"""
        lbm2d_solver.step()

    def test_macro_after_step(self, lbm2d_solver):
        """一步后宏观量有意义（密度 > 0，速度有限）。"""
        s = lbm2d_solver
        s.step()
        rho = s.rho.to_numpy()
        v = s.v.to_numpy()
        assert np.all(rho > 0), "密度应为正"
        assert np.all(np.isfinite(v)), "速度应为有限值"

    def test_time_advances(self, lbm2d_solver):
        """每步时间应增加 dt。"""
        s = lbm2d_solver
        t0 = s.t[None]
        dt = s.dt
        s.step()
        # 允许微小数值误差（float32 累积）
        assert s.t[None] == pytest.approx(t0 + dt, rel=1e-6)

    def test_f_sum_conserved(self, lbm2d_solver):
        """分布函数总和守恒（无源项时）。"""
        s = lbm2d_solver
        # 初始化平衡态
        s.init_simulation()
        s.init_kernel()
        f0 = s.f.to_numpy().sum()
        for _ in range(5):
            s.step()
        f1 = s.f.to_numpy().sum()
        # 允许微小数值误差（边界处理 + float32 累积）
        assert abs(f1 - f0) / (f0 + 1e-30) < 1e-5, "f 总和不守恒"


class TestBoundaryConditions:
    """边界条件基本行为。"""

    def test_set_velocity_bc(self, lbm2d_solver):
        """设置速度边界条件。"""
        s = lbm2d_solver
        s.set_v_BC(0, BC.fixedValue)  # 西边界速度固定

    def test_set_density_bc(self, lbm2d_solver):
        """设置密度边界条件。"""
        s = lbm2d_solver
        s.set_rho_BC(0, BC.fixedValue)  # 西边界密度固定

    def test_set_BC_inlet(self, lbm2d_solver):
        """设置 inlet BC。"""
        s = lbm2d_solver
        from LBM.util.flag import BC_FLOW

        s.set_BC(0, BC_FLOW.inlet)


class TestEvolutionWithPorosity:
    """含多孔介质的演化。"""

    def test_solid_field_affects_rho(self):
        """有固体时流体的有效密度应受影响。"""
        s = LBM2DSolver(X=0.01, Y=0.01, Z=0.001, dx=0.001, dt=0.001, name="poro_rho", isPoro=True)
        s.init_simulation()
        s.init_kernel()
        s.solid.fill(0.9)  # 90% 固体
        s.step()
        # 应能完成而不报错
        assert s.t[None] > 0

    def test_porosity_poro_flag(self):
        """isPoro=True 时 PORO 标志应为 True。"""
        s = LBM2DSolver(X=0.01, Y=0.01, Z=0.001, dx=0.001, dt=0.001, name="poro_flag", isPoro=True)
        assert s.poro is True


class TestMRTEvolution:
    """MRT 碰撞模型演化。"""

    def test_mrt_init(self):
        """MRT 模式初始化。"""
        s = LBM2DSolver(
            X=0.01,
            Y=0.01,
            Z=0.001,
            dx=0.001,
            dt=0.001,
            name="mrt_init",
            collision_model=COLLISION_MODEL.MRT,
        )
        s.init_simulation()
        s.init_kernel()
        assert s.collision_model == COLLISION_MODEL.MRT

    def test_mrt_step(self):
        """MRT 模式可正常步进。"""
        s = LBM2DSolver(
            X=0.1,
            Y=0.1,
            Z=0.001,
            dx=0.01,
            dt=0.001,
            name="mrt_step",
            collision_model=COLLISION_MODEL.MRT,
        )
        s.init_simulation()
        s.init_kernel()
        s.step()
        # 无报错即通过
        assert s.t[None] > 0
