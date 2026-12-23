"""test_lbm2d_init.py — LBM2D 求解器初始化与基础属性测试。"""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.flow


from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import COLLISION_MODEL


class TestBCFieldDataInit:
    """对流边界条件与流控参数的标量场初始化数据验证。"""

    def test_conv_cfl_default(self, lbm2d_solver):
        """conv_cfl[0..3] 默认应为 1.0（每面 CFL 系数）。"""
        cfl = lbm2d_solver.conv_cfl.to_numpy()
        assert cfl.shape == (4,)
        assert cfl[0] == 1.0
        assert cfl[1] == 1.0
        assert cfl[2] == 1.0
        assert cfl[3] == 1.0

    def test_conv_alpha_default(self, lbm2d_solver):
        """conv_alpha[0..3] 默认应为 0.5（松弛因子 α）。"""
        alpha = lbm2d_solver.conv_alpha.to_numpy()
        assert alpha.shape == (4,)
        assert alpha[0] == 0.5
        assert alpha[1] == 0.5
        assert alpha[2] == 0.5
        assert alpha[3] == 0.5

    def test_conv_speed_default(self, lbm2d_solver):
        """conv_speed[0..3] 默认应为 0.0（自动取出口速度）。"""
        speed = lbm2d_solver.conv_speed.to_numpy()
        assert speed.shape == (4,)
        assert speed[0] == 0.0
        assert speed[1] == 0.0
        assert speed[2] == 0.0
        assert speed[3] == 0.0

    def test_flow_kp_default(self, lbm2d_solver):
        """flow_kp[0..3] 默认应为 0.5（比例增益）。"""
        kp = lbm2d_solver.flow_kp.to_numpy()
        assert kp.shape == (4,)
        assert kp[0] == 0.5, f"flow_kp[0]={kp[0]} (expected 0.5)"

    def test_flow_ki_default(self, lbm2d_solver):
        """flow_ki[0..3] 默认应为 0.05（积分增益）。"""
        ki = lbm2d_solver.flow_ki.to_numpy()
        assert ki.shape == (4,)
        assert ki[0] == 0.05, f"flow_ki[0]={ki[0]} (expected 0.05)"

    def test_flow_measure_plane_default(self, lbm2d_solver):
        """flow_measure_plane[0..3] 默认应为 3（测量截面距边界的格子数）。"""
        mp = lbm2d_solver.flow_measure_plane.to_numpy()
        assert mp.shape == (4,)
        assert mp[0] == 3.0, f"flow_measure_plane[0]={mp[0]} (expected 3.0)"

    def test_flow_error_int_default(self, lbm2d_solver):
        """flow_error_int[0..3] 默认应为 0.0（误差积分累积）。"""
        ei = lbm2d_solver.flow_error_int.to_numpy()
        assert ei.shape == (4,)
        assert ei[0] == 0.0

    def test_rho_bc_default(self, lbm2d_solver):
        """rho_BC[0..3] 默认应为 1.0。"""
        rho_bc = lbm2d_solver.rho_BC.to_numpy()
        assert rho_bc.shape == (4,)
        assert rho_bc[0] == 1.0
        assert rho_bc[1] == 1.0
        assert rho_bc[2] == 1.0
        assert rho_bc[3] == 1.0


class TestLBM2DBaseInit:
    """LBM2DSolver 基本初始化。"""

    def test_grid_dimensions(self):
        s = LBM2DSolver(X=0.5, Y=0.3, Z=0.001, dx=0.01, dt=0.001, name="grid_test")
        assert s.nx == 50
        assert s.ny == 30
        assert s.nz == 1

    def test_default_dimensions(self):
        """默认参数：X=1, Y=1, dx=1, dt=1 → 1×1×1 网格。"""
        s = LBM2DSolver(X=1, Y=1, Z=1, name="default_test")
        assert s.nx == 1
        assert s.ny == 1
        assert s.nz == 1

    def test_required_fields_exist(self, lbm2d_solver):
        """速度场、密度场、固体标识场必须存在。"""
        assert hasattr(lbm2d_solver, "rho")
        assert hasattr(lbm2d_solver, "v")
        assert hasattr(lbm2d_solver, "solid")
        assert hasattr(lbm2d_solver, "f")

    def test_boundary_conditions_length(self, lbm2d_solver):
        """边界条件列表长度为 4（东西南北）。"""
        assert len(lbm2d_solver.bc) == 4

    def test_field_shapes(self, lbm2d_solver):
        """所有场 shape 应与网格尺寸匹配（SOA 布局）。"""
        s = lbm2d_solver
        assert s.rho.shape == (s.nx, s.ny, s.nz)
        assert s.v.shape == (s.nx, s.ny, s.nz)
        assert s.f_comp[0].shape == (s.nx, s.ny)

    def test_dx_dt_attributes(self):
        """dx 和 dt 属性应正确存储。"""
        s = LBM2DSolver(X=0.1, Y=0.1, Z=0.001, dx=0.005, dt=0.0005, name="dt_test")
        assert s.dx == 0.005
        assert s.dt == 0.0005

    def test_name_attribute(self):
        """name 属性正确存储。"""
        s = LBM2DSolver(X=1, Y=1, Z=1, name="my_solver")
        assert s.name == "my_solver"


class TestCollisionModel:
    """碰撞模型配置。"""

    def test_default_collision_bgk(self):
        s = LBM2DSolver(X=1, Y=1, Z=1, name="bgk_test")
        assert s.collision_model == COLLISION_MODEL.BGK

    def test_mrt_collision_model(self):
        s = LBM2DSolver(X=1, Y=1, Z=1, name="mrt_test", collision_model=COLLISION_MODEL.MRT)
        assert s.collision_model == COLLISION_MODEL.MRT


class TestThermalInit:
    """热模块初始化。"""

    def test_thermal_fields_exist_when_enabled(self):
        s = LBM2DSolver(
            X=0.1, Y=0.1, Z=0.001, dx=0.01, dt=0.001, name="thermal_test", isThermal=True
        )
        s.init_simulation()
        s.init_kernel()
        assert hasattr(s, "TS")
        assert hasattr(s, "TF")

    def test_solid_Trange(self):
        s = LBM2DSolver(
            X=0.1, Y=0.1, Z=0.001, dx=0.01, dt=0.001, name="thermal_trange", isThermal=True
        )
        s.init_simulation()
        s.init_kernel()
        s.set_solid_Trange([300, 1300])
        assert s.TS.v_ref == 300.0
        assert s.TS.v_scale == 1000.0

    def test_fluid_Trange(self):
        s = LBM2DSolver(
            X=0.1, Y=0.1, Z=0.001, dx=0.01, dt=0.001, name="fluid_trange", isThermal=True
        )
        s.init_simulation()
        s.init_kernel()
        s.set_fluid_Trange([300, 1300])
        assert s.TF.v_ref == 300.0
        assert s.TF.v_scale == 1000.0


class TestChemistryInit:
    """化学模块初始化。"""

    def test_species_empty_initially(self):
        s = LBM2DSolver(X=0.1, Y=0.1, Z=0.001, dx=0.01, dt=0.001, name="chem_test", isChemical=True)
        assert hasattr(s, "species")
        assert len(s.species) == 0
        assert len(s.specieName) == 0

    def test_add_specie(self):
        s = LBM2DSolver(
            X=0.1, Y=0.1, Z=0.001, dx=0.01, dt=0.001, name="specie_test", isChemical=True
        )
        s.set_specie("Wood", Fix=True, molemass=1.0)
        assert len(s.species) == 1
        assert s.specieName[0] == "Wood"
        assert s.species[0].fix is True

    def test_inert_specie(self):
        s = LBM2DSolver(
            X=0.1, Y=0.1, Z=0.001, dx=0.01, dt=0.001, name="inert_test", isChemical=True
        )
        s.set_specie("N2", Fix=False, molemass=0.028)
        s.set_inert_specie("N2")
        assert s.inertSpecie.name == "N2"

    def test_add_reaction_no_crash(self):
        s = LBM2DSolver(
            X=0.1, Y=0.1, Z=0.001, dx=0.01, dt=0.001, name="reaction_test", isChemical=True
        )
        s.set_specie("Wood", Fix=True, molemass=1.0)
        s.set_specie("Char", Fix=True, molemass=1.0)
        s.set_specie("N2", Fix=False, molemass=0.028)
        s.init_simulation()
        # 添加反应不应崩溃
        s.add_reaction("Wood => 1.0 Char", A=5e5, Ea=15000, b=1.0, Tmin=300.0)


class TestPoroInit:
    """多孔介质模块初始化。"""

    def test_solid_field_allocated(self, lbm2d_solver):
        assert hasattr(lbm2d_solver, "solid")
        # solid 默认应全为 0（无固体）
        solid_np = lbm2d_solver.solid.to_numpy()
        assert solid_np.shape == (lbm2d_solver.nx, lbm2d_solver.ny, lbm2d_solver.nz)

    def test_solid_can_be_set(self):
        s = LBM2DSolver(X=0.1, Y=0.1, Z=0.001, dx=0.01, dt=0.001, name="solid_set", isPoro=True)
        s.init_simulation()
        s.init_kernel()
        s.solid.fill(0.5)
        solid_np = s.solid.to_numpy()
        assert np.allclose(solid_np, 0.5)


class TestInitSimulation:
    """init_simulation 后的状态。"""

    def test_f_distributions_allocated(self, lbm2d_solver):
        """f 分布函数场已分配（SOA 布局）。"""
        assert lbm2d_solver.f_comp[0].shape == (lbm2d_solver.nx, lbm2d_solver.ny)

    def test_micro_time_zero(self, lbm2d_solver):
        """t 初始值为 0。"""
        assert lbm2d_solver.t[None] == 0.0

    def test_even_step_false_initially(self, lbm2d_solver):
        """even_step 初始为 False (0)。"""
        assert lbm2d_solver.even_step[None] == 0
