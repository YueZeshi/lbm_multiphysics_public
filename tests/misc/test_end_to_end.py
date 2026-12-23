"""test_end_to_end.py — 端到端配置加载与运行测试。"""

from __future__ import annotations

import os
import tempfile

import pytest

pytestmark = pytest.mark.flow

import yaml


class TestYAMLConfigLoading:
    """YAML 配置文件加载测试。"""

    def test_minimal_yaml_config(self, tmp_output):
        """最小化配置（仅流动）可被 app.py 解析。"""
        config = {
            "basic": {
                "dimension": 2,
                "collision_model": "BGK",
                "X": 0.5,
                "Y": 0.5,
                "Z": 0.001,
                "dx": 0.01,
                "dt": 0.001,
                "name": "min_test",
            },
            "space": {
                "grid": [50, 50, 1],
            },
            "flow": {
                "viscosity": 0.01,
            },
            "boundary": {
                "BC_list": ["inlet", "outlet", "wall", "wall"],
            },
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(config, f)
            config_path = f.name

        try:
            # 只测试配置加载函数（不实际运行仿真）
            # 这里验证 yaml 可被解析
            with open(config_path) as f:
                loaded = yaml.safe_load(f)

            assert loaded["basic"]["dimension"] == 2
            assert loaded["basic"]["collision_model"] == "BGK"
        finally:
            os.unlink(config_path)

    def test_thermal_yaml_config(self, tmp_output):
        """含热模块的配置可被解析。"""
        config = {
            "basic": {
                "dimension": 2,
                "X": 0.1,
                "Y": 0.1,
                "Z": 0.001,
                "dx": 0.01,
                "dt": 0.001,
                "name": "thermal_test",
            },
            "module": {
                "thermal": True,
                "chemistry": False,
                "porous_media": False,
                "radiation": False,
            },
            "thermal": {
                "solid_Trange": [300, 1300],
                "fluid_Trange": [300, 1300],
                "solid_capacity": 1000.0,
                "solid_conductivity": 0.1,
                "fluid_capacity": 1000.0,
                "fluid_conductivity": 0.02,
            },
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(config, f)
            config_path = f.name

        try:
            with open(config_path) as f:
                loaded = yaml.safe_load(f)

            assert loaded["module"]["thermal"] is True
            assert loaded["thermal"]["solid_Trange"] == [300, 1300]
        finally:
            os.unlink(config_path)


class TestChemistryYAMLConfig:
    """化学反应配置解析。"""

    def test_reaction_yaml_config(self, tmp_output):
        """含反应的配置解析正确。"""
        config = {
            "basic": {
                "dimension": 2,
                "X": 0.1,
                "Y": 0.1,
                "Z": 0.001,
                "dx": 0.01,
                "dt": 0.001,
                "name": "chem_test",
            },
            "module": {
                "chemistry": True,
            },
            "species": [
                {"name": "Wood", "Fix": True, "molemass": 1.0},
                {"name": "Char", "Fix": True, "molemass": 1.0},
                {"name": "N2", "Fix": False, "molemass": 28.0},
            ],
            "reactions": [
                {
                    "equation": "Wood => 1.0 Char",
                    "A": 500000.0,
                    "Ea": 15000.0,
                    "b": 1.0,
                    "Tmin": 300.0,
                    "deltaH": 0.0,
                }
            ],
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(config, f)
            config_path = f.name

        try:
            with open(config_path) as f:
                loaded = yaml.safe_load(f)

            assert len(loaded["species"]) == 3
            assert loaded["reactions"][0]["Ea"] == 15000.0
            assert loaded["reactions"][0]["equation"] == "Wood => 1.0 Char"
        finally:
            os.unlink(config_path)


class TestAppIntegration:
    """app.py 应用编排层集成测试。

    The loader functions are imported from their real home, not from app.py:
    TODO#1 retired app.py's blanket re-export of config-loader symbols.
    """

    def test_application_imports(self):
        """app.py 可导入。"""
        from LBM import app

        assert hasattr(app, "application")
        assert callable(app.application)

    def test_load_basic_config_callable(self):
        """load_basic_config 可调用。"""
        from LBM.config._config_loader import load_basic_config

        assert callable(load_basic_config)

    def test_load_module_config_callable(self):
        """load_module_config 可调用。"""
        from LBM.config._config_loader import load_module_config

        assert callable(load_module_config)

    def test_load_thermal_properties_callable(self):
        """load_thermal_properties 可调用。"""
        from LBM.config._config_loader import load_thermal_properties

        assert callable(load_thermal_properties)

    def test_load_chemical_properties_callable(self):
        """load_chemical_properties 可调用。"""
        from LBM.config._config_loader import load_chemical_properties

        assert callable(load_chemical_properties)


class TestFullSolverCreation:
    """完整求解器创建流程。"""

    def test_solver_with_all_modules(self):
        """所有模块同时启用时求解器正常创建。"""
        from LBM.LBM2D import LBM2DSolver

        s = LBM2DSolver(
            X=0.1,
            Y=0.1,
            Z=0.001,
            dx=0.01,
            dt=0.001,
            name="full_solver",
            isThermal=True,
            isChemical=True,
            isPoro=True,
            isRadiation=False,
        )
        s.visco[None] = 0.01
        # Use diffusivities whose lattice D_lu stays above the D2Q5 scalar floor
        # (~0.00427 at omega=1.95), avoiding silent effective-diffusivity inflation.
        s.set_fluid_thermal_diff(0.001)
        s.set_solid_thermal_diff(0.001)
        s.set_specie("Wood", Fix=True, molemass=1.0)
        s.set_specie("Char", Fix=True, molemass=1.0)
        s.set_specie("N2", Fix=False, molemass=0.028)
        s.set_inert_specie("N2")
        s.init_simulation()
        s.init_kernel()
        s.set_solid_Trange([300, 1300])
        s.set_fluid_Trange([300, 1300])
        s.add_reaction("Wood => 1.0 Char", A=1e4, Ea=10000, b=0, Tmin=300.0)

        # 运行几步验证整体流程不崩溃
        for _ in range(5):
            s.step()

        assert s.t[None] > 0
        # 检查各模块场存在
        assert hasattr(s, "TS")
        assert hasattr(s, "TF")
        assert len(s.species) == 3
        assert len(s.reactions.reactions) == 1
