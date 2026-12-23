"""test_flags.py — 枚举定义完整性测试。"""

from __future__ import annotations

from LBM.util import flag


class TestCollisionModel:
    """碰撞模型枚举。"""

    def test_bgk_and_mrt_exist(self):
        assert hasattr(flag, "COLLISION_MODEL")
        assert hasattr(flag.COLLISION_MODEL, "BGK")
        assert hasattr(flag.COLLISION_MODEL, "MRT")


class TestBoundaryCondition:
    """边界条件枚举。"""

    def test_bc_enum_exists(self):
        assert hasattr(flag, "BC")
        # 至少包含 periodic 和 fixedValue
        assert hasattr(flag.BC, "periodic")
        assert hasattr(flag.BC, "fixedValue")


class TestFluidStateEquation:
    """流体状态方程枚举。"""

    def test_eos_exists(self):
        assert hasattr(flag, "FLUID_STATE_EQUATION")
        # canonical spelling since the rename; the old name stays as
        # an IntEnum alias so scripts and gitignored configs keep importing.
        assert hasattr(flag.FLUID_STATE_EQUATION, "COMPRESSIBLE")
        assert hasattr(flag.FLUID_STATE_EQUATION, "IDEAL_GAS")
        assert (flag.FLUID_STATE_EQUATION.IDEAL_GAS
                is flag.FLUID_STATE_EQUATION.COMPRESSIBLE)


class TestPoroModel:
    """多孔介质模型枚举。"""

    def test_poro_model_exists(self):
        assert hasattr(flag, "PORO_MODEL")
        # 至少包含常见模型
        models = flag.PORO_MODEL
        assert hasattr(models, "DARCY") or hasattr(models, "SPHERICAL")


class TestViscosityModel:
    """粘度模型枚举。"""

    def test_viscosity_model_exists(self):
        assert hasattr(flag, "VISCOSITY_MODEL")
        assert hasattr(flag.VISCOSITY_MODEL, "CONSTANT")
        assert hasattr(flag.VISCOSITY_MODEL, "SUTHERLAND")


class TestDiffModel:
    """扩散模型枚举。"""

    def test_diff_model_exists(self):
        assert hasattr(flag, "DIFF_MODEL")
        assert hasattr(flag.DIFF_MODEL, "CONSTANT")
        assert hasattr(flag.DIFF_MODEL, "SCHMIDT")


class TestReactionType:
    """反应类型枚举。"""

    def test_reaction_type_exists(self):
        assert hasattr(flag, "REACTION_TYPE")
        assert hasattr(flag.REACTION_TYPE, "ARREHNIUS")


class TestUNIT:
    """浓度单位枚举。"""

    def test_unit_exists(self):
        assert hasattr(flag, "SPECIE_UNIT")
        assert hasattr(flag.SPECIE_UNIT, "MOLE")
        assert hasattr(flag.SPECIE_UNIT, "MASS")


class TestThermoModel:
    """热力学模型枚举。"""

    def test_thermo_model_exists(self):
        assert hasattr(flag, "THERMO_MODEL")
        assert hasattr(flag.THERMO_MODEL, "CONSTANT")
        assert hasattr(flag.THERMO_MODEL, "NASA7")
        assert hasattr(flag.THERMO_MODEL, "POLYNOMIAL")


class TestBCFlow:
    """流场边界类型枚举。"""

    def test_bc_flow_exists(self):
        assert hasattr(flag, "BC_FLOW")
        assert hasattr(flag.BC_FLOW, "inlet")
        assert hasattr(flag.BC_FLOW, "outlet")
        assert hasattr(flag.BC_FLOW, "wall")


class TestAllFlagClasses:
    """确保所有 flag 类可实例化且包含预期属性。"""

    def test_all_flag_classes_are_int(self):
        """所有枚举值应为整数（用于比较）。"""
        for name in dir(flag):
            obj = getattr(flag, name)
            if isinstance(obj, type) and not name.startswith("_"):
                # 只检查真正的枚举成员（__members__ 包含所有命名成员）
                for member_name, member in obj.__members__.items():
                    if member_name.startswith("_"):
                        continue
                    assert isinstance(member.value, int), (
                        f"{name}.{member_name} = {member.value!r} 不是整数类型"
                    )
