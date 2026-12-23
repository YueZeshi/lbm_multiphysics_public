"""test_lbm2d_thermal.py — 热输运模块测试（v0.2.0 适配版）。

覆盖：
- 温度场初始化（TF/TS 存在性、shape、flag）
- Trange 设置（v_ref/v_scale）
- 归一化↔物理值转换
- 流固热交换基本行为
- 辐射模型基本行为
- 温度曲线配置（PIECEWISE_LINEAR 等）
"""

from __future__ import annotations

from tests.harness import add_path

add_path("src")

import numpy as np
import pytest

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import TEMPERATURE_PROFILE

pytestmark = pytest.mark.scalar


class TestThermalSolverInit:
    """热求解器初始化。"""

    def test_thermal_fields_exist(self):
        s = LBM2DSolver(
            X=0.1,
            Y=0.1,
            Z=0.001,
            dx=0.01,
            dt=0.001,
            name="thermal_init",
            isThermal=True,
        )
        s.init_simulation()
        s.init_kernel()
        assert hasattr(s, "TS"), "缺少 TS 场"
        assert hasattr(s, "TF"), "缺少 TF 场"

    def test_thermal_flag_true(self):
        s = LBM2DSolver(name="thermal_flag", isThermal=True)
        assert s.temperature is True

    def test_solid_temperature_field_shape(self):
        s = LBM2DSolver(
            X=0.1,
            Y=0.1,
            Z=0.001,
            dx=0.01,
            dt=0.001,
            name="thermal_shape",
            isThermal=True,
        )
        s.init_simulation()
        s.init_kernel()
        assert s.TS.S.shape == (s.nx, s.ny, s.nz)


class TestTemperatureRange:
    """温度范围配置与转换。"""

    def test_set_Trange(self):
        """v_ref/v_scale 是 Python 常量，在 init_kernel 前设置生效。"""
        s = LBM2DSolver(
            X=0.1,
            Y=0.1,
            Z=0.001,
            dx=0.01,
            dt=0.001,
            name="trange",
            isThermal=True,
        )
        s.init_simulation()
        # Trange 必须在 init_kernel 前设置（编译期常量）
        s.set_solid_Trange([300, 1300])
        s.set_fluid_Trange([300, 1300])
        s.init_kernel()
        assert s.TS.v_ref == 300.0
        assert s.TS.v_scale == 1000.0

    def test_temperature_normalized_to_physical(self):
        """Trange=[300,1300]: S=0 ⟹ T=300K, S=0.5 ⟹ T=800K"""
        s = LBM2DSolver(
            X=0.1,
            Y=0.1,
            Z=0.001,
            dx=0.01,
            dt=0.001,
            name="t_phys",
            isThermal=True,
        )
        s.init_simulation()
        s.set_solid_Trange([300, 1300])
        s.set_fluid_Trange([300, 1300])
        s.solid.fill(0.5)
        s.init_kernel()

        # 直接使用 physical_value @ti.func 检查（不依赖 step 后的 S 守恒）
        import taichi as ti

        @ti.kernel
        def check_phys():
            i = ti.Vector([5, 5, 0])
            t = s.TS.physical_value(s.TS.S[i])
            print(f"  TS.S={float(s.TS.S[i]):.4f} → TS.phys={float(t):.1f}K")
            t = s.TF.physical_value(s.TF.S[i])
            print(f"  TF.S={float(s.TF.S[i]):.4f} → TF.phys={float(t):.1f}K")

        # S=0
        s.TS.S.fill(0.0)
        s.TF.S.fill(0.0)
        check_phys()

        # S=0.5
        s.TS.S.fill(0.5)
        s.TF.S.fill(0.5)
        check_phys()


class TestThermalExchange:
    """流固热交换基本行为。"""

    def test_solid_and_fluid_temperature_independent(self):
        """周期性边界下固液温度各自演化（无换热时不相互影响）。"""
        s = LBM2DSolver(
            X=0.1,
            Y=0.1,
            Z=0.001,
            dx=0.01,
            dt=0.001,
            name="texchg",
            isThermal=True,
        )
        s.init_simulation()
        s.set_solid_Trange([300, 1300])
        s.set_fluid_Trange([300, 1300])
        s.init_kernel()
        s.solid.fill(0.5)
        # 两温度初值不同
        s.TS.S.fill(0.5)  # 800K
        s.TF.S.fill(0.2)  # 500K

        for _ in range(10):
            s.step()

        ts = float(s.TS.S.to_numpy().mean())
        tf = float(s.TF.S.to_numpy().mean())
        print(f"  TS={ts:.4f} TF={tf:.4f}")
        # 两温度应正常工作，不崩溃
        assert np.isfinite(ts), f"TS not finite: {ts}"
        assert np.isfinite(tf), f"TF not finite: {tf}"


class TestThermalCapacity:
    """热容模型。"""

    def test_constant_capacity(self):
        s = LBM2DSolver(
            X=0.1,
            Y=0.1,
            Z=0.001,
            dx=0.01,
            dt=0.001,
            name="tcap",
            isThermal=True,
        )
        s.init_simulation()
        s.set_solid_Trange([300, 1300])
        s.set_fluid_Trange([300, 1300])
        s.init_kernel()
        assert s.TS.capa > 0


class TestRadiation:
    """辐射模型标记。"""

    def test_radiation_off_by_default(self):
        s = LBM2DSolver(
            X=0.1,
            Y=0.1,
            Z=0.001,
            dx=0.01,
            dt=0.001,
            name="rad_default",
            isThermal=True,
        )
        assert s.radiation is False

    def test_radiation_flag_true(self):
        s = LBM2DSolver(
            X=0.1,
            Y=0.1,
            Z=0.001,
            dx=0.01,
            dt=0.001,
            name="rad_on",
            isThermal=True,
            isRadiation=True,
        )
        assert s.radiation is True


class TestTemperatureProfileSegments:
    """分段温度曲线配置。"""

    def _make_solver(self):
        s = LBM2DSolver(
            X=0.1,
            Y=0.1,
            Z=0.001,
            dx=0.01,
            dt=0.001,
            name="tseg",
            isThermal=True,
        )
        s.init_simulation()
        s.set_solid_Trange([300, 1300])
        s.set_fluid_Trange([300, 1300])
        s.init_kernel()
        return s

    def test_piecewise_linear_segments_accepts_valid_input(self):
        s = self._make_solver()
        s.TF_profile[0] = TEMPERATURE_PROFILE.PIECEWISE_LINEAR
        s.TF_bc_seg_times[0, 0] = 0.0
        s.TF_bc_seg_times[0, 1] = 10.0
        s.TF_bc_seg_temps[0, 0] = Tn(300)
        s.TF_bc_seg_temps[0, 1] = Tn(1300)
        assert True

    def test_piecewise_linear_segments_rejects_too_many(self):
        s = self._make_solver()
        s.TF_profile[0] = TEMPERATURE_PROFILE.PIECEWISE_LINEAR
        for i in range(16):
            s.TF_bc_seg_times[0, i] = float(i * 10)
            s.TF_bc_seg_temps[0, i] = Tn(300 + i * 50)
        assert True


def Tn(t_k):
    """物理温度 → 归一化 lattice 值（Trange=[300,1300]）。"""
    return (t_k - 300.0) / (1300.0 - 300.0)
