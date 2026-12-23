"""test_slbm3d.py — SLBM 3D solver tests.

判据类型（报告 §28.2）：与 `test_lbm3d.py` 同形态——**(f) 有界性 + 属性/接线**为主，
无绝对守恒账。SLBM 的守恒读数在 `test_lbm3d_conservation_gates.py`：Σρ 那腿 SLBM 的实测
漂移 **2.233e-04**，比 AB/AA 大 4 个量级（台账 **A13**，未修），所以该门的门限按格式分档；
blob 绝对质量腿 SLBM 则**通过**（5.5e-08，对 A11 的负零阶矩钳位免疫）。
"""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.slbm


class TestSlbmSolver3DImport:
    """SLBM 3D 模块导入。"""

    def test_slbm3d_module_importable(self):
        from LBM.LBM3D._slbm import SlbmSolver3D

        assert callable(SlbmSolver3D)

    def test_slbm3d_bgk_func_importable(self):
        from LBM.LBM3D._slbm import slbm_bgk_cell_3d

        assert callable(slbm_bgk_cell_3d)

    def test_slbm3d_kernel_importable(self):
        from LBM.LBM3D._slbm import _step_bgk_kernel

        assert callable(_step_bgk_kernel)


class TestSlbmSolver3DInit:
    """SLBM 3D 初始化。"""

    def test_slbm3d_init(self):
        from LBM.LBM3D import LBM3DSolver
        from LBM.LBM3D._slbm import SlbmSolver3D

        s = LBM3DSolver(
            X=0.2,
            Y=0.2,
            Z=0.2,
            dx=0.01,
            dt=0.001,
            name="slbm3d_test",
            isThermal=False,
            isChemical=False,
        )
        s.static_init_kernel()
        slbm = SlbmSolver3D(s)
        assert slbm.LBM is s
        assert slbm._slbm_nu[None] == pytest.approx(2e-5, rel=1e-5)


class TestSlbmSolver3DStep:
    """SLBM 3D 单步推进。"""

    def test_slbm3d_bgk_step(self):
        from LBM.LBM3D import LBM3DSolver
        from LBM.LBM3D._slbm import SlbmSolver3D

        s = LBM3DSolver(
            X=0.2,
            Y=0.2,
            Z=0.2,
            dx=0.01,
            dt=0.001,
            name="slbm3d_step",
            isThermal=False,
            isChemical=False,
            collision_model=0,  # BGK
        )
        s.static_init_kernel()
        slbm = SlbmSolver3D(s)

        # Manually set initial rho = 1, u = 0
        s.rho.fill(1.0)
        s.v.fill([0.0, 0.0, 0.0])

        # One SLBM step
        slbm.step()
        r = s.rho.to_numpy()
        assert np.all(np.isfinite(r)), "NaN after SLBM 3D BGK step"

    def test_slbm3d_bgk_multi_step(self):
        from LBM.LBM3D import LBM3DSolver
        from LBM.LBM3D._slbm import SlbmSolver3D

        s = LBM3DSolver(
            X=0.2,
            Y=0.2,
            Z=0.2,
            dx=0.01,
            dt=0.001,
            name="slbm3d_multi",
            isThermal=False,
            isChemical=False,
            collision_model=0,  # BGK
        )
        s.static_init_kernel()
        slbm = SlbmSolver3D(s)
        s.rho.fill(1.0)
        s.v.fill([0.0, 0.0, 0.0])

        for _ in range(10):
            slbm.step()

        r = s.rho.to_numpy()
        v = s.v.to_numpy()
        assert np.all(np.isfinite(r)), "NaN after SLBM 3D 10 steps"
        assert np.all(np.isfinite(v)), "NaN in velocity"
        assert r.min() > 0, f"rho negative: min={r.min():.4f}"


class TestSlbmSolver3DMRT:
    """SLBM 3D MRT 碰撞模式。"""

    def test_slbm3d_mrt_step(self):
        """SLBM 3D MRT 单步推进 — 无 NaN。"""
        from LBM.LBM3D import LBM3DSolver
        from LBM.LBM3D._slbm import SlbmSolver3D

        s = LBM3DSolver(
            X=0.2,
            Y=0.2,
            Z=0.2,
            dx=0.01,
            dt=0.001,
            name="slbm3d_mrt_step",
            isThermal=False,
            isChemical=False,
            collision_model=1,  # MRT
        )
        s.static_init_kernel()
        slbm = SlbmSolver3D(s)
        s.rho.fill(1.0)
        s.v.fill([0.0, 0.0, 0.0])

        slbm.step()
        r = s.rho.to_numpy()
        v = s.v.to_numpy()
        assert np.all(np.isfinite(r)), "NaN after SLBM 3D MRT single step"
        assert np.all(np.isfinite(v)), "NaN in velocity after MRT step"
        assert r.min() > 0, f"rho negative: min={r.min():.4f}"

    def test_slbm3d_mrt_multi_step(self):
        """SLBM 3D MRT 多步推进 (10 steps) — 无 NaN、速度有限。"""
        from LBM.LBM3D import LBM3DSolver
        from LBM.LBM3D._slbm import SlbmSolver3D

        s = LBM3DSolver(
            X=0.2,
            Y=0.2,
            Z=0.2,
            dx=0.01,
            dt=0.001,
            name="slbm3d_mrt_multi",
            isThermal=False,
            isChemical=False,
            collision_model=1,  # MRT
        )
        s.static_init_kernel()
        slbm = SlbmSolver3D(s)
        s.rho.fill(1.0)
        s.v.fill([0.0, 0.0, 0.0])

        for _ in range(10):
            slbm.step()

        r = s.rho.to_numpy()
        v = s.v.to_numpy()
        assert np.all(np.isfinite(r)), "NaN after SLBM 3D MRT 10 steps"
        assert np.all(np.isfinite(v)), "NaN in velocity after MRT 10 steps"
        assert r.min() > 0, f"rho negative: min={r.min():.4f}"
        # Velocity should remain small (no external forcing, uniform IC)
        assert np.max(np.abs(v)) < 1e-4, f"Velocity too large: max={np.max(np.abs(v)):.6e}"

    def test_slbm3d_mrt_50_steps(self):
        """SLBM 3D MRT 50步稳定性 — 无 NaN、rho 守恒。"""
        from LBM.LBM3D import LBM3DSolver
        from LBM.LBM3D._slbm import SlbmSolver3D

        s = LBM3DSolver(
            X=0.2,
            Y=0.2,
            Z=0.2,
            dx=0.01,
            dt=0.001,
            name="slbm3d_mrt_50",
            isThermal=False,
            isChemical=False,
            collision_model=1,  # MRT
        )
        s.static_init_kernel()
        slbm = SlbmSolver3D(s)
        s.rho.fill(1.0)
        s.v.fill([0.0, 0.0, 0.0])

        for _ in range(50):
            slbm.step()

        r = s.rho.to_numpy()
        v = s.v.to_numpy()
        assert np.all(np.isfinite(r)), "NaN after SLBM 3D MRT 50 steps"
        assert np.all(np.isfinite(v)), "NaN in velocity after MRT 50 steps"
        assert r.min() > 0, f"rho negative: min={r.min():.4f}"
        # Mass conservation: total rho should remain close to initial sum
        rho_init = 1.0
        rho_mean = np.mean(r)
        assert abs(rho_mean - rho_init) < 1e-3, (
            f"rho mean drift: {rho_mean:.6f} (init {rho_init})"
        )
        # Velocity should stay bounded
        assert np.max(np.abs(v)) < 1e-3, f"Velocity too large: max={np.max(np.abs(v)):.6e}"


class TestSlbmSolver3DLongStability:
    """SLBM 3D 长时间稳定性 (BGK + MRT)。"""

    def test_slbm3d_bgk_50_steps(self):
        """SLBM 3D BGK 50步稳定性 — 无 NaN、rho 守恒。"""
        from LBM.LBM3D import LBM3DSolver
        from LBM.LBM3D._slbm import SlbmSolver3D

        s = LBM3DSolver(
            X=0.2,
            Y=0.2,
            Z=0.2,
            dx=0.01,
            dt=0.001,
            name="slbm3d_bgk_50",
            isThermal=False,
            isChemical=False,
            collision_model=0,  # BGK
        )
        s.static_init_kernel()
        slbm = SlbmSolver3D(s)
        s.rho.fill(1.0)
        s.v.fill([0.0, 0.0, 0.0])

        for _ in range(50):
            slbm.step()

        r = s.rho.to_numpy()
        v = s.v.to_numpy()
        assert np.all(np.isfinite(r)), "NaN after SLBM 3D BGK 50 steps"
        assert np.all(np.isfinite(v)), "NaN in velocity after BGK 50 steps"
        assert r.min() > 0, f"rho negative: min={r.min():.4f}"
        # Mass conservation
        rho_mean = np.mean(r)
        assert abs(rho_mean - 1.0) < 1e-3, (
            f"rho mean drift: {rho_mean:.6f}"
        )


class TestSlbmSolver3DThermalSource:
    """SLBM 3D 热源步——F08 解析交换活性腿（ 审计 P2 修复门）。

    `_slbm_source_step_kernel` 的温度/交换分支由 `ti.static(lbm.temperature)`
    编译时门控：本文件其余测试全部 `isThermal=False`，该分支被整体编译掉，
    所以把显式 `dH=h·ΔT·dt` 换成 `analytic_exchange_heat`（与 2D AB/AA、
    3D _evolution 三处、ax 对齐，R13）的改动此前没有任何测试编译过它。
    本类补上编译+行为门：热气体必须加热冷固体、不得过冲、全程有限。
    """

    def test_slbm3d_thermal_exchange_direction(self):
        from LBM.LBM3D import LBM3DSolver
        from LBM.util.flag import STREAMING_MODEL

        s = LBM3DSolver(
            X=0.04,
            Y=0.04,
            Z=0.04,
            dx=0.01,
            dt=1e-5,
            name="slbm3d_thermal_src",
            isThermal=True,
            isChemical=False,
            streaming_model=STREAMING_MODEL.SLBM,
        )
        s.set_solid_Trange((300.0, 1300.0))
        s.set_fluid_Trange((300.0, 1300.0))
        s.init_simulation()
        # 多孔床（0<solid<1 才进交换分支）；rhos>tol 防伪物理爆炸
        s.solid.fill(0.5)
        s.rhos.fill(500.0)
        s.TS.exchangeSurface.fill(1.0e4)
        s.TS.exchangeCoef.fill(1.0e3)
        s.TF.S.fill(0.8)  # 1100 K 气相
        s.TS.S.fill(0.2)  # 500 K 固相
        s.init_kernel()

        tf0 = float(s.TF.S.to_numpy().mean())
        ts0 = float(s.TS.S.to_numpy().mean())
        for _ in range(20):
            s.step()
        tf1 = float(s.TF.S.to_numpy().mean())
        ts1 = float(s.TS.S.to_numpy().mean())

        assert np.isfinite(tf1) and np.isfinite(ts1), "NaN in TF/TS.S"
        assert ts1 > ts0, f"cold solid must warm toward the hot gas: {ts0} -> {ts1}"
        assert tf1 < tf0, f"hot gas must cool toward the cold solid: {tf0} -> {tf1}"
        assert ts1 < tf1, f"no overshoot: {ts1} must stay below {tf1}"
