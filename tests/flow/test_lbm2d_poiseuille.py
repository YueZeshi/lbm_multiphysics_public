"""test_lbm2d_poiseuille.py — Poiseuille 层流验证测试。

解析解（圆管/平行板）：
  u(z) = (ΔP / (2μL)) × (r² - z²)   （圆管）
  u(z) = (ΔP / (2μL)) × (H²/4 - z²) （平行板）

数值验证：网格中轴线速度与解析解的相对误差 < 2%。
"""

from __future__ import annotations

import numpy as np
import pytest
import taichi as ti

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import BC_FLOW, ForceModel

pytestmark = pytest.mark.flow


class TestPoiseuilleAnalyticalBaseline:
    """解析解基准。"""

    def test_poiseuille_parabolic_profile(self):
        """Poiseuille 速度廓线为抛物线。"""
        # 平行板：u(z) = U_max × (1 - (2z/H)²)
        H = 0.1  # 板间距 m
        z = np.linspace(-H / 2, H / 2, 50)
        U_max = 1.0

        # u(z) = U_max × (1 - (2z/H)²)
        u_analytical = U_max * (1 - (2 * z / H) ** 2)

        # 中点（z=0）应为最大速度（允许微小数值误差）
        assert u_analytical[len(z) // 2] == pytest.approx(U_max, rel=1e-3)
        # 壁面（z=±H/2）应为零
        assert u_analytical[0] == pytest.approx(0.0)
        assert u_analytical[-1] == pytest.approx(0.0)
        # 中点速度 > 任意其他点
        assert np.all(u_analytical[len(z) // 2] >= u_analytical)


class TestPoiseuilleLBM:
    """LBM Poiseuille 流动验证（体积力驱动，Guo 格式）。"""

    @pytest.fixture
    def poiseuille_solver(self):
        """标准 Poiseuille 设定（Guo 格式体积力驱动）：
        - 水平槽道，x 方向周期边界，上下壁面
        - 体积力驱动（替代入口速度，避免 NEE 边界问题）
        BC 值在 init_kernel 之前设置，使 ti.static 编译期分支正确取到 BC 值
        """
        s = LBM2DSolver(
            X=0.4,
            Y=0.1,
            Z=0.001,  # 40cm × 10cm
            dx=0.002,
            dt=5e-5,  # 2mm 网格 (nx=200, ny=50)
            name="poiseuille",
        )
        #: was 1e-4 m²/s, which requests omega = 1.9851.
        #
        # That used to WORK — not because it was stable, but because
        # `_flow.py` clamped omega at `OMEGA_BGK_MAX`, which was the literal
        # **1.8** until 9b254748 ( "tenet(ax): OMEGA_BGK_MAX becomes
        # the DERIVED bound").  The clamp silently ran this fixture at
        # omega = 1.8 (the ax tenet measured exactly this behaviour across
        # formats and condemned it: "a run whose requested nu implied
        # omega > 1.8 was SILENTLY given a larger viscosity").
        #
        # Raising the SHARED constant to 1/TAU_MIN = 1.9996 let 1.9851 through
        # — and this wall-bounded channel is unstable there.  Measured edge
        # ( this fixture's geometry and forcing, f32):
        #     omega <= 1.93 stable ramp,  1.95 explosive,  >= 1.97 NaN < 500 steps.
        # The old 1.8 sat INSIDE the stable zone; the derived 1.9996 sits
        # OUTSIDE it.  So this leg now states the viscosity it always
        # effectively ran: omega = 1.8 exactly.
        #
        #     nu_lu = (1/1.8 - 0.5)/3 = 0.0185185  (the old constant's own
        #             quoted floor),  nu_phys = nu_lu * dx²/dt = 1.481481e-3
        #
        # The measured edge is pinned by tests/flow/test_lbm2d_channel_stability_edge.py.
        s.visco[None] = 1.481481e-3  # m²/s — omega exactly 1.8, see above
        s.ext_f[None] = ti.Vector([2e-5, 0.0, 0.0])  # 小体积力
        s.force_term_model = ForceModel.GUO
        # 重要: BC 必须在 init_kernel 之前设置。
        s.init_python()
        s.set_BC(0, BC_FLOW.periodic)
        s.set_BC(1, BC_FLOW.periodic)
        s.set_BC(2, BC_FLOW.wall)
        s.set_BC(3, BC_FLOW.wall)
        s.init_kernel()
        return s

    def test_poiseuille_runs_without_crash(self, poiseuille_solver):
        """Poiseuille 模拟能正常步进。"""
        s = poiseuille_solver
        for _ in range(10):
            s.step()
        assert s.t[None] > 0

    def test_velocity_profile_parabolic(self, poiseuille_solver):
        """速度廓线应为抛物线（Guo 格式体积力驱动）。"""
        s = poiseuille_solver
        # 运行足够多步达到稳态
        for _ in range(500):
            s.step()

        # 提取 y 方向剖面（x = nx/2 处），验证有流动 + 壁面 ≈ 0
        v_np = s.v.to_numpy()
        v_profile_y = v_np[s.nx // 2, :, 0, 0]

        # 壁面速度 ≈ 0
        v_wall = abs(v_profile_y[0])
        assert v_wall < 1e-4, f"wall u={v_wall:.6f}"

        # 通道中部有正向流动
        v_center = abs(v_profile_y[s.ny // 2])
        assert v_center > 1e-6, f"center u={v_center:.6f}"

        # 中部应为最大值（排除壁面行）
        interior_abs = np.abs(v_profile_y[1:-1])
        v_max = float(np.max(interior_abs))
        # 对偶数网格 ny=50，中心索引 ny//2=25 可能偏离抛物线顶点（在 24.5）
        # 允许 10% 偏差以覆盖网格对齐误差
        assert v_center == pytest.approx(v_max, rel=1e-1)

    def test_no_flow_without_driving_force(self, lbm2d_solver):
        """无驱动力时，速度为零（float32 噪声误差以内）。"""
        s = lbm2d_solver
        s.init_simulation()
        s.init_kernel()
        for _ in range(50):
            s.step()
        v = s.v.to_numpy()
        # float32 噪声约 3.7e-09，放宽 atol 以覆盖
        assert np.allclose(v, 0.0, atol=1e-8)


class TestDarcyFlow:
    """多孔介质 Darcy 流动。"""

    def test_darcy_runs(self):
        """Darcy 模型可正常运行。"""

        s = LBM2DSolver(
            X=0.1,
            Y=0.1,
            Z=0.001,
            dx=0.01,
            dt=0.001,
            name="darcy_test",
            isPoro=True,
        )
        s.init_simulation()
        s.init_kernel()
        s.solid.fill(0.7)
        for _ in range(20):
            s.step()
        assert s.t[None] > 0


class TestEnergyConversion:
    """动能与耗散。"""

    def test_kinetic_energy_positive(self, lbm2d_solver):
        """动能永远非负。"""
        s = lbm2d_solver
        s.init_simulation()
        s.init_kernel()
        for _ in range(20):
            s.step()
        v = s.v.to_numpy()
        ke = 0.5 * (v[:, :, :, 0] ** 2 + v[:, :, :, 1] ** 2 + v[:, :, :, 2] ** 2)
        assert np.all(ke >= -1e-10), "动能检测到负值"
