"""test_mrt_split_stability.py — MRT+SPLIT 稳定性验证。

验证 MRT 碰撞 + SPLIT 流场模式在 2000 步后无 NaN/发散。
历史：旧版 MRT 逆变换系数错误导致 ~step 43 发散。

注意：body force 方向取决于求解器内部约定，测试只验证数值稳定性，
不依赖特定流向假设。
"""

import numpy as np
import pytest

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL

pytestmark = [pytest.mark.flow, pytest.mark.slow]


class TestMRTSplitStability:
    """MRT+SPLIT 组合的长时稳定性测试。"""

    NX, NY = 30, 15
    DX = 1e-3
    DT = 1e-5
    STEPS = 2000

    @pytest.fixture(scope="class")
    def solver(self):
        """创建 MRT+SPLIT 求解器，运行 2000 步。"""
        lx = self.NX * self.DX
        ly = self.NY * self.DX
        s = LBM2DSolver(
            X=lx,
            Y=ly,
            Z=0.001,
            dx=self.DX,
            dt=self.DT,
            name="mrt_split_stability",
            streaming_model=STREAMING_MODEL.AB,
            collision_model=COLLISION_MODEL.MRT,
        )
        s.visco[None] = 2e-5  # physical m^2/s
        s.init_simulation()
        s.init_kernel()
        # Body force for Poiseuille-like flow
        import taichi as ti

        s.ext_f[None] = ti.Vector([1e-4, 0.0, 0.0])
        from LBM.util.flag import BC_FLOW

        s.set_BC(0, BC_FLOW.periodic)  # left
        s.set_BC(1, BC_FLOW.periodic)  # right
        s.set_BC(2, BC_FLOW.wall)  # bottom
        s.set_BC(3, BC_FLOW.wall)  # top
        for _ in range(self.STEPS):
            s.step()
        return s

    def test_no_nan(self, solver):
        """2000 步后无 NaN。"""
        v = solver.v.to_numpy()
        assert not np.any(np.isnan(v)), "MRT+SPLIT produced NaN"

    def test_positive_density(self, solver):
        """密度始终为正。"""
        rho = solver.rho.to_numpy()
        assert np.all(rho > 0), f"rho went negative: min={rho.min():.4f}"

    def test_flow_exists(self, solver):
        """速度场非零（存在流动）。"""
        v = solver.v.to_numpy()
        max_v = float(np.max(np.abs(v)))
        assert max_v > 1e-8, f"Flow too small: max|v| = {max_v:.2e}"
        assert max_v < 10.0, f"Unphysical velocity: max|v| = {max_v:.6f}"

    def test_density_physical(self, solver):
        """密度在物理合理范围内（body force 驱动的压力梯度导致变化，接受较大范围）。"""
        rho = solver.rho.to_numpy()
        rho_min = float(np.min(rho))
        rho_max = float(np.max(rho))
        assert rho_min > 0, f"rho went negative: min={rho_min:.4f}"
        assert rho_max < 10.0, f"rho too large: max={rho_max:.4f}"


class TestMRTSplitReinit:
    """验证 MRT+SPLIT 可多次初始化和运行（无状态残留）。"""

    def test_reinit_no_nan(self):
        """二次创建并运行 500 步。"""
        s = LBM2DSolver(
            X=0.05,
            Y=0.03,
            Z=0.001,
            dx=1e-3,
            dt=1e-5,
            name="mrt_split_reinit",
            streaming_model=STREAMING_MODEL.AB,
            collision_model=COLLISION_MODEL.MRT,
        )
        s.visco[None] = 2e-5
        s.init_simulation()
        s.init_kernel()
        import taichi as ti

        s.ext_f[None] = ti.Vector([1e-4, 0.0, 0.0])
        from LBM.util.flag import BC_FLOW

        s.set_BC(0, BC_FLOW.periodic)
        s.set_BC(1, BC_FLOW.periodic)
        s.set_BC(2, BC_FLOW.wall)
        s.set_BC(3, BC_FLOW.wall)
        for _ in range(500):
            s.step()
        v = s.v.to_numpy()
        assert not np.any(np.isnan(v)), "Re-init MRT+SPLIT produced NaN"
