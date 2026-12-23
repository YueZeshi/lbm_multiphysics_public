"""test_mrt_split_poiseuille.py — MRT+SPLIT Poiseuille 精度验证。

验证 MRT+SPLIT 组合的 Poiseuille 流稳定性：
  - 无 NaN
  - 正密度
  - 壁面无滑移
  - 存在流动（body force 驱动）
  - 细网格稳定性

注意：MRT+SPLIT 在 5000 步内尚未完全收敛到抛物线剖面
（扩散时间尺度 ~N²/ν_LU ≈ 10667）。完整的剖面匹配测试
由 test_validation_poiseuille_2d.py 覆盖（BGK+SPLIT/AA, MRT+AA）。
"""

import numpy as np
import pytest
import taichi as ti

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

pytestmark = [pytest.mark.flow, pytest.mark.slow]

# 物理参数
NX, NY = 40, 20
DX, DT = 2e-4, 5e-5
NU_PHYS = 3e-5
FX = 1e-4  # body force in lattice units


class TestMRTSplitPoiseuille:
    """MRT+SPLIT 的 Poiseuille 流稳定性验证。"""

    STEPS = 5000

    @pytest.fixture(scope="class")
    def results(self):
        """运行 MRT+SPLIT Poiseuille 并返回结果。"""
        lx, ly = NX * DX, NY * DX
        s = LBM2DSolver(
            X=lx,
            Y=ly,
            Z=1e-4,
            dx=DX,
            dt=DT,
            name="mrt_split_poiseuille",
            streaming_model=STREAMING_MODEL.AB,
            collision_model=COLLISION_MODEL.MRT,
        )
        s.set_viscosity(NU_PHYS)
        s.init_simulation()
        s.init_kernel()
        s.ext_f[None] = ti.Vector([FX, 0.0, 0.0])
        s.set_BC(0, BC_FLOW.periodic)
        s.set_BC(1, BC_FLOW.periodic)
        s.set_BC(2, BC_FLOW.wall)
        s.set_BC(3, BC_FLOW.wall)
        for _ in range(self.STEPS):
            s.step()
        v = s.v.to_numpy()
        rho = s.rho.to_numpy()
        return {"v": v, "rho": rho}

    def test_no_nan(self, results):
        """速度场无 NaN。"""
        assert not np.any(np.isnan(results["v"])), "Velocity contains NaN"

    def test_positive_density(self, results):
        """密度始终为正。"""
        assert np.all(results["rho"] > 0), f"rho min={results['rho'].min():.4f}"

    def test_wall_noslip(self, results):
        """壁面无滑移（壁面速度 < 1e-4 LU）。"""
        ux = results["v"][..., 0]
        wall_u = max(
            float(np.max(np.abs(ux[:, 0]))),
            float(np.max(np.abs(ux[:, -1]))),
        )
        assert wall_u < 1e-4, f"Wall slip = {wall_u:.2e} (threshold: 1e-4)"

    def test_flow_exists(self, results):
        """body force 驱动了非零流动。"""
        u_max = float(np.max(np.abs(results["v"][..., 0])))
        assert u_max > 1e-6, f"Flow too small: u_max = {u_max:.2e}"


class TestMRTSplitPoiseuilleFine:
    """更细网格上的快速验证。"""

    def test_fine_grid_stability(self):
        """细网格（60×30）MRT+SPLIT 1000 步无 NaN。"""
        lx, ly = 60 * 1e-4, 30 * 1e-4
        s = LBM2DSolver(
            X=lx,
            Y=ly,
            Z=1e-4,
            dx=1e-4,
            dt=2e-5,
            name="mrt_split_fine",
            streaming_model=STREAMING_MODEL.AB,
            collision_model=COLLISION_MODEL.MRT,
        )
        s.set_viscosity(2e-5)
        s.init_simulation()
        s.init_kernel()
        s.ext_f[None] = ti.Vector([1e-4, 0.0, 0.0])
        s.set_BC(0, BC_FLOW.periodic)
        s.set_BC(1, BC_FLOW.periodic)
        s.set_BC(2, BC_FLOW.wall)
        s.set_BC(3, BC_FLOW.wall)
        for _ in range(1000):
            s.step()
        v = s.v.to_numpy()
        assert not np.any(np.isnan(v)), "Fine grid MRT+SPLIT produced NaN"
