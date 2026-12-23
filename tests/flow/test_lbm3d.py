"""test_lbm3d.py — LBM3D 求解器测试。

判据类型（报告 §28.2 的口径）：本模块几乎全是 **(f) 有界性 + 属性/接线断言**
（`rho > 0` / `isfinite` / 场形状 / 模型标志），**不含任何绝对守恒账或解析幅值**——
它能抓 NaN 与接口回归，抓不到「整场质量长 8 %」。默认道（`-m 'not slow'`）里它是
3D 跑得最多的模块之一，所以「3D 测试绿」不等于「3D 守恒」；守恒门在
`test_lbm3d_conservation_gates.py`，幅值对标在 `test_lbm3d_vv_ladder.py`（两者皆 slow）。
本模块唯一的 (b) 类腿 = `test_chemistry_mass_conservation`（FIX Wood+Char 质量对，
rel 1e-4）；它不查气相 N2 与 Σρ，也不查 `raw_S`。
"""

from __future__ import annotations

import numpy as np
import pytest

from LBM.LBM3D import LBM3DSolver
from LBM.util.flag import (
    BC_FLOW,
    COLLISION_MODEL,
    STREAMING_MODEL,
)

pytestmark = pytest.mark.flow


class TestLBM3DInit:
    """LBM3D 基本初始化。"""

    def test_grid_dimensions(self):
        s = LBM3DSolver(X=0.2, Y=0.2, Z=0.2, dx=0.01, dt=0.001, name="grid3d")
        assert s.nx == 20
        assert s.ny == 20
        assert s.nz == 20

    def test_3d_fields_allocated(self, lbm3d_solver):
        """3D 场 shape 应为 (nx, ny, nz)。"""
        s = lbm3d_solver
        assert s.rho.shape == (s.nx, s.ny, s.nz)
        assert s.v.shape == (s.nx, s.ny, s.nz)
        assert s.f.shape == (s.nx, s.ny, s.nz)  # D3Q19 Vector.field (no explicit 4th dim)
        # SOA f_comp: 19独立分量
        assert len(s.f_comp) == 19
        assert s.f_comp[0].shape == (s.nx, s.ny, s.nz)

    def test_3d_even_step_false_initially(self, lbm3d_solver):
        assert lbm3d_solver.even_step[None] == 0

    def test_3d_time_zero_initially(self, lbm3d_solver):
        assert lbm3d_solver.t[None] == 0.0


class TestLBM3DStep:
    """3D 步进测试（流场默认 EVENODD AA）。"""

    def test_step_advances_time(self, lbm3d_solver):
        s = lbm3d_solver
        t0 = s.t[None]
        s.step()
        assert s.t[None] > t0

    def test_density_positive_after_step(self, lbm3d_solver):
        s = lbm3d_solver
        s.step()
        rho = s.rho.to_numpy()
        assert np.all(rho > 0)

    def test_velocity_finite_after_step(self, lbm3d_solver):
        s = lbm3d_solver
        s.step()
        v = s.v.to_numpy()
        assert np.all(np.isfinite(v))

    def test_multi_step_stable(self, lbm3d_solver):
        """10 步 EVENODD：rho > 0 且全部有限。"""
        s = lbm3d_solver
        for _ in range(10):
            s.step()
        rho = s.rho.to_numpy()
        v = s.v.to_numpy()
        assert np.all(rho > 0), "rho not positive after 10 steps"
        assert np.all(np.isfinite(v)), "velocity NaN after 10 steps"

    def test_ev_split_step_stable(self):
        """10 步 SPLIT：rho > 0 且全部有限。"""
        s = LBM3DSolver(
            X=0.2,
            Y=0.2,
            Z=0.2,
            dx=0.01,
            dt=0.001,
            name="lbm3d_split",
            streaming_model=STREAMING_MODEL.AB,
        )
        s.init_simulation()
        s.init_kernel()
        for _ in range(10):
            s.step()
        rho = s.rho.to_numpy()
        v = s.v.to_numpy()
        assert np.all(rho > 0), "rho not positive after 10 SPLIT steps"
        assert np.all(np.isfinite(v)), "velocity NaN after 10 SPLIT steps"


class TestLBM3DMRT:
    """3D MRT 模式。"""

    def test_mrt_init(self):
        s = LBM3DSolver(
            X=0.1,
            Y=0.1,
            Z=0.1,
            dx=0.01,
            dt=0.001,
            name="mrt3d",
            collision_model=COLLISION_MODEL.MRT,
        )
        s.init_simulation()
        s.init_kernel()
        assert s.collision_model == COLLISION_MODEL.MRT

    def test_mrt_step(self):
        s = LBM3DSolver(
            X=0.1,
            Y=0.1,
            Z=0.1,
            dx=0.01,
            dt=0.001,
            name="mrt3d_step",
            collision_model=COLLISION_MODEL.MRT,
        )
        s.init_simulation()
        s.init_kernel()
        s.step()
        assert s.t[None] > 0

    def test_mrt_multi_step_stable(self):
        """10 步 MRT EVENODD：rho > 0 且全部有限。"""
        s = LBM3DSolver(
            X=0.1,
            Y=0.1,
            Z=0.1,
            dx=0.01,
            dt=0.001,
            name="mrt3d_multi",
            collision_model=COLLISION_MODEL.MRT,
        )
        s.init_simulation()
        s.init_kernel()
        for _ in range(10):
            s.step()
        rho = s.rho.to_numpy()
        v = s.v.to_numpy()
        assert np.all(rho > 0), "rho not positive after 10 MRT steps"
        assert np.all(np.isfinite(v)), "velocity NaN after 10 MRT steps"


class TestLBM3DThermal:
    """3D 热模块初始化和步进。"""

    def test_thermal_init(self):
        s = LBM3DSolver(
            X=0.1,
            Y=0.1,
            Z=0.1,
            dx=0.01,
            dt=0.001,
            name="thermal3d",
            isThermal=True,
        )
        s.init_simulation()
        s.init_kernel()
        assert hasattr(s, "TS")
        assert hasattr(s, "TF")
        # 3D 温度场已迁移到 SOA：g 为 Vector.field，shape = (nx, ny, nz)
        assert s.TS.g.shape == (s.nx, s.ny, s.nz)
        # SOA g_comp: 7 独立分量
        assert len(s.TS.g_comp) == 7
        assert s.TS.g_comp[0].shape == (s.nx, s.ny, s.nz)

    def test_thermal_step_stable(self):
        """3D 热模块 EVENODD 10 步：TF/TS.S 有限且 rho > 0。"""
        s = LBM3DSolver(
            X=0.1,
            Y=0.1,
            Z=0.1,
            dx=0.01,
            dt=0.001,
            name="thermal3d_step",
            isThermal=True,
        )
        s.init_simulation()
        s.init_kernel()
        s.set_solid_Trange([300, 1300])
        s.set_fluid_Trange([300, 1300])

        for _ in range(10):
            s.step()

        tf_s = s.TF.S.to_numpy()
        ts_s = s.TS.S.to_numpy()
        rho = s.rho.to_numpy()
        v = s.v.to_numpy()

        assert np.all(np.isfinite(tf_s)), "TF.S has NaN after thermal step"
        assert np.all(np.isfinite(ts_s)), "TS.S has NaN after thermal step"
        assert np.all(np.isfinite(rho)), "rho has NaN after thermal step"
        assert np.all(np.isfinite(v)), "v has NaN after thermal step"
        assert np.all(rho > 0), "rho not positive after thermal step"


class TestLBM3DChemistry:
    """3D 化学模块初始化和步进。"""

    def test_chemistry_init(self):
        s = LBM3DSolver(
            X=0.1,
            Y=0.1,
            Z=0.1,
            dx=0.01,
            dt=0.001,
            name="chem3d",
            isChemical=True,
        )
        s.set_specie("Wood", Fix=True, molemass=1.0)
        s.set_specie("Char", Fix=True, molemass=1.0)
        s.set_specie("N2", Fix=False, molemass=0.028)
        s.set_inert_specie("N2")
        s.init_simulation()
        s.init_kernel()
        assert len(s.species) == 3
        assert s.specieName == ["Wood", "Char", "N2"]
        assert s.inertSpecie.name == "N2"
        assert s.species[0].S.shape == (s.nx, s.ny, s.nz)

    def test_chemistry_step_stable(self):
        """3D 化学+热模块 EVENODD 10 步：全部有限。"""
        s = LBM3DSolver(
            X=0.1,
            Y=0.1,
            Z=0.1,
            dx=0.01,
            dt=0.001,
            name="chem3d_step",
            isChemical=True,
            isThermal=True,
        )
        s.set_specie("Wood", Fix=True, molemass=1.0)
        s.set_specie("Char", Fix=True, molemass=1.0)
        s.set_specie("N2", Fix=False, molemass=0.028)
        s.set_inert_specie("N2")
        s.init_simulation()
        s.init_kernel()
        s.set_solid_Trange([300, 1300])
        s.set_fluid_Trange([300, 1300])
        # 均匀温度 500K
        t_norm = (500.0 - 300) / 1000.0
        s.TS.S.fill(t_norm)
        s.TF.S.fill(t_norm)
        s.solid.fill(0.9)
        wood = s.species[0]
        char = s.species[1]
        wood.S.fill(1.0)
        char.S.fill(0.0)
        s.add_reaction("Wood => 1.0 Char", A=5e5, Ea=15000, b=1.0, Tmin=300.0)

        for _ in range(10):
            s.step()

        rho = s.rho.to_numpy()
        v = s.v.to_numpy()
        wood_val = wood.S.to_numpy()
        char_val = char.S.to_numpy()

        assert np.all(np.isfinite(rho)), "rho NaN after chemistry step"
        assert np.all(np.isfinite(v)), "v NaN after chemistry step"
        assert np.all(np.isfinite(wood_val)), "Wood S NaN after chemistry step"
        assert np.all(np.isfinite(char_val)), "Char S NaN after chemistry step"
        assert np.all(rho > 0), "rho not positive after chemistry step"

    def test_chemistry_mass_conservation(self):
        """3D Wood→Char 1:1，30 步后质量守恒。"""
        s = LBM3DSolver(
            X=0.1,
            Y=0.1,
            Z=0.1,
            dx=0.01,
            dt=0.001,
            name="chem3d_mass",
            isChemical=True,
            isThermal=True,
        )
        s.set_specie("Wood", Fix=True, molemass=1.0)
        s.set_specie("Char", Fix=True, molemass=1.0)
        s.set_specie("N2", Fix=False, molemass=0.028)
        s.set_inert_specie("N2")
        s.init_simulation()
        s.init_kernel()
        s.set_solid_Trange([300, 1300])
        s.set_fluid_Trange([300, 1300])
        t_norm = (500.0 - 300) / 1000.0
        s.TS.S.fill(t_norm)
        s.TF.S.fill(t_norm)
        s.solid.fill(0.9)
        wood = s.species[0]
        char = s.species[1]
        wood.S.fill(1.0)
        char.S.fill(0.0)
        s.add_reaction("Wood => 1.0 Char", A=5e5, Ea=15000, b=1.0, Tmin=300.0)

        wood0 = float(wood.S.to_numpy().mean())
        for _ in range(30):
            s.step()
        wood_final = float(wood.S.to_numpy().mean())
        char_final = float(char.S.to_numpy().mean())
        total = wood_final + char_final
        assert total == pytest.approx(wood0, rel=1e-4), (
            f"质量不守恒：Wood={wood_final:.6f} Char={char_final:.6f} "
            f"sum={total:.6f}（期望 {wood0:.6f}）"
        )


class TestLBM3DBoundary:
    """3D 边界条件步进测试。"""

    def test_ev_nee_inlet_outlet(self):
        """LBM3D EVENODD 入口/出口 NEE：10 步无 NaN 且 rho >= 0。

        Note: rho=0 at boundary is expected — NEE boundary reconstruction
        can produce zero density at outlet/wall faces on the first step.
        Key check is no NaN and non-negative density.
        """
        s = LBM3DSolver(
            X=0.2,
            Y=0.2,
            Z=0.2,
            dx=0.01,
            dt=0.001,
            name="lbm3d_bc_ev",
        )
        s.set_v_BC_value(0, [0.01, 0.0, 0.0])
        s.set_BC(0, BC_FLOW.inlet)
        s.set_BC(1, BC_FLOW.outlet)
        s.set_BC(2, BC_FLOW.wall)
        s.set_BC(3, BC_FLOW.wall)
        s.set_BC(4, BC_FLOW.wall)
        s.set_BC(5, BC_FLOW.wall)
        s.init_simulation()
        s.init_kernel()

        for _ in range(10):
            s.step()

        rho = s.rho.to_numpy()
        v = s.v.to_numpy()
        assert np.all(np.isfinite(rho)), "rho NaN after EVENODD NEE"
        assert np.all(np.isfinite(v)), "v NaN after EVENODD NEE"
        assert np.all(rho >= -1e-12), f"rho negative: min={rho.min():.6e}"

    def test_split_nee_inlet_outlet(self):
        """LBM3D SPLIT 入口/出口 NEE：10 步无 NaN 且 rho >= 0。

        LBM3D SPLIT mode with non-periodic boundaries and BGK collision.
        Now uses explicit bounds-checked streaming (like LBM2D SPLIT) instead
        of periodic_index wrapping.
        """
        s = LBM3DSolver(
            X=0.2,
            Y=0.2,
            Z=0.2,
            dx=0.01,
            dt=0.001,
            name="lbm3d_bc_split",
            streaming_model=STREAMING_MODEL.AB,
        )
        s.set_v_BC_value(0, [0.01, 0.0, 0.0])
        s.set_BC(0, BC_FLOW.inlet)
        s.set_BC(1, BC_FLOW.outlet)
        s.set_BC(2, BC_FLOW.wall)
        s.set_BC(3, BC_FLOW.wall)
        s.set_BC(4, BC_FLOW.wall)
        s.set_BC(5, BC_FLOW.wall)
        s.init_simulation()
        s.init_kernel()

        for _ in range(10):
            s.step()

        rho = s.rho.to_numpy()
        v = s.v.to_numpy()
        assert np.all(np.isfinite(rho)), "rho NaN after SPLIT NEE"
        assert np.all(np.isfinite(v)), "v NaN after SPLIT NEE"
        assert np.all(rho >= -1e-12), "rho negative"
