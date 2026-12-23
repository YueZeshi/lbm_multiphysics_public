"""test_reaction_concentration_convention.py — 非 FIX 反应物浓度约定回归。 修复: 3D 的 S 是 Yall 归一化分数 (phi/Yall), 共享 update_dS 若按
S·rho 取非 FIX 反应物浓度, 在 ρ≠Yall 时偏离真实浓度 phi (=raw_S, 物种分布
Σg)。修复: use_raw_S=True 的求解器 (3D) 走 raw_S 分支 (精确浓度);
2D 的 S=phi/rho, S·rho=phi 本身精确 → use_raw_S=False 保持原路径 (数学等价
no-op)。本测试锁定两格式的标志与 (纯 Python) 浓度等价性。
"""

from __future__ import annotations


def _flags(solver_cls_name: str) -> bool:
    """构造求解器并返回 use_raw_S 标志 (纯 Python, 不 JIT)。"""

    import taichi as ti

    ti.init(arch=ti.cpu)
    if solver_cls_name == "LBM3D":
        from LBM.LBM3D import LBM3DSolver

        s = LBM3DSolver(
            X=0.006, Y=0.004, Z=0.004, dx=0.001, dt=1e-5,
            name="conv_3d", isThermal=True, isChemical=True,
        )
        s.set_specie("Wood", Fix=True, molemass=1.0)
        s.set_specie("Char", Fix=True, molemass=1.0)
        s.set_specie("N2", Fix=False, molemass=0.028)
        s.set_inert_specie("N2")
        s.set_specie("Tar", Fix=False, molemass=1.0)
    else:
        from LBM.LBM2D import LBM2DSolver

        s = LBM2DSolver(
            X=0.006, Y=0.004, dx=0.001, dt=1e-5,
            name="conv_2d", isThermal=True, isChemical=True,
        )
        s.set_specie("Wood", Fix=True, molemass=1.0)
        s.set_specie("Char", Fix=True, molemass=1.0)
        s.set_specie("N2", Fix=False, molemass=0.028)
        s.set_inert_specie("N2")
        s.set_specie("Tar", Fix=False, molemass=1.0)
    return bool(s.use_raw_S)


class TestReactionConcentrationConvention:
    """3D 用 raw_S (精确浓度), 2D 保持 S·rho (=phi, 数学等价)。"""

    def test_3d_uses_raw_S(self):
        assert _flags("LBM3D") is True

    def test_2d_uses_s_rho_noop(self):
        assert _flags("LBM2D") is False

    def test_s_rho_equals_phi_for_2d_convention(self):
        """2D 约定 S=phi/rho → S·rho ≡ phi; 证明 use_raw_S=False 分支是精确的。"""
        import numpy as np

        phi = np.array([0.5, 1.2, 3.0], dtype=np.float64)
        rho = np.array([1.0, 2.0, 5.0], dtype=np.float64)
        S = phi / rho  # 2D 的分数恢复
        np.testing.assert_allclose(S * rho, phi, rtol=1e-14)

    def test_3d_convention_requires_raw(self):
        """3D 约定 S=phi/Yall → S·rho ≠ phi (除非 rho==Yall) — 证明必须用 raw_S。"""
        import numpy as np

        phi = np.array([0.5, 1.2], dtype=np.float64)
        Yall = 1.0 + phi.sum()  # 含 N2 原始分数 1
        S = phi / Yall  # 3D 的分数恢复
        rho = 2.0  # 典型流体密度 (≠ Yall)
        assert not np.allclose(S * rho, phi, rtol=1e-6), "3D 若用 S·rho 会偏离真实浓度"


class TestAxRadiationProxy:
    """ax 辐射支持 : TS 代理暴露 radiation_surface/emissivity。"""

    def _make_ax(self):
        import taichi as ti

        ti.init(arch=ti.cpu)
        from LBM.LBM_ax import LBM2DAxialSolver

        s = LBM2DAxialSolver(
            Lx=0.006, Ly=0.004, nz=4, dx=0.001, dt=1e-5,
            name="ax_rad", isThermal=True, isRadiation=True,
        )
        s.allocate_scalar_fields()
        return s

    def test_ts_proxy_exposes_radiation_fields(self):
        s = self._make_ax()
        ts = s.ts
        # 共享 set_radiation_surface (app.py) 需要这两个字段
        assert hasattr(ts, "radiation_surface")
        assert hasattr(ts, "emissivity")
        assert ts.radiation_surface.shape == (s.nr, s.nz)
        assert ts.emissivity.shape == (s.nr, s.nz)

    def test_set_radiation_activates_ts_isRadiation(self):
        from LBM.util.flag import RADIATION_MODEL

        s = self._make_ax()
        s.set_radiation(RADIATION_MODEL.SURFACE_UNIFORM, 879.0)
        assert s.TS_isRadiation is True
        assert s.TS_radiation_model == RADIATION_MODEL.SURFACE_UNIFORM
        assert float(s.TS_Tambient[None]) == 879.0
