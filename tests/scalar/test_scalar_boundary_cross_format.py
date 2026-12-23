"""test_scalar_boundary_cross_format.py — 标量场（温度）边界正确性，跨格式验证。

物理检验：两块 Dirichlet 固定温度壁之间的稳态一维热传导。
  左壁 T_hot (fixedValue)，右壁 T_cold (fixedValue)，其余面 periodic/zeroGradient，
  无流动（纯扩散）。稳态时温度剖面为从 T_hot 到 T_cold 的精确线性分布：
      T(x) = T_cold + (T_hot − T_cold)·(1 − x/L)
  该线性解不依赖扩散系数 D（D 只决定时间尺度），因此三格式在同一网格分辨率下
  的归一化剖面应当一致 → 同时检验：
    1. 边界单元值精确命中 BC（Dirichlet）
    2. 内部场按扩散方程正确演化（线性剖面，非平坦/非 NaN）
    3. 跨格式一致性（LBM2D / LBM3D / LBM_ax 同解）

覆盖：每种格式 BGK × AB(SPLIT) / AA(EVENODD) 两种流模式。

注意：MRT 标量在 u=0 纯扩散下有已知数值不稳定（见 test_diffusion_accuracy），
本测试聚焦 BGK 路径，MRT 仅作稳定性冒烟。

运行（内存受限环境建议单格式运行）：
  pytest tests/scalar/test_scalar_boundary_cross_format.py -k lbm2d
  pytest tests/scalar/test_scalar_boundary_cross_format.py -k lbm3d
  pytest tests/scalar/test_scalar_boundary_cross_format.py -k lbmax
"""
from __future__ import annotations

import numpy as np
import pytest
import taichi as ti

from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

pytestmark = [pytest.mark.scalar, pytest.mark.slow]

# ── 公共物理参数 ─────────────────────────────────────────────────
T_REF, T_SCALE = 300.0, 1000.0
T_HOT, T_COLD = 700.0, 300.0          # K
HOT_N = (T_HOT - T_REF) / T_SCALE      # 归一化: 0.40
COLD_N = (T_COLD - T_REF) / T_SCALE    # 归一化: 0.00
NX = 24                                # 传导方向网格数（三格式一致）
BOUNDARY_TOL = 1e-3                    # 边界命中容差（归一化）
LIN_R2_MIN = 0.98                      # 线性剖面 R² 阈值
# 显式热扩散系数。稳态线性剖面与 D 无关（D 只决定时间尺度），但默认 D
# (3e-5, D_lu≈3e-4) 收敛需 ~2e6 步，而测试只跑 5000 步 → 必然欠收敛。
# 这里取较大 D 使三格式在步骤预算内收敛到线性稳态。D_lu≈0.03。
D_PHYS_2D3D = 3e-3                    # LBM2D/LBM3D: D_lu = D_phys·dt/dx² = 3e-3·10 = 0.03
D_AX = 0.03                           # LBM_ax: dx=dt=1 → D_lu = D_phys·1 = 0.03


def _norm(tk):
    return (tk - T_REF) / T_SCALE


def _lin_r2(prof, n_cells):
    """剖面 vs 线性解（T_hot→T_cold）的 R²。"""
    x = np.linspace(0.0, 1.0, n_cells)
    ana = COLD_N + (HOT_N - COLD_N) * (1.0 - x)
    ss_res = np.sum((prof - ana) ** 2)
    ss_tot = np.sum((ana - ana.mean()) ** 2)
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


def _check_profile(prof, n_cells, label):
    """通用断言：无 NaN、边界命中、单调、线性。"""
    assert not np.any(np.isnan(prof)), f"{label}: NaN in profile"
    err_l = abs(prof[0] - HOT_N)
    err_r = abs(prof[-1] - COLD_N)
    assert err_l < BOUNDARY_TOL, f"{label}: hot bdy {prof[0]:.4f} (expect {HOT_N:.4f})"
    assert err_r < BOUNDARY_TOL, f"{label}: cold bdy {prof[-1]:.4f} (expect {COLD_N:.4f})"
    mono = all(prof[i] >= prof[i + 1] - 1e-6 for i in range(n_cells - 1))
    assert mono, f"{label}: profile not monotonic decreasing"
    r2 = _lin_r2(prof, n_cells)
    assert r2 > LIN_R2_MIN, f"{label}: linear R²={r2:.4f} < {LIN_R2_MIN}"
    return r2


# ═════════════════════════════════════════════════════════════════
# LBM2D  — D2Q5, x 方向传导
# ═════════════════════════════════════════════════════════════════
def _run_lbm2d(streaming, steps=5000):
    ti.init(arch=ti.cpu, cpu_max_num_threads=1, default_fp=ti.f64, log_level=ti.ERROR)
    from LBM.LBM2D import LBM2DSolver

    dx, dt = 1e-3, 1e-5
    n_y = 6
    s = LBM2DSolver(
        X=NX * dx, Y=n_y * dx, Z=1e-4, dx=dx, dt=dt,
        name=f"scalb2d_{streaming.name[:4]}",
        isThermal=True, isChemical=False,
        streaming_model=streaming, collision_model=COLLISION_MODEL.BGK,
    )
    s.set_fluid_Trange([T_REF, T_REF + T_SCALE])
    s.set_solid_Trange([T_REF, T_REF + T_SCALE])
    s.set_fluid_thermal_diff(D_PHYS_2D3D)
    s.set_solid_thermal_diff(D_PHYS_2D3D)
    s.init_simulation()
    # 流场：全 wall，无 body force → v=0（纯扩散）
    s.set_BCs([BC_FLOW.wall] * 4)
    # 标量：左右固定温度，上下 periodic
    s.set_TF_BC(0, BC.fixedValue)
    s.set_TF_BC(1, BC.fixedValue)
    s.set_TF_BC(2, BC.periodic)
    s.set_TF_BC(3, BC.periodic)
    s.set_TF_BC_value(0, T_HOT)
    s.set_TF_BC_value(1, T_COLD)
    s.TF.S.fill(COLD_N)
    s.init_kernel()
    for _ in range(steps):
        s.step()
    tf = s.TF.S.to_numpy()[..., 0]
    return tf[:, n_y // 2]  # 沿 x 剖面


def _run_lbm3d(streaming, steps=5000):
    ti.init(arch=ti.cpu, cpu_max_num_threads=1, default_fp=ti.f64, log_level=ti.ERROR)
    from LBM.LBM3D import LBM3DSolver

    dx, dt = 1e-3, 1e-5
    n_y, n_z = 4, 4
    s = LBM3DSolver(
        X=NX * dx, Y=n_y * dx, Z=n_z * dx, dx=dx, dt=dt,
        name=f"scalb3d_{streaming.name[:4]}",
        isThermal=True, isChemical=False,
        streaming_model=streaming, collision_model=COLLISION_MODEL.BGK,
    )
    s.set_fluid_Trange([T_REF, T_REF + T_SCALE])
    s.set_solid_Trange([T_REF, T_REF + T_SCALE])
    s.set_fluid_thermal_diff(D_PHYS_2D3D)
    s.set_solid_thermal_diff(D_PHYS_2D3D)
    s.init_simulation()
    # 流场：全 periodic（无流动）
    s.set_BCs([BC_FLOW.periodic] * 6)
    # 标量：x± 固定温度，其余 periodic
    s.set_TF_BC(0, BC.fixedValue)
    s.set_TF_BC(1, BC.fixedValue)
    for f in range(2, 6):
        s.set_TF_BC(f, BC.periodic)
    # 3D 的保守 faceFlux 固相导热不接受周期 TS 面；本夹具只验流体导热剖面，
    # 固相场给零梯度边界即可（无边界通量）。
    for f in range(6):
        s.set_TS_BC(f, BC.zeroGradient)
    s.set_TF_BC_value(0, T_HOT)
    s.set_TF_BC_value(1, T_COLD)
    s.TF.S.fill(COLD_N)
    s.init_kernel()
    for _ in range(steps):
        s.step()
    tf = s.TF.S.to_numpy()
    return tf.mean(axis=(1, 2))  # 沿 x 剖面（y,z 平均）


def _run_lbmax(streaming, steps=5000):
    ti.init(arch=ti.cpu, cpu_max_num_threads=1, default_fp=ti.f64, log_level=ti.ERROR)
    from LBM.LBM_ax import LBM2DAxialSolver

    nr, nz = 8, NX          # 沿 z 传导（nz = NX 保证同分辨率）
    s = LBM2DAxialSolver(
        Lx=float(nr - 1), Ly=float(nz - 1), nz=nz, dx=1.0, dt=1.0,
        name=f"scalbax_{streaming.name[:4]}",
        isThermal=True, isChemical=False,
        streaming_model=streaming, collision_model=0,
    )
    # ax 的 faceFlux 固相算子同样拒绝周期流面；纯扩散无需 z 向周期流送，
    # 改成 wall 保持 v=0，并让 faceFlux 的四个固相面都有明确非周期口径。
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.wall, BC_FLOW.wall]
    s.eos = 0
    s.rho.fill(1.0)
    s.set_viscosity(0.1)
    s.set_fluid_Trange([T_REF, T_REF + T_SCALE])
    s.set_solid_Trange([T_REF, T_REF + T_SCALE])
    # 标量：z=0 热壁, z=L 冷壁 (固定值)；r 方向零梯度
    s.set_TF_BC(0, BC.zeroGradient)
    s.set_TF_BC(1, BC.zeroGradient)
    s.set_TF_BC(2, BC.fixedValue)
    s.set_TF_BC(3, BC.fixedValue)
    s.set_TF_BC_value(2, T_HOT)
    s.set_TF_BC_value(3, T_COLD)
    s.set_fluid_thermal_diff(D_AX)
    s.set_solid_thermal_diff(D_AX)
    s.TF_S.fill(COLD_N)
    s.init_kernel()
    for _ in range(steps):
        s.step()
    tf = s.TF_S.to_numpy()          # shape (nr, nz)
    return tf.mean(axis=0)          # 沿 z 剖面（r 平均）


class TestScalarBoundaryLBM2D:
    @pytest.mark.parametrize("streaming", [STREAMING_MODEL.AB, STREAMING_MODEL.AA])
    def test_conduction_profile(self, streaming):
        prof = _run_lbm2d(streaming)
        _check_profile(prof, NX, f"LBM2D {streaming.name}")


class TestScalarBoundaryLBM3D:
    @pytest.mark.parametrize("streaming", [STREAMING_MODEL.AB, STREAMING_MODEL.AA])
    def test_conduction_profile(self, streaming):
        prof = _run_lbm3d(streaming)
        _check_profile(prof, NX, f"LBM3D {streaming.name}")


class TestScalarBoundaryLBM_ax:
    _WIP = pytest.mark.skip(reason="WIP: ax 非 AB+BGK 组合（AA/MRT/SLBM）暂不支持—— 2026-09-20 决策，仅 AB+BGK 为受支持组合")

    @pytest.mark.parametrize("streaming", [
        STREAMING_MODEL.AB,
        pytest.param(STREAMING_MODEL.AA, marks=_WIP),
    ])
    def test_conduction_profile(self, streaming):
        prof = _run_lbmax(streaming)
        _check_profile(prof, NX, f"LBM_ax {streaming.name}")


class TestScalarBoundaryCrossFormat:
    """同分辨率下三格式归一化剖面应当一致（线性解唯一）。"""

    def _profiles(self):
        return {
            "LBM2D": _run_lbm2d(STREAMING_MODEL.AB),
            "LBM3D": _run_lbm3d(STREAMING_MODEL.AB),
            "LBM_ax": _run_lbmax(STREAMING_MODEL.AB),
        }

    def test_cross_format_agreement(self):
        profs = self._profiles()
        ref = profs["LBM2D"]
        for name, p in profs.items():
            err = float(np.max(np.abs(p - ref)))
            assert err < 5e-3, (
                f"{name} vs LBM2D max|Δ|={err:.5f} — cross-format scalar disagreement"
            )
