"""test_f21_tf_ledger.py — F21 2D TF 能量账本统一口径回归。

static_multiphysics_review F21：旧 2D 同一 TF 方程两种热容并存——
换热/气相辐射以 rho·rho0·cp 归一、气相反应热/DERIVED 扩散以 rho·cp，
能量残差 ≈0.156·dH。修复 = 2D 统一到 lattice rho（与反应热侧及 3D
交换/辐射族一致）。

判别式（纯换热窗，无反应——最干净）：统一口径下换热是内交换，
    C_f·ΔTf_phys + C_s·ΔTs_phys = 0    （C = cp·ρ）
修复前 TF 侧除以 rho·rho0，测得 C_f·ΔTf = −q_ex/1.185 → Σ =
+0.156·q_ex ≠ 0（18.5% 残差，判别充分）。
"""

import pytest
import taichi as ti

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import BC_FLOW

DT = 1e-5
TR = (300.0, 1300.0)
VS = TR[1] - TR[0]
CP = 1000.0
RHO = 1.0
RHOS = 500.0
H_EXT = 2e5
K_WIN = 300


def _case():
    ti.init(arch=ti.cpu)
    s = LBM2DSolver(
        X=0.004, Y=0.004, Z=0.001, dx=0.001, dt=DT,
        name="f21_tf_ledger", isThermal=True, isChemical=False,
    )
    s.set_fluid_Trange(list(TR))
    s.set_solid_Trange(list(TR))
    for face in (0, 1, 2, 3):
        s.set_BC(face, BC_FLOW.periodic)
    s.init_simulation()
    # 均匀多孔 0-D：输运无操作，纯气固换热
    s.solid.fill(0.5)
    s.rho.fill(RHO)
    s.rhos.fill(RHOS)
    s.TS.exchangeCoef.fill(H_EXT)
    s.TS.exchangeSurface.fill(1.0)
    s.TF.S.fill(0.5)  # 800 K
    s.TS.S.fill(0.1)  # 400 K
    s.init_kernel()
    return s


def _phys(s_val):
    return TR[0] + s_val * VS


@pytest.mark.slow
def test_exchange_internal_transfer_unified_capacity():
    """统一口径下换热内交换闭合：C_f·ΔTf + C_s·ΔTs = 0（±2%）。"""
    ti.init(arch=ti.cpu)
    s = _case()
    tf0 = s.TF.S.to_numpy().mean()
    ts0 = s.TS.S.to_numpy().mean()
    for _ in range(K_WIN):
        s.step()
    d_tf = (s.TF.S.to_numpy().mean() - tf0) * VS
    d_ts = (s.TS.S.to_numpy().mean() - ts0) * VS
    c_f = CP * RHO  # F21 统一口径 = cp·rho（与反应热/DERIVED 扩散同）
    c_s = CP * RHOS
    lhs = c_f * d_tf + c_s * d_ts
    q_ex_scale = c_f * abs(d_tf)  # 交换量级（修复前 Σ = +0.156·此值）
    assert abs(d_tf) > 1.0, "夹具未产生交换"
    assert lhs == pytest.approx(0.0, abs=0.02 * q_ex_scale), (
        f"F21 换热账本: C_f·ΔTf + C_s·ΔTs = {lhs:.1f} J/m³"
        f"（残差 {100 * lhs / q_ex_scale:.1f}%；修复前 ~+18.5%）"
    )
    # 两侧等量反号（内交换）
    assert c_s * d_ts == pytest.approx(-c_f * d_tf, rel=0.02)
    # 单调趋近能量加权平衡温度
    t_star = (c_f * _phys(0.5) + c_s * _phys(0.1)) / (c_f + c_s)
    assert abs(_phys(s.TF.S.to_numpy().mean()) - t_star) < abs(
        _phys(tf0) - t_star
    )
