"""test_species_bc_rho_normalization.py — 物种 fixedValue 边界在 ρ≠1 时的归一化正确性。

背景（修复 2，LBM2D AA 标量 BC 无归一化）：
  LBM2D 物种宏恢复 S = Σg/ρ（_evolution.py L543）。因此 fixedValue 物种边界
  的分布总和必须修正为 S_BC·ρ，恢复出的质量分数才等于 S_BC。
    - AB 版 apply_NEE_scalar_face_AB 早已有 is_temperature/ρ 守卫（正确基准）
    - AA 版 apply_NEE_scalar_AA_face 修复前无条件 diff = S − Σg
      → ρ≠1 时边界恢复值 S = S_BC/ρ（如 0.35/1.2 ≈ 0.292）错误

本测试构造 x 向压差流（inlet ρ=1.2 / outlet ρ=0.8）：
  1. 边界 ρ > 1.1 —— 证明压差确实生效（测试对 ρ 敏感）
  2. 边界物种 S ≈ S_BC —— fixedValue 必须精确命中（AB+AA 一致）
  3. 无 NaN，稳定步进

运行：pytest tests/scalar/test_species_bc_rho_normalization.py
"""
from __future__ import annotations

import numpy as np
import pytest
import taichi as ti

from LBM.util.flag import BC, BC_FLOW, STREAMING_MODEL

pytestmark = [pytest.mark.scalar, pytest.mark.slow]

NX, NY = 24, 8
DX, DT = 1e-3, 1e-5
RHO_IN, RHO_OUT = 1.0, 0.8      # face0 inlet（LBM2D 强制 ρ=1.0）/ face1 outlet ρ=0.8
S_BC = 0.35
RHO_TOL = 0.1        # 边界 ρ 须偏离 1.0 超过该值（证明压差生效）
S_TOL = 1.5e-2       # 边界质量分数命中容差
STEPS = 1200


def _run_lbm2d(streaming):
    ti.init(arch=ti.cpu, cpu_max_num_threads=1, default_fp=ti.f64, log_level=ti.ERROR)
    from LBM.LBM2D import LBM2DSolver

    s = LBM2DSolver(
        X=NX * DX, Y=NY * DX, Z=1e-4, dx=DX, dt=DT,
        name=f"spbc2d_{streaming.name[:4]}",
        isThermal=False, isChemical=True,
        streaming_model=streaming, collision_model=0,
    )
    s.init_simulation()
    # 流场：x 向压差流。LBM2D 的 inlet 是速度入口（ρ 零梯度且 face0 ρ 强制 1.0），
    # 因此压差来自 face1 outlet（ρ fixedValue=0.8）。物种 fixedValue 放 face1，
    # 该处 ρ=0.8≠1 → 修复前 AA 会给出 S=S_BC/ρ≈0.4375（错误）。
    s.set_BCs([BC_FLOW.inlet, BC_FLOW.outlet, BC_FLOW.wall, BC_FLOW.wall])
    s.set_v_BC_value(0, [0.005, 0.0, 0.0])
    s.set_rho_BC_value(1, RHO_OUT)
    # 物种：face1 (ρ=0.8) fixedValue 0.35，其余零梯度
    s.add_species("sp", fixed=False, molar_mass=1.0)
    s.set_specie_diff("sp", 1e-4)
    s.set_specie_BC("sp", 0, BC.zeroGradient)
    s.set_specie_BC("sp", 1, BC.fixedValue)
    s.set_specie_BC("sp", 2, BC.zeroGradient)
    s.set_specie_BC("sp", 3, BC.zeroGradient)
    s.set_specie_BC_value("sp", 1, S_BC)
    s.species[0].S.fill(0.1)
    s.init_kernel()
    for _ in range(STEPS):
        s.step()
    S = s.species[0].S.to_numpy()[..., 0]  # (nx, ny)
    rho = s.rho.to_numpy()[..., 0]     # (nx, ny)
    return S, rho


def _check(streaming):
    S, rho = _run_lbm2d(streaming)
    assert not np.any(np.isnan(S)), f"{streaming.name}: NaN in species field"
    assert not np.any(np.isnan(rho)), f"{streaming.name}: NaN in density field"

    rho_bdy = float(np.mean(rho[-1, :]))         # x=nx-1 边界（outlet face1）
    S_bdy = float(np.mean(S[-1, :]))             # x=nx-1 边界质量分数
    S_mid = float(np.mean(S[-2, :]))             # 内点（应接近边界值，扩散已发展）

    assert rho_bdy < 1.0 - RHO_TOL, (
        f"{streaming.name}: boundary ρ={rho_bdy:.3f} — pressure BC not effective (expect ≈{RHO_OUT})"
    )
    assert abs(S_bdy - S_BC) < S_TOL, (
        f"{streaming.name}: boundary S={S_bdy:.4f} (expect {S_BC:.4f}) — "
        f"species BC normalization broken (raw would give {S_BC}/ρ≈{S_BC / rho_bdy:.4f})"
    )
    assert 0.0 <= S_bdy <= 1.0, f"{streaming.name}: boundary S={S_bdy:.4f} out of [0,1]"
    return S_bdy, rho_bdy, S_mid


class TestSpeciesBCNormalization:
    @pytest.mark.parametrize("streaming", [STREAMING_MODEL.AB, STREAMING_MODEL.AA])
    def test_fixed_value_hit(self, streaming):
        """fixedValue 物种边界在 ρ≠1 时精确命中 S_BC（AB 与 AA 一致）。"""
        _check(streaming)

    def test_ab_aa_agree(self):
        """AB 与 AA 边界命中一致（跨格式铁律）。"""
        s_ab, rho_ab, _ = _check(STREAMING_MODEL.AB)
        s_aa, rho_aa, _ = _check(STREAMING_MODEL.AA)
        assert abs(s_ab - s_aa) < S_TOL, f"AB vs AA boundary S: {s_ab:.4f} vs {s_aa:.4f}"
        assert abs(rho_ab - rho_aa) < 1e-2, f"AB vs AA boundary ρ: {rho_ab:.4f} vs {rho_aa:.4f}"


if __name__ == "__main__":
    for st in (STREAMING_MODEL.AB, STREAMING_MODEL.AA):
        s_b, r_b, s_m = _check(st)
        print(f"  {st.name}: boundary S={s_b:.4f} ρ={r_b:.4f} interior[1]={s_m:.4f}")
    print("ALL PASS")
