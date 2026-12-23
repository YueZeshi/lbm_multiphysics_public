"""S17（静态审计）：AA 物种 BGK ω 上限与 AB 对齐。

AB 物种碰撞 ω 钳到 OMEGA_BGK_MAX（_ab_scalar_collide_source 两处
ti.min(1/tau, OMEGA_BGK_MAX)），AA 的 D3Q7 物种碰撞此前无钳。本修复在
AA 调用点钳（_aa_specie_collide 的 tau_eff）——**对齐本身仍然成立**：两侧
读的是同一个常量、同一个界。（用户裁定「没有魔法数没有物理钳位」）：OMEGA_BGK_MAX 从字面 1.8
改为推导值 1/TAU_MIN = 1.9996，因此本夹具的 D_lu=0.005（ω=1.923）**不再触钳**。
本腿随之翻转极性：它现在断言峰值走**未钳**理论，即物种扩散不再被静默改写。
钳位仍存在，但只做稳定性兜底——D3Q7 的钳位地板
d_floor=(1/OMEGA_BGK_MAX−0.5)/4 = 2.5e-5 太小，300 步内检不出可测量的差异
（钳后 0.697 vs 未钳 0.416 是在**旧** 1.8 界下才分开的两个分支），
所以「钳位在别处仍然生效」由 tests/core/test_omega_cap_provenance.py 与
tests/axisym/test_ax_setter_contract.py 的拒绝腿承担，不在这里重复。

判据 = AA 高斯斑峰值衰减 vs 3D 扩散解析理论（周期域、raw_S 浓度基准）：
    A(t) = A₀ · (σ₀² / (σ₀² + 2·D·t))^(3/2)，peak = bg + A(t)
"""

import numpy as np
import pytest
import taichi as ti

from LBM.LBM3D import LBM3DSolver
from LBM.util.constant import OMEGA_BGK_MAX
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, DIFF_MODEL, STREAMING_MODEL

N = 16
D_CONFIG = 0.005  # τ=0.52, ω=1.923 → 超 OMEGA_BGK_MAX
N_STEPS = 300
BG, A0, SIGMA0_SQ = 0.2, 0.5, 4.0  # blob = BG + A0·exp(−r²/(2σ₀²))


def _peak_theory(d):
    return BG + A0 * (SIGMA0_SQ / (SIGMA0_SQ + 2.0 * d * N_STEPS)) ** 1.5


@pytest.mark.slow
def test_aa_species_diffusivity_capped_to_omega_max():
    ti.init(arch=ti.cpu, default_fp=ti.f32)
    s = LBM3DSolver(
        N, N, N, 1.0, 1.0, "s17_aa_species_cap",
        isThermal=False, isChemical=True, isPoro=False,
        isRadiation=False, streaming_model=STREAMING_MODEL.AA,
        collision_model=COLLISION_MODEL.BGK,
    )
    s.set_specie("A", Fix=False, molemass=1.0)
    sp = s.species[-1]
    assert sp.name == "A" and not sp.fix
    sp.diff_model = DIFF_MODEL.CONSTANT
    sp.diff = D_CONFIG  # dx=dt=1 → D_lu=0.005
    for f in range(6):
        s.set_BC(f, BC_FLOW.periodic)
    s.init_simulation()
    s.init_kernel()

    idx = np.indices((N, N, N))
    r2 = sum((idx[d] - N // 2) ** 2 for d in range(3))
    blob = (BG + A0 * np.exp(-r2 / (2.0 * SIGMA0_SQ))).astype(np.float32)
    s.init_field(sp.S, blob)
    sp.init_g_from_S()

    for _ in range(N_STEPS):
        s.step()
    pk = float(sp.raw_S.to_numpy().max())

    d_capped = (1.0 / OMEGA_BGK_MAX - 0.5) / 4.0
    th_capped = _peak_theory(d_capped)
    th_uncapped = _peak_theory(D_CONFIG)
    #: OMEGA_BGK_MAX is the DERIVED bound (1/TAU_MIN = 1.9996), so
    # this fixture's D_lu = 0.005 now reads omega 1.923 < 1.9996 -- the cap does
    # NOT bind any more and the peak must follow the UNCAPPED theory.  The two
    # branches are far apart (0.416 vs 0.697), so the leg still discriminates
    # sharply; what it now asserts is that the species transport is no longer
    # silently run at a different diffusivity than it declares.
    assert D_CONFIG > d_capped, (
        f"fixture no longer exercises the uncapped branch: D_lu={D_CONFIG} vs "
        f"the derived cap floor {d_capped:.3e}"
    )
    assert abs(pk - th_uncapped) / th_uncapped < 0.05, (
        f"AA 峰值 {pk:.4f} vs 未钳理论 {th_uncapped:.4f}（钳后理论 "
        f"{th_capped:.4f}）——物种扩散不再应当被 ω cap 改写；若读到钳后值，"
        "说明静默改写又回来了"
    )
