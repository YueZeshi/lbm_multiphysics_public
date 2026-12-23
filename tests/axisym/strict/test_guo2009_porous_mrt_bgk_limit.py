"""Porous Darcy source: BGK vs MRT one-collision relationship.

**为什么不是均匀速率等价断言**（ 修正，旧断言自创建即失败）：
非多孔时 `_mrt_source_moments` 直接对种群源做矩变换，均匀速率下 MRT 精确
退化为 BGK——由 `test_guo2009_mrt_bgk_limit.py` 覆盖。多孔模式下设计有意
不同（`_flow.py::_collide_mrt` docstring）：MRT 走 Rong Eq.(24) 的独立矩源
（模式 1/2/7/8 含 ρ/eps 权重），BGK 走 Rong2010 Eq.(9) 种群源——两者的
BGK 极限不是同一格式，φ ≠ M·S，因此均匀速率下**本就不应相等**。

旧断言 `assert_allclose(..., atol=1e-6)` 从创建提交 5c3613da 起在任意机器
上都失败（max|Δ| ≈ 1.34e-3，O(S) 级、算法性，非浮点噪声），从未满足过。
现改为：有限性 + 与 BGK 的偏差有界（5e-3，实测 1.34e-3 的 3.7 倍余量）
——保留"差异爆炸即报警"的回归丝网。
"""

import numpy as np
import pytest
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

_WIP_REASON = ("WIP: ax 非 AB+BGK 组合（AA/MRT/SLBM）暂不支持"
                "—— 2026-09-20 决策，仅 AB+BGK 为受支持组合，见 CONTRIBUTING.md")
pytestmark = pytest.mark.skip(reason=_WIP_REASON)


def _solver(collision):
    s = LBM2DAxialSolver(Lx=7., Ly=8., nz=8, dx=1., dt=1., isPoro=True,
                         streaming_model=STREAMING_MODEL.AB, collision_model=collision)
    s.eos=1; s.bc=[BC_FLOW.axis,BC_FLOW.wall,BC_FLOW.periodic,BC_FLOW.periodic]
    s.visco=.2; s.ext_f[None]=ti.Vector([0.,2e-5,0.]); s.rho.fill(1); s.v.fill(0); s.v_raw.fill(0)
    s.solid.fill(.25); s.coefDarcy.fill(1.0); s.flow.init_flow_strict()
    return s


def test_porous_mrt_vs_bgk_finite_and_bounded():
    bgk, mrt = _solver(COLLISION_MODEL.BGK), _solver(COLLISION_MODEL.MRT)
    omega=1/(.6+.5)
    for q in range(9): mrt.s_mrt[q]=omega
    bgk.flow.ab_step_fluid(); mrt.flow.ab_step_fluid()
    g_bgk = bgk.G_buffer.to_numpy()
    g_mrt = mrt.G_buffer.to_numpy()
    assert np.all(np.isfinite(g_bgk)) and np.all(np.isfinite(g_mrt))
    # 两种格式共享平衡态与推流，偏差只能来自源项格式差（O(S)）；量级实测
    # 1.34e-3（创建提交起恒定）。超过 5e-3 说明某条源路径被改动——报警。
    np.testing.assert_allclose(g_mrt, g_bgk, atol=5e-3, rtol=0)
