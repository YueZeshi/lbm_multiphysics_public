"""test_3d_drho_velocity_limiter.py — 闭盒质量源驱动的 3D 流动失稳回归测试。

背景 (厚颗粒热解 3D 崩溃根因): 闭炉中挥发物质量源 (drho 注入) 使
流体密度 ρ 持续上升, 压差驱动的射流在壁上加速到超过 BGK 稳定边界
(|u| ≳ 0.5·cs, cs=1/√3≈0.577 LU); D3Q19 BGK 碰撞 (ω>1 过松弛) 的二次 feq
项随即把 |v| 每步指数放大 → 数步内 NaN (先出现在 rho, char NaN 为下游)。
修复: `collision.limit_velocity` 在 AB/AA/SLBM 全部宏量恢复点把 |v| 钳在
VELOCITY_LIMIT (0.3 LU)。

本测试: 16³ 全壁面闭盒 + 中心 8 格每步注入 drho=0.2 (无化学), 跑 3000 步。
修复前: v_max 在 ~2577 步变 NaN; 修复后 AB: |v| ≤ VELOCITY_LIMIT 且全部有限。 测试面审计 (§28) 补充两条口径:
1. **AA 腿是真实开放缺陷，不是测试噪声**（台账 **A12**）——本轮两次独立基线跑都在
   **第 1882 步** NaN（`rho_max=inf`，逐位可复现），同夹具 AB 腿跑满 3000
   步有限。失效量出现在 **ρ** 而非 |v|：`limit_velocity` 只钳速度，而闭盒
   里每步注入 0.2×8=1.6 LU 质量 (3000 步 ≈ 盒内自身质量 4096 的 1.2 倍)
   是**密度**发散，不在其覆盖范围内。为何只有 AA 爆 = **机制未定位**，
   登记为开放项；腿以 `xfail(strict=True)` 钉住测量签名（不得静默复活，
   也不得被当作"已通过"）。
2. 步进循环内每步做 `s.v.to_numpy()` / `rho.to_numpy()` host 读（同步点）。
   这里**刻意保留**：NaN 出现的步数 (1882) 是该开放项可复现签名的一部分，
   改动读数时序会让签名不可比（仓内已有多处"多一次场读翻转轨迹分支"的
   先例，见 CONTRIBUTING.md 观测敏感性记录）。

"""

from __future__ import annotations

import numpy as np
import pytest

from LBM.LBM3D import LBM3DSolver
from LBM.util.constant import VELOCITY_LIMIT
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

pytestmark = pytest.mark.slow


def _make_closed_box(n=16, streaming=STREAMING_MODEL.AB, steps=3000, drho=0.2):
    """全壁面闭盒 3D 求解器 + 中心质量源循环; 返回 (v_max 历史, rho_max 历史)。"""
    s = LBM3DSolver(
        X=n * 5e-4, Y=n * 5e-4, Z=n * 5e-4, dx=5e-4, dt=1e-3,
        name="drho_limiter", streaming_model=streaming,
        collision_model=COLLISION_MODEL.BGK,
    )
    for face in range(6):
        s.set_BC(face, BC_FLOW.wall)
    s.init_simulation()
    s.init_kernel()

    c = n // 2
    src_cells = [(c, c, c), (c - 1, c, c), (c, c - 1, c), (c, c, c - 1),
                 (c - 1, c - 1, c), (c - 1, c, c - 1), (c, c - 1, c - 1),
                 (c - 1, c - 1, c - 1)]
    vmax_hist = []
    rho_max_hist = []
    for _ in range(steps):
        drho_arr = np.zeros((n, n, n), dtype=np.float32)
        for cell in src_cells:
            drho_arr[cell] = drho
        s.drho.from_numpy(drho_arr)
        s.step()
        v = s.v.to_numpy()
        vm = float(np.sqrt((v**2).sum(-1)).max())
        vmax_hist.append(vm)
        rho_max_hist.append(float(s.rho.to_numpy().max()))
        if not np.isfinite(vm):
            break
    return s, vmax_hist, rho_max_hist


class TestDrhoVelocityLimiter:
    """闭盒质量源: 速度限幅必须防止 BGK 失稳 (AB 通过; AA = 开放缺陷 xfail)。"""

    @pytest.mark.parametrize(
        "streaming",
        [
            STREAMING_MODEL.AB,
            pytest.param(
                STREAMING_MODEL.AA,
                marks=pytest.mark.xfail(
                    strict=True,
                    reason=(
                        "开放项 (§28/台账 A12): AA 闭盒 drho 质量源在第 1882 步 rho->inf "
                        "→ NaN (两次基线逐位可复现)。limit_velocity 只钳 |v|，不覆盖"
                        "密度发散；AB 同夹具跑满 3000 步有限。机制未定位。"
                    ),
                ),
            ),
        ],
    )
    def test_closed_box_mass_source_stays_finite(self, streaming):
        s, vmax_hist, rho_max_hist = _make_closed_box(streaming=streaming)
        assert len(vmax_hist) == 3000, (
            f"提前 NaN: v_max 在第 {len(vmax_hist)} 步失效 "
            f"(rho_max={rho_max_hist[-1]:.4g})"
        )
        assert np.all(np.isfinite(s.v.to_numpy()))
        assert np.all(np.isfinite(s.rho.to_numpy()))
        v_peak = max(vmax_hist)
        assert v_peak <= VELOCITY_LIMIT * 1.01 + 1e-6, (
            f"v_max={v_peak:.6f} 超过限幅 {VELOCITY_LIMIT}"
        )

    def test_velocity_limit_constant_sane(self):
        """限幅值必须在 BGK 稳定域内 (小于 cs≈0.577, 大于物理射流 u≈0.03)。"""
        import math

        cs = 1.0 / math.sqrt(3.0)
        assert VELOCITY_LIMIT < cs, "限幅必须低于格子声速 (BGK 稳定域)"
        assert VELOCITY_LIMIT > 0.1
