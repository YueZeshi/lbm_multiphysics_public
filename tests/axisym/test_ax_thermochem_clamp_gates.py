"""ax 热化学钳位门（ 专项，报告
）。

钉两条已实测的修复，防止任何一侧单独漂移：

1. **径向 funds clamp 的非负池守卫**（`LBM_ax/_step_sources.py` 三处）。
   可行集 `delta ∈ [−H0, H3]` 在任一池为负时是**空集**，无守卫的 min/max 折叠后
   恒返回 `−H0`（换号），幅值由物理 `γ ~ dx·w·|S|` 变成 `r·w0·|S|`（外环 ×53）。
   实测：均匀 266 K（带 [300,2000] ⇒ S=−0.02， 线性映射定案后这是
   **合法状态**）、四面绝热、20 步 ⇒ 未守卫 −158.7 K，守卫后 +10.3 K；
   环加权库存在两棵树都守恒（9e-7）⇒ 是虚假径向泵，不是能量泄漏。
   带内对照（400 K 均匀）位移 1.9e-5 K = f32 地板 ⇒ 守卫对健康态零行为变化。
   生产腿位级对照：1200 步、9/11 场变、1–36 ulp（TF 绝对 3.1e-4 K）= 本仓既有
   LLVM 语句序列漂移档（判例 cf6de46a：1.3e-3 K）。

2. **Arrhenius 速率改直接式**（`LBM_ax/_chemical.py::batch_arrhenius`）。
   退役的 LUT 存指数 `-Ea/(R·T)`（对 1/T 精确线性）并用 1/T 权重插值 ⇒ 域内与
   直接式恒等（三个 Park Ea、0.1 K 扫掠实测最大相对偏差 2.86e-14）；它的净效果
   只剩 `[300, 2500] K` 截断，而 b=0 时截断是**速率平台**：D0 干燥在 250 K 被
   抬 ×6.9，且被抬到的那个值（8.7e-4 s⁻¹，τ=1155 s）与 1200 s 跑长同量级 ⇒ 承重。
   本模块用 250 K vs 300 K 的**消耗速率比**判这件事：直接式给解析 Arrhenius 比
   ≈0.14，旧平台给 1.0 —— 一个不可同时通过的判别量。

道次：全部 `slow`（仓规 `addopts = -m 'not slow'` ⇒ 默认道一项不跑）。
"""

from __future__ import annotations

import numpy as np
import pytest
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.constant import R
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

pytestmark = pytest.mark.slow

NR, NZ = 12, 4
T_LO, T_HI = 300.0, 2000.0         # => v_ref = 300, v_scale = 1700
D_LU = 0.2                          # in the CFL window => radial substep m = 1
F32_FLOOR_K = 1.0e-3                # 实测 f32 地板 1.9e-5 K，取 ~50× 余量

# D0 drying 的参数：唯一在冷端「速率本身有意义」的那条反应。M1-M3 在 300 K 是
# 1e-13..1e-18 1/s，平台与真值都等于零，判别不出来 —— 别换成它们，门会变空转。
_RXN_A, _RXN_EA = 13.6, 24100.0
_STEPS_CHEM = 100


def _solver(*, is_chemical: bool,
            t_lo: float = T_LO, t_hi: float = T_HI) -> LBM2DAxialSolver:
    """全域多孔固体、四面绝热、无流动、无外力。"""
    s = LBM2DAxialSolver(
        Lx=float(NR - 1), Ly=float(NZ), nz=NZ, dx=1.0, dt=1.0,
        isThermal=True, isPoro=True, isChemical=is_chemical,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK, single_buffer_aa=False,
    )
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.set_fluid_Trange([t_lo, t_hi])
    s.set_solid_Trange([t_lo, t_hi])
    for face in range(4):
        s.set_TF_BC(face, BC.zeroGradient)
        s.set_TS_BC(face, BC.zeroGradient)
    s.solid.fill(0.5)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    s.set_viscosity(0.2)
    s.set_solid_thermal_diff(D_LU)
    s.set_fluid_thermal_diff(D_LU)
    s.set_solid_capacity(1500.0)
    s.set_solid_conductivity(0.2)
    s.set_fluid_capacity(1000.0)
    return s


def _add_wood_tar(s: LBM2DAxialSolver) -> None:
    """wood => tar，deltaH=0 ⇒ 反应不能挪温度场，两条腿才真的各自待在自己的 T。"""
    s.set_specie("wood", FIX=True)
    s.set_specie("tar", FIX=False)
    s.reactions.add_reaction("wood => tar", A=_RXN_A, Ea=_RXN_EA,
                             Tmin=0.0, deltaH=0.0)
    s.sp_FIX_S[0].fill(1.0)
    s.sp_S[0].fill(0.0)


def _ts_run(T_phys: float, steps: int = 20) -> dict:
    """均匀固体 + 绝热盒 + 无源 ⇒ 精确解就是「什么都没变」。

    两个均值都报：环加权不变而无权变 = 再分配；环加权变了 = 能量账坏了。
    """
    s = _solver(is_chemical=False)
    s.set_initial_temperature(T_phys)     # 线性映射、无下限；并从 S 播种 g
    s.init_simulation()

    def readout():
        S = s.TS_S.to_numpy()
        r = np.broadcast_to(s.r_field.to_numpy()[:, None], S.shape)
        H = sum(s.TS_g_comp[q].to_numpy() for q in range(5))
        return (float((r * S).sum() / r.sum()), float(H.sum()), float(S.mean()))

    ring0, inv0, mean0 = readout()
    S0 = s.TS_S.to_numpy().copy()
    for _ in range(steps):
        s.step()
    ring1, inv1, mean1 = readout()
    scale = float(s.TS_v_scale)
    # 判别量必须是「均匀场还均匀吗」（spread），不能是环加权均值：
    # clamp 的泵**保库存** ⇒ Σ(r·S)/Σr 恒定制，对这条缺陷天然失明
    # （第一版就因此在前树上假绿，报告 §3 已记）。
    return {"ring_mean_shift_K": (ring1 - ring0) * scale,
            "inventory_rel": (inv1 - inv0) / abs(inv0) if inv0 else 0.0,
            "unweighted_shift_K": (mean1 - mean0) * scale,
            "spread_growth_K": float(np.abs(s.TS_S.to_numpy() - S0).max()) * scale}


class TestRadialFundsClampGuard:
    # 实测三分表（同夹具、同 20 步，见报告 §3）：
    #   带内 400 K（两棵树逐字相同）：spread 5.07e-5 K
    #   亚带 266 K 未守卫          ：spread 1726.6 K   ← 泵把均匀场撕成 ±1 的 S
    #   亚带 266 K 加守卫          ：spread   46.1 K   ← 残留未归因
    # 门取 300 K：未守卫超门 5.8 倍（门真有牙），守卫后留 6.5 倍余量。
    SPREAD_GUARD_K = 300.0

    def test_healthy_uniform_field_is_a_fixed_point_to_f32_floor(self):
        """带内均匀场必须不动（到 f32 地板）—— 守卫对健康态零行为变化的最小证据。

        这条读数在修复前后两棵树上逐字相同（5.07e-5 K）⇒ 守卫不是「几乎不改」，
        是对健康态**零**行为改变。
        """
        out = _ts_run(400.0)
        assert out["spread_growth_K"] < F32_FLOOR_K, out
        assert abs(out["ring_mean_shift_K"]) < F32_FLOOR_K, out

    def test_subband_state_is_not_pumped_by_the_clamp(self):
        """S<0 的合法亚带均匀态不得被 clamp 的空可行集折叠放大。

        判别量必须是最差格偏差 spread：clamp 的泵**保库存**
        （inventory_rel 两棵树都是 9e-7）⇒ 环加权均值与库存对它天然失明
        —— 第一版就因此在前树上假绿，已改。
        """
        out = _ts_run(266.0)
        assert out["spread_growth_K"] < self.SPREAD_GUARD_K, out
        assert abs(out["inventory_rel"]) < 1e-4, (
            f"绝热无源盒里环加权库存必须守恒，实测相对漂移 "
            f"{out['inventory_rel']:.3e} —— 变了就是能量账坏了，不是再分配"
        )

    #：本腿由 xfail 转正（翻转极性）。历史保留作溯源（ 合并树
    # 观测）：守卫后亚带均匀场曾有 46.1 K 的径向 spread（无权均值 +10.3 K，环加权
    # 不变 ⇒ 纯再分配）。`_step_sources.py` TS 预碰撞归一里的 `max(S_local,0)` 已由
    # 双树逐位实测排除——它套在 `if sum_h > EPS` 之下，S<0 的自洽态里 sum_h<0，
    # 故整块不执行。合并带入的 ax 内核语句序列重排（拖Seed默认裁定 + 热压强力组合点）
    # 按 ulp 重播种了这枚径向泵，与轴行 ulp 刀尖家族（A12）同族。
    # 当前树读数：`pytest tests/axisym/test_ax_thermochem_clamp_gates.py
    # -m "slow or not slow"` = 7 passed / 1 xpassed（621.18 s）——该 XPASS 就是本腿
    # 的绿读数（body 已执行且未抛）。理想契约（均匀 φ 场在亚带精确不动，spread < 1 K）
    # 现已成立 ⇒ 按仓规用断言继续守；将来若因 ulp 翻红，那是**要查的信号**，
    # 不再用 xfail 吸收。
    def test_subband_uniform_field_stays_exactly_uniform(self):
        out = _ts_run(266.0)
        assert out["spread_growth_K"] < 1.0, out


class TestArrheniusHasNoColdPlateau:
    """直接速率式 vs 旧 LUT 平台：250 K / 300 K 消耗比是唯一判别量。"""

    def _consumption(self, T_phys: float) -> float:
        # 带 [200, 3000] 让 250 K 与 300 K 两条腿都落在自己声明的带内，
        # 判别的是速率而非带边界。
        s = _solver(is_chemical=True, t_lo=200.0, t_hi=3000.0)
        s.set_initial_temperature(T_phys)
        _add_wood_tar(s)
        s.init_simulation()
        w0 = float(s.sp_FIX_S[0].to_numpy().mean())
        assert w0 > 0.0, "wood 从未初始化 —— 这条腿会空转通过"
        for _ in range(_STEPS_CHEM):
            s.step()
        w1 = float(s.sp_FIX_S[0].to_numpy().mean())
        frac = 1.0 - w1 / w0
        assert np.isfinite(frac), f"{T_phys} K 腿消耗量非有限：{frac}"
        return frac

    def test_cold_rate_follows_arrhenius_not_a_plateau(self):
        frac_250 = self._consumption(250.0)
        frac_300 = self._consumption(300.0)
        assert frac_300 > 1e-4, f"300 K 腿没消耗（{frac_300}）⇒ 夹具空转"
        k250 = _RXN_A * np.exp(-_RXN_EA / (R * 250.0))
        k300 = _RXN_A * np.exp(-_RXN_EA / (R * 300.0))
        expected = ((1.0 - np.exp(-k250 * _STEPS_CHEM))
                    / (1.0 - np.exp(-k300 * _STEPS_CHEM)))
        measured = frac_250 / frac_300
        # 判别力：旧 LUT 平台把 250 K 钉在 300 K 速率上 ⇒ measured = 1.0，
        # 而解析比 ≈ 0.14；25% 容差同时容下 f32 与 depletion 的差别。
        assert abs(measured / expected - 1.0) < 0.25, (
            f"消耗比 {measured:.4f} != Arrhenius 解析比 {expected:.4f}"
            f"（旧 LUT 平台给 1.0）")

    def test_ax_rate_law_has_no_domain_rails_in_source(self):
        """口径守卫：ax 不得再有自己的温度截断（否则平台悄悄复活）。"""
        import inspect
        import re

        from LBM.LBM_ax import _chemical

        src = inspect.getsource(_chemical)
        assert not re.search(r"^ARRHENIUS_T_(MIN|MAX)\s*=", src, re.MULTILINE), (
            "LBM_ax/_chemical.py 又出现 ARRHENIUS_T_MIN/MAX —— 直接速率式被改回"
            "带域的 LUT 了；平台行为见报告 §4")
        assert "ti.exp(-r.Ea / (R * T))" in src


class TestChemistryTemperatureDomainGuard:
    """加载期域检查：只有「负 Tmin × 带下沿 ≤ 0」这一组合同时成立才拒绝。

    安全性判据在**反应**不在带：`batch_arrhenius` 只在 `T > Tmin` 时求值，
    Ea ≥ 0 ⇒ 任何 Tmin ≥ 0 都把求值域压在 T > 0 上（冷格下溢到 0，就是物理）。
    溢出区是 `Tmin < T ≤ 0`，只有负 Tmin 才进得去。
    第一版把「带下沿 ≤ 0」单独当罪，误伤了 `test_ax_wall_dirichlet_max_principle`
    的 [0, 1000] 物种夹具 —— 由既有套件当场抓出，accept 腿就是它。
    """

    def _chem_solver(self, t_lo: float, t_hi: float,
                     tmin: float = 0.0) -> LBM2DAxialSolver:
        s = _solver(is_chemical=True, t_lo=t_lo, t_hi=t_hi)
        s.set_initial_temperature(max(t_lo, 0.0) + 200.0)
        s.set_specie("wood", FIX=True)
        s.set_specie("tar", FIX=False)
        s.reactions.add_reaction("wood => tar", A=_RXN_A, Ea=_RXN_EA,
                                 Tmin=tmin, deltaH=0.0)
        s.sp_FIX_S[0].fill(1.0)
        s.sp_S[0].fill(0.0)
        s.init_simulation()
        return s

    def test_negative_tmin_with_zero_floor_is_refused(self):
        s = self._chem_solver(-50.0, 2000.0, tmin=-20.0)
        with pytest.raises(ValueError, match="non-positive"):
            s.step()

    def test_zero_band_floor_with_nonnegative_tmin_is_accepted(self):
        """回归我自己在第一版守卫里造的误伤：Tmin ≥ 0 时带可以贴到 0 K。"""
        s = self._chem_solver(0.0, 1000.0)
        s.TS_S.fill(0.0)                        # T = 0 K：门 `T > Tmin` 挡住求值
        s.step()
        assert bool(np.all(np.isfinite(s.TS_S.to_numpy())))

    def test_positive_band_floor_is_accepted(self):
        """raise 腿必须配 accept 腿（生产族形状：250–2300 K）。"""
        s = self._chem_solver(250.0, 2300.0)
        s.step()
        assert bool(np.all(np.isfinite(s.TS_S.to_numpy())))
