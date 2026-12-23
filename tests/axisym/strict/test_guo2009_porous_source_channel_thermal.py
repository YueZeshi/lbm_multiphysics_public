"""ax 热耦合源通道的 Darcy 全域门（Gate C：strict AB+BGK + 孔隙气温度场，）。

Gate B（`test_guo2009_porous_source_channel.py`，§34）判的是**质量交付**；
本模块 = 任务 #46「逐渐拓展」的第一支 = 把同一条源驱动通道接上**孔隙气温度场**，
问两件 Gate B 问不到的事：

1. **仪器自洽**：闭合的逐链接圆柱 FV 记账 + 热源的 `Δφ = TF_dS` 口径（强度量、
   ρ-盲）+ 闭式反演的源 σ，是不是**同一把尺子**（P9a，纯导后腿）；
2. **A22 的热签名**：§34 已证 A22 的漏账长在拖曳项的动量-密度耦合上、不在连续性
   上，且生产 λR=12.7 的 ρ 已偏到 0.74/1.43 —— 那个假径流（`u_r ∝ β/r`）把
   **温度剖面**搬走多少（P9d），以及焓预算本身守不守恒（P9b）。

夹具与推导 = `ax_darcy_range_oracle.py` 的 `dipole_target` / `source_from_profile`
/ `run_radial_heat_dipole`；**判据原文 = `coupled_thermal()` docstring 的 P9a–P9d
（跑前写死）**，本文件只把读数变门。两支设计死路（D1 逐面焓交付在均匀温度下退化、
D2 环积分焓预算对内部假径流免疫 ⇒ 守恒与剖面必须两条门）记在
`run_radial_heat_dipole` docstring，勿再当判据合并。

道次：整体 `slow`（仓库默认 `-m 'not slow'` 会整文件 deselect ⇒ 必须 `-m slow`）。
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.slow

_ROOT = Path(__file__).resolve().parents[3]
_BENCH = _ROOT / "scripts" / "experiments" / "ax_darcy_range_oracle.py"

_spec = importlib.util.spec_from_file_location("ax_darcy_range_oracle", _BENCH)
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)

NR = 16
LAM_HEALTHY = 1.0
LAM_PRODUCTION = 12.7          # §33：park asphere 族 wood 端
CONDUCTION_TOL = 0.02          # P9a：内部行剖面偏差（×amp⁻¹）
ENTHALPY_TOL = 0.10            # P9b：环加权平均温漂（×amp⁻¹）
TIER_SECOND = 0.05             # P9d：二阶上界
A22 = "A22: strict 多孔阻力吃种子矩 ⇒ 均匀 ρ 模随步数漂移（off=汇 / seed=源）"

# 实测档位（ 阶梯，nr=16/nz=24/d_lu=0.2/amp=2e-4；预注册判据不改口）：
#   P9a 纯导后 = 0.12 %（门 2 %）焓漂 +0.005·amp ⇒ 仪器自洽
#   P9d 热签名 = 31 % (λR=1) / 285 % (λR=3) / 33966 % (λR=12.7) ⇒ 全档「一阶」
#   P9b 焓守恒 = +0.037/+0.017 (λR=1 off/seed) 通过；−0.617/+0.505 (λR=12.7) 红
#   P9c 有限性 = λR=25/off NaN@1268（与 Gate B P8b 同步号 ⇒ 流动本身破，非热耦合破）
_LEGS: dict[tuple[float, bool, bool], dict] = {}


def _leg(lam_r: float, seed: bool, flow: bool = True) -> dict:
    key = (lam_r, seed, flow)
    if key not in _LEGS:
        darcy = 0.0 if not flow else bench.beta_for(lam_r, NR) / (bench.EPS * bench.NU_LU)
        _LEGS[key] = bench.run_radial_heat_dipole(NR, darcy,
                                                  flow=flow,
                                                  drag_seed_compensation=seed)
    return _LEGS[key]


def _a22_thermal(lam_r: float) -> float:
    """P9d = `max_i<nr−1 |⟨φ⟩_z,off − ⟨φ⟩_z,seed| / amp`（内部行，壁行按构造排除）。"""
    o1, o2 = _leg(lam_r, False), _leg(lam_r, True)
    return float(np.abs(o1["dev_profile"][:NR - 1]
                        - o2["dev_profile"][:NR - 1]).max() / bench.DIPOLE_AMP)


@pytest.mark.parametrize("seed", [False, True], ids=["off", "seed"])
def test_pure_conduction_leg_matches_discrete_fv_oracle(seed):
    """P9a：无流腿的内部行剖面必须落在**闭式离散圆柱 FV 反演**上（<2 %·amp⁻¹）。

    这一腿 u≡0 ⇒ 唯一算子是闭合的扩散通量，偏差只可能是 ①σ 口径（`Δφ=dS` 还是
    `dS/ρ`）②轴/壁端面记账 ③播种时序。实测 0.12 %（内部行绝对残差 ~1e-7 = 几个
    f32 ulp）、焓漂 +0.005·amp ⇒ 三条口径同尺，Gate C 的其余读数可信。

    预注册的仪器发现分支（「若 seed 腿偏出 >2 % 而 off 通过 ⇒ 登记新台账」）按
    **两腿各跑一次**显式关闭，不靠「钩子在此腿应当惰性」的推理。
    """
    o = _leg(0.0, seed, flow=False)
    assert o["finite"], f"纯导热腿 NaN@{o['nan_step']}"
    assert o["profile_dev"] < CONDUCTION_TOL, (
        f"P9a 剖面偏差 {o['profile_dev']:.4f}（×amp⁻¹）≥ {CONDUCTION_TOL}；"
        f"逐行残差 {np.round(o['dev_profile'][: NR - 1] / bench.DIPOLE_AMP, 4)}"
    )


def test_wall_row_is_a_zero_gradient_copy_not_physics():
    """P9a′：壁行 i=nr−1 的温度**精确等于**壁邻行 = `zeroGradient` 盖章的拷贝。

    钉住「P9a 只判内部行」的理由是**边界重播模板**（`apply_scalar_BC` 面 1 每步
    把壁行覆写成邻格值 ⇒ 该行的目标 ψ 不可能维持），不是被吞掉的热源。实测偏差
    = ψ_{nr−2}−ψ_{nr−1} 的跳变量级（3.95 %·amp⁻¹）。若未来重播/盖章改动让这个
    等式离开 0，本腿先红 ⇒ 排除名单必须重新推导。
    """
    o = _leg(0.0, False, flow=False)
    psi = o["psi"]
    jump = abs(psi[NR - 2] - psi[NR - 1]) / bench.DIPOLE_AMP
    assert abs(o["phi_bar"][NR - 1] - o["phi_bar"][NR - 2]) < 1e-6, (
        "壁行不再等于壁邻行 ⇒ `zeroGradient` 盖章语义已变，P9a 的内部行排除名单失效"
    )
    assert abs(o["wall_stamp_dev"] - jump) < 0.02, (
        f"壁行偏差 {o['wall_stamp_dev']:.4f} ≠ 跳变量 {jump:.4f} ⇒ 不是纯盖章错位"
    )


@pytest.mark.parametrize("seed", [False, True], ids=["off", "seed"])
def test_enthalpy_budget_closed_at_healthy_lamR(seed):
    """P9b（健康档）：σ 环权重零 + 绝热壁 + z 周期 ⇒ 环加权平均温必须不动（<0.10）。

    容差地板 = f32 随机行走估计 `sqrt(steps)·eps32·T0/amp ≈ 0.02`；实测
    off +0.037 / seed +0.017（8000 步）⇒ 门在地板之上、读数之下。逐步斜率
    `dH_dstep_max` ≈ 8.8e-4 amp/步 是**交替型涨落**（净漂只 0.02 %/步量级），
    职责是抓会被净账平均掉的增长模——与 §34 P8a「交付干净、绝对阶梯假报」同族。
    """
    o = _leg(LAM_HEALTHY, seed)
    assert o["finite"], f"λR=1 seed={seed} NaN@{o['nan_step']}"
    assert abs(o["H_drift"]) < ENTHALPY_TOL, (
        f"seed={seed} 焓漂 {o['H_drift']:+.3f}·amp（门 {ENTHALPY_TOL}）"
    )


@pytest.mark.parametrize("seed", [False, True], ids=["off", "seed"])
def test_finite_at_production_lamR(seed):
    """P9c：生产 λR=12.7 的热耦合通道两腿都必须有限（λR=25/off 的 NaN 与热无关）。

    分档按 P9c 预注册的规矩：λR=25/off 在 1268 步 NaN，Gate B 的 P8b **同步号**
    ⇒ 判为流动本身破，不是开热后才破（本模块因此不取 λR=25）。
    """
    o = _leg(LAM_PRODUCTION, seed)
    assert o["finite"], f"seed={seed} NaN@{o['nan_step']}"


@pytest.mark.xfail(strict=True, reason=(
    "A22 残余改判（2026-09-27 derived 约定）：质量通道已闭合（M_ring<5e-3），"
    "焓漂 derived 腿 +0.104·amp（旧 +s：+0.505，降 86%；darcy=0 基线 +0.036）——"
    "边缘超 0.10 门，残余 +0.07·amp 不再是拖曳速度偏置，待重新归因"
    "（候选：穿流×偶极平流不对称 / D2Q5 标量耦合）；off 腿 −0.617 逐字历史行为"))
@pytest.mark.parametrize("seed", [False, True], ids=["off", "derived"])
def test_zero_ring_weight_source_keeps_enthalpy_at_production_lamR(seed):
    """生产 λR 的焓账：源环权重零 ⇒ `H_mean` 必须停在 T0。

    归档（旧钩子时代）：off −0.617 / +s +0.505·amp 反号。derived 约定实测
    +0.104·amp（）：拖曳速度偏置的焓贡献被移除 86%，残余边缘超门
    ⇒ 本腿维持挂账但**换机制标签**（见 xfail reason），不再是 A22 动量侧。
    """
    o = _leg(LAM_PRODUCTION, seed)
    assert abs(o["H_drift"]) < ENTHALPY_TOL, (
        f"H_drift={o['H_drift']:+.3f}·amp（seed={seed}）"
    )


def test_a22_thermal_signature_grows_with_drag_strength():
    """P9d（结构门）：热签名 `max|φ_off − φ_seed|/amp` 随 β 单调不降。

    实测 0.31 (λR=1) → 339.7 (λR=12.7)，跨 160 倍 β 涨 3 个数量级 ⇒ 与 A22 的
    流场签名同标度（假径流 ∝ β）。这条写成**单调性**而不是绝对下界：A22 修好后
    两腿同时归零，门照样绿；一旦签名脱离拖曳强度独立出现，那是新机制 ⇒ 先红。

    预注册档位裁决（不改口）：三档读数全部 ≥ 0.20 ⇒ **一阶** ⇒ A22 修复优先级从
    「流场幅值」升到「多物理场温度」。补充登记（**不改变档位**，只折算口径）：
    同腿的**物理**平流偏差 `profile_dev` = 15.5 / 347.8 ·amp ⇒ 签名占剖面总偏差
    的份额是 2 %（λR=1）与 **98 %**（λR=12.7）—— 生产档上 off 腿的温度剖面
    几乎**全部**由 A22 决定，即 park §29.8 的固相径向 ΔT 缺口必须按生产腿折算
    而不是按本归一化幅度外推（登记为下一腿）。
    """
    a1 = _a22_thermal(LAM_HEALTHY)
    a2 = _a22_thermal(LAM_PRODUCTION)
    assert a2 >= a1, f"热签名随 β 反而减小：λR=1 → {a1:.3f}, λR=12.7 → {a2:.3f}"


@pytest.mark.xfail(strict=True, reason=(
    "2026-09-27 derived 约定后语义更新：签名 = |φ_off − φ_derived|，derived 腿已"
    "接近真值 ⇒ 签名 ≈ off 腿自身偏置（off 逐字历史行为未修，翻默认挂验收重跑）"
    "⇒ 仍一阶档；off 修掉的同一批重跑里一并复测"))
def test_a22_thermal_signature_is_second_order_at_production_lamR():
    """生产 λR 的热签名必须落到二阶（<0.05·amp⁻¹）；实测 339.7 ⇒ 挂账。

    「一阶」档的下游后果按预注册执行：A22 的修复优先级从「流场幅值」升级到
    「多物理场温度」，且 park §29.8 的固相径向 ΔT 缺口（−25.6 K vs OF −13.7 K）
    获得一个**定量**的流场贡献项 —— 折算腿 = 同配置开/关 `dragSeedCompensation`
    重跑生产 688 K，取 `TS` 径向差分（下一腿，任务待开）。
    """
    assert _a22_thermal(LAM_PRODUCTION) < TIER_SECOND
