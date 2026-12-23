"""ax 耦合造气通道的 Darcy 全域门（Gate B：strict AB+BGK 源驱动多孔圆管，）。

Gate A（`test_guo2009_porous_darcy_range.py`）量的是**齐次管 + 体力驱动**；
§33 把生产 park 腿映射到 λR≈12.7（A22 失真带内）是**按齐次门外推的定性档位**。
本模块 = §33 末「诚实边界」预注册的**耦合定量确认腿**（任务 #45）：流由
**造气源**驱动（`set_pyro_mass_source`，strict AB post-stream 全额注入），
全域均匀多孔 + 轴向周期 + 中心造气/两端抽气的**对称源对**（`Σ_j s_j = 0`）。

为什么是这个几何（而不是「造气 + ZH 开口面」——§33 原文的那支）：开口面族
三版夹具全部被仪器自身的边界/充程瞬态主导（V1 含固面格无法开口、V2 激波管
NaN、V3 充气量是几何量 ≫ 所需压头 ⇒ 阶梯不显形 + 周期-2 棋盘），
详见 `ax_darcy_range_oracle.py` 模块 docstring「已否决夹具」。

判据原文 = `coupled()` docstring 的 P8a–P8d（跑前写死）；本文件只把读数变门。
口径要点：**逐面差分** `[F(j+1)−F(j)]/(S_r·q) = s_j/q = ±1`，按几何排除两个
源符号交替面（格心采样 vs 面控制体的模板错位，实测恰差一整格源、与钩子无关）；
绝对阶梯形式会在折角处假报 17 %。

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
STEPS = 3000                   # 定态由动量松弛控制（β 大 ⇒ 更快）；开发腿 2000≡8000
DELIVERY_TOL = 0.05            # P8a：单格源强度的 5 %，与 Dc 无关
A22 = "A22: strict 多孔阻力吃种子矩 ⇒ 均匀 ρ 模随步数漂移（off=汇 / seed=源）"

_LEGS: dict[tuple[float, bool], dict] = {}


def _leg(lam_r: float, seed: bool) -> dict:
    key = (lam_r, seed)
    if key not in _LEGS:
        darcy = bench.beta_for(lam_r, NR) / (bench.EPS * bench.NU_LU)
        _LEGS[key] = bench.run_source_channel(NR, darcy, steps=STEPS,
                                              drag_seed_compensation=seed)
    return _LEGS[key]


@pytest.mark.parametrize("seed", [False, True], ids=["off", "seed"])
@pytest.mark.parametrize("lam_r", [LAM_HEALTHY, LAM_PRODUCTION],
                         ids=["lamR1.0", "lamR12.7"])
def test_per_face_source_delivery_matches_continuity(lam_r, seed):
    """P8a：源驱动通量的**逐面交付**必须等于该面下方格子的源（与 Dc 无关）。

    「每一行的造气是否真的被轴向送出去」是连续性层面的硬契约：它不吃开口面
    自记帐（本夹具无开口面），也不依赖齐次管的剖面形状。实测两腿在 λR=1 与
    生产 λR=12.7 全档 ≈0.6 % ⇒ A22 **不**在轴向质量交付通道上。
    """
    o = _leg(lam_r, seed)
    assert o["finite"], f"λR={lam_r} seed={seed} NaN@{o['nan_step']}"
    assert o["delivery_max_err"] < DELIVERY_TOL, (
        f"λR={lam_r} seed={seed} 逐面交付最大偏差 {o['delivery_max_err']:.3f} "
        f"> {DELIVERY_TOL}；逐面残差比 {np.round(o['delivery_ratios'], 3)}"
    )


@pytest.mark.parametrize("seed", [False, True], ids=["off", "seed"])
def test_kink_face_miss_is_a_sampling_stencil_not_physics(seed):
    """P8a′：两个折角面的偏差恰等于**一整格源**（≈1.0），且与 seed 钩子无关。

    钉住「排除折角面」的理由是**采样模板**（`F` 采格心、控制体边界在面），
    不是一处被吞掉的源。若未来流送/记账改动让该偏差离开 1.0，本腿先红 ⇒
    排除名单必须重新推导，而不是悄悄继续豁免。
    """
    o = _leg(LAM_HEALTHY, seed)
    assert np.allclose(o["delivery_kink_err"], 1.0, atol=0.05), (
        f"折角面偏差 {o['delivery_kink_err']} ≠ 1（一整格源）⇒ 模板错位判断已失效"
    )
    other = _leg(LAM_HEALTHY, not seed)
    assert np.allclose(o["delivery_kink_err"], other["delivery_kink_err"], atol=0.02), \
        "折角面偏差随拖曳钩子移动 ⇒ 它不是纯采样错位"


@pytest.mark.parametrize("seed", [False, True], ids=["off", "seed"])
def test_finite_at_production_lamR(seed):
    """P8b：生产 λR=12.7 的耦合源通道两腿都必须有限（Gate A 该点是「失真非 NaN」）。"""
    o = _leg(LAM_PRODUCTION, seed)
    assert o["finite"], f"seed={seed} NaN@{o['nan_step']}"


@pytest.mark.xfail(strict=True, reason=A22 + "；默认 OFF 腿逐字历史行为，翻默认需重跑验收")
def test_zero_net_source_off_leg_still_drifts_ring_mass():
    """生产 λR 的耦合质量账（off 腿，挂账）：off 仍是汇（实测 −3.3e-4·β/步）。 derived 阻力速度落地后，**seed 腿已闭合并转硬门**（下一条）；
    off 腿保持逐字历史行为，本挂账 = 「翻默认需对归档 strict 热化学腿重跑
    验收」的记账，不再是 open 缺陷。
    """
    o = _leg(LAM_PRODUCTION, False)
    assert abs(o["M_ring"] - 1.0) < 5e-3, f"M_ring={o['M_ring']:.4f}（off）"


def test_zero_net_source_derived_seed_leg_conserves_ring_mass():
    """生产 λR 的耦合质量账（derived 腿，**已转硬门**，）。

    derived 阻力速度 `u_drag_r = f(u0r+0.5εext_r+s)/(1+βf/2)` 实测本腿
    M_ring 偏差 < 5e-3（齐次管同约定 3000/8000 步 ρ_mean = 1.000001 无漂移）；
    旧 +s 近似的「质量源」签名（+4.0e-4·β/步）不再成立。
    """
    o = _leg(LAM_PRODUCTION, True)
    assert abs(o["M_ring"] - 1.0) < 5e-3, f"M_ring={o['M_ring']:.4f}（derived）"
