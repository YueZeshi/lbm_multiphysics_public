"""ax Darcy 全域正确性门（Gate A：strict AB+BGK 齐次多孔圆管，）。

用户验收语：「确保 ax 下高低 darcy 都可计算正确、ax 下的流场正确」。
本模块把「Darcy 系数全域」压在一个闭式解上（圆柱 Brinkman），它的两端正好
是两个物理极限，因此**同一把尺子**同时量高低阻力：

    ν(u_rr + u_r/r) − β·u + ε·g = 0,  β = ε·ν·Dc
    u(r) = ε·g/β·[1 − I₀(λr)/I₀(λR)],  λ = sqrt(β/ν)
      λR→0 → 泊肃叶 u = ε·g(R²−r²)/(4ν)      （低 Darcy = 高渗透率）
      λR→∞ → 塞流   u = ε·g/β = g/(ν·Dc)     （高 Darcy = 高阻力）

判据（预注册于 `scripts/experiments/ax_darcy_range_oracle.py` 的 docstring，
本文件只是把同一批数变成门；跑完不改口）：
  P1 全域可算  λR∈[0.05,10] 逐点有限；ρ∈(0.9,1.05) 硬到 λR=3，λR=10/30 挂账
  P2 两端幅值  低 Darcy 中心线 <2 %（硬）；高 Darcy 塞流平台（挂账）
  P3 中段剖面  λR∈{1,3} 剖面 L2 <6 % 且随 nr=8/16/32 单调下降；λR=10 挂账
  P4 单调性    穿透随 Dc 单调下降
  P5 单位口径  换算链 `Dc_phys·dx²·占据` 对 A9 幻影环带参照精确复现（硬，0.004 %）
               + 口径判别 plain≪solid_weighted（硬）；vs 干净格道的 <1 % 绝对契约
               当前红 = 台账 A9（xfail 挂账，见函数 docstring）
  P6 拖曳口径  `drag_seed_compensation` 消除 NaN/塌陷 ⇒ 高 Darcy 端坏在实现层
               （机制腿硬）；derived 约定（）下幅度**恢复**（硬，曾挂账）
  P7 质量账    环加权 M=2Σr·ρ̄/nr² 收敛到 1：derived 腿**已闭合**（硬）；默认
               OFF 腿仍为汇（xfail 挂账 = 翻默认需重跑验收）
  A22-b        拖曳**速度口径**钩子（`dragSeedCompensation`/`axisDragPhysical`）
               互斥，同开 setter 级 ValueError（**已改判显式拒绝**，；
               旧「静默丢弃」行为已删）。** 缩小为两两**：
               `darcyExactIntegrator` 改判为**时间积分口径**、与速度口径正交 ⇒
               它与 `dragSeedCompensation` **可组合**（径向速率 β·f），只与
               `axisDragPhysical`（无精确腿）互斥。

首轮实测分界（nr=16，`sweep`+`drift`，）——决定了哪些腿是硬门、
哪些腿按 xfail(strict=True) 挂账（台账 **A22**）：
  λR   L2%     ρ 区间            状态
   0.05 0.45   [1.000,1.000]     ok
   0.20 0.43   —                 ok
   1.00 0.38   [0.997,0.999]     ok
   3.00 0.76   [0.983,0.994]     ok（轴/塞=0.788 = halfway 壁距偏置，非误差）
  10.00 10.22  [0.807,0.937]     红（超 6 % 门 + ρ 塌陷）
  30.00 —      —                 NaN @ step 687，|v| 先饱和在 0.2973=VELOCITY_LIMIT
  ⇒ **低 Darcy 端（含生产热解窗口下沿）可用且精确**；高 Darcy 端随 β 单调坏下去，
  且 `seed` 钩子一开即不 NaN ⇒ 「高 darcy 不能算」不是模型域极限而是实现层
  拖曳速度口径（A22）。定态质量账本身两端都不守恒：`off` 是**质量汇**
  （M 0.965→0.513，16000 步不收敛），`seed` 翻成**质量源**（1.044→1.623）。

** 追加：`darcyExactIntegrator` 的翻默认被自家预登记门否决 ⇒ 上表仍是**
**当前缺省（代数映射）的读数表，不作废。**
预登记（``
§6）把发货下限写成两条：G1 逃生舱逐位复现归档、G2「新缺省腿在 λR=30 有限」。
G2 实测 = **红**：bare default（expint ON、seed OFF）在 nr=16/λR=30 NaN@**1958**，
对代数腿 NaN@687 —— 两腿都炸。归因台
`scripts/experiments/ax_drag_expint_lam30_attribution.py`（判读先写死后跑）给的
机制读数：该档 **β = ν·(λR/nr)² = 0.7031 ⇒ `A_pade = +0.4798 > 0`**，即这条腿
**从来不在翻号区**，所以「去掉反射」不在它的失效通道上；同档把速度口径换成
derived（`dragSeedCompensation`）后**两腿都干净** ⇒ 高 Darcy 墙 = **速度口径（A22）**，
时间积分口径只改变「多快弛豫到那个错的不动点」（β>2 区实测 exp 腿寿命反而更短：
λR=60 档 alg 3000 干净 / exp NaN@550）。同轮全模块 6 xfailed、**0 XPASS**
⇒ 三条挂账腿（λR=10 ρ 塌陷、λR=30 NaN、P7→1）无一被翻默认治愈。
⇒ 缺省回退代数映射，本表与下面各腿的 `darcy_exact_integrator=False` 钉位继续有效；
`darcyExactIntegrator: true` 是逐腿 opt-in（它治的是 β>2 的动量反射，census 的三条翻号区）。

道次：本模块整体 `slow`（仓库默认 `-m 'not slow'` 会整文件 deselect ⇒
必须 `-m slow` 或 `make test-all`）。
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

# λR≤10 全档有限；ρ∈(0.9,1.05) 只到 λR=3（λR=10 实测塌陷到 0.807）；λR=30 NaN。
LAM_FINITE = (0.05, 0.2, 1.0, 3.0, 10.0)
LAM_HARD = (0.05, 0.2, 1.0, 3.0)
LAM_NAN = 30.0
# drift 台的 β 阶梯（β = ε·ν·Dc；λR = nr·sqrt(β/ν) ⇒ β=0.1 ↔ λR≈11.3）
BETA_P7 = 0.1
BETA_HOOK = 0.4
A22 = "A22: strict 多孔阻力按种子矩吃拖曳 ⇒ 高 Darcy 端 ρ 塌陷/NaN 且质量账不闭合"
A9_PHANTOM_RING = "A9: 配置路径最外径向环带在几何分区外 ⇒ 无 Darcy 阻力（幻影环带）"
P7_STEPS = 16000


def _beta(lam_r: float, nr: int) -> float:
    # 壁距约定单一来源：bench 的 R = nr（halfway），由 `limits` 腿的 R_eff 拟合
    # （16.020 @ nr=16）裁定，不是既有夹具的 nr+0.5。
    return bench.beta_for(lam_r, nr)


def _solve(lam_r: float, nr: int = 16, steps: int | None = None, **hooks):
    return _solve_beta(_beta(lam_r, nr), nr=nr, steps=steps, **hooks)


def _solve_beta(beta: float, nr: int = 16, steps: int | None = None, **hooks):
    """按格子 β（= ε·ν·Dc）取题——drift/hooks 台用 β 阶梯，不经 λR 换算。

    hooks 透传 `drag_seed_compensation`（False = 显式摘除构造缺省的 derived
    口径）、`wall_mass_projection`（None = 吃构造缺省 ON；False = 显式摘除）、
    `darcy_exact_integrator` 等。bare 口径（ 归档读数的载体）=
    两旋钮都 `False`。
    """
    out = bench.run_lattice(nr, beta / (bench.EPS * bench.NU_LU), steps=steps,
                            **hooks)
    r, exact = bench.brinkman(nr, bench.EPS, bench.NU_LU, beta, bench.ACCEL)
    return out, r, exact, beta


def _l2(out, exact) -> float:
    return float(np.linalg.norm(out["profile"] - exact) / np.linalg.norm(exact))


# ---------------------------------------------------------------- 流场可算性


@pytest.mark.parametrize("lam_r", LAM_FINITE)
def test_p1_flow_field_stays_finite_across_darcy_range(lam_r):
    """P1：Darcy 系数跨 4 个量级，strict 齐次管始终算得出有限场（λR≤10）。"""
    out, _, _, _ = _solve(lam_r)
    assert out["finite"], f"λR={lam_r} 出现非有限值"


@pytest.mark.parametrize("lam_r", LAM_HARD)
def test_p1_density_stays_in_a_narrow_band(lam_r):
    """P1 的密度半边：λR≤3 时 ρ 必须留在 (0.9, 1.05)。"""
    out, _, _, _ = _solve(lam_r)
    assert 0.9 < out["rho_min"] and out["rho_max"] < 1.05, \
        f"λR={lam_r} ρ 塌陷到 {out['rho_min']:.3f}"


@pytest.mark.parametrize("lam_r", (10.0, LAM_NAN))
def test_p1_high_darcy_density_and_finiteness(lam_r):
    """P1 的高阻力端（** 转正**）：λR=10 与 λR=30 全部有限 + ρ∈(0.9,1.05)。 预注册时挂账（A22）：bare 拖曳口径下 λR=10 ρ 塌陷 [0.807,0.937]、
    λR=30 NaN@687（|v| 先饱和 0.2973=VELOCITY_LIMIT，首格=轴线）。
    标准流程裁决把 `dragSeedCompensation` 翻为构造缺省后实测**全部转绿**
    （XPASS(strict) 可见）⇒ 按仓规转正为硬门。bare 口径仍可用
    `dragSeedCompensation: false` 显式抵达（逃生舱腿 = 本文件历史读数）。
    """
    out, _, _, _ = _solve(lam_r)
    assert out["finite"]
    assert 0.9 < out["rho_min"] and out["rho_max"] < 1.05


# ---------------------------------------------------------------- 两端渐近幅值


def test_p2_low_darcy_limit_is_poiseuille():
    """P2a：低 Darcy ⇒ 中心线 = εgR²/(4ν)（R 用实测壁距约定 nr，halfway）。"""
    lam_r, nr = 0.05, 16
    out, r, exact, beta = _solve(lam_r, nr)
    analytic_axis = bench.EPS * bench.ACCEL * (nr ** 2 - r[0] ** 2) / (4 * bench.NU_LU)
    assert out["profile"][0] / analytic_axis - 1.0 < 0.02
    # 与同一闭式解的全体剖面也必须吻合（低 λR 时闭式解即抛物线）
    assert _l2(out, exact) < 0.02


def test_p2_high_darcy_limit_is_plug():
    """P2b（** 转正**）：高 Darcy ⇒ 塞流平台 = εg/β = g/(ν·Dc)，且剖面平坦。

    预注册挂账（A22）在标准流程缺省（dragSeedCompensation ON）下实测
    XPASS(strict) ⇒ 按仓规转正为硬门。
    """
    lam_r, nr = 30.0, 16
    out, _, _, beta = _solve(lam_r, nr)
    u_darcy = bench.EPS * bench.ACCEL / beta
    prof = out["profile"][1:nr - 2]
    assert prof.mean() / u_darcy - 1.0 < 0.02
    assert prof.std() / prof.mean() < 0.02, "高 Darcy 端剖面未收敛到塞流"


# ---------------------------------------------------------------- 中段剖面


@pytest.mark.parametrize("lam_r", (1.0, 3.0))
def test_p3_mid_range_matches_brinkman_profile(lam_r):
    """P3：中段剖面吻合闭式 Brinkman 解（对齐既有 5.5 % 门的量级）。"""
    out, _, exact, _ = _solve(lam_r)
    rel = _l2(out, exact)
    assert rel < 0.06, f"λR={lam_r} 剖面 L2 相对误差 {rel:.3f}"


def test_p3_high_darcy_profile_shape():
    """P3 的高阻力端（** 转正**）：λR=10 剖面 L2 进 6 % 门。

    bare 口径的历史读数 10.22 %（A22 挂账依据）；标准流程缺省下
    XPASS(strict) ⇒ 转正。bare 口径仍可用 `dragSeedCompensation: false`
    显式抵达（逃生舱腿 = 本文件历史读数）。
    """
    out, _, exact, _ = _solve(10.0)
    assert _l2(out, exact) < 0.06


def test_p3_profile_error_decreases_with_resolution():
    """P3 的收敛半边：λR 固定（物理穿透层不变）加密 ⇒ 误差单调下降。

    壁距半格的系统偏置不随 nr 消失（它是 halfway 壁距离散，不是精度不足），
    故这里比的是**同一约定下**的单调性，与既有
    `test_guo2009_porous_brinkman_profile` 同判据形式。
    """
    errors = []
    for nr in (8, 16, 32):
        out, _, exact, _ = _solve(3.0, nr=nr, steps=6000)
        errors.append(_l2(out, exact))
    assert errors[0] > errors[1] > errors[2], f"剖面误差未随加密下降: {errors}"
    assert errors[2] < 0.06


def test_p4_penetration_monotone_in_darcy():
    """P4：Dc 单调增 ⇒ 穿透（体平均速度）单调降——「高 Darcy 趋同实心」方向。"""
    bulks = []
    for lam_r in LAM_FINITE:
        out, _, _, _ = _solve(lam_r)
        bulks.append(float(out["profile"][1:-2].mean()))
    assert all(b < a for a, b in zip(bulks, bulks[1:])), f"穿透非单调: {bulks}"


# ---------------------------------------------------------------- 拖曳口径归因


def test_p6_seed_compensation_removes_the_high_darcy_nan():
    """P6 机制腿（bare 逃生舱口径）：`drag_seed_compensation=False` 复现 NaN，
    derived 口径不 NaN ⇒ 边界是实现层不是模型。 缺省翻转后的改写：唯一自变量仍是速度口径，但 bare 端现在要
    **显式** `drag_seed_compensation=False` 才可达（构造缺省 = derived）。
    历史读数（/28，bare 代数腿）：λR=30 NaN@687、|v| 先饱和在
    VELOCITY_LIMIT。A/B 两腿都显式钉代数时间积分（`darcy_exact_integrator=
    False`），与归档读数同映射。
    """
    bare, _, _, _ = _solve(LAM_NAN, drag_seed_compensation=False,
                           wall_mass_projection=False,
                           darcy_exact_integrator=False)
    assert not bare["finite"], (
        "bare 拖曳口径在 λR=30 意外有限 ⇒ 2026-09-25 的 A22 归因读数已漂移，"
        "重开归因台再改本腿")
    derived, _, _, _ = _solve(LAM_NAN, drag_seed_compensation=True,
                              darcy_exact_integrator=False)
    assert derived["finite"], "seed 补偿后 λR=30 仍 NaN ⇒ A22 归因需重开"


def test_p6_seed_compensation_recovers_magnitude():
    """P6a 的幅度半边（**已转硬门**， derived 约定）：ρ 必须回到 1。

    旧 `+dx/(6 r_field)` 近似只换符号不守恒（hooks 台 β=0.4 实测 ρ 1.17→2.92）。
    derived 阻力速度（重构式反解 + 隐式 Darcy 闭合）在 λR=30 实测 ρ 带
    [1.0000,1.0000]、ρ_mean=1.0 —— 旧记录的「均匀涨」不再成立。：derived 已是构造缺省，本腿保留显式 `True`（自文档化），
    钉在代数时间积分上与归档读数同映射。
    """
    out, _, _, _ = _solve_beta(BETA_HOOK, drag_seed_compensation=True,
                               darcy_exact_integrator=False)
    assert abs(out["rho_mean"] - 1.0) < 0.05


def test_p6_exact_integrator_lane_is_not_finite_at_high_darcy():
    """G2（ 判负读数； 起本腿的 bare 前提消失，改钉组合）。

    历史读数（bare 拖曳口径 = 旧缺省）：精确指数腿 λR=30 NaN@1958、代数腿
    NaN@687 ⇒ 时间积分口径不是这一端的正解。 标准流程缺省把
    `dragSeedCompensation` 翻 ON 后速度口径已治愈这一端（P1/P2/P3 转正），
    「expint 也不修 bare 端」这个命题失去了缺省载体 —— 本腿改钉**显式组合**
    （expint ON ⊕ seed OFF = 复刻 bare 拖曳 + 精确积分，正是 的
    G2 腿），读数语义不变：NaN@1958 ⇒ 该档不在时间积分的修复通道上。
    """
    out, _, _, _ = _solve(LAM_NAN, darcy_exact_integrator=True,
                          drag_seed_compensation=False,
                          wall_mass_projection=False)
    assert not out["finite"], (
        "expint ⊕ bare 拖曳在 λR=30 意外有限 ⇒ 2026-09-28 的 G2 归因读数"
        "（NaN@1958）已不可复现，重开归因台再改本腿")


def test_p7_derived_seed_leg_closes_mass_ledger():
    """P7 验收契约（** derived 约定下达成**）：derived 腿质量账守恒。

    旧记录（+s 近似，已废）：off=汇（0.965→0.513@16k）、seed=源（1.044→1.623），
    两腿反号 = 同一非守恒翻符号。derived 阻力速度（重构式反解）实测 β=0.1 在
    3000/8000 步 ρ_mean = 1.000001/1.000001 ⇒ 漂移消失（f32 地板）。 标准流程缺省 = derived + projection 双 ON，bare 口径（归档
    0.513 质量汇的载体）需要**两旋钮都显式 False**：单独摘 derived 时壁章
    投影仍兜底质量账（实测 ρ_mean=1.000）——这正证明质量账修复是两个闭合
    的合力（拖曳口径治速度种子、投影治壁章 H-和失配）。
    """
    off, _, _, _ = _solve_beta(BETA_P7, steps=P7_STEPS,
                               drag_seed_compensation=False,
                               wall_mass_projection=False,
                               darcy_exact_integrator=False)
    seed, _, _, _ = _solve_beta(BETA_P7, steps=P7_STEPS, drag_seed_compensation=True,
                                darcy_exact_integrator=False)
    assert off["rho_mean"] < 0.60, f"off 腿不再是汇（{off['rho_mean']:.3f}）⇒ 行为漂移"
    assert abs(seed["rho_mean"] - 1.0) < 0.01, \
        f"derived 腿质量账未闭合（seed={seed['rho_mean']:.5f}）"


def test_p7_mass_ledger_converges_to_one():
    """P7 验收契约（** 转正**）：定态环加权质量守恒（|M−1|<1 %）。

    预注册挂账（A22）读数 = bare 口径的 0.513（质量汇）；标准流程缺省下
    XPASS(strict) ⇒ 转正。bare 口径仍可用 `dragSeedCompensation: false`
    显式抵达。
    """
    out, _, _, _ = _solve_beta(BETA_P7, steps=P7_STEPS, darcy_exact_integrator=False)
    assert abs(out["rho_mean"] - 1.0) < 0.01


def test_drag_velocity_hooks_are_rejected_in_combination():
    """A22-b（ 改判显式拒绝）； 缩小到「两枚速度口径钩子」。

    旧行为：`seed`+`axis` 同开时 `seed` 落在 `if ti.static(_axis_drag_physical)`
    的 else 分支被静默丢弃（不报错不警告，违反「不静默降级」）。derived 约定
    （dragSeedCompensation）在轴行的物理阻力速度把 `axisDragPhysical` 的掩码
    作为推论包含 ⇒ 同开属配置错误，setter 级 `ValueError`（加载期显式拒绝）。 的改判把三条钩子的互斥矩阵降为两条：`darcyExactIntegrator` 是
    **时间积分口径**（HOW），与 `dragSeedCompensation` 的**速度口径**（WHICH）
    正交 ⇒ 二者**可组合**（径向速率 β·f、轴向速率 β）；`axisDragPhysical`
    是 derived 形式的 `f=1` 前身、没有精确腿，仍与二者互斥。本腿因此写三半：
    拒绝矩阵（4 向）+ 组合接受腿（正交，两向）+ 归档 `axis` 腿的 sanctioned
    走法（先 `set_drag_exact_integrator(False)` 再开 `axis`）。仓规：**每条 raise
    腿必须配同族 accept 腿**，否则「只拒绝组合」的守卫会把合法组合拒死。
    本腿只测 setter 矩阵（零模拟成本）；单钩子行为由 P6/P7 腿背书。 标准流程缺省把 `dragSeedCompensation` 翻 ON ⇒ 一切牵涉
    `axisDragPhysical` 的组合必须**先显式摘掉构造缺省**（`set_drag_seed_
    compensation(False)`）才能进入「只有 axis」的基底——这正是缺省翻转
    不静默换腿的执行方式。
    """
    def _solver(*, darcy_exact_integrator=False):
        s = bench._build(16, 1.0, nu=bench.NU_LU, eps=bench.EPS,
                         accel=bench.ACCEL, nz=bench.NZ,
                         darcy_exact_integrator=darcy_exact_integrator)
        # 新缺省带 derived 拖曳；本腿只测 setter 矩阵，基底一律摘到
        # 「无 derived、无 axis」再逐条 arm（缺省身份的读数单独钉）。
        s.set_drag_seed_compensation(False)
        return s

    # 缺省身份（构造器直读，不经 _solver 的摘除）：速度口径 = derived ON。
    d0 = bench._build(16, 1.0, nu=bench.NU_LU, eps=bench.EPS,
                      accel=bench.ACCEL, nz=bench.NZ)
    assert d0._drag_seed_compensation is True, (
        "构造缺省不再是 derived 拖曳口径 ⇒ 2026-09-30 标准流程裁决被回退，"
        "本文件的转正腿（P1 高端/P2b/P3 高端/P7→1）全部回到挂账状态")
    d = _solver()
    assert d._drag_exact_expint is False, (
        "时间积分缺省不再是代数隐式映射 ⇒ 归档 P6/P7 表与所有钉位腿的基线要"
        "重标定；翻默认须经报告 §6 的预登记阶梯重新判负/判过，不是顺手改旗标")

    # 拒绝：速度口径 ⊕ 速度口径，以及 axis ⊕ 时间积分口径（axis 无精确腿），双向。
    # 基底一律代数腿（expint 显式 False）⇒ 冲突只能来自这一对旗标。
    for first, second in (
        ("set_drag_seed_compensation", "set_axis_drag_physical"),
        ("set_axis_drag_physical", "set_drag_seed_compensation"),
        ("set_drag_exact_integrator", "set_axis_drag_physical"),
        ("set_axis_drag_physical", "set_drag_exact_integrator"),
    ):
        s = _solver()
        getattr(s, first)(True)
        with pytest.raises(ValueError, match="cannot be combined with"):
            getattr(s, second)(True)

    # 拒绝（生产签名）：在**已显式 arm 精确腿**的基底上请求 axis ⇒ 拒，且报错必须
    # 点名「先 set_drag_exact_integrator(False)」这条唯一出路。
    e = _solver(darcy_exact_integrator=True)
    assert e._drag_exact_expint is True
    with pytest.raises(ValueError,
                       match=r"call set_drag_exact_integrator\(False\) BEFORE"):
        e.set_axis_drag_physical(True)

    # 接受：seed ⊕ 精确指数腿（两口径正交），两向都建得出、两个旗标都在
    s = _solver(darcy_exact_integrator=True)
    s.set_drag_seed_compensation(True)
    assert s._drag_seed_compensation and s._drag_exact_expint
    t = _solver()
    t.set_drag_seed_compensation(True)
    t.set_drag_exact_integrator(True)
    assert t._drag_seed_compensation and t._drag_exact_expint

    # 接受：摘除 derived 缺省后的基底上直接开 axis = 归档 axis 腿的正常走法
    a = _solver()
    a.set_axis_drag_physical(True)
    assert a._axis_drag_physical and not a._drag_seed_compensation
    assert not a._drag_exact_expint

    # 接受：精确腿基底上的归档 axis 腿正解 = 先摘掉时间积分腿
    # （基底取 expint ON，否则这条腿证的是「本来就摘了」= 静默 no-op）
    u = _solver(darcy_exact_integrator=True)
    u.set_drag_exact_integrator(False)
    u.set_axis_drag_physical(True)
    assert u._axis_drag_physical and not u._drag_exact_expint


# ---------------------------------------------------------------- 单位口径


@pytest.fixture(scope="module")
def _p5_data():
    """跑一次 P5 台（λR=3, nr=16），返回两参考格道 + 两配置剖面供三条腿复用。

    - `lat`     = 干净格道（全区有 Darcy 阻力）——物理参照。
    - `lat_ph`  = 最外径向行清空 solid/coefDarcy 的格道 = 台账 A9「幻影环带」的
                  格道复刻（配置路径最外行行心 r=Lx+dx/2 落在几何分区外 ⇒ 天然无阻力）。
    - `cfg_*`   = 物理 m⁻² 配置路径，两种 Dc 口径（×占据=1 vs /(1−ε) solid 加权）。
    """
    DX, DT = 5e-4, 5e-4
    nr, nz, steps = 16, 8, 4000
    beta = _beta(3.0, nr)
    darcy_lu = beta / (bench.EPS * bench.NU_LU)
    lat, _, _, _ = _solve(3.0, nr=nr, steps=steps)
    assert np.isclose(lat["beta"], beta, rtol=1e-12)
    lat_ph, _, _, _ = _solve(3.0, nr=nr, steps=steps, phantom_wall_row=True)

    from LBM.app import run_case
    from LBM.config._case_factory import build_case

    nu_phys = bench.NU_LU * DX * DX / DT

    def cfg(darcy_value: float):
        # 径向行数 = nx + 1（Lx = nx·dx）⇒ 要对齐 nr 行的格道必须写 nx = nr-1。
        c = build_case(dim=2, axisym=True, nx=nr - 1, ny=nz, dx=DX, dt=DT,
                       viscosity=nu_phys, porous_media=True, arch="cpu",
                       geometry={"plug": {"type": "box",
                                          "center": [0.5 * nr * DX, 0.5 * nz * DX, 0.0],
                                          "size": [1.2 * nr * DX, 1.2 * nz * DX, 0.01]}},
                       bc={"left": "symmetric", "right": "wall",
                           "up": "periodic", "down": "periodic"},
                       body_force=[0.0, bench.ACCEL, 0.0])
        c["outputControl"]["vtk"]["interval"] = 1e9
        c["outputControl"]["log"]["interval"] = 1e9
        entry = c["initialCondition"]["solid"]["solid1"]
        entry["porosity"] = bench.EPS
        entry["darcy"] = darcy_value
        entry["zone"] = "plug"
        return c

    interior = slice(1, nr - 2)

    def rel(prof):
        return float(np.abs(prof[interior] - lat["profile"][interior]).max()
                     / abs(lat["profile"][interior]).max())

    def rel_ph(prof):
        return float(np.abs(prof[interior] - lat_ph["profile"][interior]).max()
                     / abs(lat_ph["profile"][interior]).max())

    out = {"lat": lat, "lat_ph": lat_ph, "interior": interior}
    for label, dv in (("plain", darcy_lu / DX / DX),
                      ("solid_weighted", darcy_lu / DX / DX / (1.0 - bench.EPS))):
        lb = run_case(cfg(dv), steps=steps, mode="verify")
        rows = lb.v_raw.to_numpy()[:, :, 1].mean(axis=1)
        assert rows.shape[0] == nr, \
            f"配置路径径向行数 {rows.shape[0]} ≠ 格道 {nr} ⇒ 行数约定已变"
        assert np.isfinite(rows[interior]).all()
        out[f"cfg_{label}"] = rows
        out[f"rel_{label}"] = rel(rows)
        out[f"rel_ph_{label}"] = rel_ph(rows)
    return out


def test_p5_darcy_unit_chain_is_exact_against_phantom_reference(_p5_data):
    """P5 主判：换算链 `Dc_phys·dx²·占据` 精确——对 A9 幻影环带参照复现 <1 %。

    配置路径最外径向行天然无 Darcy 阻力（A9 幻影环带）。以同一缺陷复刻的格道
    `lat_ph` 为参照，`Dc = Dc_lu/dx²` 这条腿必须逐格吻合（实测 0.004 %）⇒
    **物理 m⁻² → 格子 Darcy 的单位链没有丢 dx² 因子、也没误乘 (1−ε)**。
    """
    d = _p5_data
    assert d["rel_ph_plain"] < 0.01, \
        f"对幻影环带参照仍偏 {d['rel_ph_plain']:.4f} ⇒ 单位链未结清"


def test_p5_darcy_caliber_contrast_plain_beats_solid_weighted(_p5_data):
    """P5 口径判别：solid 加权（/(1−ε)，ε=0.8 ⇒ β×5）必须被明显拉开。

    与主判同数据、不同参照（干净格道），只判「两口径相对大小」：占据口径贴住
    参照，(1−ε) 口径因 β 放大 5 倍而远离。两腿同时判才能区分「丢 dx² 因子」
    （两口径一起偏）与「占据/固相口径搞错」（仅一口径偏）。
    """
    d = _p5_data
    assert d["rel_solid_weighted"] > 0.5, \
        f"solid 加权腿意外贴合 {d['rel_solid_weighted']:.3f}"
    assert d["rel_plain"] < d["rel_solid_weighted"]


def test_p5_config_agrees_with_clean_lattice_under_one_percent(_p5_data):
    """预注册绝对契约（<1 % vs 干净格道）——** 转正**。 预注册时实测 1.222 % 超门，归因腿把残差全部记给 A9 幻影环带
    （配置路径最外行缺 Darcy 阻力）。 标准流程缺省（derived 拖曳
    口径）下本腿 XPASS(strict) ⇒ 残差本就是种子病理的组成部分，被速度口径
    修复一并吸收；A9 幻影环带作为几何分区缺陷另行挂账，不再拦本契约。
    """
    d = _p5_data
    assert d["rel_plain"] < 0.01, \
        f"vs 干净格道 {d['rel_plain']:.4f}（A9 幻影环带归因不再适用，重开归因）"
