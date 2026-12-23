"""3D 热解多物理场前沿的**守恒契约门**（报告 §28.12，台账 A11/A16/A17/A18）。

用户目标（09-23）：「主要是检验 lbm3D 的热解 多物理场计算正确性」。
本模块把 `scripts/experiments/lbm3d_pyrolysis_front_ledger.py`（四本账的判决
探针）与 `lbm3d_flow_layer_split.py`（分站/逐方向归因探针）的结论**钉成门**，
夹具 = 12×4×4 周期、AB+BGK、solid=0.6、x<3 热板 1050 K / 其余 350 K、
单步 Arrhenius R1（Wood → 0.6 Char + 0.4 tar）、drho_cap 可配。

四本账（全部从**种群**读，不从归一化场读——`S` 在恢复时被混合物总量除过，
拿它记守恒账 = 拿归一化形状记账，永真；`raw_S` 场又被 `_evolution.py:1758`
地板化，用它做钳位预测必然全盲，见 §28.5/§28.11）：

  ① 骨架  Σ(Wood+Char)·S_FIX
  ② 气相  Σ_q g_q（tar / 惰性 N2）
  ③ 流动  Σρ
  ④ 承诺  Σ dS（物种层）/ Σ drho（流动层）

契约与本轮实测（基线腿：cap=1e-4、k(T_HOT)=5e-2/步、150 步、ω_物种=1.8）：

  ③−④ 历史读数 −2.0487e-05（注入量的 −0.0119 %）——**A17 已结案**
      （修复前 `_ab_fluid_point` 的内联 BGK 把 `uv` 提到 Guo 半步偏移之前 ⇒
      Σ_k feq ≠ ρ；四腿扣解析预测的比值 1.000000。参考实现
      `collision.bgk_collide_D3Q19` 本就把 `uv`/`uF` 放在偏移之后，
      内联副本补上同样的重算后修复：`_evolution.py`，commit 3e6c95332）。
      修复后实测 −1.01e-12（60 步腿，注入 0.1659）⇒ 原始契约转正、不再 xfail。
  ②−④ = +1.8579e-03（注入量的 **+1.0762 %**）——**A11**（负零阶矩被
      `ti.max(raw_S,0)` 就地抬起）。钳位恒等式的逐步预测 = +1.857956e-03，
      与实测差 −1.28e-08（相对 6.9e-6）⇒ 已**完全归因**。
      【 结案】A11 注入载体（AB 平衡幅值钳 ×2 / AA 读侧与清零
      腿 / AB 恢复期 −tol 地板）已全部移除（fix/a11-species-zeroth-
      moment），同腿 created = **+1.2712e-08**（applied 的 ~7.7e-8 相对量
      = A18 f32 地板）；下方两枚 A11 门已改钉「零注入」，物种 blob 三腿
      守恒门同步从 strict-xfail 转正（基线树 56edc3ba 对照仍在）。
  ①+② = 总质量创造；Δ骨架 与 ④ 的 R89 同相位恒等式残差 = +5.98e-12
       （FIX 在 `update_dS` 前消费与气相同一份旧 dS，commit f5313cee5）。
  ②_N2（惰性，Σ|dS_N2| 全时 = 0.000e+00）= +8.048e-05 = **A18**
      （`common/_eq.py` 的 `equilibrium_cs3/cs4` 把幅值与返回值标成
      `ti.f32` ⇒ f64 运行里每个平衡态求值退化为单精度，碰撞按 ω 放大成
      质量注入）。逐格逐步硬闭合：预测 ω·(Σ_k eq_k − S) = +1.56967678e-07
      vs 步 10 格 (4,3,0) 实测 +1.56967678e-07（十位一致）。

道次：全部 `slow`（JIT）。本模块一条腿 = 一次 `ti.init` + 一次编译，
6 条腿 ≈ 数分钟；默认道（`-m 'not slow'`）一项都不收集。
"""
from __future__ import annotations

import numpy as np
import pytest

from tests.harness import add_path

add_path("scripts", "experiments")
add_path("src")

import lbm3d_pyrolysis_front_ledger as L  # noqa: E402,N812  (L = 探针旋钮的全局命名空间)

pytestmark = pytest.mark.slow

# 探针的出厂旋钮在此钉死：`_leg` **总是**显式写全局（不写就会把上一条腿的
# 旋钮漏给下一条腿 —— 测试顺序依赖的经典形状）。
DEF = {"CAP": L.CAP, "K_HOT": L.K_HOT, "SP_D": L.SP_D, "DH": L.DH,
       "TF_DELTA": L.TF_DELTA, "CP_F": L.CP_F, "CP_S": L.CP_S}


def _leg(name, *, steps=40, cap=None, khot=None, dh=0.0, sp_d=None,
         d_scalar=None, tf_delta=0.0, cp_f=None, cp_s=None):
    """跑一条前沿腿，返回四本账 + 两个解析预测器（A11 钳位 / A17 内联 BGK）。

    旋钮写在探针的模块级全局上（`make_solver` 在调用时读取）——探针是
    oracle 的唯一实现处，本模块不复制它的物理。
    """
    L.CAP = DEF["CAP"] if cap is None else cap
    L.K_HOT = DEF["K_HOT"] if khot is None else khot
    L.SP_D = DEF["SP_D"] if sp_d is None else sp_d
    L.DH, L.NOCHEM = dh, False
    L.TF_DELTA = DEF["TF_DELTA"] if tf_delta is None else tf_delta
    L.CP_F = DEF["CP_F"] if cp_f is None else cp_f
    L.CP_S = DEF["CP_S"] if cp_s is None else cp_s
    d_scalar = L.D_SAFE if d_scalar is None else d_scalar
    s = L.make_solver(f"frontgate_{name}", d_scalar)
    sp = {n: L._sp(s, n) for n in ("tar", "N2", "Wood", "Char")}
    omega = L.specie_omega(L.SP_D)

    rho0, sk0 = L._sum(s.rho), L._fix(s, "Wood") + L._fix(s, "Char")
    tar0, n20 = L._raw(s, "tar"), L._raw(s, "N2")
    e0 = L._e_solid(s) + L._e_fluid(s)
    seed = rho0 - L._sigma_f(s)          # t=0 播种差：第 1 步被碰撞整流，一次性

    applied = applied_rho = d_first = post = 0.0
    pred_a11 = pred_flow = step1_flow_err = 0.0
    flow_leak = 0.0
    rho_prev = rho0
    for n in range(steps):
        pre = L._sum(sp["tar"].dS)       # 本步碰撞消费的物种源（上一步订的）
        pre_rho = L._sum(s.drho)         # 同一批源在流动侧的记账
        if n == 0:
            d_first = pre
        applied += pre
        applied_rho += pre_rho
        mom = L._mom_field(s, "tar")
        eq = np.maximum(L._raw_field(s, "tar"), 0.0)
        neg = mom < 0.0
        pred_a11 += float(-omega * (mom[neg] - eq[neg]).sum())
        pred_flow += L.pred_flow_leak(
            s, s.v.to_numpy().astype(np.float64),
            s.rho.to_numpy().astype(np.float64),
            s.drho.to_numpy().astype(np.float64),
            s.solid.to_numpy().astype(np.float64),
            s.wall_mask.to_numpy().astype(np.float64))
        s.step()
        rho_now = L._sum(s.rho)
        err = rho_now - rho_prev - pre_rho
        if n == 0:
            step1_flow_err = err         # = −seed（播种整流），不算入逐步账
        else:
            flow_leak += err
        rho_prev = rho_now
    post = L._sum(sp["tar"].dS)          # 末次宏量订下的尾源：气相与骨架都尚未消费
    d_tar = L._raw(s, "tar") - tar0
    d_skel = L._fix(s, "Wood") + L._fix(s, "Char") - sk0
    return {
        "omega": omega, "steps": steps, "seed": seed,
        "d_rho": L._sum(s.rho) - rho0,
        "d_skel": d_skel,
        "d_tar": d_tar,
        "d_n2": L._raw(s, "N2") - n20,
        "dE": L._e_solid(s) + L._e_fluid(s) - e0,
        "applied": applied, "applied_rho": applied_rho, "d_first": d_first,
        "post": post,
        # 气相通道 = Δtar − Σ(被消费的源)。`applied` 已经在每步累加
        # 「本步碰撞将要消费的 dS」⇒ 它与 Δtar 同相位，**不**再扣 d_first。
        # R89（2026-11-05，commit f5313cee5）后骨架通道与气相同相位：FIX 在
        # `update_dS` **之前**消费同一份旧 dS ⇒ 60 步内骨架累计量恰是
        # `applied`；尾源 `post` 两边都还没吃，不进任何一边。
        "created_gas": d_tar - applied,
        "pred_a11": pred_a11, "pred_flow": pred_flow,
        "flow_leak": flow_leak, "step1_flow_err": step1_flow_err,
        "skel_gap": -d_skel - applied,
    }


# ── ③−④：流动层质量账；A17 已修，解析预测器留作回归对照 ──
def test_flow_layer_closes_after_a17_analytic_prediction():
    """A17 修复后，流动层质量账直接闭合；解析预测器只作「回归对照」两臂。

    修复前（commit 3e6c95332 之前）同一夹具实测 `flow_leak` ≈ `pred_flow`
    = −1.9e-05；修复后 `flow_leak` = −1.01e-12 而 `pred_flow` 仍非零。
    因此活性自检改为「预测器 + 反应源都活着」，闭合判据改为真实漏账贴
    f64 地板：若有人把 `uv` 重算挪回 Guo 半步偏移之前，漏账会重新追上
    预测，本门即红（strict-xfail 转正后不能失去退休触发）。
    """
    r = _leg("a17", steps=60)
    assert abs(r["applied_rho"]) > 1e-9, "活性自检：反应源必须活着，否则门是空的"
    assert abs(r["pred_flow"]) > 1e-9, "活性自检：A17 预测器必须在非零体力下活着"
    assert abs(r["flow_leak"]) < 1e-9, (
        f"流动层漏账 {r['flow_leak']:+.3e} 未闭合——uv 重算是否被挪回 Guo 半步偏移之前？")
    assert abs(r["flow_leak"]) < 1e-3 * abs(r["pred_flow"]), (
        f"漏账 {r['flow_leak']:+.3e} 与 A17 预测 {r['pred_flow']:+.3e} 同量级 ⇒ 修复回退")


def test_raw_flow_layer_contract_without_a17_allowance():
    """原始契约 `ΔΣρ == Σdrho`：A17 修复后转正（原 strict-xfail 已移除）。

    `applied_rho` 活体自检防止空账误判；t=0 播种的一次性整流已在 `_leg`
    里按 `n == 0` 排除（`step1_flow_err`），不进 `flow_leak`。
    """
    r = _leg("a17raw", steps=60)
    assert abs(r["applied_rho"]) > 1e-9, "活性自检：反应源必须活着，否则门是空的"
    assert abs(r["flow_leak"]) < 1e-9


# ── ②−④：A11 已结案——同一腿从「恒等式闭合」改钉「零注入」──
def test_species_a11_injection_is_gone():
    """气相造质量必须落在 A18 的 f32 平衡态地板上（A11 注入不得回来）。

    旧契约（钳位在位，报告 §28.12）：created == ω·Σ|负零阶矩|
    = +1.8579e-03（恒等式闭合到 6.9e-6）。 物种半边修复
    （AB 平衡幅值 `max(raw_S,0)` 解钳 ×2、AA 读侧逐分量/和级 `−tol→0`
    与 `<EPS→整格清零` 腿 NaN-only、AB 恢复期 −tol 地板移除；速率读侧
    `update_dS` 的 max(·,0) 保留）后，同一 60 步腿实测
    created = +1.2712e-08 —— applied 的 ~7.7e-8 相对量，即 A18 f32 地板
    （其 strict-xfail 仍在位），非输运注入。基线对照：`git archive`
    56edc3ba 同腿仍 +1.86e-3（旧 xfail 语义下）。
    """
    r = _leg("a11", steps=60)
    created = r["created_gas"]
    assert abs(created) < 1e-6, (
        f"气相造质量 {created:+.3e} 超出 A18 f32 地板——A11 级输运注入回来了"
    )


def test_a11_gas_creation_independent_of_species_omega():
    """因果门的修复后形态：ω>1 与 ω<1 两腿的造质量都贴地板。

    旧契约：ω=1.8 腿必须有 A11 足迹（>1e-3·applied）、ω=0.909 腿归零
    ——那是「机制由 ω>1 钳位驱动」的判据。钳位移除后注入源不复存在，
    两腿一律贴 A18 地板；`--spd` 只改 `set_specie_diff`，其余逐字相同。
    """
    hot = _leg("a11hot", steps=60, sp_d=1e-5)     # ω = 1.8（撞 OMEGA_BGK_MAX）
    safe = _leg("a11safe", steps=60, sp_d=0.15)   # ω = 0.909 < 1
    assert hot["omega"] > 1.0 and safe["omega"] < 1.0
    c_hot = hot["created_gas"]
    c_safe = safe["created_gas"]
    assert abs(c_hot) < 1e-6 * hot["applied"], (
        f"ω>1 腿造质量 {c_hot:+.3e} 超地板 ⇒ A11 级注入回来了")
    assert abs(c_safe) < 1e-6 * safe["applied"], (
        f"ω<1 腿的造质量 {c_safe:+.3e} 超地板")


# ── ①+④：骨架↔源的 R89 同相位契约 ──
def test_skeleton_source_phase_contract():
    """FIX 库存与气相碰撞必须消费同一份旧 dS（R89，commit f5313cee5）。

    旧口径把 FIX 记成「订量当步就吃」（`−d_skel == applied − d_first + post`），
    R89 修复后 FIX 在 `update_dS` 之前应用旧 dS ⇒ 尾源 `post` 尚未进骨架，
    正确恒等式是 `−d_skel == applied`（实测残差 5.98e-12）。若有人把 FIX
    挪回 `update_dS` 之后，门会红。
    """
    r = _leg("phase", steps=60)
    assert abs(r["applied"]) > 1e-9, "活性自检：反应源必须活着，否则门是空的"
    assert abs(r["skel_gap"]) < 1e-9, (
        f"骨架账与源账的 R89 相位差 {r['skel_gap']:+.3e} 非零"
        "（FIX 必须在 update_dS 之前消费与气相同一份旧 dS）")
    assert abs(r["applied_rho"] - r["applied"]) < 1e-12, "反应层内部源自洽差"


# ── ②_N2：惰性通道 = A18（f64 运行里的单精度平衡态）──
def test_inert_species_drift_is_a18_f32_floor():
    """无源的惰性物种只允许按 A18 地板漂移。

    界 = ω·[ulp_f32(S)/2 + 7·ulp_f32(w_k·S)/2] 逐格逐步的上界之和
    （`equilibrium_cs4(S: ti.f32) -> ti.f32` 的两级截断，按 ω 放大）。
    A18 修好后界随 ulp_f32→ulp_f64 塌到 1e-23 ⇒ 本门自动变严而不必改数。
    """
    r = _leg("a18", steps=60)
    ncell = L.NX * L.NY * L.NZ
    per_cell_step = r["omega"] * (np.spacing(np.float32(1.0)) / 2
                                  + 7 * np.spacing(np.float32(0.125)) / 2)
    bound = per_cell_step * ncell * r["steps"]
    assert abs(r["d_n2"]) < bound, (
        f"惰性 N2 漂移 {r['d_n2']:+.3e} 超出 A18 上界 {bound:.3e}"
        "⇒ 存在 f32 截断之外的非守恒机制，须另立案")


@pytest.mark.xfail(strict=True, reason=(
    "A18：`common/_eq.py:19/32/65` 的 `equilibrium_cs3/cs3_ic/cs4` 把幅值参数"
    "与返回类型硬标 `ti.f32` ⇒ `default_fp=f64` 的运行里每一次平衡态求值仍被"
    "截到单精度，碰撞再按 ω 放大成质量/能量注入。判决：S 为 f32 精确值时残差"
    "逐位 = 0；S=1.0002658985230446 时 Σ_k eq_k − S = +5.740194e-08 "
    "= round_f32(S) − S（比值 1.000000）；步 10 格 (4,3,0) 的每步造质量预测 "
    "ω·(Σeq−S) = +1.569676780555e-07 vs 实测 +1.569676780222e-07。"
    "2D/3D 共用本模块 ⇒ 所有守恒门的可达精度地板是 f32 级。"
    "修复 = 参数/返回改 `ti.float`（跟随 default_fp）并做 f64 复现验收。"))
def test_equilibrium_zeroth_moment_is_exact_in_f64_runs():
    """「f64 运行」名副其实：Σ_k geq(k,S,u) 必须逐位等于 S。"""
    import taichi as ti

    from LBM.common._eq import equilibrium_cs4

    ti.init(arch=ti.cpu, default_fp=ti.f64, log_level=ti.ERROR)
    w7 = ti.field(ti.f64, shape=7)
    e7 = ti.Vector.field(3, ti.i32, shape=7)
    w7.from_numpy(np.array([0.25, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125]))
    e7.from_numpy(np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0],
                            [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.int32))
    sf = ti.field(ti.f64, shape=1)
    uf = ti.Vector.field(3, ti.f64, shape=1)
    acc = ti.field(ti.f64, shape=1)

    @ti.kernel
    def sum_eq():
        a = 0.0
        for k in ti.static(range(7)):
            a += equilibrium_cs4(k, sf[0], uf[0], w7, e7)
        acc[0] = a

    s_val = 1.0002658985230446          # 前沿腿实测 raw_S
    sf.from_numpy(np.array([s_val]))
    uf.from_numpy(np.zeros((1, 3)))
    sum_eq()
    assert float(acc.to_numpy()[0]) == pytest.approx(s_val, abs=1e-15)


# ── ②+③ 的能量侧：A16（相间显焓不记账）──
def test_interphase_sensible_enthalpy_matches_named_term():
    """挥发物携显焓进/出气相的差额 = cp_f·Δm·(T_F−T_S)（具名机制 + 数）。

    两腿只差 `TF_DELTA`（孔隙气初温偏移，h=0 ⇒ 两相除质量注入外不耦合；
    cp 失配项由同一探针的 `--cpf/--cps` 腿单独量得 −4.55e4 J（cp_f=1000 腿）——
    差值须等于该式 ⇒ A16 已被完全归因（不是「能量莫名多出来」）。
    """
    base = _leg("e0", steps=60, tf_delta=0.0)
    off = _leg("e700", steps=60, tf_delta=700.0)
    dm = off["applied"] - off["d_first"]
    predicted = L.CP_F * dm * 700.0
    measured = off["dE"] - base["dE"]
    assert abs(measured) > 1e3, "活性自检：显焓差额必须活着"
    assert abs(measured - predicted) / abs(predicted) < 0.05, (
        f"ΔE 差额 {measured:+.4e} vs cp·Δm·ΔT {predicted:+.4e}")


@pytest.mark.xfail(strict=True, reason=(
    "A16：固→气传质的**显焓**没有对手项。Zuk 2022 Eq.2c/3c 用一对反对称源"
    "闭合它；本仓只把质量打进 ρ/物种，气相内能因此按 cp_f·Δm·(T_F−T_S) 变化"
    "而承诺焓（−ΔH·ΔWood）里没有这一项。TF_DELTA=700、cp_f=1000/cp_s=1500 "
    "的双腿差 = 实测 ΔE 与 cp·Δm·ΔT 一致到 5 % 以内 ⇒ 机制已具名。"
    "修法会移动 park 家族全部归档温度轨迹/产率读数（与 A1 同性质）⇒ 需专项。"))
def test_total_energy_closes_on_reaction_enthalpy_only():
    r = _leg("ecl", steps=60, tf_delta=700.0, cp_f=1000.0, cp_s=1500.0,
             dh=-2.1e5)
    promised = -L.DH * (-(r["applied"] - r["d_first"]) / (1.0 - L.Y_CHAR))
    assert abs(r["dE"] - promised) < 1e-3 * abs(promised)
