"""ax **strict** 各物理场守恒门（任务 #29 / 报告 §29）。

判决台 = `scripts/experiments/ax_strict_multiphysics_ledger.py`（多物理场台账）
      + `scripts/experiments/ax_strict_drho_injection_probe.py`（A19 格式对照）
      + `scripts/experiments/ax_scalar_noflux_wall_invariance_probe.py`（无通量壁不变量）。
本模块把它们判出来的**契约**钉成门；机理与逐条读数写在那三处和报告 §29。

盘点结论（09-24）：strict 流格式 + 化学 + 热 + 多孔同时打开时，`tests/axisym/`
里此前没有任何一条合计账门 —— 最接近的 `strict/test_guo2009_aa_reaction.py`
只闭「FIX + 一种气体」的物种存量（静止、无多孔、ΔH=0），而
`test_smoke_ax_drho.py::test_drho_source_injects_into_density` 这条 drho 契约
**构造的是 legacy 求解器** ⇒ strict 路径从未被覆盖（台账 A19 的藏身处）。

✅ **3 条 slow 道红腿已结案（）= 夹具停在旧口径上，不是求解器回归。**

  test_mass_ledger_closes_after_a19_fix          流层注入误差 −2065.8 %（>20 %）
  test_species_sources_close_at_f32_floor       残差 nan
  test_exchange_promise_is_energy_antisymmetric Σcap·dS = nan

上游二分（`` §5，每候选提交
单跑本模块）把引入者钉到单个提交 `8bc846d3`（粘性口径 `3*visco/rho` ⇒ `3*visco`，
就是量纲裁定那一次）：`9207d0e3`/`313f2285` 13 passed，`8bc846d3`/`e415135f` 3 failed。
本支合并树 `d0c92572` 复现**同样 3 条腿名**红（−2065.8 % / 两处 nan 是上游读数，
合并树只落盘了腿名一级）。

结案机理是**读配置读出来的**，不是推的：该夹具 `configs/ax_strict_conservation.yaml`
的注释逐字声明 value 里含一个「气相 ρ0 = 100 ⇒ 故 μ **同比放大**」的补偿，即那个 ×100
存在的唯一理由就是抵消 `/rho`。`8bc846d3` 删掉除数后没人抵消它 ⇒ 夹具按
**ν_lu = 5.0** 运行，而它自己声明的工作点是 **0.05**（τ 15.5 对 0.65、ω 0.0645 对 1.5385）。
全队 219 份配置里**只有这一份**初密度离开 1 ⇒ 「生产腿只动 ≤0.112 %、这里炸 −2066 %」
两边都是实测且自相洽：除数就是 ρ，ρ=1 时两个口径恒等。

处置 = **把工作点还回配置，一个容差、一条断言都没动**：`value: 2.5e-3 → 2.5e-5`。
读数 = 同树同门 **13 passed（323.82 s）**（处置前 3 failed / 10 passed）；
台账 200 步实测（可复现：`scripts/experiments/ax_strict_multiphysics_ledger.py --steps 200`）：
M3 承诺源自洽差 = **0.000e+00**；流层注入 `ΔM_gas − Σdrho·dV = +3.263e-10`
对承诺 `6.819e-09` ⇒ **inj_err = +4.79 %**（门 20 %，处置前 −2065.8 %）；
M1 分解的未解释项 = −3.594e-11 kg ≈ 0；逐物种 残差/f32 地板 = N2 0.01 /
tar 0.15 / wood 0.04 / char 0.00（全部 <3 = 地板）；E1 承诺层相对和（扣掉出生焓伴生项后）
在门 1e-6 内。⇒ A19 流层注入、逐物种 f32 地板、换热承诺层反对称三本账在新口径下
照样闭合；量纲裁定本身没有被这两条红质疑过，红的是它没跟着重新推导的夹具。

防复发 = 口径变更的**语料侧**合同（默认道、纯 Python、零 Taichi）
`tests/core/test_ax_fixture_operating_point.py`：
① 夹具声明的工作点必须等于**加载器实际会算出**的 `nu_lu`（换算式从 `_io.py` 的 AST 里读，
   公式变了本腿响亮拒绝而不是套用一个 —— 台账 A38「判据的第二份抄本」同族）；
② 注释不许再替一个已作废的口径说话（代码改了、头还挂着 = A8/A41 同族）；
③ 全队 ax 配置里「初密度离开 1」的集合必须等于清单 —— 再加一份就得先按新口径推导。
三条各有种回腿（① 的探测器第一版就靠种回腿抓到过一次自己失明）。

已判定的三条（下面各有门）：
  A19  【已修】化学写出的气相质量源 `drho` 曾在 strict/plain 流步里
       **从未被读取**（读取点只有 legacy BGK/MRT + SLBM）⇒ 每个 strict 热化学算例
       少注入 100 % 的产气质量。修复 = 三个流步进内核碰撞后按
       `ΔG = r·drho·w9`（plain 存纯 f ⇒ 无 r）注入并读后清零，整块包在
       `ti.static(chemistry)` 里 ⇒ 无化学腿逐位不变
       （`scripts/experiments/ax_bitwise_ab.py` 双树 A/B 实测 SHA 全等）。
       注入比（修复前 → 后）：strict 0.0000 → **1.0074**、plain 0.0000 → **1.0000**、
       legacy 恒 1.0000；生产耦合腿 40000 步 ΔM_gas 从 +1.26e-10（纯漂移）变到
       +1.14e-07（= 承诺 1.08e-07 的 1.05 倍）⇒ 报告 §30。
  地板 逐物种残差全部落在 f32 量化地板之内（N2 0.88×、tar 0.26×、char 0.02×；
       wood 2.60× 且**换步数即翻号**：60/150 步都是 −1.91e-10、600 步 = +4.88e-09
       ⇒ 既不单向也不线性 = f32 存储的舍入极限环，非机制）⇒ ax 无 A11 型造质量。
  壁面 zeroGradient 的重播**不**创造输运不变量（三种剖面 × 三场，200 步相对
       变化 ≤5e-06）⇒ 台账 T2 那个 13 % 比值的判据必须写成「绝对残差 +
       区分有固相/无固相行」，否则又被 A10 的放大骗一次。

夹具自身的两条硬事实（也写成门，防止将来把夹具缺陷读成求解器缺陷）：
  · 几何分区被裁在 `[0, Lx]` 内，而最外径向行的行心在 `Lx + dx/2` ⇒ **最后一行
    永远拿不到 solid/rhos**（把 box 放大到 20 mm 也没用）。它仍会被 zeroGradient
    盖章改写 ⇒ 「幻影环带」。这就是 `thin_layer_tube_ax*` 的 A9 现象的机制本体。
  · 守恒账必须**读分布层粒子**（输运物种 Σ_q g）与 **FIX 的 sp_FIX_S**，
    不能读 `sp_S`（那是被 ρ 除过、钳在 [0,1] 的质量分数）也不能读 `rhos`
    （porosityEvolution off 时恒定）—— 第一版两条都踩了。
"""
from __future__ import annotations

import numpy as np
import pytest
import taichi as ti
from ruamel.yaml import YAML

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

pytestmark = pytest.mark.slow

import os

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CONFIG = os.path.join(_ROOT, "configs", "ax_strict_conservation.yaml")
_NR, _NZ = 20, 12
_DRHO = 0.05
_LEDGER_STEPS = 200


# ────────────────────────── A19：drho → ρ 的格式对照 ──────────────────────────

def _duct() -> LBM2DAxialSolver:
    """静止闭合管：唯一能改动 ρ 的渠道就是 drho。"""
    # isChemical=True 属于判据本身：注入块包在 `ti.static(chemistry)` 内
    # （无化学腿必须逐位不变）⇒ chemistry=False 的腿上这条契约不存在。
    s = LBM2DAxialSolver(Lx=float(_NR - 1), Ly=float(_NZ), nz=_NZ, dx=1.0, dt=1.0,
                         isChemical=True, streaming_model=STREAMING_MODEL.AB,
                         collision_model=COLLISION_MODEL.BGK)
    s.eos = 0
    s.visco = 0.05
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    s.set_rho_unity()
    for _ in range(3):
        s.step()
    return s


def test_the_removed_legacy_format_cannot_be_selected_or_built():
    """The legacy G=r·f format and the format selector are both gone.

    R86 flip: this used to be ``test_legacy_flow_injects_chemistry_mass_source``.
    After the legacy format was removed the ``fmt`` argument to ``_duct`` was
    already ignored, so that leg was a byte-duplicate of the strict leg below,
    not a legacy test.  The live claim is the loud failure: no format setter,
    the read-only property says strict, and the tombstone names the removal.
    The mass-injection criterion itself stays pinned by the strict leg.
    """
    ti.init(arch=ti.cpu, offline_cache=False, default_fp=ti.f64)
    s = _duct()
    assert not hasattr(s, "set_strict_flow")
    assert not hasattr(s, "set_guo2009_flow")
    assert s.strict_flow is True
    with pytest.raises(ValueError, match="removed"):
        s.set_plain_flow(True)


def test_strict_injects_chemistry_mass_source():
    """A19 **已修**（）：the strict (Guo2009) flow step injects the
    chemistry mass source as `ΔG = r·drho·w9` after collision and zeroes it on
    read.  与 legacy 腿同一判据；AA-strict 属 WIP 组合，读数见
    `scripts/experiments/ax_strict_drho_injection_probe.py`（总量正确、带一步滞后）。

    This used to be parametrised over `[strict, plain]`; the plain-f Zhou2008
    leg retired with the format, and then the format selector itself was
    removed — strict is the only format, so the leg is no longer parametrised.
    """
    ti.init(arch=ti.cpu, offline_cache=False, default_fp=ti.f64)
    s = _duct()
    s.drho.fill(_DRHO)
    rho0 = float(s.rho.to_numpy().mean())
    s.step()
    d = float(s.rho.to_numpy().mean()) - rho0
    assert np.isfinite(s.rho.to_numpy()).all()
    assert abs(d / _DRHO - 1.0) < 0.02, f"strict 注入比 = {d / _DRHO:.4f}（须 1.00）"
    assert float(s.drho.to_numpy().mean()) == pytest.approx(0.0, abs=1e-12), \
        "strict 读后未清零 ⇒ 同一份产气质量会被下一步重复消费"


# ─────────────────── 多物理场质量账（同一份 strict 算例，跑一次） ───────────────────

@pytest.fixture(scope="module")
def ledger():
    """跑 `configs/ax_strict_conservation.yaml`（strict+多孔+两相热+化学）一次，
    返回台账读数。模块级夹具：JIT 只付一次。

    口径（与 `scripts/experiments/ax_strict_multiphysics_ledger.py` 同一套，
    踩过的坑都写在那支探针的 docstring 里）：
      · 输运物种存量 = 2π dx²·Σ_q Σ_i g（**分布层粒子**，不是被 ρ 除过的 `sp_S`）；
      · 骨架存量 = Σ FIX 的 `sp_FIX_S`（kg/m³），不是恒定的 `rhos`；
      · FIX 的源在**订它的同一步**被消费（`_flow.py:3055-3066`），输运物种的源
        由**下一步**碰撞打出 ⇒ 两个 vintages 不同；
      · 每条残差都配 f32 地板 √N·Σ ulp(存量)·dV。
    """
    cfg = YAML(typ="safe").load(open(CONFIG, encoding="utf-8"))
    cfg["basic"]["arch"] = "cpu"
    dt = float(cfg["timeControl"]["DT"])
    cfg["timeControl"]["endTime"] = _LEDGER_STEPS * dt
    for rxn in cfg["chemicalProperties"]["reactions"]:
        rxn["deltaH"] = 0.0
    import logging

    from LBM.run.runner import SimulationRunner

    runner = SimulationRunner(cfg, logging.getLogger("axcons-test"))
    runner._load_all()
    lb = runner.lb
    runner._load_initial()
    lb.init_simulation()

    dx = float(lb.dx)
    r = lb.r_field.to_numpy().astype(np.float64)
    dV = (2.0 * np.pi * r)[:, None] * np.ones((1, lb.nz)) * dx * dx
    names = list(lb.specieName)
    fix = {n: bool(lb.species_objs[names.index(n)].FIX) for n in names}
    fidx = {n: lb._fix_name_idx[n] for n in names if fix[n]}
    nidx = {n: lb._nonfix_sp_idx.index(names.index(n)) for n in names if not fix[n]}

    def store(n):
        """逐格存量（kg/m³）：FIX = sp_FIX_S；输运 = Σ_q g / r。"""
        if fix[n]:
            return lb.sp_FIX_S[fidx[n]].to_numpy().astype(np.float64)
        return sum(lb.sp_g_comp[nidx[n]][q].to_numpy().astype(np.float64)
                   for q in range(5)) / r[:, None]

    def mass(n):
        return float((store(n) * dV).sum())

    m0 = {n: mass(n) for n in names}
    gas0 = float((lb.rho.to_numpy().astype(np.float64) * dV).sum())
    promise = {n: 0.0 for n in names}
    drho_sum = 0.0
    for k in range(_LEDGER_STEPS):
        # 步前：本步将要消费的源。输运物种的源由**这一步**的 D2Q5 碰撞打出，
        # 所以取步前读数；FIX 的源在订它的同一 kernel 里立即消费，取步后读数。
        pre = {n: float(((lb.sp_FIX_dS[fidx[n]] if fix[n] else lb.sp_dS[nidx[n]])
                         .to_numpy().astype(np.float64) * dV).sum()) for n in names}
        for n in names:
            if not fix[n]:
                promise[n] += pre[n]
        drho_sum += float((lb.drho.to_numpy().astype(np.float64) * dV).sum())
        lb.step()
        for n in names:
            if fix[n]:
                promise[n] += float((lb.sp_FIX_dS[fidx[n]]
                                     .to_numpy().astype(np.float64) * dV).sum())
    m1 = {n: mass(n) for n in names}
    gas1 = float((lb.rho.to_numpy().astype(np.float64) * dV).sum())
    floor = {n: float(np.sqrt(_LEDGER_STEPS)
                      * (np.spacing(np.float32(1.0)) * np.abs(store(n)) * dV).sum())
             for n in names}
    return {
        "lb": lb, "names": names, "fix": fix, "dV": dV,
        "dm": {n: m1[n] - m0[n] for n in names},
        "dm_gas": gas1 - gas0, "drho_sum": drho_sum,
        "promise": promise, "floor": floor,
        "solid": lb.solid.to_numpy().astype(np.float64),
        "rhos": lb.rhos.to_numpy().astype(np.float64),
    }


def test_skeleton_chemistry_is_alive(ledger):
    """活性自检（§28 规矩）：死场会让所有守恒门「完美通过」。"""
    dm_wood = ledger["dm"]["wood"]
    assert dm_wood < 0.0, f"wood 存量没动（{dm_wood:.3e} kg）⇒ 化学没启动，门全空转"
    assert ledger["drho_sum"] > 0.0, "drho 没被订出 ⇒ 气相耦合路径未被覆盖"


def test_mass_ledger_closes_after_a19_fix(ledger):
    """A19 修复后的质量总账（**扣除式**，两侧都判）：
      ① 流层拿到的质量 = 化学承诺 `Σ_t drho·dV`（到同一个数量级的 20 % 内）；
      ② 扣掉承诺之后，总质量 `Δ(M_gas + M_skel)` 落在 f32 地板的 30× 内。
    修复前 ① 的读数是 **−92 %**（产气完全没进 ρ），所以这条门对 A19 复发是灵敏的；
    而 ② 抓任何**新的**第三方漏账。
    ⚠ 容差取 20 % 不是凑数：流层 ρ 的净改变里含轴 incompressible 表述的**本底漂移**
    （零源腿实测 +1.83e-09 kg/600 步 = 本夹具窗口内承诺的同量级），所以更紧的界
    在本夹具动态范围下不可判（A10 纪律）。多反应生产腿暴露的另一半差额另立案
    （报告 §30：`drho` 承诺只到物种层净产气的一半，疑在 `_chemical.py` 的
    `total_gas` 装配）。"""
    gas = [n for n in ledger["names"] if not ledger["fix"][n]]
    prom = ledger["drho_sum"]
    assert prom > 0.0, "化学没订出质量源 ⇒ 本门无内容（活性自检）"
    inj_err = (ledger["dm_gas"] - prom) / prom
    assert abs(inj_err) < 0.20, (
        f"流层注入误差 {inj_err:+.1%}（>20 %）：A19 复发或注入了不该注入的量")
    skel = sum(ledger["dm"][n] for n in ledger["names"] if ledger["fix"][n])
    species_gas = sum(ledger["dm"][n] for n in gas)
    total = ledger["dm_gas"] + skel
    floor = sum(ledger["floor"].values())
    assert abs(total) < 30.0 * floor + 0.25 * prom, (
        f"总质量残差 {total:.3e} kg 超过 30× 地板（{floor:.3e}）+25 % 承诺")
    assert abs(species_gas - ledger["dm_gas"]) < 0.25 * prom + 30.0 * floor, (
        f"物种层与流层差 {species_gas - ledger['dm_gas']:.3e} kg"
        f"（>25 % 承诺）⇒ 混合物自洽破了")


def test_species_sources_close_at_f32_floor(ledger):
    """ax 的 A11/A18 对照：逐物种「存量变化 − 承诺源」必须落在该物种自身的
    f32 量化地板内（实测 N2 0.88×、tar 0.26×、char 0.02×、wood 2.6× @600 步；
    且 wood 换步数即翻号 —— 60/150 步都 = −1.91e-10、600 步 = +4.88e-09 ⇒
    既不单向也不线性 = f32 存储的舍入极限环，不是机制）。
    ⇒ ax 的 D2Q5 物种源层与 FIX 消费层**不造质量**（3D 的 A11 clamp 在这里无对应物）。"""
    worst = 0.0
    for n in ledger["names"]:
        prom = ledger["promise"][n]
        resid = ledger["dm"][n] - prom
        ratio = abs(resid) / max(ledger["floor"][n], 1e-300)
        worst = max(worst, ratio)
        assert ratio < 5.0, (
            f"物种 {n}: 残差 {resid:.3e} kg = {ratio:.1f}× f32 地板 "
            f"{ledger['floor'][n]:.3e} ⇒ 有未入账的生成/丢失渠道")
    assert worst > 0.0, "所有残差精确为 0 ⇒ 读数没接通（活性自检）"


def test_phantom_ring_geometry_fact(ledger):
    """夹具/加载器事实（A9 的机制本体）：最外径向行行心在 `Lx + dx/2`，而几何
    分区裁在 `[0, Lx]` ⇒ 该行永远拿不到 solid/rhos，却仍被 zeroGradient 盖章。
    任何「壁行守恒」读数必须先看这一行。把 box 放大不解决问题（实测同样为 0）。"""
    sol, rhos = ledger["solid"], ledger["rhos"]
    assert sol.max() > 0.0
    last = sol.shape[0] - 1
    assert sol[last].max() == pytest.approx(0.0, abs=1e-12), (
        f"壁行 i={last} 现在有固相了（{sol[last].max():.3f}）——"
        "夹具/加载器语义变了：幻影环带消失，台账 §29 的该行读数需重判")
    assert rhos[last].max() == pytest.approx(0.0, abs=1e-12)
    assert (rhos[sol > 0] > 0).all()


def test_exchange_promise_is_energy_antisymmetric(ledger):
    """气固换热在**承诺层**必须严格反对称（内核结构：`_flow.py:2962-2970` 同一
    dH 分别除两相容量）。实测 600 步窗口相对和 = 2.82e-10。
    ⚠ 这只闭「承诺」；应用侧的 0.13 % 非反对称差另见报告 §29（5× 地板，未立案）。

    出生焓伴生项（#32）写进**同一个** `TF_dS` 累加器，而它是单向往孔隙气注焓、
    没有 TS 侧的对手机器 ⇒ 不减掉就把它读成反对称破缺（实测 2.0e-3 相对和）。
    这里按内核同式扣除：伴生项 `TF_dS += T_s·drho/(ρ·TF_v_scale)`，本测试口径乘回
    `TF_v_scale·cp_f·ρ·dV` ⇒ `e_comp = cp_f·Σ T_s·drho·dV`（ρ 与 vs 相消，故与 EOS
    无关；`T_ts_dbg` 与 `drho` 都是末帧宏量块写下的同一次 vintage）。
    实测（200 步台账）：未减 = **2.019e-03**（>1e-6 ⇒ 该门会误判伴生项为反对称破缺）、
    减后 = **1.091e-08**（门 1e-6，与换热承诺层自身的 2.82e-10 同量级）
    ⇒ 这条同时钉住伴生项的**单位链**（多/缺一个 ρ 或 vs 会露出 1e-3 级残差）。
    """
    lb = ledger["lb"]
    dV = ledger["dV"]
    cp_f = 1000.0
    cp_s = 1500.0
    vs = float(lb.TF_v_scale)
    e_f = float((lb.TF_dS.to_numpy().astype(np.float64) * vs * cp_f
                 * lb.rho.to_numpy().astype(np.float64) * dV).sum())
    e_s = float((lb.TS_dS.to_numpy().astype(np.float64) * vs * cp_s
                 * lb.rhos.to_numpy().astype(np.float64) * dV).sum())
    if abs(e_s) == 0.0:
        pytest.skip("末帧两相源均为 0（无温差或无固相）⇒ 该门在此夹具上无内容")
    e_comp = cp_f * float((lb.T_ts_dbg.to_numpy().astype(np.float64)
                           * lb.drho.to_numpy().astype(np.float64) * dV).sum())
    assert e_comp != 0.0, (
        "末帧 drho/T_ts 乘积为 0 ⇒ 扣除空转，本门退化成未覆盖伴生项的旧判据")
    assert abs((e_f - e_comp) + e_s) / abs(e_s) < 1e-6, (
        f"末帧承诺层反对称破缺：Σcap_f·TF_dS = {e_f:.6e}（减伴生项 {e_comp:.6e}）, "
        f"Σcap_s·TS_dS = {e_s:.6e}")


# ─────────────────── 无通量壁：输运不变量必须守住 ───────────────────

_NR2, _NZ2 = 17, 8
_PROFILES = {
    "uniform": lambda rr: np.ones_like(rr),
    "harmonic": lambda rr: np.log(rr / rr.min()),
    "curved": lambda rr: (rr / rr.max()) ** 2,
}


def _scalar_case(field: str, prof: str):
    s = LBM2DAxialSolver(Lx=float(_NR2 - 1), Ly=float(_NZ2), nz=_NZ2, dx=1.0, dt=1.0,
                         isThermal=True,
                         isChemical=(field == "sp"),
                         streaming_model=STREAMING_MODEL.AB,
                         collision_model=COLLISION_MODEL.BGK)
    s.eos = 1
    s.visco = 0.2
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    s.solid.fill(1.0 if field == "TS" else 0.0)
    s.set_fluid_Trange([0.0, 1000.0])
    s.set_solid_Trange([0.0, 1000.0])
    for f in range(4):
        s.set_TF_BC(f, BC.zeroGradient if f < 2 else BC.periodic)
        s.set_TS_BC(f, BC.zeroGradient if f < 2 else BC.periodic)
    s.set_fluid_thermal_diff(0.2)
    s.set_solid_thermal_diff(0.2)
    r = s.r_field.to_numpy().astype(np.float64)[:, None] * np.ones((1, s.nz))
    phi = _PROFILES[prof](r)
    phi = 0.3 + 0.4 * (phi - phi.min()) / max(phi.max() - phi.min(), 1e-300)
    phi32 = phi.astype(np.float32)
    s.set_initial_temperature(300.0)
    if field == "TF":
        s.TF_S.from_numpy(phi32)
    else:
        s.TS_S.from_numpy(phi32)
    s.init_simulation()
    return s


def _pop_inventory(s, field):
    gq = s.TF_g_comp if field == "TF" else s.TS_g_comp
    return float(sum(gq[q].to_numpy().astype(np.float64).sum() for q in range(5)))


@pytest.mark.parametrize("field", ["TF", "TS"])
@pytest.mark.parametrize("prof", ["uniform", "harmonic", "curved"])
def test_noflux_wall_preserves_scalar_invariant(field, prof):
    """四面无通量 + 无源：`H = r·φ` 的域总量必须不动。

    这条门盯的是 `_reseed_scalar_face`（fixedValue/zeroGradient 两支都会把壁格
    的 5 个粒子重写成 u=0 平衡态）—— fixedValue 那支有合法 Dirichlet 水库，
    zeroGradient 没有。实测三种剖面 × 两场相对变化 ≤5e-06（200 步）⇒ 重播不构成
    不变量源；台账 T2 的 13 % 比值另有其因（A10 放大 + 幻影环带）。
    """
    ti.init(arch=ti.cpu, offline_cache=False, default_fp=ti.f32)
    s = _scalar_case(field, prof)
    i0 = _pop_inventory(s, field)
    for _ in range(200):
        s.step()
    i1 = _pop_inventory(s, field)
    assert abs(i1 - i0) / max(abs(i0), 1e-300) < 1e-5, (
        f"{field}/{prof}: 无通量壁的输运不变量漂移 "
        f"{(i1 - i0) / i0:+.3e}（>1e-5 ⇒ 重播/盖章在造或毁不变量）")
