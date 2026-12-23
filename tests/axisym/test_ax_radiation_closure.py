"""test_ax_radiation_closure.py — PLIC 表面辐射的轴坐标**输运**闭合 + 能量欠账登记。

辐射只施加在最外围 PLIC 界面格(面积 = Pappus 回转精确 2πr·L,Σ A = 4πR²
机器精确);源以 r·dS 进入体积分布 H = r·g。守恒不变量:TS 体积分布总库存
ΣH 的每步变化必须恰等于 Σ r·TS_dS(mode 20 圆柱闭合的望远镜抵消)。

审计结论(rad_closure_probe):
- 求解器 TS_dS 与 SI 解析源 εσ(S/V)(Tamb⁴−T⁴)·dt/(cp·ρ·v_scale) 逐格一致
  (误差 f32 舍入级;内部格精确 0;i=0 轴格按几何视角因子跳过,份额 0.08%);
- ΣH 不变量比值 = 1.00000(本测试 ② 钉住; 改为窗口差分形式,见下 A10 段)。

⚠ 本模块标题原名「能量闭合」是**口径误称, 改判**(旧结论保留于此:
当时写「SI 能量重建对单位极敏感……守恒判断必须用求解器自身不变量(ΣH),勿用
重构能量」,把焓差当成探针伪影)。实测:同一夹具、同一承诺功率下
  ΔΣH/承诺 = 0.994..1.011(② 所测),而
  ΔΣρcp·T·dV/承诺 = **1.13..1.32 每步**(第 1 步 1.3011;_tmp/probe_ax_energy_closure_leg.py)
——13~32 % 不是单位换算噪声(单位错会给恒定乘子,不会随步演化、且 ① 已逐格
对过 SI 解析)。真根因 = PLIC 割格热容对比 × D2Q5 同步标量:表面 101 格 rhos 跨
6…630(105.8×),被守恒的是 Σ(r·T) 而非 Σ(ρc·T)。所以 ② 仍然有效——它闭的是
**输运不变量**;欠的那一半单独写成焓腿并 xfail 登记(见
test_radiation_energy_budget_closes_in_physical_enthalpy),不再由标题冒充。

台账 **A10**(② 在 HEAD 上以 1.01082 报红,`git archive HEAD` 隔离树逐位复现)已
结案 = **判据形式的测量地板，不是物理缺陷**，三腿判决(`_tmp/probe_ax_a10_attribution.py`)：
① 预热 1 步后首比值仍 0.99203 ⇒ 「一次性暂态」否决；② 逐步比值落在间隔 2.3e-3 的
离散阶梯上(0.9943/0.9967/0.9990/1.0014/1.0038/1.0061) ⇒ 逐步差分 ΣH(≈3.52) 的两数
相消，分子 ΔΣH 只有 2.53e-5，地板与 5e-3 门限同量级；③ 窗口形式(n=20 冻结承诺
1.3e-4 / n=50 逐刷新承诺 3.9e-4)远优于门限 ⇒ **真闭合精度约 1e-4 相对**。
处置 = ② 改成窗口累积承诺 + 一次差分，**门限 5e-3 一个数都没动**（改判前的形式
既判不出 0.5 % 系统泄漏、又会把它误报成红）。
"""

import numpy as np
import pytest
from ruamel.yaml import YAML


def _closure_cfg():
    cfg = YAML().load(open("configs/park_macro_ax_m3_688_plic.yaml", encoding="utf-8"))
    cfg["basic"]["name"] = "rad_closure_probe"
    cfg["spaceControl"]["geometry"] = [0.04, 0.04]
    cfg["geometry"]["wood_particle"] = {
        "type": "sphere",
        "center": [0.0, 0.02, 0.0],
        "radius": 0.0127,
        "volumeFraction": True,
    }
    cfg["radiationProperties"]["Tambient"] = 688.0
    # 绝热 + 周期:能量唯一来源 = 辐射
    for face in ("right", "down", "up"):
        cfg["boundaryCondition"][face]["thermalFluid"] = {"type": "zeroGradient"}
        cfg["boundaryCondition"][face]["thermalSolid"] = {"type": "zeroGradient"}
    cfg["initialCondition"]["solid"]["particle"]["exchangeCoef"] = 0.0
    cfg["initialCondition"]["solid"]["particle"]["exchangeSurface"] = 0.0
    out = cfg.setdefault("outputControl", {})
    if "vtk" in out:
        out["vtk"]["interval"] = 10**9
        # 归档算例的 vtk.path 带 clear: true —— 它在加载期就 rmtree 那个目录，
        # 与「本测试会不会写帧」无关。测试不得删已归档腿的输出。
        out["vtk"]["clear"] = False
    if "snapshot" in out:
        out["snapshot"]["interval"] = 10**9
    cfg.pop("sampling", None)
    return cfg


def _h_total(lb):
    return sum(float(lb.TS_g_comp[q].to_numpy().sum()) for q in range(5))


@pytest.mark.slow
def test_radiation_source_matches_analytic_and_closes():
    from LBM.app import run_case

    lb = run_case(_closure_cfg(), steps=1, mode="verify")
    dx, sigma, Tamb, dt = 5e-4, 5.67e-8, 688.0, 1e-3
    nr = lb.nr
    r = (np.arange(nr) + 0.5) * dx
    sv = lb.TS.radiation_surface.to_numpy() / dx  # 物理 1/m
    emis_field = lb.TS.emissivity.to_numpy()
    surf_pre = sv > 0
    assert emis_field[surf_pre].max() > 0.99, (
        "the emissivity field is 1.0 on the radiating cells while the config "
        "declares an emissivityUdf -- this test went red for exactly that "
        "reason on 2026-10-04 (the oracle read the field, the kernel read the "
        "UDF, and the gap was exactly 1/0.70).  Do NOT 'fix' it by making the "
        "oracle read the field again."
    )
    cp, rhos, v_scale = 1500.0, lb.rhos.to_numpy(), lb.TS_v_scale
    T = lb.TS_v_ref + lb.TS_S.to_numpy() * v_scale

    # ① 源施加:求解器 TS_dS == SI 解析(逐格,f32 舍入级),只在外围格
    #
    #：这条腿在 HEAD 上报红（max rel 0.30），而红的不是内核而是**解析式
    # 读错了发射率**。本配置声明了 `emissivityUdf`（Park Eq.15），内核走
    # `_emissivity_local` 的 UDF（T=305 K ⇒ eps=0.70），而这条腿一直读
    # `lb.TS.emissivity` **场**（`set_radiation_surface` 用配置里的标量
    # `emissivity` 播种，这里没声明 ⇒ 默认 1.0）。1/0.70 = 1.43 与实测比值
    # 逐格吻合（0.700 / 0.700 / 0.932 …）。⇒ 解析式必须与内核读同一个 eps，
    # 并由 test_emissivity_oracle_reads_what_the_kernel_reads 钉住。
    if getattr(lb, "emis_udf_on", False):
        emis = np.asarray(lb.TS_emis_udf_np(T), dtype=np.float64)
        eps_source = "emissivityUdf"
    else:
        emis = lb.TS.emissivity.to_numpy()
        eps_source = "emissivity field"
    dS_solver = lb.TS_dS.to_numpy()
    dS_ana = np.where(
        sv > 0, emis * sigma * sv * (Tamb**4 - T**4) * dt / (cp * rhos * v_scale), 0.0
    )
    surf = sv > 0
    assert surf.sum() > 0
    assert eps_source == "emissivityUdf", (
        f"eps came from the {eps_source!r} -- if the kernel's UDF path changed, "
        "this oracle is measuring a different emissivity than the solver uses"
    )
    np.testing.assert_allclose(dS_solver[surf], dS_ana[surf], rtol=1e-4, atol=1e-12)
    assert dS_solver[~surf].max() == 0.0, "radiation leaked into non-surface cells"

    # ② 输运不变量闭合:窗口内 ΔΣH == Σ(每步承诺 Σr·TS_dS)。
    #    必须窗口差分，不能逐步差分（台账 A10）：逐步形式的量化地板与 5e-3 门限
    #    同量级 —— ΔΣH/步 ≈ 2.53e-5 而 ΣH ≈ 3.52，比值落在间隔 2.3e-3 的离散阶梯上
    #    （实测 0.9943/0.9967/0.9990/1.0014/1.0038/1.0061），既判不出 0.5 % 的系统
    #    泄漏又会被它误判为红。窗口 20 步给 1.3e-4（承诺冻结）/50 步 3.9e-4（逐刷新）。
    rmat = r[:, None] * np.ones((nr, lb.nz))
    H_start = H_prev = _h_total(lb)
    promised_window = 0.0
    worst_step = 0.0
    for _ in range(20):
        # 本步的 TS_dS 是下一步消费的 pending 源；逐刷新（T 变了 T⁴ 就变，冻结给系统偏）
        p = float(np.sum(rmat * lb.TS_dS.to_numpy()))
        promised_window += p
        lb.step()
        H_now = _h_total(lb)
        worst_step = max(worst_step, abs((H_now - H_prev) / p - 1.0))
        H_prev = H_now
    ratio = (H_prev - H_start) / promised_window
    assert abs(ratio - 1.0) < 5e-3, f"windowed ΣH closure ratio {ratio:.6f} != 1"
    # 逐步项仍保留，但门限按实测量化地板给（±3 %）：它的职责不是判系统泄漏（窗口
    # 那半已经判了、且灵敏 37 倍），而是抓住会被窗口平均掉的**增长型/交替型模**
    # （mode-20 超 CFL 窗口的周期-2 径向模就是这个签名）。
    assert worst_step < 0.03, f"per-step ΣH fluctuation {worst_step:.4f} exceeds band"


@pytest.mark.xfail(
    strict=False,
    reason=(
        "② 闭的是 Σ r·φ(输运不变量),不是焓 Σ ρcp·T·dV——本模块标题曾写「能量闭合」"
        "而能量从未入账。同夹具实测(20 步,_tmp/probe_ax_energy_closure_leg.py):"
        "ΣH 比 0.994..1.011 而焓比 1.13..1.32(第 1 步 1.3011)——固相每步多得 13~32 % "
        "辐射承诺之外的能量。根因 = PLIC 割格热容对比 × D2Q5 同步标量:表面 101 格 "
        "rhos 跨 6…630(105.8×),被守恒的是 Σ(r·T) 而非 Σ(ρc·T),薄割格的温度异常按"
        "邻居满容量重加权回固体能量(AGENTS strictGeometry §未结①,通用不限辐射)。"
        "正解 = 以能量作输运量,或界面调和/容量加权传导率 + 割格源按接收容量重标定。"
        "修好即 XPASS,勿删本条"
    ),
)
def test_radiation_energy_budget_closes_in_physical_enthalpy():
    """能量守恒腿:ΔΣ ρcp·T·dV 必须等于辐射承诺功率 × dt(每步比 = 1)。"""
    from LBM.app import run_case

    lb = run_case(_closure_cfg(), steps=1, mode="verify")
    dx, cp = 5e-4, 1500.0
    nr, nz = lb.nr, lb.nz
    r = (np.arange(nr) + 0.5) * dx
    V = (2.0 * np.pi * r * dx * dx)[:, None] * np.ones((1, nz))
    rhos = lb.rhos.to_numpy()
    solid = (lb.solid.to_numpy() > 0).astype(float)
    v_scale = lb.TS_v_scale

    def enthalpy():
        T = lb.TS_v_ref + lb.TS_S.to_numpy() * v_scale
        return float((cp * rhos * T * V * solid).sum())

    ratios = []
    E_prev = enthalpy()
    for _ in range(20):
        # 与 ② 同约定:本步的 TS_dS 是下一步消费的 pending 源
        promised = float((cp * rhos * v_scale * lb.TS_dS.to_numpy() * V).sum())
        lb.step()
        E_now = enthalpy()
        ratios.append((E_now - E_prev) / promised)
        E_prev = E_now
    mean_ratio = float(np.mean(ratios[1:]))
    assert abs(mean_ratio - 1.0) < 0.02, (
        f"enthalpy closure {mean_ratio:.4f} (want 1.00 +- 2 %); "
        f"per-step min/max {min(ratios):.3f}/{max(ratios):.3f}"
    )
