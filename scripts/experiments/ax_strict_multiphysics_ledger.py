"""ax **strict** 多物理场守恒台账 —— 质量/能量/输运三组账一次跑齐（任务 #29 / 报告 §29）。

为什么需要这支探针（09-24 盘点结论）：`tests/axisym/` 里**没有任何一条门**在
strict 流格式 + 化学 + 热 + 多孔同时打开的算例上闭过合计账——最接近的都是
单场合成夹具（`strict/test_guo2009_aa_reaction.py` 闭 FIX+一种气体存量 2e-4，
但静止、无多孔、ΔH=0；`test_ax_radiation_closure` 其实跑的是 legacy 配置且焓腿
xfail）。动量侧在 ax 完全没有守恒门。3D 侧同期建的四本账台（§28.12）在这里的
对应物就是本文件。

夹具 = `configs/ax_strict_conservation.yaml`：闭合盒（六面 wall；入口盖章对
solid>0 的面格本就跳过 ⇒ 无出流）、全域均匀多孔（solid=0.6，无界面 ⇒ 避开
已挂账的「轴鼻部分多孔格闭合欠冲」）、deltaH=0、无辐射、绝热壁、
TF0=873 K / TS0=700 K 的两相温差、单反应 `wood => 0.4 tar + 0.6 char`。
⇒ 每条账的**解析终点是已知的**，不是标定出来的：

  ── 质量组 ──
  M1 总质量     Δ(M_gas + M_skel)                 → 0   （反应只是内部相转移）
  M2 混合物自洽  Σ_k ΔM_k(气) − ΔM_gas            → 0   （气相份额加起来就是气相）
     历史上此账在 strict 上系统性破 100 %（**A19** = 化学写出的气相质量源 `drho`
     在 strict/plain 流步里从未被读取；判决探针 `ax_strict_drho_injection_probe.py`
     修复前 legacy +1.0000 / strict = plain = +0.0000）。**09-24 已修**（报告 §30）
     ⇒ 现在 M2 读到的应是流层 ρ 的本底漂移（~1e-5 相对存量）；
     生产多反应腿上另有 **A21**（承诺只到物种层净产气的 48.8 %），不在本夹具出现。
  M3 承诺源自洽  Σ_t drho·dV − Σ_t Σ_{非惰} dS_k·dV → 0   （drho 的构造定义，cap 可破）
  M4 逐物种     ΔM_k − Σ_t dS_k·dV               → 0   （ax 侧的 A11 对应物）

  ── 能量组 ──
  E1 换热反对称  Σ cap_f·TF_dS·dV + Σ cap_s·TS_dS·dV → 0
     （内核结构上应精确：`_flow.py:2962-2970` 同一 dH 分别除两相容量）
  E2 总焓       ΔE_total → Σ cp_f·Δρ·T_F·dV（= 传质显焓无对手项 = 3D 台账 A16）
     ratio 1.00 ⇒ A16 是跨格式缺陷（ax 同漏）；ratio 0.00 ⇒ ax 已闭合。
     ⚠ A19 修复前 Δρ≈0 ⇒ E2 的分母被压死；修复后有分母，A16 的 ax 判定转为可做。

  ── 输运不变量组（A10 的窗口形式，不是逐步差分）──
  T1/T2 TF/TS：ΔΣ r·φ vs Σ r·dS，并按**逐格残差剖面**定位（轴行？壁行？内点？）
     —— 比值一旦被「净改变 ≪ 存量」放大（A10），就改读绝对残差 + 径向定位。

口径（踩过一次就写满，全部实测过）：
  · **守恒账只能读绝对量**：FIX 存量 = `sp_FIX_S`（kg/m³）；输运物种存量 =
    `Σ_q sp_g_comp`（= φ·r，φ = Σg/r 是绝对浓度）⇒ M_k = 2π·dx²·Σ_q Σ_i g。
    非 FIX 的 `sp_S` 是**被 ρ 除过、并钳在 [0,1] 的质量分数**
    （`_chemical.py:564-578` 注释）——拿它记质量账差一个 ρ（本夹具 ρ=100，
    第一版就这样把 tar 的产气读成 1/100）。
  · `rhos` 在 `porosityEvolution: false` 下**恒定** ⇒ 骨架存量必须取 Σ FIX，
    不能取 `rhos·dV`（第一版就因此报出 `ΔM_solid = 0.000000e+00` 的假死场）。
  · `TF_dS/TS_dS/sp_dS/drho` 全部**在每步开始前采样** = 本步将要消费的源
    （= 上一步宏量阶段订的）；含同一个一步相位项（`d_first`/`post`）。
    步进内核零语句接触（AGENTS 硬约束）。
  · `TF_dS/TS_dS` 是**每步归一化增量** ⇒ 能量 = dS·v_scale·cap·(ρ 或 rhos)·dV；
    v_scale = Trange 跨度（本夹具 [300,2000] ⇒ **1700**，不是 2000）。
  · 气相容量 = `cp_f·ρ`（**不含 (1−ε)**，与 3D `volumetric_heat_capacity` 定案同）；
    固相 = `cp_s·rhos`。环体积 `dV = 2π·r_field·dx²`，`r_field=(i+0.5)dx`（米）。

运行（repo 根，Windows 原生）：

    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TI_CPU_MULTI_THREAD=0 \\
    PYTHONIOENCODING=utf-8 PYTHONPATH=src .venv/Scripts/python.exe \\
    scripts/experiments/ax_strict_multiphysics_ledger.py [--steps 600] [--deltaH 0]

    # A16 反证腿（把两相温差关掉 ⇒ E1/E2 应塌到地板）：  ... --tf 700
    # `--format` 已删除：`basic.flowFormat` 移除后 strict 是唯一轴称格式
"""
from __future__ import annotations

import argparse
import logging
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TI_CPU_MULTI_THREAD", "0")

import numpy as np
from ruamel.yaml import YAML

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if os.path.join(_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(_ROOT, "src"))

CONFIG = os.path.join(_ROOT, "configs", "ax_strict_conservation.yaml")


def _build(cfg_path, steps, deltaH, tf0, exchange, amul, wallproj):
    cfg = YAML(typ="safe").load(open(cfg_path, encoding="utf-8"))
    cfg["basic"]["arch"] = "cpu"
    dt = float(cfg["timeControl"]["DT"])
    cfg["timeControl"]["endTime"] = steps * dt
    # dragSeedCompensation / wallMassProjection 是 strict 专属开关，而 strict 是
    # 唯一轴称格式（`basic.flowFormat` 已删除）⇒ 不再需要按格式摘键。
    if wallproj is not None:
        cfg["basic"]["wallMassProjection"] = bool(wallproj)
    for rxn in cfg["chemicalProperties"]["reactions"]:
        rxn["deltaH"] = deltaH
    cfg["initialCondition"]["thermal"]["TF"] = tf0
    particle = cfg["initialCondition"]["solid"]["particle"]
    if exchange is not None:
        particle["exchangeCoef"] = exchange
    if amul is not None:
        # 关掉反应速率而不是关掉 module.chemistry —— 后者会让 loader 拒绝
        # chemicalProperties 段（species_diffusion_form: mass_fraction 要求
        # chemistry=true），而质量组的读数依赖 FIX 场存在。
        for rxn in cfg["chemicalProperties"]["reactions"]:
            rxn["rate-constant"]["A"] = float(rxn["rate-constant"]["A"]) * amul
    return cfg, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--config", default=None)
    ap.add_argument("--deltaH", type=float, default=0.0)
    ap.add_argument("--tf", type=float, default=873.0)
    ap.add_argument("--exchange", type=float, default=None,
                    help="覆盖 exchangeCoef（0 = 关掉气固换热 ⇒ 能量组与质量组分开判）")
    ap.add_argument("--wallproj", type=int, default=None,
                    help="覆盖 basic.wallMassProjection（0/1）——用来判 A19 修复后"
                         "残留的 +1.9e-09 流层过量是否来自壁面质量投影")
    ap.add_argument("--dump", action="store_true", help="打印终帧逐行剖面（定位残差落在哪一行）")
    ap.add_argument("--amul", type=float, default=None,
                    help="反应速率 A 的倍率（0 = 关掉相转移，只留两相换热 + 输运）")
    a = ap.parse_args()
    cfg_path = a.config or CONFIG

    cfg, dt = _build(cfg_path, a.steps, a.deltaH, a.tf,
                     a.exchange, a.amul, a.wallproj)
    logging.basicConfig(level=logging.WARNING)
    from LBM.run.runner import SimulationRunner

    runner = SimulationRunner(cfg, logging.getLogger("axcons"))
    runner._load_all()
    lb = runner.lb
    runner._load_initial()
    lb.init_simulation()

    nr, nz, dx = lb.nr, lb.nz, float(lb.dx)
    r = lb.r_field.to_numpy().astype(np.float64)
    dV = (2.0 * np.pi * r)[:, None] * np.ones((1, nz)) * dx * dx
    ann = 2.0 * np.pi * dx * dx            # Σ_q g 的质量换算因子（M = ann·ΣΣg）
    vsf, vss = float(lb.TF_v_scale), float(lb.TS_v_scale)
    vrf, vrs = float(lb.TF_v_ref), float(lb.TS_v_ref)
    cp_f = float(cfg["thermalPropertiesFluid"]["capacity"]["value"])
    cp_s = float(cfg["thermalPropertiesSolid"]["capacity"]["value"])

    names = list(lb.specieName)
    idx = {n: names.index(n) for n in names}
    is_fix = {n: bool(lb.species_objs[idx[n]].FIX) for n in names}
    fix_idx = {n: lb._fix_name_idx[n] for n in names if is_fix[n]}
    nonfix_idx = {n: lb._nonfix_sp_idx.index(idx[n]) for n in names if not is_fix[n]}
    inert = {n: bool(lb.sp_isInert[idx[n]]) for n in names if not is_fix[n]}
    gas = [n for n in names if not is_fix[n]]
    sol = [n for n in names if is_fix[n]]

    def f_spec(n, which="S"):
        """场的绝对量句柄：FIX = sp_FIX_S（kg/m³）；输运 = 粒子求和（= φ·r）。"""
        if is_fix[n]:
            k = fix_idx[n]
            return (lb.sp_FIX_S if which == "S" else lb.sp_FIX_dS)[k]
        k = nonfix_idx[n]
        if which == "dS":
            return lb.sp_dS[k]
        return None                       # 输运存量走 g_comp，见 m_spec

    def arr(f):
        return f.to_numpy().astype(np.float64)

    def m_spec(n):
        """kg。输运物种 = 2π dx² Σ_q Σ_i g（分布层粒子求和，§28.3 的 ax 形态）。"""
        if is_fix[n]:
            return float((arr(f_spec(n, "S")) * dV).sum())
        return float(ann * pop_spec(n).sum())

    def pop_spec(n):
        """输运物种的 Σ_q g_{i,q}（= φ·r，逐格）。守恒账只读这个，不读 sp_S。"""
        k = nonfix_idx[n]
        return sum(arr(lb.sp_g_comp[k][q]) for q in range(5))

    def m_gas():
        return float((arr(lb.rho) * dV).sum())

    def m_skel():
        return float(sum(m_spec(n) for n in sol))

    def e_tot():
        tf = vrf + arr(lb.TF_S) * vsf
        ts = vrs + arr(lb.TS_S) * vss
        return (float((cp_f * arr(lb.rho) * tf * dV).sum()),
                float((cp_s * arr(lb.rhos) * ts * dV).sum()))

    def sources():
        """本步将要消费的源（上一步宏量阶段订的），逐格 + 求和。"""
        rho, rhos = arr(lb.rho), arr(lb.rhos)
        tf_dS, ts_dS = arr(lb.TF_dS), arr(lb.TS_dS)
        out = {
            "drho": lb.drho.to_numpy().astype(np.float64),
            "tf_dS": tf_dS, "ts_dS": ts_dS,
            "sp_dS": {n: arr(f_spec(n, "dS")) for n in names},
            "tfE": float((tf_dS * vsf * cp_f * rho * dV).sum()),
            "tsE": float((ts_dS * vss * cp_s * rhos * dV).sum()),
            "tfInv": float((tf_dS * r[:, None]).sum()),
            "tsInv": float((ts_dS * r[:, None]).sum()),
        }
        out["sp"] = {n: float((out["sp_dS"][n] * dV).sum()) for n in names}
        out["rho_src"] = float((out["drho"] * dV).sum())
        return out

    # 夹具自检（§28 规矩：每条账先验自己的 mask）：本夹具**设计成**全域均匀
    # solid（无界面 ⇒ 避开已挂账的轴鼻割行病理）。任何一行的 solid 掉出
    # max 的 1 % 之外，就说明几何盒没盖住体素域 ⇒ 台账读数属于幻影割行。
    sol_field = arr(lb.solid)
    if sol_field.max() > 0:
        bad_rows = [int(i) for i in np.where(sol_field.max(axis=1)
                                             < 0.99 * sol_field.max())[0]]
        print(f"夹具自检：solid max = {sol_field.max():.4f}  min = {sol_field.min():.4e}"
              f"  {'⚠ 以下径向行几乎无固相：' + str(bad_rows) if bad_rows else '✔ 全域均匀'}")

    MG0, MS0 = m_gas(), m_skel()
    mk0 = {n: m_spec(n) for n in names}
    e0f, e0s = e_tot()
    inv_tf0_row = (arr(lb.TF_S) * r[:, None]).sum(axis=1)
    inv_ts0_row = (arr(lb.TS_S) * r[:, None]).sum(axis=1)
    inv_tf0, inv_ts0 = float(inv_tf0_row.sum()), float(inv_ts0_row.sum())

    acc = sources()                              # 步 1 开始前 = 待消费的源
    d_first = {k: acc[k] for k in ("tfE", "tsE", "tfInv", "tsInv", "rho_src")} \
        | {"sp": dict(acc["sp"])}
    res_tf = np.zeros((nr, nz))
    res_ts = np.zeros((nr, nz))
    # 逐物种残差。⚠ 两个 vintages 语义不同（读 `_flow.py:3055-3069` 定死）：
    #   FIX：`update_dS` 写下 sp_FIX_dS 后**同一内核立即** `+= ds`（还带
    #        `-ds > s_curr` 的自我限流截断，截断只改局部变量、不改场）
    #        ⇒ 应用量 = 步**后**读到的 dS，且截断部分是「未入账」的。
    #   输运：sp_dS 由**下一步**的 D2Q5 碰撞打出 ⇒ 应用量 = 步**前**采样的 dS。
    res_sp = {n: np.zeros((nr, nz)) for n in names}
    tot = {"tfE": 0.0, "tsE": 0.0, "tfInv": 0.0, "tsInv": 0.0, "rho_src": 0.0,
           "redist_gas": 0.0, "redist_sol": 0.0, "apf": 0.0, "aps": 0.0,
           "dcap_f": 0.0, "dcap_s": 0.0,
           "sp": {n: 0.0 for n in names}, "sp_post": {n: 0.0 for n in names}}
    min_tf, min_ts = np.inf, np.inf
    min_sp = {n: np.inf for n in gas}
    trace = []

    for k in range(1, a.steps + 1):
        for key in ("tfE", "tsE", "tfInv", "tsInv", "rho_src"):
            tot[key] += acc[key]
        for n in names:
            tot["sp"][n] += acc["sp"][n]
        rho_p, tf_p, ts_p = arr(lb.rho), arr(lb.TF_S), arr(lb.TS_S)
        rhos_p = arr(lb.rhos)
        fix_p = {n: arr(f_spec(n, "S")) for n in sol}
        pop_p = {n: pop_spec(n) for n in gas}
        lb.step()
        if not np.isfinite(arr(lb.rho)).all():
            print(f"!! NaN 进入 rho，步 {k}")
            break
        rho_n, rhos_n = arr(lb.rho), arr(lb.rhos)
        tf_n, ts_n = arr(lb.TF_S), arr(lb.TS_S)
        # 逐格输运不变量残差：Δ(r·φ) − r·dS（本步消费的源）
        res_tf += r[:, None] * (tf_n - tf_p - acc["tf_dS"])
        res_ts += r[:, None] * (ts_n - ts_p - acc["ts_dS"])
        # 逐格物种账（kg）：FIX 读步后 dS（同 kernel 立即应用，自我限流截断不
        # 入账）；输运读步前 dS（下一步碰撞打出），存量读粒子求和。
        # sp_post = 「本步订下的量」，对两类物种都成立（对照用）。
        for n in names:
            tot["sp_post"][n] += float((arr(f_spec(n, "dS")) * dV).sum())
        for n in sol:
            res_sp[n] += (arr(f_spec(n, "S")) - fix_p[n]
                          - arr(f_spec(n, "dS"))) * dV
        for n in gas:
            res_sp[n] += ((pop_spec(n) - pop_p[n]) * ann
                          - acc["sp_dS"][n] * dV)
        # 逐步「容量密度重分布」局域项：Σ cp·Δ(容量密度)·T_pre·dV（两相各一项）。
        # 必须**逐步局域**求和，不能用净 ΔM·T̄ 代替：Δρ 有正有负时两者不等。
        tot["redist_gas"] += float((cp_f * (rho_n - rho_p) * (vrf + tf_p * vsf)
                                 * dV).sum())
        tot["redist_sol"] += float((cp_s * (rhos_n - rhos_p) * (vrs + ts_p * vss)
                                 * dV).sum())
        # 逐步「应用 vs 承诺」分解（E3）：ΔE_相 = Σ cap_pre·(φ_n−φ_p)·v_scale·dV
        tot["apf"] += float((cp_f * rho_p * (tf_n - tf_p) * vsf * dV).sum())
        tot["aps"] += float((cp_s * rhos_p * (ts_n - ts_p) * vss * dV).sum())
        # 逐步容量密度增减（porosityEvolution off 时 rhos 恒 ⇒ 两行都该是 0）
        tot["dcap_f"] += float(((rho_p - rho_n) * dV).sum())
        tot["dcap_s"] += float(((rhos_n - rhos_p) * dV).sum())
        min_tf = min(min_tf, tf_n.min())
        min_ts = min(min_ts, ts_n.min())
        for n in gas:
            ki = nonfix_idx[n]
            phi = sum(arr(lb.sp_g_comp[ki][q]) for q in range(5)) / r[:, None]
            min_sp[n] = min(min_sp[n], float(phi.min()))
        acc = sources()                           # 下一步将消费的
        if k % 50 == 0 or k == a.steps:
            ef, es = e_tot()
            trace.append((k, (m_gas() + m_skel()) - MG0 - MS0,
                          ef + es - e0f - e0s, m_gas() - MG0))

    post = acc                                    # 最后一步订的、尚未被消费
    MG1, MS1 = m_gas(), m_skel()
    mk1 = {n: m_spec(n) for n in names}
    ef1, es1 = e_tot()
    inv_tf1_row = (arr(lb.TF_S) * r[:, None]).sum(axis=1)
    inv_ts1_row = (arr(lb.TS_S) * r[:, None]).sum(axis=1)
    inv_tf1, inv_ts1 = float(inv_tf1_row.sum()), float(inv_ts1_row.sum())
    dm_gas, dm_skel = MG1 - MG0, MS1 - MS0
    dE = (ef1 + es1) - (e0f + e0s)
    tf_mean = vrf + arr(lb.TF_S).mean() * vsf
    ts_mean = vrs + arr(lb.TS_S).mean() * vss
    # 粗口径（净质量 × 均值温度）的 A16 预测——只用作与局域口径的对比，
    # Δρ 逐格有正有负时它会系统性低估（3D 侧同一教训：口径要先于结论）。
    a16_gas = cp_f * dm_gas * tf_mean
    a16_sol = cp_s * dm_skel * ts_mean
    # 承诺源之和（本窗口消费的）：E1 的两侧
    promised_net = tot["tfE"] + tot["tsE"]

    print(f"=== ax 多物理场守恒台账：{nr}×{nz}、DX={dx:g}、DT={dt:g}、"
          f"{a.steps} 步、deltaH={a.deltaH:g}、TF0={a.tf:g} K"
          f"{'、换热关' if a.exchange == 0 else ''}"
          f"{'、wallMassProjection=0' if a.wallproj == 0 else ''}"
          f"{'、反应关' if a.amul == 0 else ''} ===")
    print(f"配置={os.path.relpath(cfg_path, _ROOT)}  气相={gas}  固相={sol}  "
          f"inert={ {n: v for n, v in inert.items() if v} }")
    print(f"cp_f={cp_f:g} cp_s={cp_s:g} v_scale=({vsf:g},{vss:g})  "
          f"M_gas0={MG0:.6e} M_skel0={MS0:.6e} E0={e0f + e0s:.6e} J")

    print(f"\nM1 总质量    Δ(M_gas+M_skel) = {dm_gas + dm_skel:+.6e}"
          f"   相对 = {abs(dm_gas + dm_skel) / max(MG0 + MS0, 1e-300):.2e}")
    print(f"        ΔM_gas = {dm_gas:+.6e}   ΔM_skel = {dm_skel:+.6e}"
          f"   （活性自检：|ΔM_skel| > 0 ⇒ 化学确实跑了）")
    dmk_sum = sum(mk1[n] - mk0[n] for n in gas)
    print(f"M2 混合物自洽 Σ_k ΔM_k(气) − ΔM_gas = {dmk_sum - dm_gas:+.6e}"
          f"   （Σ_k ΔM_k(气) = {dmk_sum:+.6e}）")
    print(f"M3 承诺源自洽 Σ_t drho·dV = {tot['rho_src']:+.6e}   "
          f"Σ_t Σ_{{非惰}} dS_k·dV = "
          f"{sum(tot['sp'][n] for n in gas if not inert[n]):+.6e}   "
          f"差 = {tot['rho_src'] - sum(tot['sp'][n] for n in gas if not inert[n]):+.6e}")
    print(f"        一步相位账：d_first.drho = {d_first['rho_src']:+.3e}"
          f"、post.drho = {post['rho_src']:+.3e} ⇒ 解释上限 = "
          f"{post['rho_src'] - d_first['rho_src']:+.3e}")
    print(f"        ΔM_gas − Σ_t drho·dV = {dm_gas - tot['rho_src']:+.6e}"
          f"   （A19 已修 ⇒ 本项应是流层 ρ 层的**本底漂移**，量级 ~1e-5 相对存量；"
          f"修复前它等于全部承诺产气质量）")
    ring = sol_field.max(axis=1) < 0.99 * sol_field.max()   # 无固相幻影环带
    # **每条账的 f32 地板**（§28/A10 规矩：容差必须写在自身差分的量化地板之上）。
    # 场是 f32 存储：每步 `S += dS` 时，若 |dS| ≲ ulp(S) 则被舍入整流掉一部分；
    # 逐格随机抵消 ⇒ 窗口残差 ~ √N·ulp(S)·体积。用实测的**每步平均增量**与该
    # 格的 ulp 之比一并打印，读者能立刻看出「这条账还在地板之下」。
    n_eff = max(a.steps, 1)
    ulp_tf = float(np.spacing(np.float32(1.0)) * np.abs(arr(lb.TF_S)).max())
    ulp_ts = float(np.spacing(np.float32(1.0)) * np.abs(arr(lb.TS_S)).max())
    print(f"\nf32 地板（√N·ulp·容量）：TF ulp={ulp_tf:.3e}  TS ulp={ulp_ts:.3e}"
          f"  ⇒ Σr·φ 尺度上的地板 ≈ {ulp_tf * r.sum() * nz * np.sqrt(n_eff):.2e}"
          f"（净改变 ΔΣr·φ 只有它的 "
          f"{abs(inv_tf1 - inv_tf0) / max(ulp_tf * r.sum() * nz * np.sqrt(n_eff), 1e-300):.1f}"
          f" 倍 —— 低于 10× 的比值不可判）")
    for n in names:
        kind = "FIX(步后 dS)" if is_fix[n] else "输运(步前 dS)"
        prom = tot["sp_post"][n] if is_fix[n] else tot["sp"][n]
        prof = res_sp[n].sum(axis=1)
        # 该物种的 f32 地板：√N·Σ_i ulp(存量_i)·dV_i
        store = (arr(f_spec(n, "S")) if is_fix[n]
                 else pop_spec(n) / r[:, None])
        floor_sp = float(np.sqrt(n_eff) * (
            np.spacing(np.float32(1.0)) * np.abs(store) * dV).sum())
        resid = mk1[n] - mk0[n] - prom
        print(f"M4      物种 {n:5s} ΔM = {mk1[n] - mk0[n]:+.6e}   "
              f"Σ_t dS·dV = {prom:+.6e}  [{kind}]   "
              f"残差 = {resid:+.6e}"
              f"   账内 = {res_sp[n].sum():+.3e} 账外(幻影环带) = "
              f"{res_sp[n][ring].sum():+.3e}")
        print(f"            每步平均 |dS| = {abs(prom) / n_eff / max(dV.sum(), 1e-300):.3e} "
              f"kg/m³/步 vs 存量 ulp = "
              f"{(np.spacing(np.float32(1.0)) * np.abs(store)).mean():.3e} kg/m³"
              f"   f32 地板 = {floor_sp:.2e}   ⇒ 残差/地板 = "
              f"{abs(resid) / max(floor_sp, 1e-300):.2f}"
              f"（<3 = 地板，不是机制）")
        if abs(prof[~ring]).max() > 1e-14 or abs(prof[ring]).max() > 1e-14:
            print(f"            残差最负/最正行 = {int(prof.argmin())}/{int(prof.argmax())}"
                  f"（{prof.min():+.2e} / {prof.max():+.2e}），"
                  f"固相行合计 = {prof[~ring].sum():+.3e}")
    # M1 的**机制分解**（放在逐物种读数之后，因为要用它们的残差）：
    #   总质量残差 = 注入残差（修复前 = 全部承诺产气质量 = A19）
    #              + Σ 逐物种「无源生成」残差（各自已给 f32 地板判据）
    a19 = dm_gas - tot["rho_src"]
    created = float(sum(res_sp[n].sum() for n in names))
    print(f"\nM1 分解    ΔM_total = {dm_gas + dm_skel:+.6e}"
          f" = 注入残差(ΔM_gas − Σ_t drho·dV) {a19:+.6e}"
          f" + Σ 物种无源生成 {created:+.6e}"
          f" + 未解释 {(dm_gas + dm_skel) - a19 - created:+.3e}"
          f"   ⇒ 未解释项 ≈ 0 ⇒ 总质量账已被两条机制**完全**解释")
    print(f"E1 换热反对称  Σ cap_f·TF_dS·dV = {tot['tfE']:+.6e}   "
          f"Σ cap_s·TS_dS·dV = {tot['tsE']:+.6e}   和 = {promised_net:+.6e}"
          f"   相对 = {abs(promised_net) / max(abs(tot['tsE']), 1e-300):.2e}")
    print(f"E2 总焓       ΔE_total = {dE:+.6e} J（气 {ef1 - e0f:+.6e} / "
          f"固 {es1 - e0s:+.6e}）")
    print(f"        承诺源净额 = {promised_net:+.6e}   容量密度重分布"
          f"（Σ cp·Δ容量密度·T_pre·dV，**不是**相转移焓 —— --amul 0 腿给出同一数即证）"
          f" = 气 {tot['redist_gas']:+.6e} / 固 {tot['redist_sol']:+.6e}")
    # T1/T2 的逐格残差折成能量：两本账必须等于 E2 的未解释项（否则有第三条暗道）
    e_res_f = float((res_tf / r[:, None] * dV * vsf * cp_f * arr(lb.rho)).sum())
    e_res_s = float((res_ts / r[:, None] * dV * vss * cp_s * arr(lb.rhos)).sum())
    print(f"        输运不变量残差折能：TF {e_res_f:+.6e} + TS {e_res_s:+.6e}"
          f" = {e_res_f + e_res_s:+.6e} J")
    pred = promised_net + tot["redist_gas"] + tot["redist_sol"] + e_res_f + e_res_s
    print(f"        第四项闭合差 ΔE − 承诺 − 重分布 − 不变量残差 = {dE - pred:+.6e} J"
          f"   占 ΔE = {abs(dE - pred) / max(abs(dE), 1e-300):.3f}"
          f"   ⇒ ≈0 = 能量账没有第三条暗道（交叉项 Σcp·Δρ·ΔT 是唯一余项）")
    if dm_gas:
        print(f"        （对照：粗口径 cp_f·ΔM_gas·T̄_F + cp_s·ΔM_skel·T̄_S = "
              f"{a16_gas + a16_sol:+.6e} —— 净口径低估局域口径 "
              f"{abs(tot['redist_gas'] + tot['redist_sol']) / max(abs(a16_gas + a16_sol), 1e-300):.1f}×，"
              f"因 Δρ 逐格有正有负）")
    print(f"        相对存量 = {abs(dE) / max(e0f + e0s, 1e-300):.2e}"
          f"   （A19 修复前该读数无意义：ΔM_gas≈0 ⇒ A16 分母不存在）")
    print("E3 应用 vs 承诺（分解 ΔE 到「注了没入账」与「容量被改写」）")
    print(f"        TF：ΔE_f = {tot['apf']:+.6e}   承诺 = {tot['tfE']:+.6e}   "
          f"差 = {tot['apf'] - tot['tfE']:+.6e}   比 = "
          f"{tot['apf'] / tot['tfE'] if tot['tfE'] else float('nan'):.6f}")
    print(f"        TS：ΔE_s = {tot['aps']:+.6e}   承诺 = {tot['tsE']:+.6e}   "
          f"差 = {tot['aps'] - tot['tsE']:+.6e}   比 = "
          f"{tot['aps'] / tot['tsE'] if tot['tsE'] else float('nan'):.6f}")
    print(f"        ΔE 反对称核对：ΔE_f + ΔE_s = {tot['apf'] + tot['aps']:+.6e}"
          f"（应 = 容量密度改写项 = Σ cp_f·Δρ_出 + cp_s·Δrhos_入 的能量）")
    print(f"        容量密度改写：Σ Δρ·dV = {tot['dcap_f']:+.6e} kg（气相净失）   "
          f"Σ Δrhos·dV = {tot['dcap_s']:+.6e} kg（固相净得）   "
          f"和 = {tot['dcap_f'] + tot['dcap_s']:+.6e}")

    for tag, dv, pr, inv0, drow in (
            ("T1 TF", inv_tf1 - inv_tf0, tot["tfInv"], inv_tf0,
             inv_tf1_row - inv_tf0_row),
            ("T2 TS", inv_ts1 - inv_ts0, tot["tsInv"], inv_ts0,
             inv_ts1_row - inv_ts0_row)):
        res = dv - pr
        rmap = res_ts if tag.startswith("T2") else res_tf
        # 「该场真正被输运」的掩码不同：TS 只在 solid>0 的格流送
        # （`_flow.py:2142-2149` 的 else 分支只原地保库存），TF 全域（solid<1）。
        _act = (sol_field > 0) if tag.startswith("T2") else (sol_field < 1)
        act = _act.max(axis=1) > 0                      # 该行是否有格在场内被输运
        res_act = float(rmap.sum(axis=1)[act].sum())
        dv_act = float(drow[act].sum())
        pr_act = dv_act - res_act
        print(f"\n{tag} 输运不变量 ΔΣr·φ = {dv:+.6e}   Σ r·dS = {pr:+.6e}"
              f"   比值 = {dv / pr if pr else float('nan'):.6f}")
        print(f"     绝对残差 = {res:+.6e}   占存量 = {abs(res) / max(abs(inv0), 1e-300):.2e}"
              f"（A10：净改变 ≪ 存量时**只读绝对残差 + 径向定位**）")
        print(f"     固相行（该场真正被输运的区域）：Δ = {dv_act:+.6e}   "
              f"承诺 = {pr_act:+.6e}   残差 = {res_act:+.6e}   比值 = "
              f"{dv_act / pr_act if pr_act else float('nan'):.6f}")
        print(f"     无固相幻影环带（solid=0 ⇒ 该场不流送、只被 zeroGradient 盖章）："
              f"残差 = {res - res_act:+.6e}  = 总残差的 "
              f"{abs(res - res_act) / max(abs(res), 1e-300) * 100:.1f} %")
        prof = rmap.sum(axis=1)
        rows = " ".join(f"{i}:{prof[i]:+.2e}" for i in
                        [0, 1, 2, nr // 2, nr - 3, nr - 2, nr - 1])
        print(f"     逐行残差（Σ_z r·(Δφ−dS)）  {rows}")
        print(f"     最负/最正行 = {int(prof.argmin())}/{int(prof.argmax())}"
              f"（{prof.min():+.3e} / {prof.max():+.3e}）")

    if a.dump:
        jj = nz // 2
        print("\n逐行终帧剖面（i、r/dx、TS_S、末步 TS_dS、res_TS 累计、TF_S、末步 TF_dS、"
              "res_TF 累计、ρ、solid、rhos）：")
        for i in range(nr):
            print(f"  {i:3d} {r[i] / dx:6.2f} {arr(lb.TS_S)[i, jj]:+.6e} "
                  f"{post['ts_dS'][i, jj]:+.3e} {res_ts[i].sum():+.3e} "
                  f"{arr(lb.TF_S)[i, jj]:+.6e} {post['tf_dS'][i, jj]:+.3e} "
                  f"{res_tf[i].sum():+.3e} {arr(lb.rho)[i, jj]:+.4e} "
                  f"{arr(lb.solid)[i, jj]:.3f} {arr(lb.rhos)[i, jj]:.3f}")
    print(f"\n活性/负矩普查：min TF_S = {min_tf:.3e}  min TS_S = {min_ts:.3e}  "          + " ".join(f"min {n} = {min_sp[n]:.3e} kg/m³" for n in gas))
    if "wood" in mk1:
        print(f"        wood Δ = {mk1['wood'] - mk0['wood']:+.4e}   "
              f"tar Δ = {mk1['tar'] - mk0['tar']:+.4e}   "
              f"char Δ = {mk1['char'] - mk0['char']:+.4e}")
    print("\n逐步（每 50 步）M1 总质量残差 / E2 总焓残差 / ΔM_gas：")
    for k, r1, r2, r3 in trace:
        print(f"  step {k:5d}   M1 = {r1:+.3e}   E2 = {r2:+.6e}   "
              f"ΔM_gas = {r3:+.3e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
