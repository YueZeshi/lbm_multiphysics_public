"""A19 修复的**生产足迹** A/B：strict 耦合热解腿上积分量动了多少。

A19 = 化学写出的气相质量源 `drho` 在 strict/plain 流步里从未被读取（报告 §29.3、
台账 A19）。修复 = 在三个流步进内核的碰撞后按 `ΔG = r·drho·w9`（plain 无 r）注入，
整块包在 `ti.static(chemistry)` 里 ⇒ 无化学腿逐位不变（`ax_bitwise_ab.py` 已验）。

判据（预先注册在任务 #30 上，跑完不改口）：
  ① 不发散（全程有限、无 clamp 顶格）；
  ② 积分量的位移**必须报数**，不接受「几乎没动」的口头结论 ——
     修复前归档的「strict 转化率 2.09 % vs legacy 2.11 %」这条对比里，strict 腿
     结构上缺产气驱动的密度/压力响应，修好后两者应当**靠近**而不是远离；
  ③ 与 `ax_bitwise_ab.py` 的位级腿互斥成立：化学关 ⇒ 逐位不动，化学开 ⇒ 有位移。

用法（两棵树各跑一次；同一命令、不同 PYTHONPATH）：

    git archive HEAD~1 src | tar -x -C /tmp/ab_pre_a19
    PYTHONIOENCODING=utf-8 PYTHONPATH=/tmp/ab_pre_a19/src .venv/Scripts/python.exe \
        scripts/experiments/ax_a19_production_footprint.py [--steps 40000]
    PYTHONIOENCODING=utf-8 PYTHONPATH=src .venv/Scripts/python.exe \
        scripts/experiments/ax_a19_production_footprint.py [--steps 40000]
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

DEFAULT = os.path.join(_ROOT, "configs", "thick_particle_ax_dt5e4.yaml")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=DEFAULT)
    ap.add_argument("--steps", type=int, default=None,
                    help="覆盖 endTime（默认按配置跑满）")
    a = ap.parse_args()

    import LBM  # noqa: F401  (打印来源以核验 A/B 树)
    cfg = YAML(typ="safe").load(open(a.config, encoding="utf-8"))
    dt = float(cfg["timeControl"]["DT"])
    if a.steps:
        cfg["timeControl"]["endTime"] = a.steps * dt
    cfg["basic"]["arch"] = "cpu"
    logging.basicConfig(level=logging.WARNING)
    from LBM.run.runner import SimulationRunner

    print(f"LBM.__file__ = {LBM.__file__}")
    print(f"config = {os.path.relpath(a.config, _ROOT)}  "
          f"steps = {int(cfg['timeControl']['endTime'] / dt)}")
    runner = SimulationRunner(cfg, logging.getLogger("a19foot"))
    runner._load_all()
    lb = runner.lb
    runner._load_initial()
    lb.init_simulation()

    r = lb.r_field.to_numpy().astype(np.float64)[:, None]
    dV = (2.0 * np.pi * r) * np.ones((1, lb.nz)) * float(lb.dx) ** 2
    names = list(lb.specieName)
    fix = {n: bool(lb.species_objs[names.index(n)].FIX) for n in names}
    fidx = {n: lb._fix_name_idx[n] for n in names if fix[n]}
    nidx = {n: lb._nonfix_sp_idx.index(names.index(n)) for n in names if not fix[n]}

    def mass(n):
        if fix[n]:
            return float((lb.sp_FIX_S[fidx[n]].to_numpy().astype(np.float64) * dV).sum())
        return float(2.0 * np.pi * float(lb.dx) ** 2 * sum(
            lb.sp_g_comp[nidx[n]][q].to_numpy().astype(np.float64).sum()
            for q in range(5)))

    def ts_phys():
        return lb.TS_v_ref + lb.TS_S.to_numpy().astype(np.float64) * lb.TS_v_scale

    wood0 = mass("wood") if "wood" in names else float("nan")
    mgas0 = float((lb.rho.to_numpy().astype(np.float64) * dV).sum())
    yg0 = sum(mass(n) for n in names if not fix[n])
    mass0 = {n: mass(n) for n in names}
    # 承诺 vs 上限：`_chemical.py:651` 把 drho 钳在 ±1e-4 kg/m³/步。
    # 生产中若钳位 binding，流层拿到的质量就**结构性少于**物种层生成的质量 ——
    # 这是修好 A19 之后 ΔM_gas 只到物种增量一半的首要候选解释，必须量出来。
    cap = 1e-4
    prom = 0.0
    clipped = 0
    cells = 0
    # 逐物种承诺源（步前采样 = 本步物种碰撞要打出的量）。用于判
    # 「drho 是否等于 Σ_{非惰} dS_k」这条构造恒等式 —— 单反应夹具上它精确成立
    # （差 0.000e+00），生产多反应腿实测差 2 倍 ⇒ 差额必须落到具体物种上。
    dsum = {n: 0.0 for n in names}
    nsteps = int(cfg["timeControl"]["endTime"] / dt)
    snap = max(1, nsteps // 8)
    for k in range(1, nsteps + 1):
        d = lb.drho.to_numpy().astype(np.float64)
        prom += float((d * dV).sum())
        for n in names:
            f = (lb.sp_FIX_dS[fidx[n]] if fix[n] else lb.sp_dS[nidx[n]])
            dsum[n] += float((f.to_numpy().astype(np.float64) * dV).sum())
        clipped += int((np.abs(d) >= cap * (1 - 1e-9)).sum())
        cells += d.size
        lb.step()
        if not np.isfinite(lb.rho.to_numpy()).all():
            print(f"!! 非有限 rho @ 步 {k}")
            break
        if k % snap == 0 or k == nsteps:
            rho = lb.rho.to_numpy().astype(np.float64)
            print(f"  步 {k:6d}  M_gas=ΣρdV {float((rho * dV).sum()):.8e}"
                  f"  ΣY_gas={sum(mass(n) for n in names if not fix[n]):.8e}"
                  f"  wood/wood0={mass('wood') / wood0:.8f}"
                  f"  TS_c={ts_phys()[0, lb.nz // 2]:.4f} K"
                  f"  TS_max={ts_phys().max():.4f}")
    rho = lb.rho.to_numpy().astype(np.float64)
    yg1 = sum(mass(n) for n in names if not fix[n])
    print(f"\n读数（{nsteps} 步）:")
    print(f"  ΔM_gas(流层 ΣρdV − 初值) = {float((rho * dV).sum()) - mgas0:+.8e} kg")
    print(f"  Σ_t drho·dV（承诺，钳位后）= {prom:+.8e} kg")
    s_noninert = sum(dsum[n] for n in names
                     if not fix[n] and not lb.sp_isInert[names.index(n)])
    print(f"  Σ_t Σ_{{非惰气}} dS_k·dV     = {s_noninert:+.8e} kg"
          f"   ⇒ 承诺/物种源 = {prom / max(s_noninert, 1e-300):.4f}"
          f"   差 = {prom - s_noninert:+.8e}")
    for n in names:
        tag = "FIX" if fix[n] else ("inert" if lb.sp_isInert[names.index(n)] else "gas")
        print(f"      {n:9s} [{tag:5s}] Σ_t dS·dV = {dsum[n]:+.8e}"
              f"   ΔM = {mass(n) - mass0[n]:+.8e}")
    print(f"  Δ气相物种总质量           = {yg1 - yg0:+.8e} kg"
          f"   ⇒ 流层/物种层 = "
          f"{(float((rho * dV).sum()) - mgas0) / max(yg1 - yg0, 1e-300):.4f}")
    print(f"  drho 触钳格的步次占比      = {clipped / max(cells, 1):.4%}"
          f"（钳位 ±{cap:g} kg/m³/步）")
    print(f"  固相转化 1−wood/wood0     = {1.0 - mass('wood') / wood0:.8f}")
    print(f"  气相物种总质量            = {yg1:.8e} kg")
    for n in names:
        if not fix[n]:
            print(f"      {n:9s} ΔM = {mass(n) - mass0[n]:+.8e} kg"
                  f"   (初值 {mass0[n]:.6e})")
    mg1 = float((rho * dV).sum())
    print(f"  混合物闭合：ΔΣ_k M_k(气) − ΔM_gas = {(yg1 - yg0) - (mg1 - mgas0):+.8e} kg"
          f"   ⇒ 物种层/流层 = {(yg1 - yg0) / max(mg1 - mgas0, 1e-300):.4f}")
    print(f"  TS 中心 / 最大            = {ts_phys()[0, lb.nz // 2]:.4f} / "
          f"{ts_phys().max():.4f} K")
    print(f"  ρ 最大 / 最小             = {rho.max():.6f} / {rho.min():.6f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
