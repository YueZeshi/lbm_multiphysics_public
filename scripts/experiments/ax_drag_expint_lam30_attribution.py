"""G2 归因台（）：λR=30 的新缺省腿为什么仍 NaN —— 时间积分 vs 边界层格数。

预登记的发货下限 **G2**（`test_p6_composed_default_lane_is_finite_at_high_darcy`：
bare default = expint ON、seed OFF，nr=16/λR=30 必须全程有限）实测 **红**。
本台只回答一个问题：**这条腿测的是不是翻默认所修的那条通道**。

跑前写死的推导（用 bench 的单一来源 `beta_for` / `darcy_for`，不是新公式）：

    beta = NU_LU * (lamR/nr)^2      （R 用 halfway 约定 R = nr）
    delta = sqrt(NU_LU/beta) = nr/lamR      （Brinkman 边界层用几格解析）

    NU_LU = 0.2 ⇒  beta > 2  <=>  delta < sqrt(0.2/2) = 0.3162

⇒ **在本夹具族里「代数腿翻号区」（beta>2）是「边界层欠分辨区」（delta<0.316）的子集**：
每一条会反射的腿同时是一条 δ<0.32 的腿，而 AGENTS 与本口 §8.1 已实测
「δ=0.5 的腿指数腿只把寿命 ×4.6，照样炸」——所以 G2 用 λR=30/nr=16
（beta=0.70 ⇒ A_pade=+0.46 **不翻号**、delta=0.53 欠分辨）当发货下限，
是把「不去治 δ」的 §8.1 结论当「能治反射」用：判据自身推错了。

判决（全部跑前写死，跑后不改口；c4 的补登记见其自身段落，同样在跑前）：

* **c1 归因**：同夹具两枚口径配对（`darcy_exact_integrator` False/True，seed 一律 OFF）。
  若**两腿都 NaN** ⇒ 该腿与时间积分口径无关（翻默认既没治好也没弄坏它）；
  若只有代数腿 NaN ⇒ G2 原判据成立，翻默认发货下限达成。
* **c2 控制量**：同 λR=30 上 nr=8/16/32（δ=0.27/0.53/1.07）。有限性若随 **δ** 翻绿
  ⇒ δ 是控制量（与 AGENTS「delta>=4 才进 5 % 窗口」一致）。
* **c3 无新增失败**：翻号区（λR=60/nr=16 ⇒ beta=2.81、A_pade=-0.31）取两枚口径的
  首炸步，要求 `exp >= alg`。若 `exp < alg` ⇒ 翻默认引入新失败模式，判负。

**c4 的补登记（，跑前写死；起因 = c1..c3 只证「G2 测不到该修的通道」，
没有回答「该通道到底能不能被测出来」）**：由 β = ν/δ²，本夹具族的 ν 固定 ⇒
翻号区与「边界层已分辨」**结构上不可同时成立**。抬 ν 是解耦二者的唯一走法，
于是取 δ=1.0（nr=λR=32，已达 AGENTS 的 δ≥1 档）、ν=3.0 ⇒ β=3.0、
`A_pade=−0.3333`（每步反射）、`A_exp=0.0498`。判据（跑前写死，跑后不改口）：
`exp` 腿存活 ≥ `alg` 腿 ⇒ 指数腿在其**自己的定义域**内不比代数腿差；
`c4b`（同档 ν=0.2 ⇒ β=0.2 不翻号）作为「不是 δ=1 本身救了两腿」的对照。
c4 只回答可达性，**不撤销** G2 首版的红 —— 那条按 A15 的规矩改判为
「判据落在不可达的构造上」（先验可达成性缺失），与「实测未达标」是两回事。

每腿都**显式钉**两枚旋钮（`None` 一律不许出现）——「静默换腿」是本口扫出的最大面。
逐步 host 读 = 诊断腿（与 `localize_first_nan` 同语义），不用于任何干净轨迹主张。

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe \
        scripts/experiments/ax_drag_expint_lam30_attribution.py
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import taichi as ti

_ROOT = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location(
    "ax_darcy_range_oracle", _ROOT / "scripts" / "experiments" / "ax_darcy_range_oracle.py")
bench = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(bench)

CAP = 3000      # 每腿步预算（steps_for 的下界，与本夹具族各档同额 ⇒ 可比）


def _a_pade(beta: float) -> float:
    return (1.0 - beta / 2.0) / (1.0 + beta / 2.0)


def _leg(nr: int, lam_r: float, *, exact: bool, seed: bool,
         nu: float = bench.NU_LU) -> dict:
    """同 bench 的单一来源换算，但允许抬 ν —— 见 c4 的「同号区可达性」构造。

    beta = nu·(λR/nr)²、darcy = beta/(ε·nu) ⇒ **β = nu/δ²**（δ = nr/λR）。
    抬 ν 是在**不动边界层分辨度**（δ）的前提下把 β 推进翻号区的唯一走法。
    """
    beta = nu * (lam_r / nr) ** 2
    darcy = beta / (bench.EPS * nu)
    loc = bench.localize_first_nan(nr, darcy, steps=CAP, nu=nu,
                                  darcy_exact_integrator=bool(exact),
                                  drag_seed_compensation=bool(seed))
    return {"nr": nr, "lamR": lam_r, "beta": beta, "delta": nr / lam_r,
            "nu": nu, "exact": bool(exact), "seed": bool(seed),
            "nan": None if loc is None else loc.get("step"), "loc": loc}


def _print(o: dict) -> None:
    tag = f"NaN@{o['nan']}" if o["nan"] else f"clean<{CAP}"
    where = ""
    if o["loc"]:
        keys = ("rho_nan_at", "v_nan_at")
        where = " ".join(f"{k}={o['loc'][k]}" for k in keys if k in o["loc"])
        fv = o["loc"].get("v_finite_max")
        if fv:
            where += f" |v|max={fv:.4f}"
    print(f"nr={o['nr']:>3} lamR={o['lamR']:>5} nu={o['nu']:>4} "
          f"beta={o['beta']:>7.4f} "
          f"delta={o['delta']:>5.3f} expint={str(o['exact']):>5} "
          f"seed={str(o['seed']):>5} A_pade={_a_pade(o['beta']):+.4f} "
          f"A_exp={np.exp(-o['beta']):.4f} -> {tag:<10} {where}", flush=True)


def main() -> int:
    import LBM
    print(f"LBM.__file__ = {LBM.__file__}")
    ti.init(arch=ti.cpu, cpu_max_num_threads=1, offline_cache=True)
    print(f"consts NU_LU={bench.NU_LU} EPS={bench.EPS} ACCEL={bench.ACCEL} "
          f"NZ={bench.NZ} | beta=NU*(lamR/nr)^2  delta=nr/lamR")
    print(f"identity  beta>2 <=> delta<{(bench.NU_LU / 2.0) ** 0.5:.4f}  "
          f"⇒ 翻号区 ⊂ 边界层欠分辨区（本夹具族）")

    legs = [("c1 配对（nr=16 lamR=30）", [(16, 30.0, False, False, bench.NU_LU),
                                        (16, 30.0, True, False, bench.NU_LU)]),
            ("c1b 同档 + derived 速度口径", [(16, 30.0, False, True, bench.NU_LU),
                                            (16, 30.0, True, True, bench.NU_LU)]),
            ("c2 delta 阶梯（expint ON）", [(8, 30.0, True, False, bench.NU_LU),
                                          (32, 30.0, True, False, bench.NU_LU)]),
            ("c2b delta 阶梯（代数腿）", [(8, 30.0, False, False, bench.NU_LU),
                                        (32, 30.0, False, False, bench.NU_LU)]),
            ("c3 翻号区（nr=16 lamR=60）", [(16, 60.0, False, False, bench.NU_LU),
                                           (16, 60.0, True, False, bench.NU_LU)]),
            # c4 = 「同号区 ⊕ δ≥1」的可达性构造：β = ν/δ² ⇒ δ=1 时 β=ν，
            # 要 β>2 必须 ν>2。取 nr=λR=32（δ=1.0）、ν=3.0 ⇒ β=3.0、
            # A_pade=−0.3333（反射）、A_exp=0.0498（耗散）。
            ("c4 同号区可达（nr=32 lamR=32 nu=3.0, delta=1.0）",
             [(32, 32.0, False, False, 3.0), (32, 32.0, True, False, 3.0)]),
            ("c4b 同档种子对照（nu=0.2 ⇒ beta=0.2 不翻号）",
             [(32, 32.0, False, False, bench.NU_LU),
              (32, 32.0, True, False, bench.NU_LU)])]
    got: dict[tuple, dict] = {}
    for title, spec in legs:
        print(f"\n== {title}")
        for nr, lam, ex, sd, nu in spec:
            o = _leg(nr, lam, exact=ex, seed=sd, nu=nu)
            got[(nr, lam, ex, sd, nu)] = o
            _print(o)

    alg, exp = got[(16, 30.0, False, False, bench.NU_LU)], \
        got[(16, 30.0, True, False, bench.NU_LU)]
    c1 = "both-NaN（与时间积分无关）" if alg["nan"] and exp["nan"] else (
        "G2 达成（只有代数腿炸）" if alg["nan"] and not exp["nan"] else
        "两腿都干净 ⇒ G2 应绿，红在别处")
    print(f"\nc1 判读: {c1}  存活 alg={_surv(alg)} exp={_surv(exp)} "
          f"beta={exp['beta']:.4f} A_pade={_a_pade(exp['beta']):+.4f}")
    e8 = got[(8, 30.0, True, False, bench.NU_LU)]
    e32 = got[(32, 30.0, True, False, bench.NU_LU)]
    a8 = got[(8, 30.0, False, False, bench.NU_LU)]
    a32 = got[(32, 30.0, False, False, bench.NU_LU)]
    print(f"c2 判读: delta 0.267/0.533/1.067 -> exp 腿存活 {_surv(e8)}/{_surv(exp)}/"
          f"{_surv(e32)} | alg 腿存活 {_surv(a8)}/{_surv(alg)}/{_surv(a32)}")
    f_alg = got[(16, 60.0, False, False, bench.NU_LU)]
    f_exp = got[(16, 60.0, True, False, bench.NU_LU)]
    c3 = _surv(f_exp) >= _surv(f_alg)
    print(f"c3 判读: beta>2 档（{f_exp['beta']:.3f}, A_pade={_a_pade(f_exp['beta']):+.4f}）"
          f"alg={_surv(f_alg)} exp={_surv(f_exp)} => 指数腿不比代数腿差: {c3}")
    g_alg = got[(32, 32.0, False, False, 3.0)]
    g_exp = got[(32, 32.0, True, False, 3.0)]
    g0_alg = got[(32, 32.0, False, False, bench.NU_LU)]
    g0_exp = got[(32, 32.0, True, False, bench.NU_LU)]
    c4 = _surv(g_exp) >= _surv(g_alg)
    print(f"c4 判读: delta=1.0 且 beta={g_exp['beta']:.3f}"
          f"（A_pade={_a_pade(g_exp['beta']):+.4f} 反射）"
          f"alg={_surv(g_alg)} exp={_surv(g_exp)} => 指数腿不比代数腿差: {c4}")
    print(f"c4b 判读: 同档 nu=0.2（beta={g0_exp['beta']:.3f} 不翻号）"
          f"alg={_surv(g0_alg)} exp={_surv(g0_exp)}")
    return 0 if (c3 and c4) else 1


def _surv(o: dict) -> int:
    """存活步：干净 = 预算满额（CAP），炸 = 首炸步号。"""
    return CAP if o["nan"] is None else o["nan"]


if __name__ == "__main__":
    sys.exit(main())
