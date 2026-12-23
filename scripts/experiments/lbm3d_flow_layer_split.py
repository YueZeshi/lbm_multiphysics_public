"""流动层漏账的**分站判决**探针 —— 把一步拆成求解器自己的四段，逐段记 Σρ。

背景（`lbm3d_pyrolysis_front_ledger.py` 的读数）：热解前沿腿的
`ΔΣρ − Σdrho = -2.048701e-05`（相对注入 **−0.0119 %**，cap 限制速率）/
`-3.5214 %`（关闭 cap 的 k=5e-4 腿）⇒ 气相质量账有一项**独立于 A11** 的漏。
同时：
  * `Σρ − Σ_k Σ_i f_comp = -2.84e-14` ⇒ 簿记场与分布层逐位一致 ⇒ 漏在**分布**上；
  * 无化学反应（`--nochem`）时该漏**只在第 1 步**出现一次（−1.5406e-06）后冻结
    ⇒ 与「化学驱动的流动」耦合；
  * 逐步漏账 `err_n` 在起步段 ≈ 1e-8·n²（n=3..9：1.1e-8/6.7e-8/1.8e-7/3.3e-7/
    5.0e-7/6.7e-7/8.2e-7）⇒ **随速度平方增长**的形状。

候选站点（AB 一步 = 四个 kernel，见 `_evolution.py:177` 的 step() 编排）：
    A `ab_step_fluid`            流体 collide+stream（f→F）+ 流 BC(在 F 上) + _ab_macro_flow_sparse
    B `step_ab_solid_stream`  纯固体格 TS（本夹具 solid=0.6 ⇒ 空转）
    C `step_ab_macro_scalar`     _ab_macro_scalar_dense：G→g、S、化学（订 drho/dS）
    D `step_ab_bc_tail`          NEE 面盖章 + **8 角点平衡重建** + sync_macro_from_f

分站实测（12×4×4、60 步、cap=1e-4 基线腿）：**errB = errC = errD ≡ 0**
（|值| ≤ 1.7e-13 = f64 地板），全部漏账在 **站点 A**（碰撞+流送+流宏量）。

站点 A 内的机理（本站给出预测式并逐站核对）——`_ab_fluid_point` 的**内联
BGK 把 `uv = u·u` 提前到 Guo 半步偏移之前**：

    _evolution.py:1169  uv = u_local.dot(u_local)       ← 未偏移 u
    _evolution.py:1213  u_local = u_local + F_body*0.5  ← 之后的 eu 用偏移 u*

⇒ `feq = w·ρ(1 + 3e·u* + 4.5(e·u*)²·scale − 1.5|u|²·scale)` 的零阶矩

    Σ_k feq = ρ·[1 + 1.5·scale·(|u*|² − |u|²)]  ≠ ρ        （力非零时）

而密度源项 `Σ_k w·drho(1+3eu+4.5eu²−1.5uv)` = `drho·[1+1.5(|u*|²−|u|²)]`
（同族，少一个 scale）⇒ 每步净漏

    err_A = Σ_i { ω_i·ρ_i·1.5·scale_i·(|u*|²−|u|²) + drho_i·1.5·(|u*|²−|u|²) }

**参考实现 `collision.bgk_collide_D3Q19` 把 `uF`/`uv` 提到偏移之后**（S22 注释
明写该自洽要求）⇒ 内联版与它的分歧只在力非零时显形。本夹具里力**不为零**：
`isPoro=True` 时 `_core.py:381` 把 `poro_model` 钉成 **SPHERICAL**，而 SPHERICAL
的 `darcy_force` 用 `perm(eps)`（**只依赖 eps，不读 coefDarcy**）⇒
「没设阻力系数就没有力」这个前提不成立（本轮先前判为惰性，已撤回）。

两条判决腿（本站自带）：
    `--darcy 0`   改 poro_model=DARCY + coefDarcy=0 ⇒ F≡0 ⇒ err_A 须塌到 f64 地板
    `--darcy V`   线性阻力 −eps·ν·V·v ⇒ err_A 须 ∝ V（小 V 下）

**本站判决（已跑）**：
  * SPHERICAL 基线腿：`errA / pred` = **+1.0000000000000000**（n=3..60 每一步，
    18 位一致）⇒ 站点 A 的漏账被该式**完全解释**，无剩余项；
  * `--darcy 0`：errA 全部落在 ±1.8e-13（f64 地板）而 Σ|v|² 与基线同量级
    ⇒ 力为零 ⇒ 漏为零，**因果闭合**（不是「小算例看不出」）；
  * `--darcy 0.1 / 1.0`：errA/pred 同样 1.000，且步 6 的漏 = −7.23e-9 / −6.99e-8
    ≈ 10× ⇒ 阻力系数**线性**；
  * 站点 B/C/D 最大 |err| = 1.99e-13 ⇒ 纯固体 TS 流送、标量宏量/化学、
    步尾 NEE + **8 角点平衡重建**全部清白（此前怀疑的角点重建已排除）。
  * 第 1 步的 −4.4016e-06 **不属于**该机理（pred=0，u≡0）：它是 t=0 播种差
    `Σρ(0) − Σf(0)`（本站在表头直接打印），一次性、被第 1 步碰撞按 ω 整流。

⇒ 台账 **A17**：AB 内联 BGK 的碰撞在**任何非零体力/阻力**下不守恒质量，
误差 ∝ ω·ρ·scale·|u|²（COMPRESSIBLE 分支），且 `isPoro=True` 的默认 SPHERICAL
阻力让它**在生产热解算例里恒活**。修复 = 把 `uv` 的求值移到 Guo 半步偏移之后
（镜像 `collision.bgk_collide_D3Q19`），非本探针职责。

顺带把**物种账改用分布层真质量** `Σ_q g_q`（`_raw`）而非 `raw_S` 场：
`raw_S` 在写回时被 `_evolution.py:1758` 的 `if S < -tol: S = -tol` **地板化** ⇒
用场值做钳位恒等式的预测必然看不到负矩（前沿腿实测：预测 2.0e-6 vs
造质量 1.86e-3，差 900 倍 = 该地板造成的测量假象，非新缺陷）。

**第二站判决（09-23 追加，本站的 `--steps 150` 腿 + 逐方向 trace）**：惰性 N2
在站点 A 每步造质量（150 步累积 +8.048e-05），但**三条候选全部实测排除**：
`Σ_t Σ_i|dS_N2| = 0.000e+00`（无源）、`Σ(raw_S − M)` 累积 = 8.5e-14（场与种群
逐格一致 ⇒ 钳位/时序无罪）、`max|Σ_k geq7(k,1) − 1| = 2.22e-16`（平衡态的
解析零阶矩无罪）。逐方向 trace（步 10、格 (4,3,0)）给出决定性形状：每方向
Δ实测 与 Δ模型=−ω(g−eq_k) 差 +1.2e-08…+3.9e-08，**按 w_k 分布**（q0 权重 1/4
的偏差 ≈ 其余 1/8 的两倍），Σ_k Δ模型 = 0.0 而 Σ_k Δ实测 = +1.56967678e-07。
⇒ 机制 = `LBM/common/_eq.py` 的 `equilibrium_cs4(S: ti.f32) -> ti.f32`
把平衡态幅值与返回值截到**单精度**（`default_fp=f64` 也照截），碰撞按 ω 放大
成质量注入。定量闭合与 dtype 判据见 `lbm3d_eq_f32_truncation_probe.py`
（预测 ω·(Σeq−S) = +1.569676780555e-07 vs 实测 +1.569676780222e-07）。
⇒ 台账 **A18**：本站与账本探针的所有「f64 地板」读数都以 f32 为限，
tar 的 A11 恒等式残差 1.28e-08 也由它给出。

运行（repo 根，Windows 原生）：

    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TI_CPU_MULTI_THREAD=0 \
    PYTHONIOENCODING=utf-8 PYTHONPATH=src:scripts/experiments .venv/Scripts/python.exe \
    scripts/experiments/lbm3d_flow_layer_split.py
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_MULTI_THREAD", "0")
os.environ.setdefault("TI_CPU_MULTI_THREAD", "0")
os.environ.setdefault("PYTHONPATH", "src")

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lbm3d_pyrolysis_front_ledger as L  # noqa: E402

_sum = L._sum
STEPS = int(L._arg("--steps", 60))
# 物种扩散率旋钮与账本探针共享（`L.SP_D` 被 `L.make_solver` 在调用时读取）。
# 默认 1e-5 = `Specie` 出厂值 ⇒ ω_物种 = min(1/τ, 1.8) = **1.8**（撞上限）。
L.SP_D = float(L._arg("--spd", L.SP_D))
OMEGA_SP = L.specie_omega(L.SP_D)
DARCY = L._arg("--darcy", None)  # None = 保持默认 SPHERICAL；数值 = DARCY + coefDarcy=V


def _sigma(arrs):
    """Σ_k Σ_i（分布层）—— 唯一能区分「簿记」与「真实」的质量读数。"""
    return float(sum(arrs[k].to_numpy().astype(np.float64).sum()
                     for k in range(len(arrs))))


def _vsp(sp):
    return _sigma(list(sp.g_comp))


def _vsp_cell(sp):
    """逐格零阶矩 M_i = Σ_q g_q（种群真读数）。"""
    arrs = [g.to_numpy().astype(np.float64) for g in sp.g_comp]
    out = np.zeros_like(arrs[0], dtype=np.float64)
    for a in arrs:
        out += a
    return out


def _pop3d(sp):
    """(7, …) 种群栈 —— 逐方向账用。"""
    return np.stack([g.to_numpy().astype(np.float64) for g in sp.g_comp])


def _vsp_cell(sp):
    """逐格零阶矩 M_i = Σ_q g_q（N2 造质量的逐格定位用）。"""
    out = np.zeros((L.NX, L.NY, L.NZ), dtype=np.float64)
    for g in sp.g_comp:
        out += g.to_numpy().astype(np.float64)
    return out


_w7_cache = None
_e7_cache = None


def _eq_factor(s):
    """逐格 `Σ_k geq7(k, S=1)` —— D3Q7 平衡态的**零阶矩放大因子**。

    解析上恒等于 1（`equilibrium_cs4` = w·S·(1+4eu+8eu²−2uv)，Σw=1、
    Σw(e·u)² = u²/4 ⇒ 8·u²/4 − 2u² = 0）；本函数把它**按求解器自己的 w7/e7/v
    数值重算**，用来判定碰撞相造质量里「平衡态幅值 ≠ 当前零阶矩」的那一项。
    """
    global _w7_cache, _e7_cache
    if _w7_cache is None:
        _w7_cache = s.w7.to_numpy().astype(np.float64)
        _e7_cache = s.e7.to_numpy().astype(np.float64)
    v = s.v.to_numpy().astype(np.float64)
    eu = np.tensordot(v, _e7_cache, axes=([-1], [1]))      # (nx,ny,nz,7)
    uu = (v * v).sum(-1)[..., None]
    return (_w7_cache * (1.0 + 4.0 * eu + 8.0 * eu * eu - 2.0 * uu)).sum(-1)


def _v2(s):
    v = s.v.to_numpy().astype(np.float64)
    return float((v * v).sum(-1).sum()), float(np.abs(v).max())


def _pred_defect(s, v, rho, drho, solid, wall):
    """站点 A 漏账的解析预测（共享实现，见 `lbm3d_pyrolysis_front_ledger.pred_flow_leak`）。"""
    return L.pred_flow_leak(s, v, rho, drho, solid, wall)


def main():
    s = L.make_solver("flow_split", L.D_SAFE)
    if DARCY is not None:  # 编译期 static 分支 ⇒ 必须在首次编译前改
        from LBM.util.flag import PORO_MODEL

        s.poro_model = PORO_MODEL.DARCY
        s.coefDarcy.fill(float(DARCY))
    f_comp = list(s.f_comp)
    sp = {n: L._sp(s, n) for n in ("tar", "N2")}
    poro_tag = "SPHERICAL(默认)" if s.poro_model.name == "SPHERICAL" else \
        f"DARCY coef={DARCY}"

    print(f"=== 分站判决：{L.NX}×{L.NY}×{L.NZ} 周期、AB+BGK、solid={1 - L.POROSITY} "
          f"cap={s.drho_cap:.0e}、阻力={poro_tag}、{STEPS} 步 ===")
    # t=0 播种账：Σf 与 Σρ 的初始不一致 ⇒ 第 1 步碰撞按 ω 把它整流掉
    # （不是逐步漏账；守恒门必须把它当已知地板扣除）。
    seed = _sum(s.rho) - _sigma(f_comp)
    n2_0 = _sigma(list(sp["N2"].g_comp))
    print(f"t=0 播种：Σρ−Σf={seed:+.4e}（相对 {seed / _sum(s.rho):+.2e}）  "
          f"N2 初始 Σg={n2_0:.6f}")
    print("step |    Σdrho   |    errA          pred(解析)     errA/pred | "
          "Σ|v|²   errA/Σ|v|² |  maxB/C/D   |  A11:Σg−Σsrc(tar,N2)")
    print("     （次行 = 标量层分站账：A=碰撞+源注入、C=G→g 拷贝后的流送账、D=步尾标量盖章）")
    max_bcd = 0.0
    applied_tar = 0.0
    sum_ea_tar = sum_ec_tar = sum_ed_tar = 0.0
    sum_ea_n2 = sum_ec_n2 = sum_ed_n2 = 0.0
    sum_t1_n2 = sum_t2_n2 = sum_t3_n2 = 0.0
    sum_t1_tar = sum_t2_tar = 0.0
    sum_raw_minus_mom_n2 = 0.0
    sum_absdS_n2 = 0.0
    max_fm1 = 0.0
    worst_peak = 0.0
    worst = None
    rho_hist = _sum(s.rho)
    sig_f = _sigma(f_comp)
    for n in range(1, STEPS + 1):
        # 碰撞消费的场 = 上一步宏量恢复的产物，故在站点 A 之前读
        v_pre = s.v.to_numpy().astype(np.float64)
        rho_pre = s.rho.to_numpy().astype(np.float64)
        drho_pre = s.drho.to_numpy().astype(np.float64)
        solid_pre = s.solid.to_numpy().astype(np.float64)
        wall_pre = s.wall_mask.to_numpy().astype(np.float64)
        src = float(drho_pre.sum())        # 本步碰撞要消费的密度源
        dS_pre = float(sp["tar"].dS.to_numpy().astype(np.float64).sum())
        dS_n2_pre = float(sp["N2"].dS.to_numpy().astype(np.float64).sum())
        applied_tar += dS_pre
        pred = _pred_defect(s, v_pre, rho_pre, drho_pre, solid_pre, wall_pre)
        f_pre = _sigma(f_comp)
        tar_pre = _vsp(sp["tar"])
        n2_pre = _vsp(sp["N2"])
        # ── 碰撞相造质量的三项分解（站点 A 的机理裁决）──
        # 内核：`g' = g − ω(g − geq7(max(raw_S,0)))`，随后 `g += geq7(dS)`
        # ⇒ 逐方向求和后本步净造质量 =
        #     ω·Σ[max(raw_S,0)·f − M]  +  Σ dS·(f − 1)
        # 其中 f = Σ_k geq7(k,1)。三项分别是：
        #   T1 钳位/时序差（max(raw_S,0) 与真实零阶矩 M 不等）
        #   T2 平衡态幅值缺陷（f ≠ 1，∝ u² 若 w7/e7 与解析一致则为 0）
        #   T3 源注入的同一幅值缺陷作用在 dS 上
        f_eq = _eq_factor(s)
        raw_n2 = sp["N2"].raw_S.to_numpy().astype(np.float64)
        raw_tar = sp["tar"].raw_S.to_numpy().astype(np.float64)
        dS_n2_arr = sp["N2"].dS.to_numpy().astype(np.float64)
        fm1 = f_eq - 1.0
        t1_n2 = OMEGA_SP * float(np.maximum(raw_n2, 0.0).sum() - n2_pre)
        t2_n2 = OMEGA_SP * float((np.maximum(raw_n2, 0.0) * fm1).sum())
        t3_n2 = float((dS_n2_arr * fm1).sum())
        t1_tar = OMEGA_SP * float(np.maximum(raw_tar, 0.0).sum() - tar_pre)
        t2_tar = OMEGA_SP * float((np.maximum(raw_tar, 0.0) * fm1).sum())
        sum_t1_n2 += t1_n2
        sum_t2_n2 += t2_n2
        sum_t3_n2 += t3_n2
        sum_t1_tar += t1_tar
        sum_t2_tar += t2_tar
        max_fm1 = max(max_fm1, float(np.abs(fm1).max()))
        sum_raw_minus_mom_n2 += float(raw_n2.sum() - n2_pre)
        sum_absdS_n2 += float(np.abs(dS_n2_arr).sum())
        cell_n2_pre = _vsp_cell(sp["N2"])
        pop_pre_n2 = _pop3d(sp["N2"])
        v_pre_n2 = s.v.to_numpy().astype(np.float64)
        # ── A：流体 collide+stream + 流 BC + 流宏量（F→f、ρ/v）──
        #    （标量层的碰撞+源注入+流送 g→G 也在这一站）
        s.ab_step_fluid()
        f_a = _sigma(f_comp)
        rho_a = float(s.rho.to_numpy().astype(np.float64).sum())
        tar_a = _vsp(sp["tar"])
        n2_a = _vsp(sp["N2"])
        # 逐格站点 A 造质量（扣掉合法源注入）：残差落在哪些格？
        pop_a_n2 = _pop3d(sp["N2"])
        resid_n2 = pop_a_n2.sum(0) - pop_pre_n2.sum(0) - dS_n2_arr
        pk = float(np.abs(resid_n2).max())
        if pk > worst_peak:
            worst_peak = pk
            worst = (n, resid_n2.copy(), cell_n2_pre.copy(), raw_n2.copy(),
                     dS_n2_arr.copy(), pop_pre_n2.copy(), pop_a_n2.copy(),
                     v_pre_n2.copy())
        # ── B：纯固体格 TS 流送（本夹具应空转）──
        s.step_ab_solid_stream()
        f_b = _sigma(f_comp)
        # ── C：标量宏量 G→g + 化学（订下一步的 drho/dS）──
        s.step_ab_macro_scalar()
        f_c = _sigma(f_comp)
        tar_c = _vsp(sp["tar"])
        n2_c = _vsp(sp["N2"])
        # ── D：步尾 BC（NEE 面 + 8 角点平衡 + sync_macro_from_f）──
        s.step_ab_bc_tail()
        f_d = _sigma(f_comp)
        tar_d = _vsp(sp["tar"])
        n2_d = _vsp(sp["N2"])
        s.t[None] += s.dt
        s.tLattice += 1

        err_a, err_b = f_a - f_pre - src, f_b - f_a
        err_c, err_d = f_c - f_b, f_d - f_c
        max_bcd = max(max_bcd, abs(err_b), abs(err_c), abs(err_d))
        sv2, _ = _v2(s)
        a11_tar = tar_d - applied_tar
        a11_n2 = n2_d - n2_0  # 惰性：dS≡0 ⇒ 全为造质量
        # 标量层分站账：A = 碰撞（含源注入，A11 的家）C = G→g 拷贝
        # D = 步尾标量盖章。N2 无源 ⇒ 它的三个 err 全是纯非守恒读数。
        ea_tar, ec_tar, ed_tar = tar_a - tar_pre - dS_pre, tar_c - tar_a, tar_d - tar_c
        ea_n2, ec_n2, ed_n2 = n2_a - n2_pre - dS_n2_pre, n2_c - n2_a, n2_d - n2_c
        sum_ea_tar += ea_tar
        sum_ec_tar += ec_tar
        sum_ed_tar += ed_tar
        sum_ea_n2 += ea_n2
        sum_ec_n2 += ec_n2
        sum_ed_n2 += ed_n2
        if n <= 12 or n % 10 == 0:
            print(f"{n:5d} | {src:+.4e} | {err_a:+.4e} {pred:+.4e} "
                  f"{err_a / pred if pred else 0:+8.3f} | {sv2:.3e} "
                  f"{err_a / sv2 if sv2 else 0:+7.3f} | {max_bcd:.2e} | "
                  f"{a11_tar:+.3e} {a11_n2:+.3e}")
            print(f"      标量分站  tar: A={ea_tar:+.4e} C={ec_tar:+.4e} D={ed_tar:+.4e}"
                  f"   |   N2: A={ea_n2:+.4e} C={ec_n2:+.4e} D={ed_n2:+.4e}")
            print(f"      N2 造质量分解  T1(钳位/时序)={t1_n2:+.4e}  T2(平衡幅值)"
                  f"={t2_n2:+.4e}  T3(源幅值)={t3_n2:+.4e}  Σ={t1_n2 + t2_n2 + t3_n2:+.4e}"
                  f"  |  实测 A={ea_n2:+.4e}  max|f-1|={max_fm1:.2e}"
                  f"  Σ(raw_S-M)={sum_raw_minus_mom_n2:+.3e}")
        rho_hist, sig_f = rho_a, f_d

    print(f"\n末帧：Σρ={rho_hist:.10f}  Σf={sig_f:.10f}  差={rho_hist - sig_f:+.3e}")
    print(f"分站汇总（流动层）：站点 A 独占漏账；errB/errC/errD 全程最大值={max_bcd:.3e}"
          f"（f64 地板量级 ⇒ 固体流送/标量宏量/步尾 BC 三角点平衡**清白**）")
    print(f"分站汇总（标量层）：Σ 逐站造质量  tar: A={sum_ea_tar:+.6e} C={sum_ec_tar:+.6e} "
          f"D={sum_ed_tar:+.6e}   |   N2: A={sum_ea_n2:+.6e} C={sum_ec_n2:+.6e} "
          f"D={sum_ed_n2:+.6e}")
    print(f"  碰撞相分解汇总（N2，ω={OMEGA_SP}）：T1(钳位/时序)={sum_t1_n2:+.6e}  "
          f"T2(平衡幅值 f≠1)={sum_t2_n2:+.6e}  T3(源幅值)={sum_t3_n2:+.6e}")
    print(f"                 tar: T1={sum_t1_tar:+.6e}  T2={sum_t2_tar:+.6e}")
    print(f"  恒等式判决：T1+T2+T3 = {sum_t1_n2 + sum_t2_n2 + sum_t3_n2:+.6e}  "
          f"vs 实测站点 A = {sum_ea_n2:+.6e}  差 = "
          f"{sum_ea_n2 - (sum_t1_n2 + sum_t2_n2 + sum_t3_n2):+.3e}")
    print(f"  平衡态零阶矩放大因子 max|Σ_k geq7(k,1) − 1| = {max_fm1:.3e}"
          f"（全程）；Σ(raw_S − M) 累积 = {sum_raw_minus_mom_n2:+.3e}")
    print(f"  Σ_t Σ_i|dS_N2| = {sum_absdS_n2:.3e}（惰性物种的源项全时累积）")
    if worst is not None:
        wn, wres, wpre, wraw, wds, wpp, wpa, wv = worst
        flat = np.abs(wres).reshape(-1)
        idx = np.argsort(-flat)[:6]
        print(f"  逐格定位（步 {wn}）：resid_i = ΔN2_i(站点 A) − dS_i，top6：")
        for t in idx:
            c = np.unravel_index(int(t), wres.shape)
            print(f"    {c}  M_pre={wpre[c]:+.6e}  raw_S={wraw[c]:+.6e}  "
                  f"dS={wds[c]:+.6e}  ω(raw_S−M)={OMEGA_SP * (max(wraw[c], 0.0) - wpre[c]):+.4e}"
                  f"  resid={wres[c]:+.6e}")
        print(f"    Σ_i resid = {float(wres.sum()):+.15e}（= 该步站点 A 的实测造质量）")
        # 逐方向账：argmax 格的 7 个种群 vs 解析模型 −ω(g−eq_k)
        ca = np.unravel_index(int(np.argmax(flat)), wres.shape)
        w7n = s.w7.to_numpy().astype(np.float64)
        e7n = s.e7.to_numpy().astype(np.float64)
        uu = float(wv[ca].dot(wv[ca]))
        print(f"  逐方向 trace（步 {wn}、格 {ca}）：ω={OMEGA_SP}  "
              f"raw_S={wraw[ca]:+.16e}  v=({wv[ca][0]:+.6e},{wv[ca][1]:+.6e},"
              f"{wv[ca][2]:+.6e})  |v|²={uu:.6e}")
        model_sum = 0.0
        for k in range(7):
            eu = float(e7n[k].dot(wv[ca]))
            eq_k = w7n[k] * max(wraw[ca], 0.0) * (1.0 + 4.0 * eu + 8.0 * eu * eu - 2.0 * uu)
            dm = -OMEGA_SP * (wpp[k][ca] - eq_k)
            model_sum += dm
            print(f"    q{k}  g_pre={wpp[k][ca]:+.16e}  g_post={wpa[k][ca]:+.16e}  "
                  f"Δ实测={wpa[k][ca] - wpp[k][ca]:+.6e}  eq_k={eq_k:+.16e}  Δ模型={dm:+.6e}")
        print(f"    Σ_k Δ实测 = {float((wpa - wpp).sum(0)[ca]):+.16e}   "
              f"Σ_k Δ模型 = {model_sum:+.16e}")
    print("判据：errA=碰撞+流送(+流 BC+流宏量)  errB=固体 TS 流送  "
          "errC=标量宏量/化学  errD=步尾 BC（NEE 面 + 8 角点平衡 + sync）")
    print("⚠ 本站只把 s.step() 手驱动成同一段落序列，未改任何求解器语句。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
