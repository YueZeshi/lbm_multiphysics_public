"""LBM3D 热解前沿上的**质量/能量账本**探针 —— 报告 §28 / 台账 A11 生产足迹量测。

为什么需要这支探针（用户目标 = 「检验 LBM3D 的热解多物理场计算正确性」）：
3D 侧现有的热解腿全是**均匀场 0-D 约化**（`test_lbm3d_vv_ladder.py`
::TestCoupledPyrolysisZeroD3D —— h=0、无输运、无梯度），所以它们验的是
「源项时序 + ODE 镜像」，**不验前沿**（有梯度的输运 + 反应 + 质量注入）。
而 A11（负零阶矩被钳位整流 ⇒ 物种场凭空得/失质量）的判据目前只钉在
**纯扩散 blob**（`test_lbm3d_conservation_gates.py`，AB 物种 +7.9988 % /
TF +6.325 %）——热解前沿上到底漏多少，从未量测（§28.10 余账 #1）。

四本账（逐样本输出**差分**）：

    ① 骨架：Σ(Wood+Char)·S_FIX        [kg/m³]  —— 化学计量 0.6+0.4=1
    ② 气相：Σ raw_tar, Σ raw_N2       [kg/m³]  —— raw = Σ_q g_q（绝对浓度）
    ③ 流动：Σρ                        [kg/m³]  —— `f_out += w19·drho·(...)`，
       Σ_q w19(1+3eu+4.5eu²−1.5uv)=1 ⇒ ΔΣρ = Σ drho **在解析上精确**
    ④ 承诺：Σ_i specie.dS（每步累加）  [kg/m³]  —— 反应层实际开出的源

⚠ **精度口径更正（09-23，台账 A18）**：`ti.init(default_fp=ti.f64)` 让**场**
是 f64（本站所有 numpy 累加也在 f64），但 `LBM/common/_eq.py` 的
`equilibrium_cs3/cs3_ic/cs4` 把**幅值参数与返回类型硬标 `ti.f32`** ⇒ 每一次
平衡态求值仍被截到单精度，碰撞再按 ω 放大成质量/能量注入。所以「f64 探针」的
可达地板是 **f32 级**（每格每步 ≤ ω·ulp_f32(S)/2），上面 ③ 的「精确」只在
解析上成立。这条正是惰性 N2 通道 +8.048e-05（150 步）漂移的出处——判决与
十位一致的定量闭合见 `lbm3d_eq_f32_truncation_probe.py`。

「承诺 ④ = 流动 ③ = 气相 ② = −骨架 ①」是热化学求解器的**闭合契约**；
两两之差各自指向一个唯一的责任路径：

    ③ − ④  = 0          （drho ← total_gas_source，`_reaction_base.py:878`，同源）
    ② − ④  = A11 足迹    （物种 D3Q7 碰撞/流送把源改成多少：`_evolution.py:1325`
                           的 `S_raw_eq = ti.max(raw_S, 0)` 整流 + 输运）
    ① + ②  = 总质量创造  （骨架减少 ≠ 气相增加）
    ②_N2   = 纯**精度地板**读数（A18）——惰性组分 dS≡0 且无负零阶矩
             （实测 Σ_t Σ_i|dS_N2| = 0、Σ(raw_S−M) = 8.5e-14、
             max|Σ_k geq7(k,1)−1| = 2.2e-16 三条候选全排除），
             剩下的漂移由 `_eq.py` 的 `ti.f32` 注解给出的截断解释：
             步 10 格 (4,3,0) 预测 ω·(Σeq−S)=+1.569676780555e-07
             vs 实测 +1.569676780222e-07（十位一致，见
             `lbm3d_eq_f32_truncation_probe.py`）⇒ **不是**新的非守恒机制

能量账把每相 ΔE 精确拆成三块（恒等式，非拟合）：

    ΔE_phase = cp·Σ(Δcapacity·T_now)  [随质量进出]
             + cp·Σ(capacity0·ΔT)     [纯温度变化：传导/源]
             + cp·Σ(Δcapacity·ΔT)     [交叉余项]

⇒ ΔH=0 时若「随质量进出」两块不互相抵消，就是**挥发物携带的显焓没有记账**
（固相按 T_S 失去 cp·dm·T_S，气相只按 T_F 得到 cp·dm·T_F，且质量注入不带
任何温度源）。这是与反应焓独立的一条通道，必须单独量。

旋钮：
    --cap V      drho 注入上限 [kg/m³/步]（默认 1e-4 = 求解器默认；1e30 = 关闭）
    --D V        **热标量**扩散率 LU（默认 0.15；ω_TF = 1/(4D+0.5) 无上限）
    --spd V      **物种**扩散率 LU（默认 1e-5 = Specie 出厂值 ⇒ ω_物种撞 1.8 上限）
                 ⚠ A11 的带（ω>1 ⇔ D_lu<0.125）由 --spd 决定，**不由 --D**
    --dh V       反应焓 [J/kg]（默认 0 = 纯质量账）
    --khot V     k(T_HOT) [1/步]（默认 5e-2；决定自然注气率 vs cap 的比值）
    --steps N    推进步数（默认 150）
    --cps / --cpf  两相比热 [J/kg/K]（默认同为 1500 ⇒ 分开设可**隔离 cp 失配项**）
    --nochem     不加反应 = 纯传导对照腿（隔离热算子自身的非守恒）
    --lowD       等价 --D 0.05（ω_TF=1.4286>1，A11 触发带——热侧）

能量泄漏的**两项分解**（各由一条隔离腿钉住）：注入质量不带显焓账 ⇒

    ΔE = Δm·(cp_f·T_f − cp_s·T_s) = Δm·cp·ΔT  +  Δm·T·Δcp
        （`--tfdelta 700` 腿：+1.811e5 对预测 +1.813e5）（`--cpf 1000` 腿：−4.548e4）

⇒ **即使 T_f ≡ T_s，cp 失配项也在漏**，且在生产量级（Δcp~400 J/kg/K、T~600 K）
它是 2.4e5 J/kg = Park R1 反应焓（1.1e5 J/kg）的 **2.2 倍**——一阶偏置而非舍入。
OF（Zuk Eq.2c/3c）用一对**严格反称**的源 `(cp_gas, T_f)·ṁ` 把该通道闭成零。

运行（repo 根，Windows 原生）：

    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TI_CPU_MULTI_THREAD=0 \
    PYTHONIOENCODING=utf-8 PYTHONPATH=src .venv/Scripts/python.exe \
    scripts/experiments/lbm3d_pyrolysis_front_ledger.py

判决抄进报告 §28.12；本脚本自身不设断言（探针 = 量测，门写在
`tests/flow/test_lbm3d_pyrolysis_front_gates.py`）。
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TI_CPU_MULTI_THREAD", "0")

import numpy as np
import taichi as ti

from LBM.LBM3D import LBM3DSolver
from LBM.util import constant
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

# ── 夹具（格点单位 dx=dt=1 ⇒ LU 数值 = 物理数值，单位链不参与判据）──
NX, NY, NZ = 12, 4, 4
SAMPLE_EVERY = 10

T_LO, T_HI = 300.0, 2000.0  # Trange：归一 S = (T − T_LO)/(T_HI − T_LO)
T_COLD, T_HOT = 350.0, 1050.0
HOT_SLAB = 3  # x < HOT_SLAB 的平面热区，前沿沿 x 传播

CP_S, CP_F = 1500.0, 1500.0  # [J/kg/K]（--cps / --cpf 可分开设，隔离 cp 失配项）
RHOS0 = 400.0  # 初始固相密度 = Wood 库存 [kg/m³]
POROSITY = 0.4  # ⇒ solid = 0.6（混合格，H7 的 0<solid<1 分支活着）
Y_CHAR = 0.6  # 质量化学计量：Wood → 0.6 Char + 0.4 tar

# Arrhenius：k 由 --khot 给定（默认在 T_HOT 处 5e-2/步）
EA = 1.48e5  # [J/mol]，Park R1 量级
D_SAFE = 0.15  # τ = 4D+0.5 = 1.1 ⇒ ω = 0.909 < 1（A11 的 ω>1 带之外）——**仅对热标量**
D_A11 = 0.05  # τ = 0.7 ⇒ ω = 1.4286 > 1
# 物种自身的扩散率。**必须显式设**：`Specie` 的默认是 `diff=1e-5`
# （`_specie_base.py:235`）⇒ τ = 4·1e-5+0.5 ⇒ ω = min(1/τ, 1.8) = **1.8**，
# 即 `--D/--lowD` 这两个旋钮**从未**移动过物种带（它们只经
# `set_{fluid,solid}_thermal_diff` 改 TF/TS）。先前几轮把 ω_物种 记成
# `1/(4·D_lu+0.5)` = 0.909/1.4286，使 A11 预测系统性偏低 1.98 倍
# （实测 1.858e-3 vs 预测 9.384e-4，比值 1.980 = 1.8/0.909）。
F_NORM = 1.0 / (T_HI - T_LO)
OMEGA_BGK_MAX = constant.OMEGA_BGK_MAX  # 物种 BGK 碰撞的 ω 上限（内核同源常量）

DH = 0.0
CAP = 1e-4
K_HOT = 5e-2
STEPS = 150
NOCHEM = False
TF_DELTA = 0.0  # 孔隙气初温相对固相的偏移 [K]（--tfdelta）
SP_D = 1e-5     # 物种扩散率 LU（--spd）；默认 = Specie 的出厂值 ⇒ ω 撞 1.8 上限


def specie_omega(d_lu):
    """物种 BGK 碰撞的实际松弛率（`_evolution.py:1324`）。"""
    return min(1.0 / (4.0 * d_lu + 0.5), OMEGA_BGK_MAX)


def _flag(name):
    return name in sys.argv


def _arg(name, default):
    if name in sys.argv:
        return float(sys.argv[sys.argv.index(name) + 1])
    return default


def _sp(s, name):
    return s.species[s.specieName.index(name)]


def make_solver(name, d_scalar):
    ti.init(arch=ti.cpu, default_fp=ti.f64, log_level=ti.ERROR)
    s = LBM3DSolver(
        float(NX), float(NY), float(NZ), 1.0, 1.0, name,
        isThermal=True, isChemical=not NOCHEM, isPoro=True,
        streaming_model=STREAMING_MODEL.AB, collision_model=COLLISION_MODEL.BGK,
    )
    # `drho_cap` 是**编译期常量**（`_core.py:368`，内核按 python 浮点内联）⇒
    # 必须在任何 kernel 首次编译之前覆盖。
    s.drho_cap = CAP
    s.visco[None] = 0.05
    if NOCHEM:
        s.init_simulation()
    else:
        s.set_specie("Wood", Fix=True, molemass=1.0)
        s.set_specie("Char", Fix=True, molemass=1.0)
        s.set_specie("tar", Fix=False, molemass=0.028)
        s.set_specie("N2", Fix=False, molemass=0.028)
        s.set_inert_specie("N2")
        # 物种扩散率**显式落笔**（默认 1e-5 会让 ω 悄悄撞 1.8 上限，
        # 使 `--D/--lowD` 的名义带与实际带不一致 —— 见 SP_D 注释）。
        s.set_specie_diff("tar", SP_D)
        s.set_specie_diff("N2", SP_D)
        s.init_simulation()  # 化学场的 reactions.dS 只在这里创建
        a_arr = K_HOT / np.exp(-EA / (constant.R * T_HOT))
        s.add_reaction(
            f"Wood => {Y_CHAR} Char + {1 - Y_CHAR} tar",
            A=a_arr, Ea=EA, b=0.0, Tmin=300.0, deltaH=DH,
            unit=1, kinetics_unit=1,  # SPECIE_UNIT.MASS = 1（mass-based）
        )
        k_cold = a_arr * np.exp(-EA / (constant.R * T_COLD))
        print(f"动力学：A={a_arr:.3e}  Ea/R={EA / constant.R:.1f} K  "
              f"k(T_HOT={T_HOT})={K_HOT:.3e}/步  k(T_COLD={T_COLD})={k_cold:.3e}/步")
        print(f"自然注气率（热区首步）≈ k·Wood·(1−Y_char) = "
              f"{K_HOT * RHOS0 * (1 - Y_CHAR):.3e} kg/m³/步  vs  cap={CAP:.1e}  ⇒ "
              f"钳制倍率 {K_HOT * RHOS0 * (1 - Y_CHAR) / CAP:.1e}×")
    s.set_solid_Trange([T_LO, T_HI])
    s.set_fluid_Trange([T_LO, T_HI])
    s.set_solid_capacity(CP_S)
    s.set_fluid_capacity(CP_F)
    s.set_solid_thermal_diff(d_scalar)
    s.set_fluid_thermal_diff(d_scalar)
    for face in range(6):
        s.set_BC(face, BC_FLOW.periodic)
    mask = np.ones((NX, NY, NZ), dtype=np.float64)
    s.set_porous_solid(mask, POROSITY, RHOS0, 0.0, 0.0)  # h=0：关气固换热通道
    x = np.arange(NX)[:, None, None] * np.ones((1, NY, NZ))
    t_phys = np.where(x < HOT_SLAB, T_HOT, T_COLD)
    s.TS.S.from_numpy((t_phys - T_LO) * F_NORM)
    # TF_DELTA：将孔隙气初温整体偏移（h=0 ⇒ 两相除质量注入外不耦合）。
    # 用于把「挥发物随质量进出的显焓」两项的相互抵消打开——T_S≠T_F 时，
    # 若注入不带焓源，ΔE 泄漏 = cp·Δm·(T_F−T_S) 会直接显形。
    s.TF.S.from_numpy((t_phys + TF_DELTA - T_LO) * F_NORM)
    if not NOCHEM:
        _sp(s, "Wood").S.fill(RHOS0)
        _sp(s, "Char").S.fill(0.0)
        _sp(s, "tar").S.fill(0.0)
        _sp(s, "N2").S.fill(1.0)
    s.init_kernel()
    return s


def _sum(f):
    return float(f.to_numpy().astype(np.float64).sum())


def _fix(s, name):
    return _sum(_sp(s, name).S)


def _raw(s, name):
    """非 FIX 物种的绝对质量 = Σ_i Σ_q g_q（守恒量；`S` 是 Yall 归一化分数）。"""
    sp = _sp(s, name)
    return float(sum(_sum(g) for g in sp.g_comp))


def _raw_field(s, name):
    return _sp(s, name).raw_S.to_numpy().astype(np.float64)


def _mom_field(s, name):
    sp = _sp(s, name)
    out = np.zeros((NX, NY, NZ), dtype=np.float64)
    for g in sp.g_comp:
        out += g.to_numpy().astype(np.float64)
    return out


def pred_flow_leak(s, v, rho, drho, solid, wall):
    """**台账 A17** 的解析预测：AB 内联 BGK 的 `uv` 早于 Guo 半步偏移 ⇒ 碰撞非守恒。

    `_ab_fluid_point` 修复前先取 `uv = u·u`（未偏移），之后才
    `u_local = u_local + F_body*0.5`（然后 `eu` 全用偏移的 u*）⇒

        Σ_k feq = ρ·[1 + 1.5·scale·(|u*|² − |u|²)]      ≠ ρ
        Σ_k 密度源 = drho·[1 + 1.5·(|u*|² − |u|²)]      ≠ drho
        Σ_k Guo 力项 = 0                                （精确相消）

    ⇒ 本格本步净漏 `ω·ρ·scale·1.5·Δ(u²) + drho·1.5·Δ(u²)`，Δ(u²)=|u*|²−|u|²。
    参考实现 `collision.bgk_collide_D3Q19` 把 `uv`/`uF` 提到偏移**之后**（S22
    注释明写该自洽要求）⇒ 内联版的分歧只在**力非零**时显形；本仓 `isPoro=True`
    默认 `poro_model=SPHERICAL`（`_core.py:381`）的 Ergun 阻力用 `perm(eps)`，
    **不需要 coefDarcy** ⇒ 「没设阻力就无力」不成立。

    入参是**碰撞前**的场（= 上一步宏量恢复的产物）。

    【现状】`_ab_fluid_point` 的 BGK 分支已在 Guo 半步偏移之后重算 `uv`
    （commit 3e6c95332），A17 已结案：本函数仍按旧缺陷算出非零预测，
    只作回归对照——真实漏账贴地板而预测非零，二者分离即证明修复在位；
    若 `uv` 重算被挪回偏移前，真实漏账会重新追上本预测。
    """
    eps = 1.0 - solid
    act = (solid < 1) & (wall < 1)  # 流体分支的激活掩膜（_ab_fluid_collide_stream）
    nu_dyn = float(s.visco[None]) * float(s.dt) / float(s.dx) ** 2  # VISCOSITY_MODEL.NONE
    if s.eos.name == "COMPRESSIBLE":
        nu_kin = nu_dyn / np.maximum(rho, 1e-30)
    else:
        nu_kin = np.full_like(rho, nu_dyn)
    omega = np.minimum(1.0 / (3.0 * nu_kin + 0.5), OMEGA_BGK_MAX)  # OMEGA_BGK_MAX
    scale = np.minimum(1.0 / (eps + 1e-12), 1e6)  # EPS
    F = np.broadcast_to(s.ext_f.to_numpy().astype(np.float64), v.shape).copy()
    model = s.poro_model.name
    if model == "SPHERICAL":
        perm = eps**3 / (1.000001 - eps) ** 2
        beta = 1.75 / np.sqrt(150.0 * eps * perm)
        F += (-(nu_dyn / perm * eps) - beta * np.sqrt((v * v).sum(-1)))[..., None] * v
    elif model == "DARCY":
        F -= (eps * nu_kin * s.coefDarcy.to_numpy().astype(np.float64))[..., None] * v
    elif model not in ("NONE",):
        raise NotImplementedError(f"预测式未覆盖 poro_model={model}")
    us = v + 0.5 * F
    d_u2 = (us * us).sum(-1) - (v * v).sum(-1)
    return float((omega * rho * scale * 1.5 * d_u2 + drho * 1.5 * d_u2)[act].sum())


def _t_solid(s):
    return s.TS.S.to_numpy().astype(np.float64) / F_NORM + T_LO


def _t_fluid(s):
    return s.TF.S.to_numpy().astype(np.float64) / F_NORM + T_LO


def _e_solid(s):
    return float((CP_S * s.rhos.to_numpy().astype(np.float64) * _t_solid(s)).sum())


def _e_fluid(s):
    return float((CP_F * s.rho.to_numpy().astype(np.float64) * _t_fluid(s)).sum())


def _arr_sum(a):
    return float(a.sum())


def _sigma_f(s):
    """Σ_k Σ_i f_comp[k] —— 分布层携带的真实质量（与簿记场 Σρ 对照）。"""
    return float(sum(_sum(f) for f in s.f_comp))


def _top_cells(err, label, k=6):
    """账差最大的若干格（定位非守恒的空间形状：壁/热区/前沿？）。"""
    flat = np.abs(err).ravel()
    order = np.argsort(flat)[::-1][:k]
    parts = []
    for o in order:
        idx = np.unravel_index(int(o), err.shape)
        parts.append(f"{idx}{err[idx]:+.2e}")
    print(f"    {label} top{k}: " + "  ".join(parts))


class Snap:
    """一次采样的全部标量（用于恒等式分解）。"""

    def __init__(self, s):
        self.rho = _sum(s.rho)
        self.rhos = _sum(s.rhos)
        self.sk = (_fix(s, "Wood") + _fix(s, "Char")) if not NOCHEM else 0.0
        self.tar = _raw(s, "tar") if not NOCHEM else 0.0
        self.n2 = _raw(s, "N2") if not NOCHEM else 0.0
        self.es = _e_solid(s)
        self.ef = _e_fluid(s)
        self.rho_f = s.rho.to_numpy().astype(np.float64)
        self.rhos_f = s.rhos.to_numpy().astype(np.float64)
        self.ts = _t_solid(s)
        self.tf = _t_fluid(s)


def run(d_scalar, tag):
    s = make_solver(f"pyrofront_{tag}", d_scalar)
    omega_sp = None if NOCHEM else specie_omega(SP_D)
    # 热标量的 ω **不设上限**（`_evolution.py:1285/1293` 直接 `1/tau`），与物种
    # 的 `min(1/tau, OMEGA_BGK_MAX)`（:1324）不同口径 ⇒ D→0 时 TF 可 ω→2。
    omega_th = None if NOCHEM else 1.0 / (4.0 * d_scalar + 0.5)
    print(f"\n=== {tag}: 热 D_lu={d_scalar}（ω_TF={omega_th}）  "
          f"物种 D_lu={SP_D}（ω_物种={omega_sp}）  ΔH={DH} J/kg  "
          f"cp_s={CP_S} cp_f={CP_F}  "
          f"solid=0.6  drho_cap={s.drho_cap:.1e}  chem={not NOCHEM}  "
          f"{NX}×{NY}×{NZ} 周期 ===")

    # 时序口径（必须写清，否则「创造质量」是假签名）：FIX 消耗**订量即应用**
    # （`_evolution.py:1784`，macro 相内），气相物种与 ρ 的源在**下一步碰撞**
    # 才注入（AB 单缓冲 pending-source，`_collision` 读 dS/drho）。⇒ 骨架账比
    # 气相/流动账**快一步**：①+② 里天然含一个 dS_n 的相位项，不是漏。
    #   applied_gas(n)  = Σ_{i=0..n−1} dS_i   （本步碰撞刚消费的那批）
    #   applied_skel(n) = Σ_{i=1..n}   dS_i   （macro 相已应用到最后一步）
    s0 = Snap(s)
    rho_f0, rhos_f0, ts0, tf0 = s0.rho_f, s0.rhos_f, s0.ts, s0.tf
    skel_gap = d_tar = a11 = 0.0

    # 逐格定位（Δρ_i 与 Σ_t drho_i 的账差落在哪些格 = 流动层的非守恒形状；
    # Δtar_i 与 Σ_t dS_i 的账差 = A11 整流在哪些格造质量）
    cell_drho = np.zeros((NX, NY, NZ), dtype=np.float64)
    cell_dS = np.zeros((NX, NY, NZ), dtype=np.float64)
    a11_prev = 0.0
    wood0 = _fix(s, "Wood") if not NOCHEM else 0.0
    mom0_tar = _mom_field(s, "tar") if not NOCHEM else None
    mom0_n2 = _mom_field(s, "N2") if not NOCHEM else None
    # A11 钳位恒等式的**预测累加器**：`ΔM(步 n) = −ω·Σ_{M<0}(M − max(raw_S,0))`
    # （`_evolution.py:1327` 的 `S_raw_eq = ti.max(raw_S, 0)`；物种无上限钳位）。
    # 零阶矩 M **必须从种群 Σ_q g_q 读**，不能读 `raw_S` 场：宏观恢复在写回时
    # 已把 S 地板化（`_evolution.py:1758` `if S < -tol: S = -tol`，随后
    # `:1767 raw_S = S`）⇒ 场值永远看不到大的负矩，用它做预测必然全盲
    # （本轮实测：场口径预测 2.04e-6 vs 造质量 1.858e-3 = 差 900 倍；
    #  N2 预测恰好 0.0 vs 实测 +8.05e-5）。种群是守恒量的唯一真读数。
    # 若逐步预测与实测造质量闭合到 ~1e-6 相对 ⇒ 前沿上的 A11 已被**完全归因**。
    omega_sp_ = float(omega_sp) if omega_sp else 0.0
    pred_a11 = 0.0
    pred_a11_n2 = 0.0
    # 流动层：ρ 是**簿记场**（`_ab_fluid_point:1251` 的 `rho += drho`）还是
    # 由 Σ_q f_q 重算？两者之差 = 注入种群在流送里的实际去向。
    fsum_err = 0.0
    step_errs = []  # (步号, ΔΣρ − Σdrho)：全局逐步漏账，只在超 1e-12 时登记
    # 台账 A17（内联 BGK 的 `uv` 早于 Guo 半步偏移 ⇒ 碰撞非守恒）的解析预测累加
    pred_flow = 0.0

    print("step | ΔΣρ  Δ骨架  Δtar  ΔN2 | 已注入气相 ②−④(A11) 骨架账差 "
          "| E进出_固 E进出_气 E温度_固 E温度_气 ΔE_total 承诺焓 闭合残差")
    applied = 0.0  # Σ_{i=0..n−1} dS_i
    applied_rho = 0.0  # Σ_{i=0..n−1} drho_i（流动层拿到的同一批源）
    src_gap = 0.0  # Σ(drho − ΣdS)：反应层内部是否自洽
    d_first = 0.0
    first_err = 0.0  # 第 1 步的流动层账差 = t=0 播种差（一次性）
    rho_prev = s0.rho
    for n in range(1, STEPS + 1):
        if not NOCHEM:
            pre = _sum(_sp(s, "tar").dS)  # dS_{n−1}：本步碰撞要消费的源
            pre_rho = _sum(s.drho)  # 同一批源在流动侧的记账
            src_gap += pre_rho - pre
            if n == 1:
                d_first = pre
            applied += pre
            applied_rho += pre_rho
            cell_drho += s.drho.to_numpy().astype(np.float64)
            cell_dS += _sp(s, "tar").dS.to_numpy().astype(np.float64)
            # 钳位恒等式的逐步预测（读**碰撞前**的种群零阶矩 = 碰撞要用的那个）
            for nm in ("tar", "N2"):
                mom = _mom_field(s, nm)
                eq = np.maximum(_raw_field(s, nm), 0.0)
                neg = mom < 0.0
                gain = float(-omega_sp_ * (mom[neg] - eq[neg]).sum())
                if nm == "tar":
                    pred_a11 += gain
                else:
                    pred_a11_n2 += gain
        # A17 预测：碰撞消费的场 = 上一步宏量恢复的产物 ⇒ 在 step() 之前读
        pred_flow += pred_flow_leak(
            s, s.v.to_numpy().astype(np.float64),
            s.rho.to_numpy().astype(np.float64),
            s.drho.to_numpy().astype(np.float64),
            s.solid.to_numpy().astype(np.float64),
            s.wall_mask.to_numpy().astype(np.float64),
        )
        rho_before = rho_prev
        s.step()
        if not NOCHEM:
            sn_ = Snap(s)
            a11_now = (sn_.tar - s0.tar) - applied
            if a11_now - a11_prev > 1e-9:
                print(f"    ↳ 步 {n}：A11 本步造 {a11_now - a11_prev:+.3e}"
                      f"（累计 {a11_now:+.3e}）")
            a11_prev = a11_now
            # 流动层**全局**逐步平衡（逐格差含对流输运，不可用作局域非守恒判据）
            step_err = (sn_.rho - rho_before) - pre_rho
            if n == 1:
                first_err = step_err  # t=0 播种差（一次性），A17 比较时要扣除
            if abs(step_err) > 1e-12:
                step_errs.append((n, step_err))
            rho_prev = sn_.rho
            fsum_err = sn_.rho - _sigma_f(s)
        if n % SAMPLE_EVERY and n > 20:
            continue
        sn = Snap(s)
        post = _sum(_sp(s, "tar").dS) if not NOCHEM else 0.0  # dS_n：骨架已吃、气相未吃
        if not NOCHEM:
            d_tar = sn.tar - s0.tar
            a11 = d_tar - applied
            skel_gap = -(sn.sk - s0.sk) - (applied - d_first + post)
        else:
            d_tar = a11 = skel_gap = 0.0
        # ΔE 恒等分解（每相）：进出 / 温度 /（交叉项并入代数恒等，不单列）
        e_in_s = float((CP_S * (sn.rhos_f - rhos_f0) * sn.ts).sum())
        e_tmp_s = float((CP_S * rhos_f0 * (sn.ts - ts0)).sum())
        e_in_f = float((CP_F * (sn.rho_f - rho_f0) * sn.tf).sum())
        e_tmp_f = float((CP_F * rho_f0 * (sn.tf - tf0)).sum())
        d_e = (sn.es - s0.es) + (sn.ef - s0.ef)
        # 承诺焓的**基准 = 反应物（Wood）消耗质量**，不是骨架净减：
        # `_reaction_base.py:330` 用 `dH = deltaH * consumed`，consumed =
        # 第一反应物消耗量（= 骨架净减 /(1−Y_char)）。骨架净减口径会把焓
        # 少算 1/(1−0.6) = 2.5 倍（dh 腿实测 E温度_固 = −ΔH·ΔWood 到 0.03 %）。
        promise_e = 0.0 if NOCHEM else -DH * (wood0 - _fix(s, "Wood"))
        print(f"{n:5d} | {sn.rho - s0.rho:+.4e} {sn.sk - s0.sk:+.4e} "
              f"{d_tar:+.4e} {sn.n2 - s0.n2:+.4e} | {applied:+.4e} {a11:+.4e} "
              f"{skel_gap:+.4e} | {e_in_s:+.4e} {e_in_f:+.4e} {e_tmp_s:+.4e} "
              f"{e_tmp_f:+.4e} {d_e:+.4e} {promise_e:+.4e} "
              f"{d_e - (e_in_s + e_in_f) - promise_e:+.4e}")
    sn = Snap(s)
    post = _sum(_sp(s, "tar").dS) if not NOCHEM else 0.0
    if not NOCHEM:
        mom = _raw_field(s, "tar")
        i = np.unravel_index(int(np.argmax(mom)), mom.shape)
        print(f"末帧：max(TS)={sn.ts.max():.1f} K  max(TF)={sn.tf.max():.1f} K  "
              f"argmax tar={i} tar={mom[i]:.4f} ρ={sn.rho_f[i]:.4f}")
        print(f"末帧 Σ：ρ={sn.rho:.6f} tar={sn.tar:.6f} N2={sn.n2:.6f} "
              f"骨架={sn.sk:.6f}  已注入气相={applied:.6f}  骨架已吃={applied - d_first + post:.6f}")
        neg = _mom_field(s, "tar") < -1e-8
        neg_n2 = _mom_field(s, "N2") < -1e-8
        neg_mass = float(_mom_field(s, "tar")[neg].sum()) if neg.any() else 0.0
        dS_now = _sp(s, "tar").dS.to_numpy().astype(np.float64)
        print(f"末帧负零阶矩格数：tar={int(neg.sum())}（其质量和 {neg_mass:.3e}）"
              f" N2={int(neg_n2.sum())}  |dS|≥cap 的饱和格数={int((np.abs(dS_now) >= 0.999 * s.drho_cap).sum())}")
    e_in_tot = ((sn.es - s0.es) + (sn.ef - s0.ef))
    e_out_tot = float((CP_S * (sn.rhos_f - rhos_f0) * sn.ts).sum()) + \
        float((CP_F * (sn.rho_f - rho_f0) * sn.tf).sum())
    d_tar_tot = sn.tar - s0.tar
    if not NOCHEM:
        print(f"逐格定位（流动层）：err_i = Δρ_i − Σ_t drho_i，"
              f"Σerr={_arr_sum(sn.rho_f - rho_f0 - cell_drho):+.3e}"
              f"  ⚠ 逐格差含**对流输运**，只作形状参考不作局域非守恒判据")
        _top_cells(sn.rho_f - rho_f0 - cell_drho, "ρ 账差")
        print(f"簿记场 vs 分布层：Σρ − Σ_k Σ_i f_comp = {fsum_err:+.6e}")
        if step_errs:
            tot = sum(e for _, e in step_errs)
            head = "  ".join(f"#{n}{e:+.2e}" for n, e in step_errs[:8])
            print(f"流动层逐步漏（|err|>1e-12 的步共 {len(step_errs)} 个，"
                  f"和 {tot:+.3e}）：{head}")
        else:
            print("流动层逐步漏：无非零步")
        print(f"逐格定位（A11）：err_i = Δtar_i − Σ_t dS_i，"
              f"Σerr={_arr_sum(_mom_field(s, 'tar') - mom0_tar - cell_dS):+.3e}"
              f"  ⚠ 同上：含输运")
        _top_cells(_mom_field(s, "tar") - mom0_tar - cell_dS, "tar 造质量")
        n2_err = _mom_field(s, "N2") - mom0_n2
        print(f"逐格定位（惰性 N2，dS≡0）：Σerr={_arr_sum(n2_err):+.3e}")
        _top_cells(n2_err, "N2 漂移")
        print(f"A11 钳位恒等式判决：实测造质量 tar={d_tar_tot - applied:+.6e}  "
              f"预测 ω·Σ|负零阶矩|={pred_a11:+.6e}  差={d_tar_tot - applied - pred_a11:+.3e}")
        print(f"                 惰性 N2 实测={sn.n2 - s0.n2:+.6e}  "
              f"预测={pred_a11_n2:+.6e}  差={sn.n2 - s0.n2 - pred_a11_n2:+.3e}")
    print(f"总账：ΔΣρ={sn.rho - s0.rho:+.6e}  −Δ骨架={-(sn.sk - s0.sk):+.6e}  "
          f"Δtar={d_tar_tot:+.6e}  ΔN2={sn.n2 - s0.n2:+.6e}")
    print(f"注入侧对账：ΣdS(物种层)={applied:+.6e}  Σdrho(流动层)={applied_rho:+.6e}  "
          f"源层自洽差={src_gap:+.3e}")
    if not NOCHEM and applied:
        leak = sn.rho - s0.rho - applied_rho
        print(f"流动层质量账：ΔΣρ − Σdrho = {leak:+.6e} "
              f"（相对注入 {leak / applied * 100:+.4f} %）")
        # 第 1 步的 err 是 t=0 播种差（Σρ(0)≠Σf(0)，碰撞按 ω 整流一次），不是
        # 逐步漏账；A17 的比较必须扣掉它（该步 u≡0 ⇒ 预测式天然给 0）。
        leak_tail = leak - first_err
        print(f"  A17 判决（内联 BGK 的 `uv` 未随 Guo 半步偏移）："
              f"扣播种后实测={leak_tail:+.6e}  解析预测={pred_flow:+.6e}  "
              f"比值={leak_tail / pred_flow if pred_flow else 0:.6f}")
        print(f"A11 足迹（Δtar − ΣdS）= {d_tar_tot - applied:+.6e} kg/m³  "
              f"= 注入量的 {(d_tar_tot - applied) / applied * 100:+.4f} %")
        created = (sn.sk - s0.sk) + d_tar_tot + (sn.n2 - s0.n2)
        print(f"总质量创造（Δ骨架+Δtar+ΔN2）= {created:+.6e}  "
              f"= 注入量的 {created / applied * 100:+.4f} %")
    promise_tot = 0.0 if NOCHEM else -DH * (wood0 - _fix(s, "Wood"))
    print(f"能量：ΔE_total={e_in_tot:+.6e} J（相对初始总内能 {e_in_tot / (s0.es + s0.ef):+.3e}）  "
          f"随质量进出={e_out_tot:+.6e} J  承诺焓=−ΔH·(Wood 消耗)={promise_tot:+.6e}")


def main():
    global DH, CAP, K_HOT, STEPS, NOCHEM, TF_DELTA, CP_S, CP_F, SP_D
    DH = _arg("--dh", 0.0)
    CAP = _arg("--cap", 1e-4)
    K_HOT = _arg("--khot", 5e-2)
    STEPS = int(_arg("--steps", 150))
    TF_DELTA = _arg("--tfdelta", 0.0)
    SP_D = _arg("--spd", SP_D)
    CP_S = _arg("--cps", CP_S)
    CP_F = _arg("--cpf", CP_F)
    NOCHEM = _flag("--nochem")
    d_scalar = _arg("--D", D_A11 if _flag("--lowD") else D_SAFE)
    run(d_scalar, f"D{d_scalar}_spd{SP_D:g}_dh{int(DH)}_cap{CAP:.0e}_k{K_HOT:.0e}"
                  f"{'_dTf' + str(int(TF_DELTA)) if TF_DELTA else ''}"
                  f"{'_cps' + str(int(CP_S)) if CP_S != 1500.0 else ''}"
                  f"{'_cpf' + str(int(CP_F)) if CP_F != 1500.0 else ''}"
                  f"{'_nochem' if NOCHEM else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
