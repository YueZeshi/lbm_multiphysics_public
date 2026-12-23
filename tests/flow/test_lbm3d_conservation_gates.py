"""3D 守恒门（非均匀初值 Σρ + 标量/物种绝对质量）——§28 测试面审计产物。

为什么新建这个模块（审计发现的三条盲区，每条都有实测支撑）：

1. **均匀初值的「守恒」门在结构上是瞎的。** 3D 既有的 rho 相关腿
   （``tests/flow/test_lbm3d.py`` 一族）用均匀静止初值 ⇒ Σρ 恒等于 1·N，
   与流送/边界是否正确无关（均匀场没有任何通量可漏）。本模块改用
   **正弦密度波**（振幅 ±2 %），让流送真的在搬质量。
2. **3D 此前没有任何「物种绝对质量」守恒腿，也没有热标量总量腿。**
3. **物种的 ``S`` 是被 ``Yall`` 归一化后的质量分数**（``S = raw_S/Yall``，
   见 ``LBM3D/_step_sources.py`` 与 ``_evolution.py`` 的宏恢复）⇒ 拿 ``S``
   做守恒门是恒等式。守恒量必须是**绝对浓度** ``raw_S`` = ``Σ_q g_q``；
   本模块同时断言二者自洽，防止「门测了个恒等式」。

══ 已结案的开放项（台账 A11）：负零阶矩钳制创造/销毁质量 ══

陡峭梯度 + 过松弛（ω = 1/(4·D_lu+0.5) > 1，即 **D_lu < 0.125 = 生产常态**）
会让某些格的**零阶矩 Σ_q g_q 变负**；随后碰撞的平衡幅值被钳非负
（物种 ``S_raw_eq = ti.max(raw_S, 0.0)``，``_evolution.py:1327``）/ 恢复值被
钳进 [0,1]（热 ``TF.S = ti.min(ti.max(Tf,0.0),1.0)``，``_evolution.py:874``）
⇒ 每步把这些负质量**抬回钳位值**，向域内注入质量（上钳则反向销毁）。

机制闭合到 1e-6 相对量级（探针 ``scripts/experiments/lbm3d_negative_population_clamp_probe.py``，
09-23 从 gitignored 的 ``_tmp/`` 迁入版本控制）：

    ΔM(step n) = ω · |负零阶矩质量(step n−1)| − (上钳销毁量)

实测（N=12³、f64、D_lu=0.05、ω=1.4286、blob 初值 4³=64 格 φ=1、周期、u=0、
无反应）：物种 AB 64.000000→69.119250 (**+7.9988 %**)、AA →66.552122
(**+3.9877 %**)、SLBM 64.000004 (5.5e-08)；热标量 TF AB 64.000000→68.047815
(**+6.325 %**，其中 +4.2857 注入 −1.0714 上钳销毁)。逐步签名：step1/2 精确
守恒、step3 起长、~8 步饱和；**均匀初值 rel = 0.000e+00**（虚增需要梯度）；
D=0（ω 钳 1.8）+17.488 %（随 ω）。⇒ 缺陷在**通用 D3Q7 标量管线**（热与物种
同病），不在物种归一化路径，也不在流送。

正解方向（未实现）：守恒的正性限制器——把负零阶矩按**质量中性**方式重分配
（而非就地抬到 0），或对 [0,1] 值域钳制改用「先按零阶矩归一再平移」的形式。
`limit_velocity` 那类"钳宏量"的写法在动量上合法（ρu 非守恒量的读数口径），
在标量零阶矩上**直接破坏守恒**，勿照搬。

本模块的 blob 腿钉的是**机理**。A11 在**热解转化前沿**上的生产足迹另由
``test_lbm3d_pyrolysis_front_gates.py`` 钉住（报告 §28.12）：限速腿造质量
= 注入气相的 **+1.0762 %**、不限速 400 步腿 **+12.59 %**、恒等式
``Δtar == ω·Σ|负零阶矩|`` 闭合到相对 6.9e-6，且把物种 ω 从 1.8 打到 0.909
（同夹具只改 ``set_specie_diff``）足迹归零 = **因果**闭合。⇒ 读 A11 的量级
时按「有陡峭标量前沿就有它」估计，不是 blob 夹具的特有产物。

SLBM 的 ρ 门比 AB/AA 松 3 个量级是**实测结论**而非宽容：SLBM 的宏量恢复
（``slbm_macro_recovery``）与 AB/AA 不同源，2.2e-4 是它当前的真实漂移，
收紧需先定位恢复口径（另登开放项）。

门的「活性」自检（``assert |v|max > 0``）：均匀/冻结场上 Σρ 守恒是恒等式，
一旦初值退化（或被误改成常数）门就会静默变成永真。这条断言保证门测量的是
**真的在流动**的质量守恒。它在本轮**已经抓到一次**：夹具最初漏掉
``init_python()`` ⇒ D3Q19 的矩矩阵未播种 ⇒ MRT 两腿把 ρ 写成**精确 0**
（`rel = 1.000e+00`、`peak|v|max = 5.17e-18`），Σρ「守恒」退化成 0=0 ——
没有这条自检，那两腿会以「通过」的姿态留在套件里。
实测 peak|v|max（f64、60 步）= AB-BGK 1.056e-2 / AA-BGK 1.054e-2 /
AB-MRT 1.056e-2 / AA-MRT 1.054e-2 / SLBM-BGK 1.251e-2 ⇒ 门限 1e-5 只在
「完全冻结」时咬合。
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TI_CPU_MULTI_THREAD", "0")

import numpy as np
import pytest
import taichi as ti

from LBM.LBM3D import LBM3DSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

pytestmark = pytest.mark.slow

N = 12
STEPS = 60
BLOB = slice(2, 6)
D_LU = 0.05


def _init_f64():
    ti.init(arch=ti.cpu, default_fp=ti.f64, log_level=ti.ERROR)


def _abs_mass(field) -> float:
    """分布的绝对质量 Σ_i Σ_q g_q —— 守恒量（`S` 不是，见模块 docstring）。"""
    return float(sum(g.to_numpy().astype(np.float64).sum() for g in field.g_comp))


# ═══════════════════════════ 1. Σρ（非均匀初值） ═══════════════════════════

def _run_density_wave(streaming, collision):
    """周期盒 + 正弦密度波（沿 x，振幅 ±2 %）+ 静止初速，跑 STEPS 步。

    返回 (Σρ 相对漂移, |v|max)。声学波在 60 步内不触及周期缝，所以漂移全部
    来自流送/碰撞/宏量恢复本身——正是均匀初值看不见的量。

    两条初始化口径（都是本轮踩出来后写进注释的，勿再简化）：
    - **必须 `set_viscosity()` 而不是 `visco[None] =`**：MRT 的剪切弛豫率在
      `__init__` 里就用**当时的** `visco`（默认 1e-5）烤进 `s_mrt_D3Q19`
      （``_core.py:385-403``），事后再写 `visco` 不会重算 ⇒ MRT 腿实际以
      ω≈1.9999（零粘性）跑，与 BGK 腿不同口径。`set_viscosity` 显式重算 tau
      并同步（``_io.py:118-131``）。
    - **必须 `init_python()`**：D3Q19 的矩矩阵 `M19`/`invM19` 只在这里
      `from_numpy` 播种（``_evolution.py:50-52``）。缺它 **MRT 不报错、把 ρ
      写成精确 0**（实测 AB 第 1 步、AA 第 2 步起 `rho≡0`、`|v|max=5.17e-18`），
      于是「Σρ 守恒」退化成 0=0 的恒等式——正是下面活性自检存在的理由。
    """
    _init_f64()
    s = LBM3DSolver(float(N), float(N), float(N), 1.0, 1.0,
                    f"consgate_rho_{streaming.name}_{collision.name}",
                    isThermal=False, isChemical=False,
                    streaming_model=streaming, collision_model=collision)
    for face in range(6):
        s.set_BC(face, BC_FLOW.periodic)
    s.set_viscosity(0.05)  # dx=dt=1 ⇒ LU 数值与物理相同
    s.init_python()
    x = np.arange(N, dtype=np.float64)
    rho0 = np.tile((1.0 + 0.02 * np.sin(2.0 * np.pi * x / N))[:, None, None], (1, N, N))
    s.rho.from_numpy(rho0)
    s.v.fill([0.0, 0.0, 0.0])
    s.init_kernel()
    m0 = float(s.rho.to_numpy().sum())
    for _ in range(STEPS):
        s.step()
    r = s.rho.to_numpy().astype(np.float64)
    v = np.asarray(s.v.to_numpy(), dtype=np.float64)
    assert np.all(np.isfinite(r)), "Σρ 门夹具出现 NaN/inf"
    return abs(float(r.sum()) - m0) / m0, float(np.abs(v).max())


# 每格式实测漂移（`_tmp/probe_rho_wave_table.py`，f64、60 步、peak|v|max 同量级）：
#   AB-BGK 5.296e-09 | AA-BGK 7.298e-09 | AB-MRT 1.035e-09 | AA-MRT 5.712e-08
#   SLBM-BGK 2.233e-04（比 AB/AA 大 4 个量级 = 台账 A13，未修）
# 门限按格式分档、各留 ~2 个量级余量；SLBM 那档是**当前真实漂移的登记**，
# 收紧的前置条件是定位 `slbm_macro_recovery` 的恢复口径（勿改成全局最宽者）。
_RHO_TOL = {
    STREAMING_MODEL.AB: 1e-6,
    STREAMING_MODEL.AA: 1e-6,
    STREAMING_MODEL.SLBM: 1e-3,
}


@pytest.mark.parametrize(
    "streaming,collision",
    [
        (STREAMING_MODEL.AB, COLLISION_MODEL.BGK),
        (STREAMING_MODEL.AA, COLLISION_MODEL.BGK),
        (STREAMING_MODEL.SLBM, COLLISION_MODEL.BGK),
        (STREAMING_MODEL.AB, COLLISION_MODEL.MRT),
        (STREAMING_MODEL.AA, COLLISION_MODEL.MRT),
    ],
    ids=lambda v: v.name,
)
def test_density_wave_total_mass_drift(streaming, collision):
    rel, vmax = _run_density_wave(streaming, collision)
    # 活性自检：初值必须真的在动（否则 Σρ 守恒退化成恒等式）。
    # 实测 BGK 三格式 |v|max = 3.7e-3 / 4.6e-3 / 1.3e-2。
    assert vmax > 1e-5, (
        f"{streaming.name}/{collision.name}: 夹具退化，|v|max={vmax:.3e} — "
        "非均匀初值没有产生流动，此门成为恒等式"
    )
    assert rel < _RHO_TOL[streaming], (
        f"{streaming.name}/{collision.name}: Σρ 相对漂移 {rel:.3e} ≥ "
        f"{_RHO_TOL[streaming]:.0e}（流送/宏量恢复泄漏）"
    )


# ═══════════════ 2. 标量绝对质量（blob 纯扩散）：热 + 物种 ═══════════════

def _make_thermal():
    _init_f64()
    s = LBM3DSolver(float(N), float(N), float(N), 1.0, 1.0, "consgate_tf",
                    isThermal=True, isChemical=False,
                    streaming_model=STREAMING_MODEL.AB,
                    collision_model=COLLISION_MODEL.BGK)
    for face in range(6):
        s.set_BC(face, BC_FLOW.periodic)
    s.visco[None] = 0.05
    s.set_fluid_thermal_diff(D_LU)
    s.set_fluid_Trange([0.0, 1.0])
    s.init_simulation()
    s.rho.fill(1.0)
    s.v.fill([0.0, 0.0, 0.0])
    return s, s.TF


def _make_species(streaming):
    _init_f64()
    s = LBM3DSolver(float(N), float(N), float(N), 1.0, 1.0,
                    f"consgate_sp_{streaming.name}",
                    isThermal=False, isChemical=True,
                    streaming_model=streaming, collision_model=COLLISION_MODEL.BGK)
    for face in range(6):
        s.set_BC(face, BC_FLOW.periodic)
    s.visco[None] = 0.05
    s.add_species("A", fixed=False, molar_mass=100.0)
    s.add_species("N2", fixed=False, molar_mass=28.0)
    s.set_specie_diff("A", D_LU)
    s.set_specie_diff("N2", D_LU)
    # 初值顺序陷阱（登记 §28）：化学场的 reactions.dS 只在 python_init
    # （init_simulation 内部）创建——只调 init_kernel() 会
    # AttributeError: 'Reactions' object has no attribute 'dS'。
    s.init_simulation()
    s.rho.fill(1.0)
    s.v.fill([0.0, 0.0, 0.0])
    a = [sp for sp in s.species if sp.name == "A"][0]
    return s, a


def _blob_ic():
    phi = np.zeros((N, N, N), dtype=np.float64)
    phi[BLOB, BLOB, BLOB] = 1.0
    return phi


def _check_scalar_mass(field, m0, tol, tag):
    m1 = _abs_mass(field)
    rel = abs(m1 - m0) / abs(m0)
    assert rel < tol, (
        f"{tag}: 标量绝对质量 {m0:.6f}→{m1:.6f} (rel {rel:.3e} ≥ {tol:.0e}) "
        "— 负零阶矩钳制注入/销毁质量（台账 A11，见模块 docstring 的机制闭合）"
    )


# 台账 A11 结案记录（原文保留为历史）。它原是一枚无人引用的模块级
# `_A11 = "..."` 字符串，没有任何测试读它；同一族的死物 `_xfail(reason)`
# 已于 删除（"门必须先证明自己读到了东西"）。
#
# 【已结案】台账 A11 / 报告 §28：D3Q7 过松弛下的负零阶矩被非负
# 钳位抬回，每步注入质量 = ω·|负零阶矩|（机制闭合到 1e-6 相对量级）。
# 生产足迹已测（§28.12）：热解**转化前沿**腿上 = 注入气相的 +1.0762 %（限速）
# / +12.59 %（不限速 400 步），物种 ω 打到 0.909 时归零 = 因果闭合；
# 门在 `test_lbm3d_pyrolysis_front_gates.py`。
# 更新：**热的半边已结案**——注入的载体是宏恢复的 [0,1] 钳位，
# 随 2D/3D Trange 解钳（feat/2d3d-trange-unclamp）消失，热 blob 腿已从
# strict-xfail 转正（基线树同夹具仍 +6.325 % = 对照在）；
# 物种半边（AB 平衡钳 + AA 读侧/清零腿）已随 A11 物种半边修复（）
# 一并结案，AB/AA 腿同步转正。


@pytest.mark.parametrize("streaming", [STREAMING_MODEL.AB, STREAMING_MODEL.AA,
                                        STREAMING_MODEL.SLBM],
                         ids=lambda v: v.name)
def test_species_blob_absolute_mass_conserved(streaming):
    """物种 blob 三腿（AB/AA/SLBM）绝对质量守恒。 AB/AA 从 strict-xfail 转正（原标记「实测 AB +7.9988 % /
    AA +3.9877 %」）。A11 物种半边的注入载体共四处，全部为输运路径上的
    非负钳：AB 平衡幅值 `max(raw_S,0)`（×2 分支）、AA 读侧逐分量
    `g < -tol → 0` 与和级 `S_local < -tol → 0`、AA `S_local < EPS → 整格
    清零` 腿、AB 恢复期 −tol 地板（截掉的负矩在幅值上按 ω 差额重新注入）。
    修复 = 输运一律未钳（NaN-only 垃圾守卫保留），速率读侧的 max(·,0)
    （update_dS / 消耗 cap）原样保留。对照：`git archive` 基线树
    （56edc3ba）同夹具 AB/AA 仍 xfail（注入在）——转正是机制消失。
    """
    s, a = _make_species(streaming)
    phi = _blob_ic()
    n2 = [sp for sp in s.species if sp.name == "N2"][0]
    a.S.from_numpy(phi)
    n2.S.from_numpy(1.0 - phi)
    s.init_kernel()
    m0 = _abs_mass(a)
    assert abs(float(a.raw_S.to_numpy().astype(np.float64).sum()) - m0) \
        <= 1e-8 * m0, "Σraw_S ≠ ΣΣg：守恒量口径本身不自洽"
    for _ in range(STEPS):
        s.step()
    assert float(np.abs(np.asarray(s.v.to_numpy(), dtype=np.float64)).sum()) < 1e-6, \
        "夹具应为纯扩散（否则此门口径改变）"
    _check_scalar_mass(a, m0, 1e-6, f"species/{streaming.name}/blob")
    # 宏量与分布必须始终自洽（这条在钳位修复后仍应成立，非 xfail 的一半）
    assert abs(float(a.raw_S.to_numpy().astype(np.float64).sum()) - _abs_mass(a)) \
        <= 1e-8 * m0


@pytest.mark.parametrize("streaming", [STREAMING_MODEL.AB], ids=lambda v: v.name)
def test_thermal_blob_total_enthalpy_conserved(streaming):
    """同一条 D3Q7 管线的**热标量**腿。 曾随 3D Trange 解钳从 strict-xfail 转正（机制 = 宏恢复
    [0,1] 钳位，2D/ax 半边已结案）；同日晚间 3D 解钳因辐射泄漏阻塞回退，
    本腿随之回到 strict-xfail（注入回归 = 钳位回归的直接证据）。

    ** 再次转正**：阻塞项已按其自身登记的顺序修掉——固相体积源改用
    `rhos > tol` 判据（`_evolution.py` 八处），几何平滑留下的 denormal `solid`
    残值不再能让除数落到 tol 地板。被删掉的 xfail 理由原文正是「待 rhos 除数
    修复落地后随重解钳再转正」。**对照组读数（TF AB +6.325 % 注入）是 在带钳位树上测的，本轮未重测**（那棵树带 12 处钳位，直接跑它
    需要回退工作树；本轮只补了 50/1000 步 `park_open_3d_fex` canary 作独立
    有限性证据，见
    §3.1）。要严格复现对照组，跑
    `git archive 5a9cab3a src tests` 隔离树上的同一条腿。
    """
    s, tf = _make_thermal()
    tf.S.from_numpy(_blob_ic())
    s.init_kernel()
    m0 = _abs_mass(tf)
    for _ in range(STEPS):
        s.step()
    _check_scalar_mass(tf, m0, 1e-6, f"TF/{streaming.name}/blob")


@pytest.mark.parametrize("streaming", [STREAMING_MODEL.AB, STREAMING_MODEL.AA,
                                        STREAMING_MODEL.SLBM],
                         ids=lambda v: v.name)
def test_species_uniform_ic_is_exact_stationary(streaming):
    """均匀初值 + u=0 必须是**逐位不动点**（rel < 1e-9）。

    blob 腿的对照组：它证明虚增由梯度触发（钳位只在负零阶矩出现时咬合），
    同时钉住更强的性质——任何把均匀场推出常数的改动即缺陷。
    """
    s, a = _make_species(streaming)
    phi = np.full((N, N, N), 0.5, dtype=np.float64)
    n2 = [sp for sp in s.species if sp.name == "N2"][0]
    a.S.from_numpy(phi)
    n2.S.from_numpy(1.0 - phi)
    s.init_kernel()
    m0 = _abs_mass(a)
    for _ in range(STEPS):
        s.step()
    _check_scalar_mass(a, m0, 1e-9, f"species/{streaming.name}/uniform")
    prof = np.asarray(a.S.to_numpy(), dtype=np.float64)
    assert float(np.ptp(prof)) < 1e-12, (
        f"species/{streaming.name}: 均匀分数场被推出常数 (ptp {np.ptp(prof):.3e})"
    )
