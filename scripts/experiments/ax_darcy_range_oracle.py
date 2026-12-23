"""ax Darcy 全域正确性判据台（Gate A：流场 + 齐次多孔介质）.

用户验收语（）：「确保 ax 下高低 darcy 都可计算正确、ax 下的流场正确、
ax 的多物理场计算正确、逐渐拓展」。本台回答第一层（纯流 + 齐次多孔），
把「Darcy 系数全域」压到**同一个闭式解**上：

    ν(u_rr + u_r/r) − β·u + ε·g = 0,   β = ε·ν_lu·Dc_lu
    u(r) = ε·g/β · [1 − I₀(λr)/I₀(λR_wall)],   λ = sqrt(β/ν)

两端渐近（同一式子的极限，不是两个拟合）：
  · λR→0（低 Darcy / 高渗透率）→ **泊肃叶** u = ε·g(R²−r²)/(4ν)
  · λR→∞（高 Darcy / 高阻力）  → **塞流** u = ε·g/β = g/(ν·Dc)（与 r 无关）

预注册判据（跑之前写死，跑后不改口）：
  P1 全域可算：λR ∈ [0.05, 30]（β 跨 5 个量级、含生产热解窗口 β∈[0.015,0.2]）
     每点有限、无 NaN；
  P2 两端幅值：塞流平台 vs g/(ν·Dc) 相对误差 <2 %；泊肃叶中心线 vs
     εgR²/(4ν) 相对误差 <2 %（壁距半格的系统偏置按 R_eff 拟合单独报，不吃进门里）；
  P3 中段剖面：λR∈{1,3,10} 的剖面 L2 相对误差 <6 %（对齐既有
     `test_guo2009_porous_brinkman_profile` 的 5.5 % 门），且随 nr 加密单调下降；
  P4 单调性：塞流平台值随 Dc 单调下降（穿透→0 的高阻尼方向）；
  P5 单位口径：`initialCondition.solid.particle.darcy`（物理 m⁻²）经
     `set_poro_Darcy` 的 `Dc·dx²·s` 换算，而 `s` 是 app._load_poro_solid 传入的
     **几何占据分数**（porous_fraction，整域 box ⇒ 1），**不是** (1−ε) 固相分数
     （`set_porous_solid` 才把 solid 写成 (1−ε)·occ）。⇒ 预测：喂 `Dc = Dc_lu/dx²`
     的腿复现格道剖面（<1 %），额外除 (1−ε) 的腿把 β 放大 5 倍（ε=0.8）而不吻合。
     两腿同时判才区分「dx² 因子丢了」与「占据/固相口径搞错」——单腿两个错误会互掩。

预注册判据 P6（拖曳速度口径 A/B， 追加，跑前写死）：
  首轮 `limits`/`edge` 实测（见 §首轮读数）：低 Darcy 端**可用且精确**
  （β=2.9e-7，u_axis/εgR²/(4ν)=1.0035，拟合 R_eff=16.020=nr ⇒ halfway 壁距），
  但高 Darcy 端随 β **单调坏下去**：体平均/塞流比 0.879(β=.05)→0.523(β=.4)，
  ρ 全域塌陷 0.876→0.243，β≥0.5 NaN。塌陷 ∝β 且从中间半径开始 ⇒ 首要嫌疑
  = 阻力吃了**原始矩种子速度**（strict 的动量重建 ur=(u0r+1/(6r))·r/(r+τ/3)
  使对称定态的 u0r=−1/(6r_lu)，`_drag_seed_compensation` 默认 OFF ⇒ 阻力看到
  一个 O(β/r) 的假径向速度，打出假径向力）。两个已存在的钩子做 A/B：
  P6a `drag_seed_compensation=True`（行通用、可推导）必须：ρ 全域回到
      |ρ−1|<5 % 且 β 扫到 1.5 不 NaN、体平均/塞流比→1（λR≤10 剖面 L2<5 %）；
  P6b `axis_drag_physical=True`（只修 i=0）必须**只部分**恢复（种子 ∝1/r
      在每一行都在），即 ρ 赤字显著小于 P6a 但不归零；
  P6c 若两钩子都不改变 β 依赖 ⇒ 嫌疑移到 `_source` 的 at_r 几何项（下一轮）。
  通过 P6a 即坐实「高 Darcy 不可算 = 实现层的拖曳速度口径，不是模型域极限」，
  与 develop 归档对低 β 端「纯 Darcy 界面适用域极限」的判词**分开**成立/推翻。

P6 首轮读数（nr=16，β∈[0.05,1.5]，`hooks`，）——按预注册原话判：
  · P6a **未满足**：`seed` 腿 β 扫到 1.5 **全程有限无 NaN**（NaN 与 ρ 塌陷两者
    都被消除 ⇒ 「塌陷+NaN = 阻力吃种子径向矩」这一条机制成立），但 ρ 不是回到
    1 而是**全域均匀地涨**：1.07(β=.05)→1.47(β=.4)→2.31(β=1.5)，且
    体平均/塞流比 **逐点 = ρ**（β=1.5: 比 2.323 / ρ 2.31）。⇒ 幅度未恢复，
    `seed` 不是正解，只是把同一个非守恒从「销毁」翻到「创造」。
  · P6b 比预测更弱：`axis`（只修 i=0）与 `off` 在比/L2/ρ 三个量上**逐点相同到
    读数位**（β=.05 L2 6.5%→6.4%，其余完全一致）⇒ 种子病理完全不在轴线，
    「只部分恢复」都不成立，是**零恢复**。
  · 附带发现的代码级缺陷（不静默降级红线）：`seed+axis` 腿 = `axis` 腿逐点相同
    ⇒ `_flow.py::_acceleration` / `_acceleration_at_velocity` 里
    `_drag_seed_compensation` 块挂在 `if ti.static(_axis_drag_physical)` 的
    `else` 分支内——两钩子**互斥**，同时开启时 `seed` 被静默丢弃，setter 不报错。
  · P6c 未触发（`seed` 显著改变了 β 依赖）。

预注册判据 P7（质量账 vs 步数， 追加，跑前写死）：
  P6 的「ρ 均匀涨到 = 速度比」有两种成因，必须分开：
    P7a 每步质量源：M(步) 随步数**单调线性增长、不收敛** ⇒ 补偿后的阻力
        在造质量（非守恒），`seed` 作闭合被否决，需重新推导；
    P7b 错误但稳定的定态：M(步) 收敛到平台 ⇒ 误差是定态口径问题，不是守恒。
  对照 `off` 腿：M(步) 单调下降 = 质量汇（与「ρ 赤字」自洽），同样按是否收敛判。
  取 β∈{0.1,0.4}×步数∈{1000,2000,4000,8000,16000}，M 用环加权
  Σr_i·ρ̄_i/Σr_i（r_i=i+0.5 ⇒ Σr_i=nr²/2，故 ρ≡1 时 M≡1，无量纲）。每档
  **独立跑一条干净腿**（不在循环内读场），保持与 P1–P6 腿逐位可比。

预注册判据 P8（耦合造气通道， 追加；夹具 定稿，判据不变）：
  P6/P7 的读数全部来自**齐次管 + 体力驱动**；§33 把 λR 映射到生产 park 腿
  （wood 端 λR≈12.7，落在 A22 失真带内）是**外推**。P8 把同一根旋钮（Darcy
  系数）放到**源驱动**的几何上，逐点 A/B `dragSeedCompensation`。

  夹具定稿 = **全域均匀多孔 + 轴向周期 + 中心造气 / 两端抽气**的对称源对
  （`s_j = −q (j<a, j≥nz−a)`, `+q (a≤j<nz−a)`，`Σ_j s_j = 0`），每格每步
  `drho = s_j`（strict AB post-stream 全额注入，cap 抬到不钳位）。
  连续性给出**与 Dc 无关**的定态判据，写成**逐面差分**形式：过站 j 的质量通量
  `F(j) = Σ_i (i+½)·ρ u_z|_j` 满足 `[F(j+1)−F(j)]/(S_r·q) = s_j/q = ±1`
  （折角面 j∈{a−1, nz−a−1} 按几何排除——`F` 采在格心、控制体边界在面，
  源剖面折角处的格心读数把该格源记到下一格；绝对阶梯形式
  `F(j)−F(0)=S_r·Q(j)` 让同一错位沿整个源段累积，λR=3 开发腿实测假报 17.1 %
  而其余 21 个面 ≤0.3 % ⇒ 判据取差分形式，见 `run_source_channel` docstring）。
  选这一几何的三个理由（都是前两版踩出来的，见下「已否决夹具」）：
    ① `Σ s = 0` ⇒ 全域质量守恒 ⇒ **没有缓慢漂移的常数密度模**（定压出口把
       ρ 钉在 1，域内充/排气的 secular 项就成了主项）；
    ② `s_j` 关于中面对称 ⇒ `Q(j)=Σ_{i<j}s_i` 反称 ⇒ `∫Q dz = 0` ⇒ 周期 ρ
       与达西动量账**相容**（单符号源在周期盒里无定态：`∂zρ=−βu/c_s²` 处处
       非零却要求 ρ 周期）；
    ③ 无开口面 ⇒ 不碰 `apply_flow_BC` 的「含固面格不盖章」防线，也不给
       出口留周期-2 模的入口。
  判据原文见 `coupled()` docstring（P8a 健康带逐面交付 + P8a′ 折角面旁证 / P8b 生产带有限性 /
  P8c A22 耦合签名是否随 seed 钩子移动 / P8d ρ 极差随 λR 单调）。
  ⚠ 本腿在步进循环内读 `rho`（NaN 定位需要），故与 P1–P7 的「干净轨迹」
  口径**不逐位可比**；两腿（off/seed）读法相同 ⇒ A/B 内部自洽。

  已否决夹具（跑阶梯**之前**的夹具开发读数，记录以免被当成判据改动）：
    V1 全域多孔 + 顶面 outlet：**结构上无法开口** —— `apply_flow_BC` 对
       `solid>0` 的面格跳过盖章（AGENTS「泵压封闭腔」防线）⇒ 造气 100 % 留在
       域内、`u_z ≡ −1e−9`。加顶部自由气 plenum 后可开口。
    V2 全强度阶跃源：域先均匀充到 ρ≈1.4 而出口钉 ρ=1 ⇒ 激波管，|u_z| 撞
       `VELOCITY_LIMIT=0.3` 并翻号，<600 步 NaN。改线性开闸（ramp）后有限。
    V3 plenum + ramp + 定压出口（q=5e-4, ramp=1500, λR=3, 1000 步）：有限，
       但**交付判据不可读** —— 站点通量近似**平**（F[1]=3.09 对 F[13]=1.76，
       阶梯 `F(j)∝j` 完全不显形），`|u_z|` 随步数线性增长（0.019@1000 步），
       4000–8000 步退化成 z 方向周期-2 棋盘（uz −0.17/+0.23、closure_top
       2.29→2.40）。机理 = 要维持通量阶梯必须先给管道「充气」，充气量是
       **几何量**（`q·nz/(2·npor)`，与 q 无关）≫ 所需压头（λR=3 时 ~2e-3）
       ⇒ 仪器自身的边界/充程瞬态主导读数，与被测的 A22 无关。曾疑 develop 的
       整列盖章出口，读 `_core.py:389` 后**证伪**（`_open_z_missing_pop_bc=True` (RETIRED 2026-11-01: the directed-face closure is now unconditional)
       即 ZH 非平衡保持盖章本就在位）。⇒ 换成上面的对称源对（①②③）。

用法（仓库 .venv，先跑 detect_arch 无关——一律 cpu）：
    python scripts/experiments/ax_darcy_range_oracle.py limits
    python scripts/experiments/ax_darcy_range_oracle.py sweep [--nr 16]
    python scripts/experiments/ax_darcy_range_oracle.py edge
    python scripts/experiments/ax_darcy_range_oracle.py hooks
    python scripts/experiments/ax_darcy_range_oracle.py drift
    python scripts/experiments/ax_darcy_range_oracle.py units
    python scripts/experiments/ax_darcy_range_oracle.py coupled [--nr 16]
    python scripts/experiments/ax_darcy_range_oracle.py coupled_thermal [--nr 16]

预注册判据 P9（热耦合， 追加）= **Gate C**：把 P8 的源驱动通道接上
孔隙气温度场，问「A22 的假径向流在**温度**上打多少折扣、热耦合本身守不守恒」。
判据原文 + 夹具推导见 `coupled_thermal()` / `run_radial_heat_dipole()` /
`source_from_profile()` 三段 docstring；数值门（跑前写死，跑后不改口）：
  P9a 纯导热门（无流）= 离散圆柱 FV 剖面，内部行 `max|φ−(T0+ψ)|/amp < 0.02`；
  P9b 焓守恒门（有流）= 环加权平均温漂 `|φ̄−T0| < 0.10·amp`；
  P9c 有限性 = 全 λR 阶梯 × 两 seed 腿无 NaN；
  P9d A22 热签名 = `max|φ_off − φ_seed|/amp`，<0.05 = 二阶 / ≥0.20 = 一阶。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import taichi as ti

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from LBM.LBM_ax import LBM2DAxialSolver  # noqa: E402
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL  # noqa: E402

try:
    from scipy.special import i0e  # 指数缩放 Bessel：λR≫1 时 I₀ 溢出
except ImportError:  # pragma: no cover
    i0e = None

# 与既有验收夹具同族的格子工作点（tests/axisym/strict/test_guo2009_porous_*）
NU_LU = 0.2
EPS = 0.8
ACCEL = 2.0e-5
NZ = 8
J1 = 2.405  # 一阶贝塞尔第一零点：径向衰减模 ν(2.405/R)²

# Gate C（P9）热耦合夹具常数；推导见 source_from_profile / run_radial_heat_dipole
TF_D_LU = 0.2        # 孔隙气扩散数（显式 CFL 窗 d_lu ≲ 1/4 内 ⇒ 子步 m=1）
T0_NORM = 0.35       # 基准归一化温度（φ = (T−T_ref)/ΔT_range）
DIPOLE_AMP = 2.0e-4  # 径向温度偶极幅值（归一化单位；所有 P9 门按它归一）


def beta_for(lam_r: float, nr: int) -> float:
    """λR 阶梯 → 格子 β 的唯一定义（R = nr，与 brinkman 的默认壁距一致）。"""
    return NU_LU * (lam_r / nr) ** 2


def darcy_for(lam_r: float, nr: int) -> float:
    return beta_for(lam_r, nr) / (EPS * NU_LU)


def brinkman(nr: int, eps: float, nu: float, beta: float, accel: float,
             wall_offset: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """稳态圆柱 Brinkman 解（与代码同源：阻力 β·u、体力 ε·g、壁面 no-slip）。

    行心 r_i=(i+0.5)·dx（i=0..nr−1）。无滑移半径 R = nr + wall_offset：
    **默认 0**（halfway 壁面，AGENTS「无滑移点在 halfway R=nr·dx」）——
    `limits` 腿实测拟合 R_eff = **16.020 格**（nr=16，β=2.9e-7 泊肃叶极限），
    即钉在 nr 而非既有夹具 `_brinkman_profile` 用的 nr+0.5（差半格 = 中心线
    ~6 %，正是那条 5.5 % 门的相当一部分）。两种约定都留作显式旋钮。
    """
    r = np.arange(nr, dtype=np.float64) + 0.5
    R = nr + wall_offset
    if beta <= 0.0:
        return r, eps * accel * (R * R - r * r) / (4.0 * nu)
    lam = np.sqrt(beta / nu)
    if i0e is not None:
        # I0(λr)/I0(λR) 用指数缩放函数写：i0e(x)=e^{-x}I0(x) ⇒ 比值要补回 e^{λ(r−R)}
        ratio = i0e(lam * r) / i0e(lam * R) * np.exp(lam * (r - R))
    else:  # 小 λR 兜底（np.i0 只在 λR ≲ 20 内安全）
        ratio = np.i0(lam * r) / np.i0(lam * R)
    return r, eps * accel / beta * (1.0 - ratio)


def _build(nr: int, darcy_lu: float, *, nu: float, eps: float, accel: float,
           nz: int, drag_seed_compensation: bool | None = None,
           axis_drag_physical: bool = False,
           darcy_exact_integrator: bool | None = None,
           wall_mass_projection: bool | None = None,
           phantom_wall_row: bool = False,
           bc=None, pyro_source: bool = False, plenum_rows: int = 0,
           tf_profile: np.ndarray | None = None, tf_d_lu: float = TF_D_LU):
    s = LBM2DAxialSolver(Lx=float(nr - 1), Ly=float(nz), nz=nz, dx=1.0, dt=1.0,
                         isPoro=True, streaming_model=STREAMING_MODEL.AB,
                         collision_model=COLLISION_MODEL.BGK,
                         isThermal=tf_profile is not None)
    s.eos = 1
    s.bc = bc if bc is not None else [BC_FLOW.axis, BC_FLOW.wall,
                                      BC_FLOW.periodic, BC_FLOW.periodic]
    s.visco = nu
    s.ext_f[None] = ti.Vector([0.0, accel, 0.0])
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.drho.fill(0.0)
    s.solid.fill(1.0 - eps)
    s.coefDarcy.fill(darcy_lu)
    s.coefForchheimer.fill(0.0)
    # strict 是唯一格式（`basic.flowFormat` 已删除），不再有「格式 setter 必须先于
    # 源项 setter」的顺序约束：pyro 质量源只走 strict 通道。
    if pyro_source:
        # strict 消费 drho（A19 修复），源全额进流场。
        #: the `set_drho_cap(1e9)` line was removed. The symmetric
        # drho cap was retired on (it passed only ~3.7 % of the
        # burn-window production to the flow while species and heat ran at full
        # strength); `basic.pyroMassSourceCap` is now REFUSED by the loader and
        # tests/axisym/test_ax_pyro_mass_source.py pins that refusal. A 1e9 cap
        # therefore carried no meaning — and because the setter is gone the line
        # made this instrument crash on its first call, with no pytest coverage
        # to notice (same family as ax_scalar_tracer_flush_probe.py).
        s.set_pyro_mass_source(True)
    if phantom_wall_row:
        # 台账 A9 的「幻影环带」= 配置路径最外径向行的行心在 r = Lx + dx/2，
        # 落在几何分区 [0, Lx] 之外 ⇒ solid/rhos/coefDarcy 恒为构造默认 0。
        # 本旋钮在格道上复刻同一件事（只动步进循环之前的一次性填场 ⇒ 其余腿
        # 逐位不变），用来判 P5 的 1.2 % 残差是不是它。
        for j in range(nz):
            s.solid[nr - 1, j] = 0.0
            s.coefDarcy[nr - 1, j] = 0.0
    if plenum_rows:
        # `apply_flow_BC` 对 solid>0 的面格跳过盖章（泵压封闭腔防线，AGENTS
        # 「z 面 flow BC」条）⇒ **全域多孔的通道没有任何开口面**（第一版就栽在
        # 这里：造气 100 % 留在域内、u_z ≡ 0）。顶部 plenum_rows 行取自由气相
        # （solid=0、coefDarcy=0）后 outlet 才可盖章；物理对应 = 多孔样品上方的
        # 自由气腔 + 定压出口。
        for j in range(nz - plenum_rows, nz):
            for i in range(nr):
                s.solid[i, j] = 0.0
                s.coefDarcy[i, j] = 0.0
    # 时间积分口径必须在**速度口径之前**应用：`axisDragPhysical` 与
    # `darcyExactIntegrator` 互斥（该钩子没有精确腿）⇒ 请求 `axis` 时若基底上
    # 已开着时间积分腿，只有先摘掉它才建得出来；把顺序反过来会让第一条 setter
    # 拒绝的是「基底 ⊕ axis」而不是矩阵要证的那一对（#22 的静默换腿教训）。
    # None = 吃缺省（= 代数隐式解； 翻默认尝试已按 G2 判据回退）。
    # 标准流程缺省把两个闭合 flag 翻 ON（derived 拖曳口径 + NEES
    # 壁章质量投影）⇒ `wall_mass_projection=None` 吃构造缺省，显式 bool 才覆写；
    # `drag_seed_compensation` 语义不变（False ⇒ 显式摘除构造缺省，bare 口径）。
    if darcy_exact_integrator is not None:
        s.set_drag_exact_integrator(bool(darcy_exact_integrator))
    if wall_mass_projection is not None:
        s.set_wall_mass_projection(bool(wall_mass_projection))
    if drag_seed_compensation is True:
        s.set_drag_seed_compensation(True)
    elif drag_seed_compensation is False:
        s.set_drag_seed_compensation(False)
    # None / 未传 = 吃构造缺省（ 标准流程：derived 拖曳 + 壁章投影）
    if axis_drag_physical:
        s.set_axis_drag_physical(True)
    s.flow.init_flow_strict()
    if tf_profile is not None:
        # Gate C 的孔隙气温度场。径向两面必须显式 zeroGradient：`bc_TF` 缺省是
        # `[BC.periodic]*4`（AGENTS「TS 分支在生产里活着」那条撤回就是被这个缺省
        # 坑过），周期会把壁行与轴行配对 ⇒ P9a 的绝热 oracle 无从成立。
        # 气固交换系数/表面积留构造默认 0 ⇒ analytic_exchange_heat 精确返 0
        # （已读源码核过 h_sav=0 支），固相 TS 只当惰性陪跑场。
        s.set_fluid_thermal_diff(tf_d_lu)      # dx=dt=1 ⇒ D_lu = diff
        s.set_solid_thermal_diff(tf_d_lu)
        for f in range(4):
            s.set_TF_BC(f, BC.zeroGradient if f < 2 else BC.periodic)
            s.set_TS_BC(f, BC.zeroGradient if f < 2 else BC.periodic)
        base = np.full((nr, nz), T0_NORM, dtype=np.float32)
        s.TF_S.from_numpy(base + tf_profile[:, None].astype(np.float32))
        s.TS_S.from_numpy(base)
        s.scalar.init_scalar_g_from_S()          # 按 u=0 平衡态播种 g_comp
    s.set_time_lattice(1.0)
    return s


def steps_for(nr: int, beta: float, nu: float = NU_LU) -> int:
    """定态步预算：衰减速率 ν(j₁/nr)² + β（β 只会加快），取 30 个衰减时标。"""
    rate = nu * (J1 / nr) ** 2 + beta
    return int(min(15000.0, max(3000.0, 30.0 / rate)))


def run_lattice(nr: int, darcy_lu: float, *, steps: int | None = None,
                nu: float = NU_LU, eps: float = EPS, accel: float = ACCEL,
                nz: int = NZ, drag_seed_compensation: bool | None = None,
                axis_drag_physical: bool = False,
                darcy_exact_integrator: bool | None = None,
                wall_mass_projection: bool | None = None,
                phantom_wall_row: bool = False):
    """齐次多孔圆管（strict AB+BGK、径向 axis+wall、轴向周期 + 体力驱动）。

    `darcy_exact_integrator=None` 吃**当前生产缺省**（= 代数隐式映射；
    翻默认的尝试已按预登记判据回退，见
    `` §6）。
    精确指数腿是**研究开关**，要测它必须显式传 `True`。
    `drag_seed_compensation` / `wall_mass_projection`：None = 吃构造缺省
    （ 标准流程 = ON）；True/False = 显式覆写。bare 口径（
    归档读数的载体）= 两旋钮都显式 `False`。
    """
    beta = eps * nu * darcy_lu
    if steps is None:
        steps = steps_for(nr, beta, nu)
    s = _build(nr, darcy_lu, nu=nu, eps=eps, accel=accel, nz=nz,
               drag_seed_compensation=drag_seed_compensation,
               axis_drag_physical=axis_drag_physical,
               darcy_exact_integrator=darcy_exact_integrator,
               wall_mass_projection=wall_mass_projection,
               phantom_wall_row=phantom_wall_row)
    for _ in range(steps):
        s.step()
    prof = s.v_raw.to_numpy()[:, :, 1].mean(axis=1)
    rho = s.rho.to_numpy()
    # 环加权平均密度（Σr_i·ρ̄_j / Σr_i，r_i=i+0.5 ⇒ Σr_i = nr²/2）= 无量纲质量账
    # （ρ≡1 时 M≡1），P7 用。
    mass = float((np.arange(nr) + 0.5) @ rho.mean(axis=1) / (0.5 * nr ** 2))
    return {"profile": prof, "steps": steps, "beta": beta, "darcy": darcy_lu,
            "finite": bool(np.isfinite(prof).all() and np.isfinite(rho).all()),
            "rho_min": float(np.nanmin(rho)), "rho_max": float(np.nanmax(rho)),
            "rho_mean": mass,
            "uz_min": float(np.nanmin(prof)), "uz_max": float(np.nanmax(prof))}


def localize_first_nan(nr: int, darcy_lu: float, *, nu: float = NU_LU,
                       eps: float = EPS, accel: float = ACCEL, nz: int = NZ,
                       steps: int | None = None,
                       darcy_exact_integrator: bool | None = None,
                       drag_seed_compensation: bool = False):
    """NaN 定位腿（诊断用，独立于干净轨迹）：逐步查三个宏量场，报首次越界。

    逐字段 host 读会引入同步点，故只在主腿已判红时另跑一遍——主腿本身不在
    循环内读场（仓库有「多一次场读把轨迹翻到另一分支」的先例）。（G2 归因）：两枚口径旋钮改为**显式可钉**（`None` = 吃缺省）。
    本函数原先无条件 `_build(...)` ⇒ 翻默认后它只能定位新缺省腿，
    「代数腿的归档 NaN 步号」无处可测（静默换腿的第二处实例）。
    """
    beta = eps * nu * darcy_lu
    if steps is None:
        steps = steps_for(nr, beta, nu)
    s = _build(nr, darcy_lu, nu=nu, eps=eps, accel=accel, nz=nz,
               darcy_exact_integrator=darcy_exact_integrator,
               drag_seed_compensation=drag_seed_compensation)
    for n in range(1, steps + 1):
        s.step()
        rho = s.rho.to_numpy()
        v = s.v.to_numpy()
        bad_rho = ~np.isfinite(rho)
        bad_v = ~np.isfinite(v)
        if not (bad_rho.any() or bad_v.any()):
            continue
        out = {"step": n}
        # 分别报两场的越界位置：ρ 先炸 = 质量/压力病理，v 先炸 = 速度限幅器
        # （VELOCITY_LIMIT=0.3）饱和后的下一步——前兆不同 ⇒ 归因不同。
        if bad_rho.any():
            i, j = (int(x) for x in np.argwhere(bad_rho)[0])
            out["rho_nan_at"] = (i, j)
            out["rho_finite"] = (float(np.nanmin(rho)), float(np.nanmax(rho)))
        if bad_v.any():
            loc = np.unravel_index(int(np.argmax(bad_v)), v.shape)
            out["v_nan_at"] = tuple(int(x) for x in loc)
            out["v_finite_max"] = float(np.nanmax(np.abs(v)))
        return out
    return None


def _fit_wall_radius(r, u, eps, nu, accel):
    """泊肃叶极限下由 u(0) 反解有效壁半径 R_eff = sqrt(4ν·u_c/(εg))。"""
    uc = float(u[0])
    if uc <= 0.0:
        return float("nan")
    return float(np.sqrt(4.0 * nu * uc / (eps * accel)))


def _head():
    print(f"{'lam*R':>7} {'Dc_lu':>10} {'beta':>9} {'uz_axis':>11} "
          f"{'uz_bulk':>11} {'u_Darcy':>11} {'L2%':>7} {'rho[min,max]':>16} "
          f"{'steps':>6} {'状态':>4}")


def sweep(nr: int = 16, lamR: tuple[float, ...] = (0.05, 0.2, 1.0, 3.0, 10.0, 30.0)):
    """λR 阶梯：同一 oracle 覆盖泊肃叶→塞流，逐点判 P1/P2/P3/P4。"""
    print(f"== sweep nr={nr} nu={NU_LU} eps={EPS} g={ACCEL} nz={NZ} "
          f"(β = ε·ν·Dc, λR = sqrt(β/ν)·R, R=nr)")
    _head()
    rows = []
    prev_bulk = None
    for x in lamR:
        beta = beta_for(x, nr)
        darcy = beta / (EPS * NU_LU)
        t0 = time.time()
        out = run_lattice(nr, darcy)
        r, exact = brinkman(nr, EPS, NU_LU, beta, ACCEL)
        bulk = slice(1, nr - 2)  # 去掉轴线与壁邻两行：塞流极限比平台值
        l2 = float(np.linalg.norm(out["profile"] - exact) / np.linalg.norm(exact))
        u_darcy = EPS * ACCEL / beta
        rows.append((x, out, l2, u_darcy))
        state = "ok" if out["finite"] else "NaN"
        plug = "" if x < 1 else f"  轴/塞={out['profile'][0] / u_darcy:.3f}"
        print(f"{x:7.2f} {darcy:10.3e} {beta:9.3e} {out['profile'][0]:11.3e} "
              f"{out['profile'][bulk].mean():11.3e} {u_darcy:11.3e} "
              f"{100 * l2:7.2f} [{out['rho_min']:.3f},{out['rho_max']:.3f}] "
              f"{out['steps']:6d} {state:>4}  {time.time() - t0:5.1f}s{plug}")
        if not out["finite"]:
            print(f"        ↑ 定位: {localize_first_nan(nr, darcy)}")
        elif prev_bulk is not None:
            assert out["profile"][bulk].mean() < prev_bulk, "P4 单调性破：Dc 增大而穿透不降"
        prev_bulk = out["profile"][bulk].mean() if out["finite"] else None
    return rows


def limits(nr: int = 16):
    """P2 两端幅值 + 壁距约定扫描（R_eff 拟合）。"""
    print(f"== limits nr={nr}")
    # 低 Darcy：泊肃叶极限
    beta_lo = beta_for(0.02, nr)
    out = run_lattice(nr, beta_lo / (EPS * NU_LU))
    r = np.arange(nr) + 0.5
    u_par = EPS * ACCEL * (nr * nr - r * r) / (4.0 * NU_LU)
    R_eff = _fit_wall_radius(r, out["profile"], EPS, NU_LU, ACCEL)
    print(f"  低 Darcy  β={beta_lo:.3e}  u_axis={out['profile'][0]:.4e}  "
          f"u_par(R=nr)={u_par[0]:.4e}  比={out['profile'][0] / u_par[0]:.4f}")
    print(f"            R_eff(拟合)={R_eff:.3f} 格  vs 约定 nr={nr} / nr+0.5={nr + 0.5}")
    if not out["finite"]:
        print(f"        ↑ 定位: {localize_first_nan(nr, beta_lo / (EPS * NU_LU))}")
    # 高 Darcy：塞流极限
    for x in (10.0, 30.0, 100.0):
        beta = beta_for(x, nr)
        o = run_lattice(nr, beta / (EPS * NU_LU))
        if not o["finite"]:
            print(f"  高 Darcy  λR={x:6.2f}  β={beta:.3e}  ** NaN ** "
                  f"定位={localize_first_nan(nr, beta / (EPS * NU_LU))}")
            continue
        bulk = slice(1, nr - 2)
        u_d = EPS * ACCEL / beta
        _, exact = brinkman(nr, EPS, NU_LU, beta, ACCEL)
        l2 = float(np.linalg.norm(o["profile"] - exact) / np.linalg.norm(exact))
        print(f"  高 Darcy  λR={x:6.2f}  β={beta:.3e}  u_bulk={o['profile'][bulk].mean():.4e}"
              f"  u_Darcy={u_d:.4e}  比={o['profile'][bulk].mean() / u_d:.4f}"
              f"  平坦度={o['profile'][bulk].std() / o['profile'][bulk].mean():.3e}"
              f"  闭式 L2={100 * l2:.2f}%")


def edge(nr: int = 16, betas: tuple[float, ...] =
         (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.66, 1.0, 1.5)):
    """高 Darcy 稳定边界：β 逐点扫，红点即时定位（首步 + 首格 + 现场极值）。

    λR=30（β≈0.7）在 `limits` 腿 NaN ⇒ 「高 darcy 也能算」这条验收语的
    真实边界在哪、以什么形态坏（轴线？壁行？ρ 还是 u？）由本腿回答。
    """
    print(f"== edge nr={nr}  (β = ε·ν·Dc_lu, 齐次 ε={EPS})")
    for beta in betas:
        darcy = beta / (EPS * NU_LU)
        o = run_lattice(nr, darcy)
        bulk = slice(1, nr - 2)
        u_d = EPS * ACCEL / beta
        if o["finite"]:
            print(f"  β={beta:5.2f}  Dc_lu={darcy:9.3e}  ok  "
                  f"u_bulk={o['profile'][bulk].mean():.4e} (塞流 {u_d:.4e}, "
                  f"比={o['profile'][bulk].mean() / u_d:.3f})  "
                  f"ρ∈[{o['rho_min']:.4f},{o['rho_max']:.4f}]  steps={o['steps']}")
        else:
            loc = localize_first_nan(nr, darcy)
            print(f"  β={beta:5.2f}  Dc_lu={darcy:9.3e}  ** NaN **  {loc}")


HOOK_LEGS = {  # name → (drag_seed_compensation, axis_drag_physical,
               #           darcy_exact_integrator)
    #：`darcyExactIntegrator` 与 **速度**口径正交 ⇒ 矩阵加一维。
    # 本表曾计划把它翻为生产缺省，**预登记判据 G2 实测红后已回退**（报告 §6）⇒
    # 它是**可选腿**而非缺省。`False` = 显式钉回代数隐式解（一步实际映射
    # A_pade(β)=(1−β/2)/(1+β/2)，β>2 为负），归档 P6/P7 表全在它上面测得 ⇒
    # 缺省腿即归档腿；本表仍逐腿显式钉位，使「哪条腿在哪个映射上」在读表时零歧义。
    # `seed+axis` 腿已删：它曾是「seed 被 elif 静默丢弃」缺陷的显形， 起
    # setter 级 ValueError， 的互斥矩阵里它依然非法（axis 与两枚钩子互斥）。
    "off": (False, False, False),          # 归档基线 = 当前缺省（代数映射）
    "axis": (False, True, False),          # f=1 前身，仅代数腿可达
    "seed": (True, False, False),          # derived 速度 ⊕ 代数映射
    "expint": (False, False, True),        # 精确指数腿（无速度补偿）
    "seed+expint": (True, False, True),    # 16 条 dragSeedCompensation 生产配置
                                           # ⊕ 精确指数腿（两口径组合）
}
EDGE_BETAS = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.66, 1.0, 1.5)


def hooks(nr: int = 16, betas: tuple[float, ...] = EDGE_BETAS,
          legs: tuple[str, ...] = ("off", "axis", "seed", "expint",
                                   "seed+expint")):
    """P6：拖曳口径 A/B（速度口径 × 时间积分口径 × β 阶梯）。"""
    print(f"== hooks nr={nr}  (β 阶梯 {betas}; 腿 {legs})")
    table = {}
    for name in legs:
        seed, axis, expint = HOOK_LEGS[name]
        cells = []
        for beta in betas:
            darcy = beta / (EPS * NU_LU)
            o = run_lattice(nr, darcy, drag_seed_compensation=seed,
                            axis_drag_physical=axis,
                            darcy_exact_integrator=expint)
            if o["finite"]:
                bulk = o["profile"][1:nr - 2].mean()
                l2 = float(np.linalg.norm(o["profile"]
                                          - brinkman(nr, EPS, NU_LU, beta, ACCEL)[1])
                           / np.linalg.norm(brinkman(nr, EPS, NU_LU, beta, ACCEL)[1]))
                cells.append(f"β={beta:4.2f}:比={bulk / (EPS * ACCEL / beta):.3f}"
                             f" L2={100 * l2:4.1f}% ρ[{o['rho_min']:.2f},"
                             f"{o['rho_max']:.2f}]")
            else:
                cells.append(f"β={beta:4.2f}:NaN")
        table[name] = cells
        print(f"  {name:>10}: " + " | ".join(cells))
    return table


DRIFT_STEPS = (1000, 2000, 4000, 8000, 16000)


def drift(nr: int = 16, betas: tuple[float, ...] = (0.1, 0.4),
          legs: tuple[str, ...] = ("off", "seed")):
    """P7：环加权质量账 vs 步数（每档独立干净腿，不在循环内读场）。

    缺省腿 = 归档 pair（`off`/`seed`，都钉在**代数**映射上 ⇒ 与 的表
    逐字可比）。精确指数腿用 `legs=("expint", "seed+expint")` 显式点（它曾计划
    翻为缺省，G2 判负后回退，见报告 §6）；本表一律靠显式钉位而非靠缺省，
    使「哪条腿在哪个映射上」不随缺省变动而断链。
    """
    print(f"== drift nr={nr}  M = 2Σr·ρ̄/nr²  (ρ≡1 ⇒ M=1;  β∈{betas}, 步∈{DRIFT_STEPS})")
    for name in legs:
        seed, axis, expint = HOOK_LEGS[name]
        for beta in betas:
            darcy = beta / (EPS * NU_LU)
            u_d = EPS * ACCEL / beta
            cells = []
            for n in DRIFT_STEPS:
                o = run_lattice(nr, darcy, steps=n, drag_seed_compensation=seed,
                                axis_drag_physical=axis,
                                darcy_exact_integrator=expint)
                if o["finite"]:
                    cells.append(f"{n:5d}:M={o['rho_mean']:.4f} "
                                 f"比={o['profile'][1:nr - 2].mean() / u_d:.3f}")
                else:
                    cells.append(f"{n:5d}:NaN")
            print(f"  {name:>5} β={beta:4.2f} | " + " | ".join(cells))


def units(steps: int = 4000):
    """P5：物理单位配置路径 vs 格道路径（Dc 的 ×dx² 与 ×solid 加权）。"""
    from LBM.app import run_case
    from LBM.config._case_factory import build_case

    DX, DT = 5e-4, 5e-4
    nr, nz = 16, 8
    lamR = 3.0
    beta_lu = beta_for(lamR, nr)
    darcy_lu = beta_lu / (EPS * NU_LU)          # 格道路径直接填这个
    darcy_phys = darcy_lu / (DX * DX)           # 配置路径吃物理值
    # set_poro_Darcy 写的是 Dc_phys·dx²·s，s = 几何占据分数（整域 box ⇒ 1），
    # 不是固相分数 (1−ε)；两个候选都跑，看哪一个复现格道剖面。
    darcy_solidweighted = darcy_phys / (1.0 - EPS)
    nu_phys = NU_LU * DX * DX / DT
    print(f"== units  DX={DX} DT={DT} nu_phys={nu_phys:.3e} "
          f"Dc_phys={darcy_phys:.3e} m^-2 (beta={beta_lu:.3e}, steps={steps})")

    def cfg(darcy_value):
        # 行数约定：ax 配置路径的径向行数 = nx + 1（Lx = nx·dx，行心 (i+0.5)dx，
        # i=0..nx），而格道 `Lx=float(nr-1)` 给 nr 行 ⇒ 要拿 nr 行的格道做参照，
        # 配置必须写 nx = nr-1（否则 17 vs 16 直接广播错，见 首跑）。
        c = build_case(dim=2, axisym=True, nx=nr - 1, ny=nz, dx=DX, dt=DT,
                       viscosity=nu_phys, temperature=False, chemistry=False,
                       porous_media=True, arch="cpu",
                       geometry={"plug": {"type": "box",
                                          "center": [0.5 * nr * DX, 0.5 * nz * DX, 0.0],
                                          "size": [1.2 * nr * DX, 1.2 * nz * DX, 0.01]}},
                       bc={"left": "symmetric", "right": "wall",
                           "up": "periodic", "down": "periodic"},
                       body_force=[0.0, ACCEL, 0.0])
        c["outputControl"]["vtk"]["interval"] = 1e9
        c["outputControl"]["log"]["interval"] = 1e9
        entry = c["initialCondition"]["solid"]["solid1"]
        entry["porosity"] = EPS
        entry["darcy"] = darcy_value
        entry["zone"] = "plug"
        return c

    lat = run_lattice(nr, darcy_lu, steps=steps)
    # A9「幻影环带」归因腿：配置路径最外径向行拿不到 Darcy 阻力（无拖曳 ⇒ 中心线
    # 偏高），在格道上把同一行清空复现它。若 P5 的 1.2 % 残差确实由它引起，
    # 配置剖面应当贴住 lat_ph 而不是 lat。
    lat_ph = run_lattice(nr, darcy_lu, steps=steps, phantom_wall_row=True)
    r, exact = brinkman(nr, EPS, NU_LU, lat["beta"], ACCEL)
    interior = slice(1, nr - 2)

    def rel_to(prof, ref):
        return float(np.abs(prof[interior] - ref[interior]).max()
                     / max(1e-30, abs(ref[interior]).max()))

    print(f"  {'[参照] 格道 lat_ph (A9 幻影环带)':28s} u_axis={lat_ph['profile'][0]:.4e}  "
          f"剖面 L2 vs 闭式 = {100 * float(np.linalg.norm(lat_ph['profile'] - exact) / np.linalg.norm(exact)):5.2f}%  "
          f"vs 格道 max|Δ|/u_bulk = {100 * rel_to(lat_ph['profile'], lat['profile']):7.3f}%")
    for label, dv in (("Dc = Dc_lu/dx^2", darcy_phys),
                      ("Dc /(1-eps)  (solid 加权)", darcy_solidweighted)):
        t0 = time.time()
        lb = run_case(cfg(dv), steps=steps, mode="verify")
        prof = lb.v_raw.to_numpy()[:, :, 1].mean(axis=1)
        assert prof.shape[0] == nr, (f"配置路径径向行数 {prof.shape[0]} ≠ 格道 {nr}"
                                     f"——行数约定已变，本腿的换算需重新核对")
        l2 = float(np.linalg.norm(prof - exact) / np.linalg.norm(exact))
        print(f"  {label:28s} u_axis={prof[0]:.4e}  剖面 L2 vs 闭式 = {100 * l2:5.2f}%  "
              f"vs 格道 max|Δ|/u_bulk = {100 * rel_to(prof, lat['profile']):7.3f}%  "
              f"vs 幻影环带格道 = {100 * rel_to(prof, lat_ph['profile']):7.3f}%   "
              f"{time.time() - t0:5.1f}s")


COUPLED_Q = 3.0e-3           # 源/汇强度；峰值环均 u_z = a·q = 1.8e-2 LU（Ma²≈1e-3）
COUPLED_NZ = 24              # 周期 z 行数
COUPLED_SINK = 6             # 每端的抽气行数（中心造气 = nz − 2a = 12 行，Σs=0）
COUPLED_RAMP = 500           # 源线性开闸步数（只缓启动量，无充气 secular 项）

# Gate B/C 的腿表 = (名, dragSeedCompensation, darcyExactIntegrator)。
# 起 `darcyExactIntegrator` 是**生产缺省**，而 §34/§35 归档的 off/seed
# 两腿读数（逐面交付 0.41…0.64 %、`dM_ring/dstep ≈ (3.3…4.2)e-4·β`、λR=25/off
# NaN@1268、P9d 热签名档位）全部测在**代数隐式解**（Padé 一步映射）上 ⇒ 前两腿
# 显式钉 `False`；第三条 `seed+expint` 是 16 条 `dragSeedCompensation: true` 生产
# 配置在新缺省下的真实轨迹（两钩子正交：速度口径 × 时间积分口径，可组合）。
# `expint` 单独一腿（seed=False）不在 Gate B/C 里跑：它对应的生产配置数为 0
# （β census 里越界区全部开了 seed 补偿），且 P8/P9 的 off↔seed 差是 A22 签名、
# seed↔seed+expint 差才是时间积分差——两条轴都要各自干净的对照。
COUPLED_LEGS = (("off", False, False),
                ("seed", True, False),
                ("seed+expint", True, True))


def source_pair(nz: int, a: int, q: float) -> np.ndarray:
    """(nz,) 的对称源对：中心 `nz−2a` 行 `+q`，两端各 `a` 行 `−q`，`Σ_j s_j = 0`。

    关于中面对称 ⇒ 累积量 `Q(j)=Σ_{i<j}s_i` 反称 ⇒ `Σ_j Q(j) = 0`，
    这正是「周期 ρ 与达西动量账相容」的离散条件（`∂zρ = −β u/c_s²` 的环量
    必须为零）。逐面差分 oracle 是 `[F(j+1)−F(j)]/(S_r·q) = s_j/q = ±1`
    （绝对阶梯 `F(j)−F(0)=S_r·Q(j)` 只作旁证上报，见 `run_source_channel`）。
    """
    s = np.full(nz, -q, dtype=np.float64)
    s[a:nz - a] = q
    return s


def run_source_channel(nr: int, darcy_lu: float, *, q: float = COUPLED_Q,
                       steps: int | None = None, nu: float = NU_LU,
                       eps: float = EPS, nz: int = COUPLED_NZ,
                       sink: int = COUPLED_SINK, ramp: int = COUPLED_RAMP,
                       drag_seed_compensation: bool = False,
                       darcy_exact_integrator: bool | None = None):
    """全域均匀多孔 + 轴向周期 + 中心造气 / 两端抽气的耦合通道（P8 夹具）。

    ``darcy_exact_integrator=None`` 吃**当前生产缺省**（= 代数隐式解；
    翻默认的尝试已按预登记判据 G2 回退，见
    `` §6）。
    §34 归档的 `off`/`seed` 两腿读数（逐面交付 0.41…0.64 %、
    `dM_ring/dstep ≈ (3.3…4.2)e-4·β`、λR=25/off NaN@1268）全部测在**代数隐式解**
    上 ⇒ 缺省腿即归档腿；精确指数腿要显式传 `True`（另起一名，见 COUPLED_LEGS）。

    与 Gate A 的体力驱动管相对：这里**流由源驱动**（热解造气的抽象），
    连续性给出**与 Dc 无关**的定态判据。判据取**逐面差分**形式：
    `dF(j) = F(j+1) − F(j)` 必须等于本格源 `s_j·S_r`
    （`F(j) = Σ_i (i+½)·ρ u_z|_j`，`S_r = nr²/2`），并按**几何**（跑前定死、
    不看读数）排除两个源符号交替面 `j ∈ {a−1, nz−a−1}`。

    为什么不用绝对阶梯形式 `F(j)−F(0) = S_r·Q(j)`：λR=3 夹具开发腿实测它假报
    **17.1 %**，误差精确等于「一整格源」，且**只**出现在两个符号交替面处
    （其余 21 个面全部 ≤0.3 %）。机理 = 采样模板，不是守恒：控制体是
    「面 j−½ 到面 j+½」，而 `F(j)` 采在**格心**；源剖面是分段常数，其累积
    `Q(j)` 的折角正好落在符号交替的面上，折角两侧各差半格 ⇒ 交替面处
    格心读数把该格的源记到下一格去（实测：`F(6)−F(5) = 0` 而 `s_5 = −q`，
    `F(7)−F(6) = +q·S_r` 而 `s_6 = +q` ⇒ 延迟一格，两处同号、与 `s` 无关）。
    绝对阶梯形式让同一个错位沿 `Q` 的整个源段累积 ⇒ 读数随 j 漂移。
    差分形式只在折角处敏感，其余逐格精确 ⇒ 用它作 P8a。
    Dc 只决定达到该通量所需的**压差/ρ 梯度**，不决定通量本身 ⇒
    「每一行的源是否真的被轴向送出去」是 A22 的直接耦合探针，而不依赖
    任何开口面的自记帐（本夹具**没有开口面**）。
    每步按行重填 `drho`（strict 读后清零），cap 抬到不钳位。
    **源在 `ramp` 步内线性开闸**：只缓启动量瞬态；因 `Σ s = 0`，域质量守恒，
    不存在 V3 定压出口那种「充气量 ≫ 压头」的 secular 项（见模块 docstring
    「已否决夹具」）。定态步预算取 `max(动量 30τ, 6 个过站时间)`。
    差分误差按 `|s_j| = q` 归一（无量纲、与 j 无关），因此不吃
    `Q(j)` 在两端与中面过零的除法放大。
    """
    beta = eps * nu * darcy_lu
    if steps is None:
        steps = int(min(20000.0, max(steps_for(nr, beta, nu),
                                     6.0 * nz / (sink * q))))
    s = _build(nr, darcy_lu, nu=nu, eps=eps, accel=0.0, nz=nz,
               drag_seed_compensation=drag_seed_compensation,
               darcy_exact_integrator=darcy_exact_integrator, pyro_source=True)
    prof = source_pair(nz, sink, q)
    src = np.broadcast_to(prof[None, :], (nr, nz)).astype(np.float32).copy()
    Q = np.concatenate([[0.0], np.cumsum(prof)])              # Q(j), j=0..nz
    finite = True
    nan_step = steps
    for n in range(1, steps + 1):
        s.drho.from_numpy(src * np.float32(min(1.0, n / max(ramp, 1))))
        s.step()
        rho = s.rho.to_numpy()
        if not (np.isfinite(rho).all() and np.isfinite(s.v.to_numpy()).all()):
            finite = False
            nan_step = n
            break
    uz = s.v_raw.to_numpy()[:, :, 1]                       # (nr, nz)
    rho = s.rho.to_numpy()
    rw = np.arange(nr, dtype=np.float64) + 0.5
    S_r = float(rw.sum())                                  # = nr²/2
    flux = rw @ (rho * uz)                                 # 逐站质量通量 / (2π dx²)
    # P8a 判据 = 逐面差分：面 j（格 j 与格 j+1 之间，含周期回绕面）的
    # 通量增量必须恰等于本格源 `s_j·S_r`；按 |s_j| = q 归一 ⇒ 期望值 ±1。
    dflux = (np.roll(flux, -1) - flux) / (S_r * q)
    err = np.abs(dflux - prof / q)
    # 几何排除（跑前定死、不看读数）：两个源符号交替面——控制体取格心、
    # F 采在格心，折角处的源被记到下一格（详见 docstring）。仍单独上报。
    kink = np.array([sink - 1, nz - sink - 1])
    keep = np.ones(nz, dtype=bool)
    keep[kink] = False
    # 旧的绝对阶梯形式只作旁证上报（错位沿整个源段累积 ⇒ 假报 ~17 %）
    Qn = Q[1:nz] / (q * sink)
    abs_err = float(np.abs((flux[1:nz] - flux[0]) / (S_r * q * sink) - Qn).max())
    wts = rw / S_r
    return {"beta": beta, "darcy": darcy_lu, "finite": finite, "nan_step": nan_step,
            "sink": sink, "steps": steps, "q": q,
            "uz_profile": uz.mean(axis=0), "flux": flux,
            "delivery_max_err": float(err[keep].max()),
            "delivery_err": err, "delivery_ratios": dflux,
            "delivery_kink_err": err[kink], "delivery_abs_err": abs_err,
            "net_circ": float(flux[0] / (S_r * q * sink)),
            "rho_min": float(np.nanmin(rho)), "rho_max": float(np.nanmax(rho)),
            "rho_span": float(np.nanmax(rho) - np.nanmin(rho)),
            "rho_profile": rho.mean(axis=0),
            "M_ring": float(wts @ rho.mean(axis=1))}


def coupled(nr: int = 16, lamR: tuple[float, ...] = (1.0, 3.0, 10.0, 12.7, 25.0)):
    """P8：把 Darcy 全域判据从齐次管推到**源驱动（造气 + 抽气）的耦合通道**。

    预注册判据（跑前写死，跑后不改口；对应 §33 判决 1 的耦合定量确认）：
      P8a 健康带（λR≤3）逐面交付 = 连续性：保留面（全部 nz 个面去掉两个几何
          折角面）上 `|[F(j+1)−F(j)]/(S_r·q) − s_j/q|` 最大值 < 0.05
          （即单格源强度的 5 %，**与 Dc 无关**）⇒ 求解器把每一行的源按连续性送出。
      P8a′ 折角面单独上报（不设门）：`delivery_kink_err` 应≈1（= 一格源的采样
          错位，与 seed 钩子无关）；若它显著 <1 而保留面不动，说明错位机理判断有误。
      P8b 生产带（λR≈12.7）有限性：三条腿（off / seed / seed+expint）都必须有限
          （无 NaN）；
          否则记为「源驱动通道在 λR=12.7 也破」并对照 §32.5（该点 Gate A 齐次门是
          有限但失真，非 NaN）。
      P8c A22 的耦合签名 = **逐面交付误差 / ρ 场**随 seed 钩子移动：
          - 若 λR≥10 处 seed=off 的交付误差显著 > 健康带（源在某段被吞或被造）
            而 seed=on 改变它 ⇒ 与 Gate A
            「off=汇 / seed=源、皆不收敛」同族 ⇒ **坐实 A22 在耦合源场里同样失真
            流场**，§33 判决 1 的 ~10 % 流场污染从齐次指示量升级为耦合实测；
          - 若两腿交付误差都 ≈ 健康带水平 ⇒ 生产 λR=12.7 的耦合流场其实干净
            （源速太低、A22 不显形）⇒ §33 的失真档位被**下调**，park 对标读数安全。
      P8d ρ 极差随 β 单调：λR↑ ⇒ 同流量所需压差↑ ⇒ `ρ_max−ρ_min` 随 λR 单调增
          （趋势判据，非绝对值；`Σ s=0` 下 ρ 均值被质量守恒钉住，极差即压头）。
      P8e（ 新增，翻默认腿）`seed+expint` = 16 条生产 `dragSeedCompensation`
          配置在新缺省（精确指数时间积分）下的真实轨迹。**同一套 P8a/P8b/P8d 判据
          直接适用**（跑前定死，不给它单独放宽）：P8a 的逐面交付是**定态连续性**
          契约、与时间积分口径无关（两种映射同一个不动点 `u=F/β`），P8b 有限性是
          翻默认的唯一硬判据（代数腿在 λR=25 NaN 是 §34 归档事实 ⇒ 新腿必须不 NaN，
          否则 `darcyExactIntegrator` 翻默认判负）。
          额外上报（不设门）：`Δ交付 = |err_seed+expint − err_seed|`、
          `ΔM = M_ring(seed+expint) − M_ring(seed)` = **纯时间积分差**，与 P8c 的
          A22（速度口径）差正交——归档 §34 的 `dM_ring/dstep ∝ β` 测在代数腿上，
          新腿若把该斜率打到地板以下，就是「换力形式必测一步实际映射」的兑现。
      附带读数（不设门，只作旁证）：`net_circ` = 全域净通量 / 峰值，周期性要求
          它为常数模且应随步数衰减到 ≪1；`M_ring` 应恒为 1（`Σ s=0` 的质量账）；
          `delivery_abs_err` = 被否决的绝对阶梯形式（错位沿源段累积，λR=3 实测 17 %）。
    """
    nz, a = COUPLED_NZ, COUPLED_SINK
    print(f"== coupled 对称源对通道 nr={nr} nz={nz}（中心造气 {nz - 2 * a} 行 / "
          f"两端抽气各 {a} 行）q={COUPLED_Q:.1e} 周期 z、无开口面")
    print(f"   oracle: [F(j+1)−F(j)]/(S_r·q) = s_j/q = ±1（逐面差分，与 Dc 无关）；"
          f"排除折角面 j∈{{{a - 1},{nz - a - 1}}}（几何定死）")
    drho_span = {name: [] for name, _, _ in COUPLED_LEGS}   # (λR, ρ_max−ρ_min)，P8d 用
    last = {name: None for name, _, _ in COUPLED_LEGS}      # 逐腿缓存，P8e 用作差
    for x in lamR:
        darcy = beta_for(x, nr) / (EPS * NU_LU)
        line = [f"λR={x:5.1f} β={beta_for(x, nr):.2e}"]
        for name, seed, expint in COUPLED_LEGS:
            o = run_source_channel(nr, darcy, drag_seed_compensation=seed,
                                   darcy_exact_integrator=expint)
            last[name] = o if o["finite"] else None
            if o["finite"]:
                line.append(f"{name}:交付误差={100 * o['delivery_max_err']:5.2f}% "
                            f"折角={100 * o['delivery_kink_err'].max():4.1f}% "
                            f"净环流={o['net_circ']:+.3f} "
                            f"ρ[{o['rho_min']:.3f},{o['rho_max']:.3f}] "
                            f"M={o['M_ring']:.4f} n={o['steps']}")
                drho_span[name].append((x, o["rho_span"]))
                if x == lamR[0]:
                    print("   [基准腿逐面交付残差 "
                          f"{name}] " + " ".join(f"{v:+.3f}" for v in o["delivery_ratios"]))
            else:
                line.append(f"{name}:NaN@{o['nan_step']}")
                drho_span[name].append((x, None))
        # P8e：纯时间积分差（seed 腿 vs seed+expint 腿，同速度口径）
        if last["seed"] is not None and last["seed+expint"] is not None:
            d_del = abs(last["seed+expint"]["delivery_max_err"]
                        - last["seed"]["delivery_max_err"])
            d_m = last["seed+expint"]["M_ring"] - last["seed"]["M_ring"]
            line.append(f"P8e Δ交付={100 * d_del:5.2f}% ΔM={d_m:+.2e}")
        print("  " + " | ".join(line))
    # P8d：ρ 极差随 λR 单调（NaN 点跳过；剩下一旦有非单调即报，不改口）
    for name, _, _ in COUPLED_LEGS:
        pts = [(x, d) for x, d in drho_span[name] if d is not None]
        mono = all(pts[i][1] < pts[i + 1][1] for i in range(len(pts) - 1))
        print(f"  P8d {name:>11}: (ρ_max−ρ_min) 随 λR 单调增 = {mono}  "
              + " ".join(f"λR={x:g}:{d:.2e}" for x, d in pts))


# ---------------------------------------------------------------------------
# Gate C（P9）：源驱动通道 + 孔隙气温度场
# ---------------------------------------------------------------------------

def dipole_target(nr: int, amp: float = DIPOLE_AMP) -> np.ndarray:
    """(nr,) 径向温度偶极 ψ：余弦形、内半热外半冷，且**环权重零** `Σ r_i ψ_i = 0`。

    环权重零是两件事的前提：① 域的总焓 `Σ r φ` 的基准值不被初始条件扰动 ⇒
    P9b 的漂移读数全归输运账；② 维持它所需的源 `σ = L[ψ]` 自动满足
    `Σ r σ = 0`（见 `source_from_profile` 的壁面零梯度闭合），于是纯导热的
    稳态解**存在**（绝热壁 + 净零源是圆柱 FV 的可解性条件）。
    幅值 `amp` 取小（2e-4 归一化 ≈ 0.4 K）让「偏离 oracle」始终线性归因于
    输运机制，而不是温度依赖的物性（本夹具 D 为 CONSTANT，本就不依赖 T）。
    """
    r = np.arange(nr, dtype=np.float64) + 0.5
    psi = amp * np.cos(np.pi * r / nr)
    return psi - (r @ psi) / r.sum()


def source_from_profile(nr: int, psi: np.ndarray, d_lu: float) -> np.ndarray:
    """稳态圆柱 FV 反演：给定 z-均匀径向剖面 ψ，求维持它所需的每步源 σ。

    本求解器的径向标量输运 = 逐链接精确交换闭合（mode zoo 删除后的唯一行为），
    它把每个径向面 (i+½) 的净交换**强制**为目标物理通量
        F_{i+½} = −d_lu·r_{i+½}·(φ_{i+1} − φ_i) + u_r,face·r_{i+½}·φ_face
    （`_flow.py` 2257-2262 注释）。**无流腿**取 u_r≡0 ⇒ 稳态余额
        σ_i = (F_{i+½} − F_{i−½}) / r_i,   F_{−½} = 0（轴面半径 = 0）
    壁面取 ψ_{nr} := ψ_{nr−1}（零梯度）⇒ `Σ_i r_i σ_i = F_{nr−½} = 0` **精确**，
    即环权重零源 ↔ 绝热壁可解性条件。

    这条构造是**自洽的**（σ 由 ψ 与算子本身给出），所以 P9a 判的不是
    「连续极限对不对」而是「闭式反演 + 内核闭合 + 源口径三者是否同一把尺子」——
    若 seed 腿在 P9a 上偏出 >2 %，那是**仪器发现**（登记，不改门）。
    注意 σ ∝ d_lu：把 d_lu 改大即等比放大源，剖面不变。
    """
    r = np.arange(nr, dtype=np.float64) + 0.5
    r_face = np.arange(1, nr + 1, dtype=np.float64)      # 面 (i+½) 半径 = i+1
    dphi = np.append(np.diff(psi), 0.0)                  # 壁面零梯度
    F = -d_lu * r_face * dphi
    F_prev = np.concatenate([[0.0], F[:-1]])             # 面 (i−½)；轴面 = 0
    return (F - F_prev) / r


def run_radial_heat_dipole(nr: int, darcy_lu: float, *, q: float = COUPLED_Q,
                           steps: int | None = None, nu: float = NU_LU,
                           eps: float = EPS, nz: int = COUPLED_NZ,
                           sink: int = COUPLED_SINK, ramp: int = COUPLED_RAMP,
                           flow: bool = True, amp: float = DIPOLE_AMP,
                           tf_d_lu: float = TF_D_LU,
                           drag_seed_compensation: bool = False,
                           darcy_exact_integrator: bool | None = None):
    """P9 夹具：Gate B 的对称源对通道 + 径向热偶极的维持源 σ（无反应、无辐射）。

    与 Gate B 唯一的差别是 `isThermal=True` 与每步重填 `TF_dS = σ`（strict 读后
    清零，与 `drho` 同一订源口径；`Δφ = dS` 每步精确——TF 碰撞走 ρ-盲的强度形式
    `H_out[q] += r·invar·dS`，见 `_collision.bgk_collide_D2Q5_axial`）。

    为什么判据必须这样搭（两支设计死路，写下来免得被当判据改动）：
      D1 **逐面焓交付**（Gate B 的 P8a 形状）在均匀温度下**退化**：无流时
         Σ_q g 的轴向净交换恒 0，任何 BC 都「交付完美」⇒ 无识别力。
      D2 **环积分焓预算**对**内部**假径向流**免疫**：`u_r ∝ 1/r` 使 `r·u_r`
         跨面为常数、轴/壁端面项相消 ⇒ 它抓得住造/灭质量（A11/A17 族），
         抓不住 A22 的形状污染。⇒ A22 的热签名只能读**剖面差**（P9d），
         守恒只能读预算（P9b），两件事不能合并成一条门。
    生产对应：park §29.8 的固相径向 ΔT（−25.6 K vs OF −13.7 K）里有多少是
    孔隙气假径流带进来的 ⇒ 本腿给归一化幅度。

    上报量：`profile_dev` = max_i<nr−1 |⟨φ⟩_z − (T0+ψ)|/amp（有流腿含**物理**径流
    平流，非纯 A22）；`a22_dev` 由 `coupled_thermal` 用 off/seed 两腿现场作差；
    `H_drift` = (环加权平均 φ − T0)/amp（P9b）；`ur_profile` = ⟨u_r⟩_z（机理读出）。

    夹具开发读数（，nr=12/200 步，无流腿；**判据定稿前**的构造事实，
    不是判据改动）：内部行 `⟨φ⟩_z − T0` 与 ψ 吻合到 1e-6 绝对量（= 3e-3·amp，
    f32 读数地板），**但壁行 i=nr−1 精确等于 i=nr−2 的拷贝** —— 径向 `bc_TF`
    设成 `zeroGradient` 后，`apply_scalar_BC` 面 1 每步把壁行盖章成邻格值，
    该行的 ψ 值不可能维持（差 = ψ_{nr−2}−ψ_{nr−1} ≈ 0.07·amp）。⇒ P9a 只判
    **内部行 i<nr−1**，壁行单列为 `wall_stamp_dev`（期望 = 该跳变量级，不设门）。
    同一事实也是 §29 撤回的「TS 不变量残差 98.5 % 落在壁行」的同族表现。
    """
    psi = dipole_target(nr, amp)
    sig = source_from_profile(nr, psi, tf_d_lu)
    beta = eps * nu * darcy_lu
    if steps is None:
        # 三档取最大：动量松弛（30τ）、过站 6 次、**热**径向扩散 30τ_h
        # （τ_h = 1/(d_lu·(j1/nr)²)；d_lu=0.2、nr=16 ⇒ τ_h≈221 步 ⇒ 6600 步）
        cands = [30.0 / (tf_d_lu * (J1 / nr) ** 2)]
        if flow:
            cands += [steps_for(nr, beta, nu), 6.0 * nz / (sink * q)]
        steps = int(min(20000.0, max(cands)))
    s = _build(nr, darcy_lu, nu=nu, eps=eps, accel=0.0, nz=nz,
               drag_seed_compensation=drag_seed_compensation,
               darcy_exact_integrator=darcy_exact_integrator,
               pyro_source=flow, tf_profile=psi, tf_d_lu=tf_d_lu)
    src = np.broadcast_to(sig[:, None], (nr, nz)).astype(np.float32).copy()
    prof = source_pair(nz, sink, q)
    drho_src = np.broadcast_to(prof[None, :], (nr, nz)).astype(np.float32).copy()
    rw = np.arange(nr, dtype=np.float64) + 0.5
    S_r = float(rw.sum())
    H_hist: list[float] = []
    finite, nan_step = True, steps
    for n in range(1, steps + 1):
        g = min(1.0, n / max(ramp, 1))
        s.TF_dS.from_numpy(src)
        if flow:
            s.drho.from_numpy(drho_src * np.float32(g))
        s.step()
        phi = s.TF_S.to_numpy()
        rho = s.rho.to_numpy()
        if not (np.isfinite(phi).all() and np.isfinite(rho).all()
                and np.isfinite(s.v.to_numpy()).all()):
            finite, nan_step = False, n
            break
        if n % 200 == 0 or n == steps:
            H_hist.append(float(rw @ phi.mean(axis=1)) / S_r)
    phi = s.TF_S.to_numpy()
    uz = s.v_raw.to_numpy()[:, :, 1]
    rho = s.rho.to_numpy()
    phi_bar = phi.mean(axis=1)                            # ⟨φ⟩_z, (nr,)
    dev = phi_bar - (T0_NORM + psi)
    H_mean = float(rw @ phi_bar / S_r)
    dH = np.diff(H_hist) / 200.0 if len(H_hist) > 1 else np.zeros(1)
    return {"beta": beta, "darcy": darcy_lu, "flow": flow, "finite": finite,
            "nan_step": nan_step, "steps": steps, "amp": amp,
            "psi": psi, "sigma_max": float(np.abs(sig).max()),
            "phi_bar": phi_bar, "dev_profile": dev,
            "profile_dev": float(np.abs(dev[:nr - 1]).max() / amp),
            "wall_stamp_dev": float(abs(dev[-1]) / amp),
            "H_mean": H_mean, "H_drift": (H_mean - T0_NORM) / amp,
            "dH_dstep_max": float(np.abs(dH).max() / amp),   # 单位 = amp/步
            "ur_profile": s.v.to_numpy()[:, :, 0].mean(axis=1),
            "uz_profile": uz.mean(axis=0),
            "phi_field": phi, "rho_span": float(rho.max() - rho.min()),
            "rho_max": float(rho.max())}


def coupled_thermal(nr: int = 16,
                    lamR: tuple[float, ...] = (1.0, 3.0, 12.7, 25.0)):
    """P9：热耦合源通道的 Darcy 全域门（Gate C）。预注册判据（跑前写死）。

    夹具 = `run_radial_heat_dipole`：Gate B 的对称源对通道（造气/抽气、周期 z、
    无开口面）+ 每步维持一个**环权重零**的径向温度偶极所需的源 σ。腿 = 每个 λR
    跑 `COUPLED_LEGS` 三条（off / seed 钉在**代数隐式解**上 = §35 归档口径；
    seed+expint = 新生产缺省）；另跑一条**无流**（q=0、accel=0）纯导后腿。
    纯导后腿 `darcy=0` ⇒ β=0，两种时间积分映射同到 O(β)（`A_pade(0)=A_exp(0)=1`）
    ⇒ 该腿与口径无关，吃缺省即可。

      P9a 仪器自洽（纯导后腿 = 离散圆柱 FV oracle）：
          `max_i<nr−1 |⟨φ⟩_z − (T0+ψ)| / amp < 0.02`。这一腿 u≡0 ⇒ 唯一算子是
          闭合的扩散通量，偏差只可能是①σ 口径（Δφ=dS 还是 dS/ρ）②壁/轴端面记账
          ③播种时序。壁行 i=nr−1 因径向 `bc_TF=zeroGradient` 每步被盖章成邻格拷贝
          ⇒ 按构造排除、单列 `wall_stamp_dev` 上报（夹具开发读数已核实，见
          `run_radial_heat_dipole` docstring）。
          ⚠ 若 **seed 腿**在这条上偏出 >2 % 而 off 腿通过（或反之），那是**仪器
          发现**（闭合与钩子相互作用），登记为新台账，**不改门、不改判据**。
      P9b 焓守恒（全部有流腿）：`|H_mean − T0_NORM| / amp < 0.10`，其中
          `H_mean = Σ_i r_i ⟨φ⟩_z / Σ r_i`。理由：σ 环权重零 + 轴面零通量 +
          壁面 zeroGradient + z 周期 ⇒ `Σ r φ` 的解析变化率恒 0；任何非零漂移
          = A11/A17 族的新漏账。容差地板 = f32 随机行走估计
          `sqrt(steps)·eps32·T0 / amp ≈ 0.02`（nr=16、2e4 步）⇒ 0.10 在其上 5 倍。
          同时上报逐步斜率 `dH_dstep_max`（与 §34 的 `dM_ring/dstep ∝ β` 同族对照）。
      P9c 有限性：全 λR × 三条腿 `TF_S/rho/v` 全程有限。若某点 NaN ⇒ 按
          Gate B 的 P8b 同一处分：先查该 λR 的 P8b 是否也红（= 流动本身破），
          再查是否只在开热后破（= 热耦合破）。
      P9d A22 的**热**签名 = `max_i<nr−1 |⟨φ⟩_z,off − ⟨φ⟩_z,seed| / amp`。判决档
          （跑前定死）：
            < 0.05 ⇒ 二阶（park §29.8 的径向 ΔT 缺口中 A22 可忽略，维持 §34 档位）
            ≥ 0.20 ⇒ 一阶（A22 修复优先级从「流场幅值」升到「多物理场温度」，
                      并给 §29.8 的 −25.6/−13.7 K 差一个定量流场贡献项）
            两者之间 ⇒ 同量级，登记为「需生产腿折算」，不下结论。
          ⚠ 该定义**只在 off/seed 两条代数腿之间取**（两条腿同一个时间积分口径 ⇒
          差纯粹是速度口径）。 缺省翻转后若把它接到 expint 腿上，
          读到的就是「速度口径 + 时间口径」的混合差，§35 的档位不可比。
      P9e（ 新增）**纯时间积分的热签名** =
          `max_i<nr−1 |⟨φ⟩_z,seed+expint − ⟨φ⟩_z,seed| / amp`（同速度口径、
          只差时间积分）。不设判决档：它是翻默认对归档 §35 读数的**账面影响量**，
          新缺省腿自身的 P9a/P9b/P9c 三条硬门（剖面 / 焓守恒 / 有限性）才是判据。
          ⚠ `profile_dev`（有流腿 vs 纯导 oracle）**不是** A22 度量：它含
          **物理**径流平流（造气外排）。A22 只由 off−seed 差给出。
      附带读数（不设门）：`ur_profile` = ⟨u_r⟩_z，两腿之差 `Δu_r` = A22 假径流的
          **成因侧**幅度（热签名是效应侧，两者一起才判「小效应是速度真的小、
          还是平流本就被扩散压住」）；`sigma_max`（源强度）、`rho_span`（P8d 压头旁证）。
    """
    nz, a = COUPLED_NZ, COUPLED_SINK
    print(f"== coupled_thermal 热偶极源通道 nr={nr} nz={nz} d_lu={TF_D_LU} "
          f"amp={DIPOLE_AMP:.1e} T0={T0_NORM}")
    base = run_radial_heat_dipole(nr, 0.0, flow=False)
    verdict_a = base["profile_dev"] < 0.02
    print(f"  P9a 纯导热腿(无流): 剖面偏差={100 * base['profile_dev']:5.2f}% "
          f"(<2%)={'PASS' if verdict_a else 'FAIL'}  焓漂={base['H_drift']:+.3f}·amp "
          f"壁行盖章={100 * base['wall_stamp_dev']:5.2f}% "
          f"σ_max={base['sigma_max']:.2e} n={base['steps']}")
    if not np.isfinite(base["phi_bar"]).all():
        print("  P9a 腿出现非有限值 ⇒ 夹具/播种本身坏，后续判据作废")
        return
    prof = {name: {} for name, _, _ in COUPLED_LEGS}
    for x in lamR:
        darcy = beta_for(x, nr) / (EPS * NU_LU)
        line = [f"λR={x:5.1f} β={beta_for(x, nr):.2e}"]
        for name, seed, expint in COUPLED_LEGS:
            o = run_radial_heat_dipole(nr, darcy, drag_seed_compensation=seed,
                                       darcy_exact_integrator=expint)
            prof[name][x] = o
            if o["finite"]:
                line.append(f"{name}:焓漂={o['H_drift']:+6.3f} 斜率={o['dH_dstep_max']:.1e} "
                            f"vs oracle={100 * o['profile_dev']:6.2f}% "
                            f"|u_r|max={100 * np.abs(o['ur_profile']).max():5.3f}% "
                            f"ρ[{o['rho_max']:.3f}] n={o['steps']}")
            else:
                line.append(f"{name}:NaN@{o['nan_step']}")
        # P9d = A22（速度口径）；P9e = 时间积分口径。两把尺子各自同口径取差。
        for pair, tag in ((("off", "seed"), "P9d 热签名"),
                          (("seed", "seed+expint"), "P9e Δ时间积分")):
            n1, n2 = pair
            both = [prof[n][x]["finite"] for n in (n1, n2)]
            if all(both):
                o1, o2 = prof[n1][x], prof[n2][x]
                a22 = float(np.abs(o1["dev_profile"][:nr - 1]
                                   - o2["dev_profile"][:nr - 1]).max() / DIPOLE_AMP)
                dur = float(np.abs(o1["ur_profile"] - o2["ur_profile"]).max())
                tail = (f" → {'二阶' if a22 < 0.05 else '一阶' if a22 >= 0.20 else '同量级'}"
                        if tag.startswith("P9d") else "")
                line.append(f"{tag}={100 * a22:6.2f}%{tail}  Δ|u_r|={dur:.2e}")
            else:
                line.append(f"{tag}=— (finite={both})")
        print("  " + " | ".join(line))
    # P9b/P9c 汇总
    bad_b = [(x, n, prof[n][x]["H_drift"]) for x in lamR for n, _, _ in COUPLED_LEGS
             if prof[n][x]["finite"] and abs(prof[n][x]["H_drift"]) >= 0.10]
    bad_c = [(x, n, prof[n][x]["nan_step"]) for x in lamR for n, _, _ in COUPLED_LEGS
             if not prof[n][x]["finite"]]
    print("  P9b 焓守恒 |H−T0|/amp<0.10: "
          + ("PASS" if not bad_b else "FAIL " + " ".join(f"λR={x:g}/{n}:{d:+.3f}" for x, n, d in bad_b)))
    print("  P9c 有限性: " + ("PASS" if not bad_c else "NaN " + " ".join(f"λR={x:g}/{n}@{k}" for x, n, k in bad_c)))


def main() -> int:
    args = sys.argv[1:]
    mode = args[0] if args else ""
    # 与 tests/conftest.py 同一初始化（arch/cpu_max_num_threads），保证判据台
    # 与 pytest 门的轨迹逐位可比。
    ti.init(arch=ti.cpu, cpu_max_num_threads=1, offline_cache=True)
    if mode == "sweep":
        nr = int(args[args.index("--nr") + 1]) if "--nr" in args else 16
        sweep(nr)
    elif mode == "limits":
        limits()
    elif mode == "edge":
        nr = int(args[args.index("--nr") + 1]) if "--nr" in args else 16
        edge(nr)
    elif mode == "hooks":
        nr = int(args[args.index("--nr") + 1]) if "--nr" in args else 16
        hooks(nr)
    elif mode == "drift":
        nr = int(args[args.index("--nr") + 1]) if "--nr" in args else 16
        drift(nr)
    elif mode == "units":
        units()
    elif mode == "coupled":
        nr = int(args[args.index("--nr") + 1]) if "--nr" in args else 16
        coupled(nr)
    elif mode == "coupled_thermal":
        nr = int(args[args.index("--nr") + 1]) if "--nr" in args else 16
        coupled_thermal(nr)
    else:
        print(__doc__)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
