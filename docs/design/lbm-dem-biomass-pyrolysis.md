# LBM-DEM 生物质热解：颗粒内模型与耦合路线

> 状态：设计说明（2026-11-30）。本文件回答「做什么、按什么顺序、接口长什么样、怎么判收」，
> 不下判决、不记录一次性读数（读数按 R68 进 `tests/docs/experiments/`）。
> 适用对象：`src/LBM/DPM` 的颗粒热化学扩展。规则约束：R09（不加依赖）、R10/R12（kernel 纪律）、
> R16（响亮失败）、R18（≤500 行）、R19（常量带单位）、R26（热源符号）、R32（守恒账）、R71/R73（文档分层与路径）。

## 0 结论（下游可直接消费）

1. **本仓不缺「LBM-DEM」，缺的是颗粒内热化学与床层闭合。** LBM 三格式、点颗粒 DPM（曳力/重力/
   Brownian/DRW/壁面/双向动量记账）、Park 化学框架与单颗粒 macro-TGA 基准都已存在；要做的是给 DPM
   颗粒补「温度 + 固相组分」，并把颗粒内传热-反应用子网格模型表示。
2. **不能把 LBM-DEM 当 DNS 卖。** 全解析 PR-DNS 的成本随 `(D/dx)^3` 增长，只能算几十到几百个颗粒；
   床层级必须用「未解析点颗粒 + 曳力/传热闭合」[10]。本仓 DPM 正是未解析点颗粒，方向一致。
3. **mm 级颗粒必须非等温。** `Bi = hR/k_p` 在 `R ≥ 1 mm`、`h ≥ 300 W/(m²K)` 时已 ≥ 2（§2）；等温 0D
   在热厚颗粒上把转化时间算短（Lu 等 2021 报告：相对 PRS 过估颗粒温度最多 130 K、低估转化时间 30 s）[6]。
4. **路线：P0 离线 1D → P1 在线批量 1D（参考实现）→ P2 修正 0D 查表（生产）→ P3 床层闭合/3D 接线 →
   P4 接触力学。** P0 只新增纯 Python 模块；P1 才碰 DPM；P3/P4 才动内核与 3D。
5. **代理先做「修正因子查表」，不要一上来上神经网络。** 修正因子对 `(Bi, X, T)` 光滑，三维表 +
   三线性插值即可，可检查、可复现、无新依赖；只有表误差 > 5% 才升级到 NumPy MLP。
6. **可行性有量级证据。** 批量 1D（1e4 颗粒 × 32 层）一次更新在本机约 0.14 s（NumPy 2.1.3、单线程、
   2026-11-30，`scripts/experiments/particle1d_feasibility_bench.py`）；按 100 步更新一次摊到每个 LBM 步
   约 1.4 ms。真实模型（更多反应、物种簿记）按 2–3 倍预留。

## 1 先把「LBM-DEM」的分辨率说清楚

LBM-DEM 是一族耦合方法，不是一个分辨率承诺。按 Ström 等 2024 的分档[10]：

| 档位 | 网格/颗粒直径 | 曳力与传热 | 本仓对应 | 可算颗粒数 | 用途 |
|---|---|---|---|---|---|
| PR-DNS（全解析） | `dx ≪ d_p`（约 1/10） | 直接积分表面力，无经验闭合 | 无（单颗粒用 `solid` 网格解析代替） | 10¹–10² | 单颗粒机理、闭合标定 |
| 半解析 | `dx ~ d_p/3` | 部分闭合 | 无 | 10²–10³ | 小簇/固定床 |
| 未解析点颗粒 | `dx ≥ d_p` | 曳力/传热闭合（Schiller–Naumann、Ranz–Marshall、床层修正） | **DPM（现状）** | 10⁴–10⁶ | 床层/反应器 |

结论：目标若是「床层产率」，就必须接受未解析点颗粒；此时**颗粒内温度梯度不能由网格解析**，只能由
子网格颗粒模型或代理提供。这就是本设计要补的那一块。

## 2 为什么 0D 等温不够：量级判据

木材量级：`k_p ≈ 0.15 W/(m·K)`、`ρ_s ≈ 630 kg/m³`、`c_p ≈ 1500 J/(kg·K)` ⇒ `α = k/(ρc_p) ≈ 1.6e-7 m²/s`。

| 半径 `R` | `Bi`（h=100） | `Bi`（h=300） | `Bi`（h=700） | `τ_c = R²/α` |
|---|---|---|---|---|
| 0.25 mm | 0.17 | 0.50 | 1.17 | 0.4 s |
| 1 mm | 0.67 | 2.0 | 4.7 | 6.3 s |
| 2.5 mm | 1.7 | 5.0 | 11.7 | 39 s |
| 5 mm | 3.3 | 10.0 | 23.3 | 158 s |

判读：

- `Bi < 0.1` 才真正等温；本表里只有 `R ≤ 0.25 mm` 且 `h ≈ 100` 才接近。生物质热解颗粒通常在
  1–10 mm，`Bi` 为 O(1)–O(10)。
- 当 `τ_c` 与热解时间同量级（mm 级颗粒在 700–900 K 下为数十秒到数分钟），颗粒内会出现干燥锋/
  热解锋；Park 等 2010 的 25.4 mm 干木球实验里，中心温度出现两个相继热事件[1]，正是这个机制。
- 因此：**`R ≥ 1 mm` 用分层模型；`R ≤ 0.25 mm` 可退回 0D**。0D 可以作为「快但偏」的对照腿保留，
  不能作为唯一的颗粒内模型。

## 3 文献证据（结论 + 可复用点）

| # | 文献 | 方法 | 对本设计的作用 |
|---|---|---|---|
| [1] | Park, Atreya & Baum 2010 | 25.4 mm 干木球、管式炉六温度档 633–879 K（论文标称 638–879 K；仓内最低档按实测 633 K 记录）macro-TGA，中心/表面温度 + 失重 | 本仓已有的唯一实验基准；中心温度双事件是 1D 模型的硬判据 |
| [2] | Thunman 等 2002 | 一维颗粒模型（球/有限圆柱/长方体）：内温度梯度、挥发分释放、收缩/膨胀 | 1D 模型的方程与边界来源；形状可扩展 |
| [3] | Di Blasi 2008 | 木材/生物质热解建模综述 | 动力学与传热耦合的取舍依据 |
| [4] | Li, Thunman & Ström 2020 | 快速求解颗粒模型（fast-solving particle model） | 若 1D 在线太贵，这是「降阶但不查表」的中间方案 |
| [5] | Luo 等 2023 | 用 1D 结果训练修正系数，把热厚颗粒从 1D 降到 corrected 0D；ANN 学修正系数 | **P2 的直接方法论来源**：修正因子结构优于「黑箱端到端」 |
| [6] | Lu 等 2021 (CEJ) | ANN 回归颗粒解析解，给 0D 提供颗粒内模型；耦合 MFiX | 证明「离线高保真 + 在线轻量」可行；给出等温 0D 的偏差量级 |
| [7] | Lu 等 2022 (CES) | MFiX 多尺度生物质快速热解综述 | 多尺度耦合的工程约束清单 |
| [8] | Lu 等 2021 (CEJ, glued-sphere) | glued-sphere CFD-DEM + 3D 颗粒内模型 | **反面参照**：3D 颗粒内模型成本极高，不作为首选 |
| [9] | Lu 等 2020 (CES) | PRS 与粗粒化 CFD-DEM 耦合 | 离线/在线分工的先例 |
| [10] | Ström, Luo & Xiong 2024 | 不同分辨率下颗粒-流体耦合的综述（热化学转化） | 分辨率谱系与闭合需求的权威表述 |
| [11] | Fei 等 2023 (JFM) | LBM-DEM 气液固耦合 | LBM-DEM 直接耦合的实现参照（本仓不走这条线，但要能解释为什么） |
| [12] | Cundall & Strack 1979 | DEM 软球接触模型原始文献 | P4 的算法基线 |
| [13] | Wang, Luo & Fan 2020 | CFD-DEM + 热化学子模型，气化验证与敏感性 | 子模型清单与验证口径 |
| [14] | Qi & Wright 2020 | DEM 模拟双螺旋反应器快速热解 | 颗粒尺度热解 + 反应器尺度的工程案例 |
| [15] | Fan 等 2024 | LBM/CFD-DEM 非球形颗粒输运与堆积综述 | P4 非球形的现状 |

关键判断：

- **1D 是「真值」，不是「产品」。** [5][6] 的共同结构是：离线用 1D/PRS 生成响应，在线用轻量模型；
  没有谁把 1D 直接塞进每个颗粒的每个时间步。
- **修正因子 > 黑箱。** [5] 的 corrected 0D 保留了 0D 的物理骨架（质量/能量守恒、Arrhenius），只让
  代理学「内部梯度造成的倍率」。这给在线模型结构性的守恒与正性保证，也更容易外推审计。
- **3D 颗粒内模型不划算。** [8] 用 glued-sphere 做 3D 颗粒内解，成本高；本仓更不该在 Python 层做。

## 4 本仓现状与缺口

### 4.1 已有能力（路径均为现行代码）

| 能力 | 现状 | 位置 |
|---|---|---|
| LBM 流体 2D/3D/ax | 完整 | `src/LBM/LBM2D`、`src/LBM/LBM3D`、`src/LBM/LBM_ax` |
| 点颗粒 DPM（曳力/重力/Brownian/DRW/壁面/双向动量） | 2D 完整，3D 仅 Python API | `src/LBM/DPM/_base.py`、`_dpm2d.py`、`_dpm3d.py` |
| DPM 配置与 runner 接线 | `dpmModel` 段 + after-steady/with-flow + checkpoint 侧车 | `src/LBM/config/_dpm_loader.py`、`src/LBM/run/runner.py` |
| 化学框架（Arrhenius LUT、mass-based、FIX 固相） | 完整 | `src/LBM/common/_reaction_base.py`、`src/LBM/LBM2D/_step_sources.py` |
| 单颗粒 macro-TGA（Eulerian，2D/3D/ax） | 完整，含 ax 球算例与参考数据 | `configs/park_macro_ax_m3_688_asphere_dry_ofgeom_h300_ofalign_kt.yaml`、`data/reference/park_macro_tga/` |
| 单颗粒实验基准 | 六个温度档（633/688/736/783/831/879 K） | `data/reference/park_macro_tga/` |
| DPM 门 | Stokes 终端速度 + 双向耦合 + checkpoint + 配置 | `tests/dpm/` |

### 4.2 缺口

| 缺口 | 影响 | 阻塞阶段 | 严重度 |
|---|---|---|---|
| 颗粒无温度、无固相组分 | 无法做热解/干燥/挥发分 | P1 | 高 |
| 无颗粒内传热 | 热厚颗粒的时间尺度错 | P0/P1 | 高 |
| 无挥发分注入通道 | 颗粒失重无法进入气相 | P1 | 高 |
| 无局部空隙率与床层曳力闭合 | 密相床用单颗粒曳力会系统性错 | P3 | 高（床层场景） |
| 无接触力学/旋转 | 颗粒堆积、碰撞、混合缺失 | P4 | 中（取决于研究问题） |
| 3D DPM 未接 YAML | 3D 床层不可配置 | P3 | 中 |
| 无颗粒收缩 | `d_p`、`Bi`、曳力都随时间变 | P1b | 低 |

## 5 方案比较与选择

成本以「DPM + 等温 0D」为 1×；人日为量级估算（假设 1 名熟悉本仓的开发者），不是承诺。

| 方案 | 颗粒内精度 | 相对成本 | 实现风险 | 人日 | 改内核 |
|---|---|---|---|---|---|
| A 现状：`solid` 网格解析单颗粒 | 高（但只能单个/固定颗粒） | 极高/颗粒 | 低（已有） | 0 | 否 |
| B DPM + 等温 0D | 低（`Bi>1` 失效，偏快） | 1× | 低 | 3–5 | 小 |
| C DPM + 逐颗粒批量 1D | 高（≈PRS 的中心/转化率） | ~100× | 中 | 12–18 | 中 |
| D DPM + 修正 0D 查表（P2） | 接近 C（目标 ≤3 K / ≤2% X） | 3–8× | 中 | 10–14（含 C 的数据） | 中 |
| E DPM + 接触力学（Hertz–Mindlin） | 水动力保真，热化学不变 | — | 高 | 20–30 | 大 |

选择：**先 C 后 D，B 只作为接线阶段的临时腿**。理由：

- 没有 C 就没有在线真值，D 的误差无法归因（表不准还是耦合错）。
- C 的批量实现可离线复用（P0 与 P1 共享方程与动力学），不会因「最终上代理」而白写。
- E 的数值风险最高（LBM `dt` 与接触 `dt` 不同量级），且回答的是水动力问题，不该被它绑架工期。

## 6 推荐路线

每阶段都有可执行的退出判据（§9），不通过不进入下一阶段。

### P0 离线 1D 球对称颗粒模型（纯 NumPy，不改求解器）

- 目标：给定 `T_g(t)`、`h(t)`、`T_wall(t)`，解出 `T(r,t)`、固相组分 `ρ_i(r,t)`、失重、挥发分。
- 交付：`particle1d` 包（§7.1）、Park 六温度档的对比脚本与报告、可行性 bench。
- 退出：解析导热 ≤1%、空间收敛二阶（1.9–2.1）、能量/质量账 ≤1e-6，Park 中心峰 ≤20 K（腿 A：等温包络）、
  `t_90` ≤15 % 与产率 ≤10 %（腿 B：实测表面回放）。**两条腿的边界条件不可互换**，见 §9。
- 关键决策：**无量纲径向坐标 `ξ = r/R(t)`**。所有颗粒共用同一套 `ξ` 网格，多分散与收缩只改系数，
  批量求解不需要为每个 `d_p` 重建矩阵。

### P1 在线批量 1D（2D DPM，参考实现）

- 目标：DPM 颗粒带热状态；气相 ↔ 颗粒传热/传质双向耦合；2D 可跑。
- 交付：`DPMThermalMixin`（§7.3）、`dpmModel.thermal` 配置、单颗粒验证算例、账本诊断。
- 顺序：**P1a 先接管道**（等温 0D 走通 gather/deposit/账本）→ **P1b 换批量 1D**。管道与物理分开验收，
  避免「一次改两件事」。
- 退出：单颗粒 `T_p(t)` ≤2%（对集总解析）、耦合能量账 ≤1%、质量账 ≤1e-6、`updateEvery` 无关性
  ≤1 K、`thermal.enabled: false` 与基线逐位一致。
- 明确不做：3D 接线、空隙率、接触。

### P2 修正 0D 查表（生产路径）

- 目标：用 P1 的 1D 结果生成 `(Bi, X, T/T_ref) → f_r` 表；在线用 0D + 修正因子。
- 交付：修正表文件 data/surrogate/park2010_m3_corr.npz（纯文本路径：尚未生成，落地后改回反引号；
  含 meta：生成命令、参数范围、commit）、查表模型、外推守护、表 vs 1D 的在线 A/B。
- 升级条件：表误差 >5% 才上 MLP（NumPy 实现，权重 npz 入库；不允许引入 PyTorch，R09）。
- 退出：留出集 `|ΔT| ≤3 K`、`|ΔX| ≤2%`、产率 ≤5%；外推触发 WARNING/raise；≥10× 快于 P1。

### P3 床层水动力与 3D 接线（进入流化床前必须）

- 目标：局部空隙率场 + 空隙率相关曳力闭合 + 半隐式动量耦合；`dpmModel` 支持 `dimension: 3`。
- 交付：`voidage` 场（散射体积，和恒等）、床层曳力闭合、Ergun/最小流化速度验证、3D loader 解禁。
- 退出：空隙率散射和 ≤1e-12、固定床压降 vs Ergun ≤10%、`u_mf` vs Wen–Yu ≤15%、3D 能跑 100 步。
- 说明：在 P3 之前，`dpmModel.thermal` 只允许稀相/单颗粒/下落颗粒场景；密相床必须在文档与配置
  注释里显式标注「曳力未闭合，结果不可用于床层结论」。

### P4 接触力学与非球形（研究项，按需启动）

- 目标：Hertz–Mindlin 软球 + 摩擦 + 恢复系数 + 邻接表 + 接触子步；可选旋转与 glued-sphere。
- 交付：`_contact.py`、接触子步、休止角/恢复系数门。
- 退出：恢复系数 ≤2%、两颗粒动量 ≤1e-12、休止角 25–35°、`dt` 减半最大重叠 ≤5%。
- 明确不做：把接触力塞进 LBM 的同一 kernel（R10 会破）；接触在 DPM 的 Python 编排层做，接触力作为
  动量源进入现有 `momentum_src`。

### 最小可演示（贯穿 P0–P2 的验收故事）

2D 单颗粒在热气流中下落：`T_p(t)` 与 P0 的 1D 参考一致（≤2%），颗粒失重等于气相挥发分注入
（≤1e-6），全程能量账 ≤1%。这个故事同时覆盖颗粒内模型、耦合管道与守恒，不需要床层。

## 7 接口契约

命名先按本文件定稿，落地前按 R14 词表核对一次；改名的成本远低于改接口形状。

### 7.1 离线包 `particle1d`

```python
# src/LBM/particle1d/model.py
@dataclass(frozen=True)
class Particle1DConfig:
    k_s_W_mK: float = 0.15
    cp_s_J_kgK: float = 1500.0
    rho_s_kg_m3: float = 630.0
    porosity: float = 0.4
    T_init_K: float = 305.0
    emissivity: float = 0.7
    n_cells: int = 32
    shrinkage: str = "none"        # none | linear
    max_substeps: int = 20

@dataclass
class Particle1DState:
    T_K: np.ndarray                # (n_cells,)
    rho_i: np.ndarray              # (n_solid, n_cells) kg/m^3 固相
    radius_m: float
    mass_kg: float
    conversion: float              # 1 - m_solid/m_solid0
    T_surface_K: float
    q_surface_W: float             # 颗粒 → 气相，正 = 放出
    m_volatiles_kg: np.ndarray     # (n_volatile,)

class Particle1D:
    def __init__(self, cfg: Particle1DConfig, scheme: KineticsScheme, radius_m: float) -> None
    def step(self, dt_s: float, T_gas_K: float, h_W_m2K: float,
             T_wall_K: float | None = None) -> Particle1DState
    def state(self) -> Particle1DState

class BatchedParticle1D:          # P1 用；P0 的单颗粒是 P=1 的特例
    def __init__(self, cfg: Particle1DConfig, scheme: KineticsScheme,
                 radius_m: np.ndarray) -> None      # (P,)
    def step(self, dt_s: float, T_gas_K: np.ndarray, h_W_m2K: np.ndarray,
             T_wall_K: np.ndarray | None = None) -> Particle1DState
```

```python
# src/LBM/particle1d/kinetics.py
@dataclass(frozen=True)
class ReactionSpec:
    name: str
    reactants: dict[str, float]    # 固相/气相物种计量数（反应物）
    products: dict[str, float]
    A: float; Ea: float; b: float
    deltaH_J_kg: float
    t_min_K: float = 0.0

class KineticsScheme:
    @classmethod
    def from_chemical_properties(cls, chemical_properties: dict) -> "KineticsScheme"
    # 从 chemicalProperties.species 的 type 判定 solid/fluid：
    # solid 产品留在颗粒，fluid 产品进入挥发分通道；未登记物种 → ValueError（R16）。
```

硬约束：

- 速率式必须与 `src/LBM/common/_reaction_base.py` 的 mass-based 语义逐项一致；用一致性测试
  （同 T、同组成下与 `Reaction` 的解析速率比 ≤1e-12）钉住，不允许「大致一样」。
- `Arrhenius` 只在 `[300, 4216] K` 有定义（同仓库 LUT 带）；越界由 `KineticsScheme` 抛错，
  不做静默外推。
- 导热用有限体积 + 隐式三对角（无条件稳定）；反应源显式，`dt` 超稳定限时内部子步。

### 7.2 修正表 `table0d`

```text
data/surrogate/<scheme>_corr.npz
  bi        (n_bi,)      # Bi 网格
  conv      (n_x,)       # 转化率网格
  t_ratio   (n_t,)       # T/T_ref 网格
  corr      (n_bi, n_x, n_t, n_reaction + 1)   # float64；最后一路是传热修正
  meta      json：生成命令、参数范围、commit、日期
```

- 插值：三线性；网格内误差由网格细化保证（生成时同时出一张 2× 网格的误差表）。
- 外推：范围外 10% 内线性外推并置 `out_of_range=True` + WARNING（只报一次）；超过 10% 按
  `guards.extrapolation` 决定 WARNING 还是 `ValueError`。
- 修正因子作用在 0D 的每个反应速率与对流换热项上，形式上 `f = 1 + tanh(g(x))`，值域 `(0,2)`，
  保证速率非负、不会把 0D 推到非物理区。

### 7.3 在线耦合 `DPMThermalMixin`

```python
# src/LBM/DPM/_thermal.py   —— 含 @ti.data_oriented，禁止 from __future__ import annotations（R17）
@ti.data_oriented
class DPMThermalMixin:
    # 编译期开关：lb._has_dpm_thermal（与 _has_dpm 同址登记，首步前定）
    # Taichi 字段
    T_p:     ti.field(f32, shape=(max_particles,))            # K
    m_s:     ti.field(f32, shape=(max_particles, n_solid))    # kg
    conv_p:  ti.field(f32, shape=(max_particles,))
    h_p:     ti.field(f32, shape=(max_particles,))            # W/(m^2 K)
    cell_p:  ti.field(i32, shape=(max_particles, 3))
    q_inj:   ti.field(f32, shape=())                          # 累计 J（气相获得）
    m_inj:   ti.field(f32, shape=())                          # 累计 kg
    def attach_thermal(self, cfg: dict, lb) -> None
    def _gather_kernel(self) -> None            # 三线性取 TF/u，写 Tg_p/ug_p/cell_p
    def _thermal_update_numpy(self, dt_s: float) -> None
    def _deposit_kernel(self) -> None           # atomic_add 能量/物种源
    def thermal_diagnostics(self) -> dict
```

数据流（每次热更新一次，不是每个 LBM 步）：

```text
lb.step(n)                      # LBM 宏量步（warm start / 主循环）
dpm.step()                      # 既有：曳力/运动/动量源
  if step_counter % updateEvery == 0:
      _gather_kernel()          # 小数组：Tg_p, ug_p, cell_p
      to_numpy()                # P×少量标量，代价可忽略
      _thermal_update_numpy()   # 批量 1D 或查表 → T_p, m_s, Q_p, dm_i
      _deposit_kernel()         # 气相能量源 + 挥发分源，atomic_add
```

- **cadence 的物理依据**：颗粒导热时间 `τ_c` 为秒级，LBM 步为 1e-5–1e-4 s；`updateEvery` 默认 100，
  仍远小于 `τ_c`，不是精度瓶颈。数值上要求 `dt_p = updateEvery·dt_LBM ≤ Δξ²R²/(2α)`（用隐式格式则
  只受精度约束，本条作为推荐值）。
- **不改 runner**：`dpm.step()` 原本就在 `lb.step()` 之后调用；cadence 逻辑放进 DPM，P1 对
  `src/LBM/run/runner.py` 零改动。
- **源项相位（R89 同构）**：颗粒失重 `dm_i` 与挥发分注入是同一份量，同一次更新内完成；固相库存
  不存在「先消费后记账」的错相位。P1 的账本门必须显式断言这一点。
- **能量口径（R32）**：气相能量源 = 对流 `hA(T_s−T_g)` + 辐射 `εσA(T_s⁴−T_w⁴)` + 挥发分带焓
  `Σ dm_i·c_p,g·T_s`；固相内能变化、气相显焓、边界通量三者闭合，`H_vol` 单列，不得藏在 `ΔH_r` 里。
- **禁止**：颗粒中心落在 `solid > 0` 的格（与 Eulerian 固相双重计数）→ attach 或首步 `ValueError`；
  R16 的响亮失败，不做「自动跳过」。

### 7.4 配置契约

```yaml
dpmModel:
  thermal:
    enabled: true
    model: batched1d          # batched1d | table0d | isothermal0d
    updateEvery: 100          # LBM 步；>= 1
    particle:                 # 单颗粒物性（半径取该颗粒 d_p/2）
      nCells: 32
      k: 0.15                 # W/(m K)
      cp: 1500.0              # J/(kg K)
      rho: 630.0              # kg/m^3
      porosity: 0.4
      emissivity: 0.7
      shrinkage: none         # none | linear
    gas:
      conductivity: 0.05      # W/(m K)
      cp: 1200.0              # J/(kg K)
      prandtl: 0.7
    radiation:
      enabled: false
      TWall: 800.0            # K；缺省取局部 TS
    table:
      path: data/surrogate/park2010_m3_corr.npz
    guards:
      forbidSolidOverlap: true
      extrapolation: warn     # warn | raise
```

- 所有键必须进 `_dpm_loader.py` 的显式校验（未知键 → `ValueError` 点名，R16）；缺省值只写在这里
  和 loader 里，文档不单方面声明（R55）。
- 只允许 2D（`dimension: 3` 在 P3 前点名 raise，不静默忽略）；`model: table0d` 缺 `table.path` 即 raise。
- **与 `start` 的交互**：`thermal.enabled: true` 要求气相推进——`start: with-flow`，或 `after-steady` 且
  two-way。后者的冻结流分支不调 `lb.step()`（`src/LBM/run/runner.py`，行号绑 ab930d0ad：主循环
  496→500，DPM 相位 580–583 仅 two-way 推进），源项会写进不演化的场；该组合 loader 记 ERROR。

## 8 编辑清单（文件级）

计划路径用纯文本书写（落地后再改成反引号，避免 `make doc-links` 把未创建的文件判红）。

P0 已落地（路径可点，行数按当棵树的实测）：`src/LBM/particle1d/{__init__,model,kinetics,io}.py`（导出 4 个公开名、ξ 网格 + 隐式导热、配置→`KineticsScheme`、npz 轨迹），
`scripts/experiments/{particle1d_park_sweep,particle1d_park_replay}.py`（六温度档 sweep + 实测表面回放），`tests/particle1d/` 五个测试（解析解/双账/速率一致/中心温度/回放判据）。

| 阶段 | 动作 | 路径 | 要点 | 预算（行） |
|---|---|---|---|---|
| P1a | 新增 | src/LBM/DPM/_thermal.py | mixin + gather/deposit + 账本 | 220 |
| P1a | 改 | src/LBM/DPM/__init__.py | 导出 mixin；不改变现有类名 | 3 |
| P1a | 改 | src/LBM/DPM/_dpm2d.py、_dpm3d.py | MRO 插入 mixin；3D 只留位不接线 | 10 |
| P1a | 改 | src/LBM/config/_dpm_loader.py | `thermal` 段校验；未知键 raise | 60 |
| P1a | 改 | src/LBM/LBM2D/_flow.py（`_has_dpm` 附近，行号绑 ab930d0ad） | 新增 `_has_dpm_thermal` 静态开关 | 8 |
| P1a | 改 | src/LBM/LBM2D/_step_sources.py | `dpm_heat_src` 并入 `_aa_tf_point` 的 `S_T` | 25 |
| P1a | 改 | src/LBM/LBM2D/_chemical.py（或 `_step_sources.py`） | `dpm_spec_src` 并入物种源 | 25 |
| P1a | 新增 | configs/dpm_thermal_single_2d.yaml | 单颗粒下落算例 | — |
| P1a | 新增 | tests/dpm/test_dpm_thermal_single_particle.py | ≤2% 集总解析 | 90 |
| P1a | 新增 | tests/dpm/test_dpm_thermal_ledger.py | 能量/质量账 + A/B 关闭腿 | 90 |
| P1b | 改 | src/LBM/DPM/_thermal.py | `model: batched1d` 分支 | 60 |
| P2 | 新增 | src/LBM/surrogate/table.py | 三线性查表 + 外推守护 | 120 |
| P2 | 新增 | scripts/experiments/particle1d_corr_table.py | 1D sweep → 表 + meta | 140 |
| P2 | 新增 | data/surrogate/park2010_m3_corr.npz | 生成物（<1 MB，入库） | — |
| P2 | 新增 | tests/surrogate/test_table_interpolation.py | 网格点上 ≤1e-12 | 50 |
| P2 | 新增 | tests/surrogate/test_extrapolation_guard.py | warn/raise 两腿 | 50 |
| P3 | 改 | src/LBM/DPM/_base.py | 空隙率散射 + 床层曳力分支 | 120 |
| P3 | 改 | src/LBM/config/_dpm_loader.py | 解禁 3D；键校验 | 20 |
| P3 | 新增 | tests/dpm/test_dpm_voidage_sum.py、test_dpm_bed_drag.py | 和恒等 + Ergun | 100 |
| P4 | 新增 | src/LBM/DPM/_contact.py | Hertz–Mindlin + 邻接表 + 子步 | 220 |
| P4 | 新增 | tests/dpm/test_dpm_contact_restitution.py | 恢复系数/动量 | 80 |

文档改动（已落地）：新增本文件；`docs/INDEX.md` §6 加一行索引（不新增章节）。
P0 顺带修一处数据注释错误：`data/reference/park2010_kinetics.csv` 头注释把论文标题写成
「Thermal decomposition of wood: kinetics, exothermicity and pressure generation」；实际标题是
「Experimental and theoretical investigation of heat and mass transfer processes during wood
pyrolysis」（DOI 10.1016/j.combustflame.2009.10.006）。属数据文件注释，改一行即可，不要动数据行。

## 9 验收判据

所有容差都在「差分量化地板」之上（R32）；每条都要有门，不能只写在文档里（R62）。

### P0

| 判据 | 条件 | 容差 | 实测（2026-11-30，`develop`，单核） | 门 / 证据 |
|---|---|---|---|---|
| 纯导热解析 | 常物性球、Dirichlet 表面、Fo=0.1/0.5、N=40、dt=0.5 s；判据比**单元平均**（48 点 Gauss–Legendre），不比点值 | `max\|T−T_exact\| ≤ 1% ΔT0` | 0.177 % / 0.025 % | `tests/particle1d/test_conduction_analytic.py` |
| 空间收敛 | N=20/40/80、dt=0.2 s（时间误差在相邻差分的商里精确相消） | **二阶**，斜率 1.9–2.1 | p=1.996 / 2.001 | V1.2，`tests/docs/experiments/lbdem_v1_results/V1.2.json` |
| 能量账 | 每步 `Q_surf − ΔH_rxn − ΔU` | `\|残差\|/Q_surf ≤ 1e-6` | 2.8e-15…5.1e-14 | V1.5（四条腿） |
| 质量账 | `Σ_i Δm_i + Δm_vol` | `≤ 1e-10·m0` | 3.2e-16…9.6e-16 | V1.4（三条腿） |
| Park 中心峰 | 腿 A（688 K 等温包络，见下）中心峰值 vs 实验 722 K | ≤20 K | 715.9 K，**−6.1 K** | `particle1d_park_sweep_2026-11-30.md`（腿 A） |
| Park 转化时间 | 腿 B（实测表面回放，见下）`t_90` vs 实验 192.9 s | ≤15% | 211.6 s，**+9.7 %** | `particle1d_park_replay_2026-11-30.md`（腿 B） |
| Park 终产率 | 腿 B vs 实验 0.242（插值到实验的 1000 s） | 相对 ≤10% | 0.2239，**−7.5 %** | 同上（腿 B） |
| 网格无关 | N=20/40/80（腿 A）/ 40、80（腿 B） | 中心温度差 ≤5 K | 腿 A 三档全同；腿 B <0.01 K | 两份证据脚本都遍历网格 |

**Park 对标必须先点名边界条件**——两条腿回答两个不同问题，**不能互换**：

- **腿 A（等温包络）**：`T_gas=T_wall=688 K` 从 t=0 起恒定，取中心温度**峰值**与实验 722 K 比。峰值由「炉温 + 内部放热」决定，几乎不依赖升温历程（本模型 715.9 K，−6.1 K，落在 20 K 内）。**但这条腿的 `t_90`（79 s）不可拿来对 192.9 s**：实验从 305 K 起、经约 200 s 升到 688 K，头 10 % 失重被升温推迟。把包络的 `t_90` 当判据等于拿错了边界条件（旧版 §9 的「≤5 %」即此，实测 −59 %，FAIL）。
- **腿 B（实测表面回放）**：把 Park Fig. 3 的**实测表面温度**（1 s 分辨率，峰值 678.8 K @726 s，矢量数字化）作为 Dirichlet 边界（`h=1e9`，`ε=0`：曲线本身已含净表面热流，再猜一个 `T_wall` 只会引入未知量），比较 `t_90`、终产率与中心峰。实测 211.6 s（+9.7 %）、0.2239（−7.5 %，在实验的 1000 s 处插值取同一个时刻）、中心峰 688.6 K（−33.4 K）。
- **腿 B 的中心峰不达标是边界条件的代价，不是求解器缺陷**：把埋在 1–2 mm 深的热电偶读数当作真实表面 Dirichlet，会压掉表面自身的放热，内部过冲被削平。同一锚点上三条腿的过冲分散得很开——本模型包络 +27.8 K、3D 耦合 +260 K（948 K）、实验 +34 K（722 K）——说明**峰值对边界条件高度敏感**，因此峰值判据只挂腿 A（边界明确），腿 B 只判时间与产率。见 `data/reference/park_macro_tga/README.md`。
- **`t_90` 的 15 % 依据**：同一 688 K 锚点上，全求解器的**格式间**差已达 +3.4 %（`of3d`）与 −10.6 %（`ofax`），跨度 14.0 个百分点（`data/reference/park_macro_tga/anchors.csv`）。粒内子模型不应被要求比它所服务的耦合求解器的格式跨度更紧；15 % = 该跨度取整。收紧到 5 % 需要先证明格式跨度 ≤5 %，那是 P3 的事。

### P1

| 判据 | 条件 | 容差 |
|---|---|---|
| 单颗粒温度 | 热气流中 `T_p(t)` vs 集总解析（Bi→0） | ≤2% |
| 传热系数 | 与 Ranz–Marshall 解析式比 | 逐点 ≤1e-12（同式） |
| 耦合能量账 | 1e4 步 `ΔU_gas + ΔU_s + Q_bc + H_vol` | ≤1% |
| 质量账 | 注入挥发分 vs 颗粒失重 | ≤1e-6 |
| cadence 无关 | `updateEvery`=1/10/100 | `|ΔT_p| ≤1 K`、`|ΔX| ≤0.5%` |
| 关闭腿 | `thermal.enabled: false` | 与基线逐位一致（R69） |
| 双重计数守护 | 颗粒落在 `solid>0` 格 | `ValueError`，文案点名网格与颗粒 |

### P2

| 判据 | 条件 | 容差 |
|---|---|---|
| 表自洽 | 训练网格点 | ≤1e-12 |
| 留出集 | 未参与训练的 `(d_p,h,T_g)` 组合 | `|ΔT| ≤3 K`、`|ΔX| ≤2%`、产率 ≤5% |
| 在线 A/B | 同算例 table0d vs batched1d | 同上 |
| 外推 | `Bi` 超范围 | WARNING + `out_of_range>0`；`raise` 档抛错 |
| 成本 | 同算例 wall clock | ≥10× |

### P3 / P4

| 判据 | 条件 | 容差 |
|---|---|---|
| 空隙率和恒等 | 全域 `Σ ε_p V_cell = Σ V_p` | ≤1e-12 |
| 固定床压降 | vs Ergun | ≤10% |
| 最小流化速度 | vs Wen–Yu | ≤15% |
| 3D 接线 | `dimension: 3` 跑 100 步 | 不 raise、无 NaN |
| 恢复系数 | 单颗粒撞墙 | ≤2% |
| 两颗粒碰撞 | 动量/能量 | 动量 ≤1e-12，能量按 e ≤1e-6 |
| 休止角 | 玻璃珠堆积 | 25–35°（定性） |

## 10 风险、退役条件与开放问题

| 风险 | 说明 | 处置 / 退役条件 |
|---|---|---|
| 几何语义 | 1D 是球；本仓 2D macro 算例是「圆柱截面」，与 3D/ax 球不是一件事（L19 同源问题） | P0 只与 ax 球算例和 3D 比；2D 圆截面不作定量判据 |
| 表面温度 | 1 mm 网格上表面温度不收敛（L18） | 判据只用球心/等深度/转化率/物种积分 |
| 收缩 | `R(t)` 变化同时改 `Bi`、`d_p`、曳力；归一化 ξ 网格下系数随 `1/R²` 变 | P0 先 `shrinkage: none`，P1b 再开；开关默认关 |
| 多分散 | 同 `nCells` 下小颗粒层更薄，分辨率随 `R` 变 | 记录在案；`nCells` 取 `R_min` 对应层厚标定 |
| 强源稳定 | 挥发分注入 + 能量汇可能让 LBM 局部失稳 | 耦合层亚松弛（不是物理限幅，不破坏守恒）；若仍失稳，缩 `updateEvery` 并记录 |
| 密相曳力 | P3 前单颗粒曳力在 `ε<0.9` 系统性错 | P3 前禁止把床层结果当结论；配置注释显式标注 |
| 代理外推 | 表只覆盖训练范围 | warn/raise 双档；`raise` 是生产默认的候选 |
| 3D DPM | P3 前 `dimension: 3` 直接 raise | 保持响亮失败，不静默降级 |

L 候选（待 Lead 裁定后进 `CONTRIBUTING.md` §10）：

- **L-DPM-T1**：`dpmModel.thermal` 在未接床层曳力闭合前只适用于稀相；密相床结果不作物理结论。
  退役条件：P3 的空隙率曳力闭合 + Ergun 门落地。
- **L-DPM-T2**：1D 颗粒模型为球对称；柱状/片状生物质用等效球半径，误差带待 P0 标定。
  退役条件：非球形（有限圆柱）1D 落地并带门。

开放问题（需要 Lead 决策，不阻塞 P0）：

1. 目标是「单颗粒热解机理验证」还是「流化床产率预测」？前者 P0/P1 即闭环；后者必须 P3，工期翻倍。
2. 生产模型是否接受「修正 0D 查表」？若不接受、坚持逐颗粒 1D，则 P1 的成本要按 3D 颗粒数重算。
3. 接触力学是不是本阶段的研究问题？若不是，P4 只留接口与文档，不排期。

## 11 参考文献

| # | 文献 | 出处 |
|---|---|---|
| 1 | Park W.C., Atreya A., Baum H.R. *Experimental and theoretical investigation of heat and mass transfer processes during wood pyrolysis* | Combustion and Flame 157(3):481–494, 2010；DOI 10.1016/j.combustflame.2009.10.006 |
| 2 | Thunman H., Leckner B., Niklasson F., Johnsson F. *Combustion of wood particles — a particle model for Eulerian calculations* | Combustion and Flame 129(1–2):30–46, 2002；DOI 10.1016/S0010-2180(01)00371-6 |
| 3 | Di Blasi C. *Modeling chemical and physical processes of wood and biomass pyrolysis* | Progress in Energy and Combustion Science 34(1):47–90, 2008；DOI 10.1016/j.pecs.2006.12.001 |
| 4 | Li T., Thunman H., Ström H. *A fast-solving particle model for thermochemical conversion of biomass* | Combustion and Flame 213:117–131, 2020；DOI 10.1016/j.combustflame.2019.11.018 |
| 5 | Luo H., Wang X., Liu X., Yi L., Wu X., Yu X., Ouyang Y., Liu W., Xiong Q. *Machine learning based prediction of biomass pyrolysis with detailed reaction kinetics for thermally-thick particles: from 1D to 0D* | Chemical Engineering Science 280:119060, 2023；DOI 10.1016/j.ces.2023.119060 |
| 6 | Lu L., Pecha M.B., Wiggins G.M., Xu Y., Gao X., Hughes B., Shahnam M., Rogers W.A., Carpenter D., Parks J.E. *Multiscale CFD simulation of biomass fast pyrolysis with a machine learning derived intra-particle model and detailed pyrolysis kinetics* | Chemical Engineering Journal 431:133853, 2022；DOI 10.1016/j.cej.2021.133853 |
| 7 | Lu L., Gao X., Dietiker J.-F., Shahnam M. *MFiX based multi-scale CFD simulations of biomass fast pyrolysis: a review* | Chemical Engineering Science 248:117131, 2022；DOI 10.1016/j.ces.2021.117131 |
| 8 | Lu L., Gao X., Shahnam M. *Simulations of biomass pyrolysis using glued-sphere CFD-DEM with 3-D intra-particle models* | Chemical Engineering Journal 419:129564, 2021；DOI 10.1016/j.cej.2021.129564 |
| 9 | Lu L., Gao X., Shahnam M. *Bridging particle and reactor scales in the simulation of biomass fast pyrolysis by coupling particle resolved simulation and coarse grained CFD-DEM* | Chemical Engineering Science 216:115471, 2020；DOI 10.1016/j.ces.2020.115471 |
| 10 | Ström H., Luo H., Xiong Q. *Perspectives on particle–fluid coupling at varying resolution in CFD-DEM simulations of thermochemical biomass conversion* | Energy & Fuels 38(18):17179–17190, 2024；DOI 10.1021/acs.energyfuels.4c02898 |
| 11 | Fei L., Qin F., Wang G., Huang J., Wen B., Zhao J., Luo K.H., Derome D., Carmeliet J. *Coupled lattice Boltzmann method–discrete element method model for gas–liquid–solid interaction problems* | Journal of Fluid Mechanics 975:A20, 2023；DOI 10.1017/jfm.2023.822 |
| 12 | Cundall P.A., Strack O.D.L. *A discrete numerical model for granular assemblies* | Géotechnique 29(1):47–65, 1979；DOI 10.1680/geot.1979.29.1.47 |
| 13 | Wang S., Luo K., Fan J. *CFD-DEM coupled with thermochemical sub-models for biomass gasification: validation and sensitivity analysis* | Chemical Engineering Science 217:115550, 2020；DOI 10.1016/j.ces.2020.115550 |
| 14 | Qi F., Wright M.M. *A DEM modeling of biomass fast pyrolysis in a double auger reactor* | International Journal of Heat and Mass Transfer 150:119308, 2020；DOI 10.1016/j.ijheatmasstransfer.2020.119308 |
| 15 | Fan D. 等 *LBM/CFD-DEM applications for transport and packing of non-spherical particles: a review* | Physics of Fluids 36:081302, 2024；DOI 10.1063/5.0222339 |

未核实、本文件不引用：IIT Madras GRU-RNN 的「3696 CPU 小时降到秒级」；「2.54 cm 木球中心比表面低 200 K」；LEDDS 的年份与性能数字。

## 12 相关文档

入口与口径：`docs/dev/dpm-experimental-decision.md`（DPM 现状与已知缺陷）、`data/reference/park_macro_tga/README.md`（六温度档口径）、`docs/reference/pyrolysis_kinetics_schemes.md`（Park 2010 动力学与命名）、`src/LBM/common/_reaction_base.py`（mass-based 速率与 LUT）、`docs/dev/units_guide.md`（SI 换算）。
