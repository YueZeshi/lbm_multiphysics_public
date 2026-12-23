# LBM-DEM 生物质热解验收设计（2026-11-30）

> 状态：**设计冻结 v1**（判据注册表已落地，判据先于读数登记）。
> 适用：本仓库三格式 LBM（2D / 3D / ax）+ 颗粒相（DPM 已存在，DEM 未实现）+ 颗粒内模型（P0 已实现，见 §10）+ 代理（未实现）。
> 关联：`docs/design/acceptance_rescoping_2026-11-23.md`（3D-vs-ax 热解判据重定标）、
> `docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md`（已继承的 C1–C6 电池）、
> `docs/dev/validation_guide.md`（两层配置校验）、`docs/dev/dpm-experimental-decision.md`（DPM 晋级条件）。

## 1 目的

回答一个问题：**这套 LBM-DEM 生物质热解求解器，凭什么算对？**

判据分五层，每一层只回答一个可被判否的问题，且下一层不得替上一层作证：

| 层 | 回答的问题 | 工件 | 算例 |
|---|---|---|---|
| L0 解析 | 单颗粒内导热/对流/力学的实现对得上闭式解吗？ | `lbdem_reference.py` 锚点 | V1.1–V1.3 |
| L1 单颗粒 | 热解质量/能量/表面通量账闭得上吗？ | 颗粒内账簿 | V1.4–V1.6 |
| L2 颗粒相 | DEM 碰撞、静止、堆积的力学对吗？ | DEM 单位置 | V3.1–V3.5 |
| L3 耦合 | 单颗粒曳力、固定床压降、最小流化速度对吗？ | 耦合算例 | V4.1–V4.4 |
| L4 反应器 | 质量/能量/固相库存守恒、网格无关、实验对照？ | 反应器电池 | V5.1–V5.4 |
| L5 代理 | 代理在其训练分布内/外的误差与延迟可接受吗？ | 代理验收 | S1–S4 |

**不做**：本设计不验收“产物分布是否与某篇文献一致”（需要实验数据，见 V5.4），也不验收“代理是否比 1D 更快”
之外的性能承诺。性能只在 S3 的 `runtime_ratio` 一项里出现。

## 2 现状（2026-11-30 实测，非文献）

- **没有 DEM 模块**：`git grep -i dem` 只命中 `src/LBM/LBM_ax/_flow.py:1255`、`src/LBM/LBM_ax/_io.py:805` 的注释。
- ~~**没有颗粒内 1D 径向模型**~~（**已被 §10 取代**，2026-11-30 回环补记）：设计冻结时 `src/` 下无球坐标
  导热/热解求解器；`scripts/experiments/radial_conduction_reference.py` 只是“用实测表面温度驱动的一维参考”，
  不是解析解，也不能算热解。现 `src/LBM/particle1d/` 已落地并通过 V1.1–V1.6，读数见 §10。
- **没有代理模型**：仓库内无训练/推理代码。
- **已有**：2D/3D/ax 的 LBM 流场与标量输运、固体热解化学（`tests/core`、`configs/thick_particle_ax_r8.yaml`）、
  流场 IBM（仅流动，无热 IBM）、2D DPM 点颗粒（`src/LBM/DPM/`，YAML 仅 2D；3D 仅 Python API，未验证）、
  已有 3D-vs-ax 热解验收电池（`scripts/experiments/lbm3d_acceptance.py`，1153 行）。

结论：**上游路线（LBM 流场 + DEM 颗粒 + 颗粒内 1D + 代理）在仓库里目前有 LBM、DPM 与颗粒内 1D 三段**
（末段为 2026-11-30 回环新增，见 §10）。
因此验收注册表用 `status` 明确区分“现在能判”与“等实现/等数据”，而不是用一句“待补充”糊过去：

| status | 含义 | 判据行为 |
|---|---|---|
| `ready` | 工件已存在，今天就能跑出 result | 正常判 PASS/FAIL/NO TEETH |
| `pending-config` | 代码在，缺算例/配置 | **VOID**（exit 3），不当作失败 |
| `pending-code` | 代码不存在 | **VOID** |
| `pending-data` | 需要实验数据 | **VOID** |
| `inherited` | 已有独立门，本表只登记不重跑 | **VOID**，指向 `gate` |

## 3 判据注册表（唯一真源）

文件：`scripts/experiments/lbdem_cases.yaml`（schema 1，`version: lbdem-2026-11-30-r4`；版本随判据变更升，
当前值以文件头为准）。
判官：`scripts/experiments/lbdem_acceptance.py`（exit 0 PASS / 1 FAIL / 2 NO TEETH / 3 VOID）。
解析锚点：`scripts/experiments/lbdem_reference.py`（纯 stdlib 构建器/求解器，**没有 `--check`**）。自检走判官与门：
`lbdem_acceptance.py --validate`（注册表 25 算例 / 68 判据 / 12 锚点）与 `--selftest`（10 条变异腿）；
注册表活性、锚点重算、四判词与变异腿在 `tests/core/test_lbdem_acceptance.py`。

每个算例字段：

```yaml
- id: V1.1
  level: V1
  title: ...
  status: ready | pending-config | pending-code | pending-data | inherited
  runner: solver | unit | dem | surrogate | inherited
  config: configs/...            # solver 算例必须指向真实存在的文件
  blocked_by: "..."              # pending-* 必须写明
  question: "..."                # 一句话，可被判否
  reference: {kind: ..., anchor: {name, value, rel_tol} | null, note: ...}
  pins: {Bi: [lo, hi], Fo: [lo, hi], ...}   # 工作点，越界 = NO TEETH
  legs: {required: N, names: [...], params: {...}}
  criteria:
    - id: V1.1a
      metric: T_center_rel_err
      op: le | ge | between
      threshold: 0.01            # 或 low/high
      unit: "1"
      scope: leg | case          # leg 默认；case 用 result.metrics
      leg: n80                   # 只对某个腿
      floor: {kind: analytic | measured, basis: "..."}
  falsifier: "..."               # 什么读数会推翻这个算例的前提
  cost: {lane: fast | slow | heavy, minutes: 2}
```

四条硬规则：

1. **判据先于读数**：`reference.anchor.value` 由 `lbdem_reference.py` 现算，`--validate` 逐条重算；
   任何一条锚点漂移（`rel > rel_tol`）即 `NO TEETH`，不允许“先跑再调阈值”。
2. **工作点点名**：每个腿的 `params` 必须落在 `pins` 区间内；换工况必须改注册表并升 `version`，
   否则结果文件与注册表版本对不上，判 `NO TEETH`。
3. **容差有地板**：`floor.kind: measured` 的判据必须由 result 提供 `floor[metric]`，且容差 ≥ 3× 地板
   （`factor` 可显式覆盖）；未测地板或容差落在地板内 ⇒ `NO TEETH`。这对应 R63“门槛先证可达成”。
4. **缺数不是过**：任何判据的 metric 缺失/非有限 ⇒ `NO TEETH`；不写默认值、不插值、不跳过。

## 4 分层判据

### L0 解析（V1.1–V1.3）

- **球体 Dirichlet 级数**（`sphere_center_theta`）：θ=1−T/T∞ 归一，Fo=αt/R²。中心 θ 取
  `2Σ(−1)^(n+1)exp(−n²π²Fo)`；平均 θ 取 `(6/π²)Σexp(−n²π²Fo)/n²`；任意半径按 `sin(nπr*)/(nπr*)`。
  锚点 `sphere_center_theta_Fo0p2 = 0.277077610191473`（另有 `Fo0p1 = 0.707100348157759`、
  `Fo0p5 = 0.014383761361076754`）。
- **P0 解析判据**：N=40 时 Fo=0.1、Fo=0.5 两腿的 `max|T−T_exact|/ΔT0 ≤ 1%`（V1.1a/V1.1b），
  与 `docs/design/lbm-dem-biomass-pyrolysis.md` §9 P0 逐字对齐；Fo=0.2 的 n=20/40/80 三腿另判
  中心/半半径/能量分数相对误差（V1.1c–e），两套判据不互相替代。
- **网格收敛**：n=20/40/80 三腿拟合阶 p ∈ [1.9, 2.1]（**二阶**单元中心有限体积，V1.2，`scope: case`）。
  这条判据只对球坐标有限体积离散有意义；若实现换成谱方法，应显式改 `p` 的来源，不得复用。
  **2026-11-30 复测（注册表 r2）**：原先登记的 `[0.9, 1.1]` 是错的——单元中心 FV 对**单元平均**量是
  二阶，与半格 Dirichlet 表面闭合（`g_wall = kA/(0.5Δr)`）的阶一致；实测 p=1.996（中心）/2.001（能量分数）。
  时间误差在相邻差分的商里精确相消，所以 `dt` 必须取小（0.2 s）而网格必须是 20/40/80 三档。
  改带子走注册表 `version` bump（本例 `lbdem-2026-11-30` → `-r2`），不静默改数。
- **0D 极限**：Bi=0.01 时 1D 解与集中参数 `exp(−3Bi·Fo)` 之差 ≤ 0.5%（V1.3）。
  0D 假设的适用范围因此由 V1.3 给出：Bi ≲ 0.01 时均质化可接受；Bi=1 以上必须用 1D（对应调研里
  “热厚颗粒表面-中心温差 200 K”的量级）。

### L1 单颗粒热解（V1.4–V1.6）

- **质量闭合**：`|m_in − m_out − Δm_store| / m_in ≤ 1e-10`（V1.4a，P0 账簿量级；double 累积上限）。
- **转化率网格收敛**：n=40/80/160 三腿，相邻两格的最大转化率差 ≤ 0.5 pp（V1.4b，`scope: case`，
  容差必须由三格 pilot 的重复性给出，注册表里 `floor.kind: measured`）。
- **化学计量闭合**：char+tar+gas 的总质量 / 初始 wood ∈ [0.9999999999, 1.0000000001]（V1.4c，1e-10 带）。
- **吸/放热成对**：同一工况只把反应焓符号翻过来，`ΔT` 对惰性颗粒的差必须 ≤ −5 K（吸热）与 ≥ +5 K（放热）
  成对出现（V1.5）；单侧通过不算。能量闭合 ≤ 1e-6。
- **表面通量簿**：注入热流 = 表面传导 + 辐射 + 反应热 + 存储变化，相对误差 ≤ 1%（V1.6），
  且必须点名 `q_surface` 的积分面（R90：面名缺省会让你在 3D 里恒得 0）。

### L2 颗粒相（V3.1–V3.5）

- **自由落体**：dt=1e-4/5e-5/2.5e-5 三腿，最细腿 `|z−½gt²|/½gt² ≤ 1e-3`，三腿拟合阶 p ≥ 1.0（V3.1）。
- **恢复系数**：e=0.5 时反弹速度比 ∈ [0.49,0.51]（2%），单次碰撞能量比 ∈ [0.2401,0.2601]（e²），切向速度变化 ≤ 1e-3（V3.2）。
- **弹性对撞**：两球正碰，总动量 ≤ 1e-12、总动能 ≤ 1e-10、碰后速度对 ≤ 1e-6（V3.3）。
- **堆积**：≥1000 球沉降，孔隙率 ∈ [0.33,0.46]，最大重叠 ≤ 2%（V3.4，容差先测）。
- **静止接触**：单球静置 2 s，穿透 ≤ 1%，末 20% 时间段 `v_rms ≤ 0.01 m/s`（V3.5）。

### L3 耦合（V4.1–V4.4）

- **V4.1 现在可跑**：`configs/dpm_settling_2d.yaml`，10 µm 硅球，Stokes `v_t = Δρ g d²/(18µ)`
  锚点 `0.00756581111111111 m/s`，`vt_rel_err ≤ 5%`，横向漂移 ≤ 1e-6。数据取自 `get_particle_data()`
  （pos×dx、vel×dx/dt）；已知 `wallBC: reflect` 在快速穿底时失败，本算例必须用 `escape` 或缩短时长。
- **V4.2 解析球终端速度**：0.2 mm 球 Re≈19，Schiller–Naumann 锚点 `1.41999829618997 m/s`，
  `vt_rel_err ≤ 10%`。粗格对拖曳系统性偏高（L07：D=10 时 +90%，定量需 D≥40），所以本算例的
  10% 是**回归带**，不是文献精度声明；与 Stokes 值一致反而判失败（说明忽略了惯性）。
- **V4.3 Ergun 固定床**：ε=0.4、d=1 mm、u=0.01/0.05 m/s，`dp_rel_err ≤ 10%`，两速度比 ≤ 15%。
  锚点 `153.84375 Pa/m`。Ergun 只在 Re<5 有效，u=0.05 时 Re≈3.3，仍在内。
- **V4.4 Wen–Yu 最小流化**：ε=0.4、d=0.5 mm，`U_mf` 锚点 `0.212764978475851 m/s`，误差 ≤ 15%；
  1.5 U_mf 时床高膨胀 ≥ 10%。这条同时验“曳力模型 + 两相耦合方向”，不能只看 U_mf。

### L4 反应器（V5.1–V5.4）

- **V5.1 继承**：`tests/core/test_acceptance_battery_regression.py` 钉住归档的 3D/ax 表与 C1–C4 标签，
  本表不重跑、不改判据；它的通过与否由该门负责。
- **V5.2 账簿**：质量 ≤ 1e-3、能量 ≤ 1e-2、固相库存 ≤ 1e-3（容差先测；对应 R32/R89）。
- **V5.3 网格无关**：转化率差 ≤ 1.5 pp、中心温度差 ≤ 2 K（沿用 C3/C4 口径）。
- **V5.4 实验**：转化率/产物收率 ≤ 5 pp，`pending-data`，必须写明实验来源与工况。

### L5 代理（S1–S4）

- **S1 先验**：留出集 T RMSE ≤ 1.5 K、最大 ≤ 3 K；转化率 RMSE ≤ 1.0 pp、最大 ≤ 2 pp；产物收率
  最大相对误差 ≤ 5%；`split_disjoint = 1`（训练/留出按样本而非按时间点切）、`n_holdout ≥ 200`。
  这四项与 `docs/design/lbm-dem-biomass-pyrolysis.md` §9 P2 的 3 K / 2% / 5% 同口径。
- **S2 分布外**：输入落在训练域外时 `ood_reject_rate = 1`、误拒 ≤ 1%、`n_oos ≥ 50`。
  没有这一条，代理在反应器里遇到新工况会静默外推。
- **S3 后验**：把代理嵌回同一反应器算例，对 1D 参考 `ΔT ≤ 3 K`、`ΔX ≤ 2 pp`、
  `runtime_ratio ≤ 0.1`（至少 10× 加速，P2 口径）。代理的训练标签必须来自 1D/PRS，不得用代理自身输出回流（数据泄漏）。
- **S4 溯源**：训练/留出/模型三个 sha256 必填；`train_test_overlap = 0`；`n_train ≥ 1000`。

## 5 与上游“均质化 + 单独求解颗粒 + 代理”路线的关系

| 上游步骤 | 本设计中的位置 | 现在的状态 |
|---|---|---|
| 均质化（0D 等温） | V1.3 给出适用边界（Bi≤0.01）；Bi 大时 V1.1/V1.4 判 1D | P0 已实现（§10） |
| 单独求解颗粒（1D 径向） | V1.1–V1.6、V2.1–V2.2 | P0 已实现；V2.1–V2.2 待配置（§10） |
| 代理降维（1D→0D/ANN/RNN） | S1–S4；训练标签 = V1 的 1D 解 | 未实现 |
| LBM 流场 + DEM 颗粒 | V3、V4；DEM 未实现，DPM 仅 2D | 部分 |

因此**代理验收不能先于 1D 验收**：S1 的标签若来自未验收的 1D，代理只是把 1D 的错抄一遍。
实施顺序在 §6 固定。

与并行产出的 `docs/design/lbm-dem-biomass-pyrolysis.md` §9 的关系：该文档的 P0–P4 判据是**总设计口径**，
本表是其可执行化——凡重叠项（P0 解析误差/二阶收敛/质量 1e-10、P1 单颗粒、P2 留出集、P3 Ergun/U_mf、
P4 恢复系数）逐字同容差；本表没有的项（Park 宏观 TGA 的中心峰 20 K、`t90` 15 %、产率 10 %、网格无关 5 K、
h 恒等 1e-12、禁用腿位级相同、
porosity 1e-12、repose 角）由两处既有门覆盖，不在此重复登记：Park 由 `tests/core/test_reference_data.py`
钉锚点、`scripts/experiments/particle1d_park_sweep.py`（腿 A：峰值）与
`scripts/experiments/particle1d_park_replay.py`（腿 B：`t90`/产率）出表；其余见该文档 §9 的 gate 清单。

## 6 实施顺序与阶段门

| 阶段 | 先决条件 | 阶段门（全绿才算过） |
|---|---|---|
| P0（现在） | 无 | `lbdem_acceptance.py --validate` + `--selftest` + `tests/core/test_lbdem_acceptance.py`；V4.1 产出一个真实 result 并判 PASS/FAIL |
| P1 | 1D 径向模块 | V1.1–V1.6；V2.1–V2.2 配置补齐后转 `ready` |
| P2 | DEM 模块 | V3.1–V3.5；与 P1 可并行 |
| P3 | LBM-DEM 两相耦合 | V4.2–V4.4 |
| P4 | 反应器闭环 | V5.2–V5.3；V5.4 等实验数据 |
| P5 | 代理 | S1–S4，且 S1 的标签必须来自已过 P1 的 1D |

任何阶段门失败的处理：先判 `NO TEETH`（仪器/数据）还是 `FAIL`（物理），只有后者才允许改模型；
改判据必须新增版本并重跑该阶段全部腿。

## 7 维护与反例

- **改判据 = 升版本**：`version` 必须变；旧 result 因 `registry_version` 不匹配直接 `NO TEETH`。
- **加算例**：只加 `pending-*` 不算覆盖；转 `ready` 必须同时给出 config/harness 与 `--emit-template` 可解析的指标。
- **反例库**（`falsifier` 字段）：每条判据写明“什么读数会推翻前提”，例如 V4.2 的“与 Stokes 一致 = 失败”、
  V3.4 的“孔隙率 <0.33 说明重叠/未沉降”。没有 falsifier 的算例不允许进注册表。
- **不要**用 `lbdem_acceptance.py` 判 3D-vs-ax 热解（V5.1 继承门负责），也不要用它替代 `make validate`
  （后者是物理报警，不是门禁）。

## 8 已知限制

- **粗格解析球拖曳系统性偏高**（L07）：V4.2 的 10% 是回归带；定量对标需 D≥40。
- **表面温度在 1 mm 网格不收敛**（L17/L18）：V1/V5 判据用中心/等深度/转化率，表面只作监控。
- **DPM `wallBC: reflect` 边界缺陷**：V4.1 必须 `escape` 或短时长，否则会读到穿底后的假速度。
- **热预算**：V4.2–V4.4 是 `heavy` 道，必须过 `make preflight` 与 `ThermalWatchdog`（R92），不得并发。
- **代理外推**：S2 只覆盖注册表声明的输入域；域外行为不作承诺。
- **输入文件编码（P2，未修）**：`lbdem_acceptance.py`、`lbdem_reference.py`、`particle1d_park_*.py` 与
  `LBM/particle1d/io.py` 一律 `encoding="utf-8"` 直读；Windows 上把注册表/result/CSV 另存为 UTF-16 或
  带 BOM，会裸抛 `UnicodeDecodeError`（不点名文件与编码）。仓内输入全为 UTF-8，判据与验证结论不受影响；
  修法 = BOM 嗅探（`utf-8-sig` / `utf-16`）+ 点名报错并带门（R16），不阻塞 P1。

## 9 文件

| 路径 | 作用 |
|---|---|
| `scripts/experiments/lbdem_cases.yaml` | 判据注册表（25 算例、68 判据、12 个锚点规格；锚点值由 reference 模块的闭式函数逐条重算） |
| `scripts/experiments/lbdem_acceptance.py` | 判官（validate / selftest / judge / emit-template / list） |
| `scripts/experiments/lbdem_reference.py` | 解析锚点与闭式解（纯 stdlib 构建器/求解器；自检由 `--validate` / `--selftest` 承担） |
| `tests/core/test_lbdem_acceptance.py` | 门：注册表活性、锚点重算、模板覆盖、四判词、变异腿 |
| `docs/design/lbdem_pyrolysis_acceptance_design_2026-11-30.md` | 本文件 |
| `src/LBM/particle1d/model.py` | P0 离线 1D 颗粒模型（`Particle1D` / `BatchedParticle1D`；球坐标 FV + 后向 Euler + Thomas） |
| `src/LBM/particle1d/kinetics.py` | `KineticsScheme.from_chemical_properties`（固/气相按 `type` 分派，未登记物种 `ValueError`） |
| `src/LBM/particle1d/io.py` | NPZ 状态回放与化学属性读取 |
| `tests/particle1d/test_conduction_analytic.py` | 解析解门（单元平均对比，48 点 Gauss–Legendre） |
| `scripts/experiments/particle1d_park_sweep.py` | Park 腿 A（恒定 688 K 包络，中心峰判据） |
| `scripts/experiments/particle1d_park_replay.py` | Park 腿 B（实测表面回放，`t90` / 终产率判据） |
| `tests/docs/experiments/lbdem_v1_results/V1.1.json` | V1 判定证据（`registry_version: lbdem-2026-11-30-r4`；V1.2–V1.6 同目录） |
| `tests/docs/experiments/particle1d_park_sweep_2026-11-30.md` | 腿 A 证据表（dt=0.5，N=20/40/80） |
| `tests/docs/experiments/particle1d_park_replay_2026-11-30.md` | 腿 B 证据表（N=40/80 网格无关） |

## 10 实现进展（2026-11-30 回环补记）

> 本节只追加“冻结之后哪些判据已能满足”，不修改上文任何判据（判据是契约，读数只证明已满足）。
> 每条读数都可用文末命令复跑；读数树 = `develop` @ `4c3413e23`（父提交 `ab930d0ad`）。

**P0（离线 1D 颗粒模型）已落地**：`src/LBM/particle1d/`（纯 NumPy，不建 Taichi 对象，可在无 solver 的进程里跑）。

- `model.py`：`Particle1D` / `BatchedParticle1D`（P 条腿共用一套径向网格）、`Particle1DConfig`、`Particle1DState`、
  `RadialGrid`；球坐标有限体积 + 后向 Euler + Thomas，含 Arrhenius 固相消耗、挥发分质量账、表面辐射
  （`R` / `SIGMA` 取自 `src/LBM/util/constant.py`，R19）；无量纲坐标 `xi = r/R`。
- `kinetics.py`：`KineticsScheme.from_chemical_properties(chemical)` 按 `species.*.type` 区分固相/气相，未登记物种 `ValueError`。
- 门：`tests/particle1d/`（解析解、能量/质量双账、速率一致、Park 中心温度、回放判据）+ `tests/core/test_lbdem_acceptance.py`。
  2026-11-30 实测：`28 passed, 2 deselected`（`tests/particle1d` + 上述 core 门）。

**V1.1–V1.6 判定（`registry_version: lbdem-2026-11-30-r4`，逐条 `--judge` 全 PASS）**

| 算例 | 关键读数 | 证据 |
|---|---|---|
| V1.1 | `max_abs_err_theta` 0.001741 / 0.000244；中心 0.00166；`T_r0p5` 0.00607；能量 5.75e-4 | `tests/docs/experiments/lbdem_v1_results/V1.1.json` |
| V1.2 | `p_order_center` 1.9961；`p_order_energy` 2.0015 | `tests/docs/experiments/lbdem_v1_results/V1.2.json` |
| V1.3 | `theta_rel_err` 5.80e-5；`Bi_eff` 0.00998 | `tests/docs/experiments/lbdem_v1_results/V1.3.json` |
| V1.4 | 质量账 3.21e-16 / 9.63e-16；转化率峰间差 0.0165 pp；V1.4c 覆盖三条腿 | `tests/docs/experiments/lbdem_v1_results/V1.4.json` |
| V1.5 | 吸热 −140.79 K / 放热 +78.91 K；能量 2.8e-15 / 5.1e-14 | `tests/docs/experiments/lbdem_v1_results/V1.5.json` |
| V1.6 | `q_surface_rel_err` 1.09e-15；能量 3.37e-14 | `tests/docs/experiments/lbdem_v1_results/V1.6.json` |

Park 对标（两条腿的边界条件见上文）：腿 A 中心峰 715.9 K（−6.1 K，dt=0.5，N=20/40/80 三档同值）；
腿 B `t90` 211.6 s（+9.7 %）、终产率 0.2239（−7.5 %）、中心峰 688.6 K（−33.4 K，非判据）。
证据：`tests/docs/experiments/particle1d_park_sweep_2026-11-30.md`、`tests/docs/experiments/particle1d_park_replay_2026-11-30.md`。

**仍未实现**（对应 §5 表）：DEM 接触力学（P4）、DPM 热耦合（P1）、代理训练/推理（P2、S1–S4）、
V2.1–V2.2 配置（注册表 `pending-config`）。

**复跑命令**

```bash
.venv/Scripts/python.exe scripts/experiments/lbdem_acceptance.py --validate
.venv/Scripts/python.exe scripts/experiments/lbdem_acceptance.py --selftest
.venv/Scripts/python.exe scripts/experiments/lbdem_acceptance.py --judge V1.1 --result tests/docs/experiments/lbdem_v1_results/V1.1.json
.venv/Scripts/python.exe -m pytest tests/particle1d tests/core/test_lbdem_acceptance.py -q
```
