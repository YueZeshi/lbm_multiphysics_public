# LBM 文档索引

> 本索引只列**通用**文档：规则、指南、配置/API 参考、设计契约、约定。
> 带日期的实验报告、审计与开发日志属于证据，按目录与 `docs/devlog/INDEX.md` 检索（R72/R68），
> 不在这里逐条罗列——索引跟着算例长，等于把算例绑进核心文档。
> 索引不写「最后更新」时间戳：时间戳会静默过期；引用任何路径或计数前先实测。

---

## 1 规则（权威）

| 文档 | 主题 |
|---|---|
| [../CONTRIBUTING.md](../CONTRIBUTING.md) | 现行规则唯一清单：`Rxx` 硬约束 / `Lxx` 已裁定限制 / §11 主题索引 |
| [../CONTRIBUTING.zh.md](../CONTRIBUTING.zh.md) | 中文速览；不得含主版之外的规则 |
| [dev/branch-management.zh.md](dev/branch-management.zh.md) | 分支模型、合并门与提交流程 |
| [dev/doc-conventions.md](dev/doc-conventions.md) | 文档规范：语言、命名、长度预算、表格 |

## 2 入门

| 文档 | 主题 |
|---|---|
| [../README.md](../README.md) | 仓库总览：安装、快速跑通、目录结构、许可与引用 |
| [README_zh.md](README_zh.md) ｜ [README.en.md](README.en.md) ｜ [README.fr.md](README.fr.md) | 同一总览的中/英/法文版 |
| [CONFIG.md](CONFIG.md) | 配置最小可用示例与键索引 |
| [API.md](API.md) | Python API 入口速查 |
| [tutorials/README.md](tutorials/README.md) | 教程索引；附两个 notebook（快速上手、后处理可视化） |

## 3 指南（`docs/dev/`）

| 文档 | 主题 |
|---|---|
| [dev/units_guide.md](dev/units_guide.md) | 单位制：SI 与 lattice 的换算，`dx`/`dt` 的用法 |
| [dev/dependency-envelope.md](dev/dependency-envelope.md) | 依赖范围、`uv.lock` 锁定与复现步骤 |
| [dev/boundary-condition-system.md](dev/boundary-condition-system.md) | 边界条件体系：类型、配置键与实现的映射 |
| [dev/boundary-condition-theory.md](dev/boundary-condition-theory.md) | 边界条件理论：闭合与分布函数层面的推导 |
| [dev/checkpoint_restart_guide.md](dev/checkpoint_restart_guide.md) | checkpoint 的写读、重启与跨形式兼容标记 |
| [dev/run_budget_and_thermal_gate.md](dev/run_budget_and_thermal_gate.md) | 长腿的墙钟预算与热闸（R92）：预算随设备变、怎么现场测、什么时候必须分段 |
| [dev/conservation_audit_method.md](dev/conservation_audit_method.md) | 守恒审计方法：闭哪个不变量、容差地板怎么定 |
| [dev/measurement_and_bookkeeping_invariants.md](dev/measurement_and_bookkeeping_invariants.md) | 测量与簿记不变量（R88–R91）：几何测度解析积分、反应源项同相位、通量采样点名面、3D 入口面同法向 |
| [dev/validation_guide.md](dev/validation_guide.md) | 验证方法：道次定义、门纪律、判据来源 |
| [dev/sparse-macro-fields.md](dev/sparse-macro-fields.md) | 稀疏宏量场：固相掩码下的场布局与更新 |
| [dev/lbm_ax_axisymmetric_guide.zh.md](dev/lbm_ax_axisymmetric_guide.zh.md) | 轴对称（ax）求解器使用指南 |
| [dev/dpm-experimental-decision.md](dev/dpm-experimental-decision.md) | DPM 通道的实验性处置与边界 |
| [dev/error_reference.md](dev/error_reference.md) | 错误参考：报错文案的含义与处置 |
| [dev/gpu-optimization-iteration-guide.md](dev/gpu-optimization-iteration-guide.md) | GPU 优化现行做法：旋钮、现场测量协议、门禁与 GPU 平台迭代路线 |

## 4 配置参考（`docs/config/`）

| 文档 | 主题 |
|---|---|
| [config/index.md](config/index.md) | 配置总览与加载顺序 |
| [config/minimal.md](config/minimal.md) | 最小配置骨架 |
| [config/basic.md](config/basic.md) | `basic` 段：维度、格式、精度、路径 |
| [config/geometry.md](config/geometry.md) | `geometry` 段：尺寸、网格、固体与 IBM 体 |
| [config/flow.md](config/flow.md) | `flowProperties` 段：黏度、状态方程、物性通道 |
| [config/thermal.md](config/thermal.md) | 热段：导热、比热、辐射、温度归一化 |
| [config/chemical.md](config/chemical.md) | 化学段：反应、物种、扩散形式 |
| [config/ic.md](config/ic.md) | `initialCondition` 段 |
| [config/bc.md](config/bc.md) | `boundaryConditions` 段 |
| [config/output.md](config/output.md) | 输出段：VTK 节奏、checkpoint 节奏 |
| [config/velocity_profile.md](config/velocity_profile.md) | 速度入口剖面（非均匀/射流型）契约 |
| [config/multiphysics.md](config/multiphysics.md) | 多场耦合：同时启用多物理时的键组合 |
| [config/YAML_best_practices.md](config/YAML_best_practices.md) | YAML 写法约定与常见错误 |

## 5 Python API（`docs/api/`）

| 文档 | 主题 |
|---|---|
| [api/index.md](api/index.md) | API 总览与公共入口 |
| [api/app.md](api/app.md) | 应用层入口与运行编排 |
| [api/cli.md](api/cli.md) | 命令行参数与退出码 |
| [api/solver-2d.md](api/solver-2d.md) ｜ [api/solver-3d.md](api/solver-3d.md) ｜ [api/slbm.md](api/slbm.md) | 各求解器类的构造与 setter |
| [api/scalar.md](api/scalar.md) | 标量（温度/物种）传输接口 |
| [api/chemistry.md](api/chemistry.md) | 化学源项与动力学接口 |
| [api/sampling.md](api/sampling.md) | 采样与体积/环体积口径 |
| [api/enums.md](api/enums.md) | 枚举：流送模式、碰撞模型、边界模型、力模型 |

## 6 设计契约（`docs/design/`）

| 文档 | 主题 |
|---|---|
| [design/README.md](design/README.md) | 前端控制台设计资产索引（不是设计契约索引） |
| [design/solver_naming_unification.md](design/solver_naming_unification.md) | 管线词表：`ab_step_*` / `aa_step_*` / setter 命名 |
| [design/evolution_refresh_device_only.md](design/evolution_refresh_device_only.md) | 演化刷新只在设备侧：约束与后果 |
| [design/ax_nonisothermal_variable_density.md](design/ax_nonisothermal_variable_density.md) | ax 非等温变密度：方程、变量口径与边界 |
| [design/acceptance_rescoping_2026-11-23.md](design/acceptance_rescoping_2026-11-23.md) | 验收判据重划提案：D1–D4 取代 C1–C6 的理由与成本（未生效） |
| [design/interface_heat_series_resistance.md](design/interface_heat_series_resistance.md) | 气固界面 `h = 2k_g/dx` 的串联热阻提议（OI-15，未实现） |
| [design/band_sdf_3d_analytic.md](design/band_sdf_3d_analytic.md) | 3D 带沉积的解析 SDF 权重提案（OI-36，`bandSdfMode: analytic` opt-in，未实现） |
| [design/dem-module.md](design/dem-module.md) | DEM 颗粒子系统：公共接口、`demModel` 闭集、9 道验证门与容差理由、已知验证缺口 |
| [design/multiphysics-capability-matrix.md](design/multiphysics-capability-matrix.md) | 多功能组合开发矩阵：能力 × 格式 × 验证状态、模块职责、P0–P5 进展与未接通道 |
| [design/lbm-dem-biomass-pyrolysis.md](design/lbm-dem-biomass-pyrolysis.md) | LBM-DEM 生物质热解：分辨率谱系、颗粒内 1D/代理模型、P0–P4 路线与接口契约 |
| [design/lbdem_pyrolysis_acceptance_design_2026-11-30.md](design/lbdem_pyrolysis_acceptance_design_2026-11-30.md) | LBM-DEM 热解验收：25 算例注册表、四判词判官、P0–P5 阶段门（可执行版） |
| [design/psc-moving-boundary.md](design/psc-moving-boundary.md) | PSC/IMB 动边界设计：固体分数碰撞混合、力/扭矩、2D/3D/ax × BGK/MRT/SLBM 接入点与分阶段状态 |
| [design/fixed_grid_amr_2d.md](design/fixed_grid_amr_2d.md) | 固定网格块结构 AMR：调度、粗细界面代数、多格式适配、不变量与已知限制 |
| [design/fixed_grid_amr_handoff.md](design/fixed_grid_amr_handoff.md) | AMR 实现交接：文件地图、踩坑表（症状→根因→修法）、能力矩阵、门怎么跑、后续任务入口 |
| [design/ab_pingpong_nee_boundary_shuttle.md](design/ab_pingpong_nee_boundary_shuttle.md) | AB 乒乓的 NEE 边界穿梭：为逐位等价做的设计，已试未成并回退（保留记录） |
| [design/ab_pingpong_default_decision.md](design/ab_pingpong_default_decision.md) | AB 乒乓默认值决策备忘：证据、`f_comp` 规范缓冲硬约束与 A–D 选项（待决策） |

带日期的设计说明（算法流程图、复盘、可行性调研、守卫分类快照、重构记录等）是**历史快照**，
按 R72 只作证据引用，不在本索引单列。

## 7 理论、外部数据与判决记录

| 文档 | 主题 |
|---|---|
| [theory/README.md](theory/README.md) | 由代码外移出来的物性/公式推导 |
| [reference/pyrolysis_kinetics_schemes.md](reference/pyrolysis_kinetics_schemes.md) | 热解动力学方案与参数来源 |
| [TDW_retired.md](TDW_retired.md) | 已退役开关的判决与退役条件记录 |

## 8 约定与环境

| 文档 | 主题 |
|---|---|
| [CONVENTIONS/PATHS.md](CONVENTIONS/PATHS.md) | 路径与文件管理约定 |


| 文档 | 主题 |
|---|---|
| [LBM_TOOLBOX_PLUGIN.en.md](LBM_TOOLBOX_PLUGIN.en.md) | 工具箱插件接口说明 |

## 10 证据与历史（按目录检索）

| 位置 | 内容 |
|---|---|
| [audit/](audit/) | 审计快照（带日期）；口径以当时绑定的 commit 为准 |
| [../tests/docs/experiments/](../tests/docs/experiments/) | 实验报告与读数台账（带日期） |
| [devlog/INDEX.md](devlog/INDEX.md) | 开发日志索引（一天一个文件，只追加） |
| [archive/](archive/) | 归档：规则书迁移索引、旧上下文 |
| [figures/](figures/) | 入库图（由脚本生成，可在报告里引用） |

本轮「核心文档去算例绑定」的搬运凭证（原句 → 处理 → 证据落点）见 [audit/core_docs_case_decoupling_2026-11-01.md](audit/core_docs_case_decoupling_2026-11-01.md)。

3D 与 ax 的孪生比对汇总（2026-11-16，修 18 个缺陷后的判决表与排除清单）：[audit/lbm3d_vs_lbm_ax_parity_2026-11-16.md](audit/lbm3d_vs_lbm_ax_parity_2026-11-16.md)。
| 3D/ax 比对判定口径（三方案） | docs/audit/parity_acceptance_criteria_proposal_2026-11-16.md |
- [lbm3d_vs_lbm_ax_verdict_zh_2026-11-16.md](audit/lbm3d_vs_lbm_ax_verdict_zh_2026-11-16.md) — 3D vs ax 比对结论（一页版，中文）
- [ax_vs_3d_pyrolysis_consistency_2026-11-18.md](audit/ax_vs_3d_pyrolysis_consistency_2026-11-18.md) — ax vs 3D 热解**实现**一致性（角色×格式表 + B1–B10 分歧 + `T_eq` 归因 + 常驻门）
- [lbm3d_pyrolysis_acceptance_2026-11-21.md](audit/lbm3d_pyrolysis_acceptance_2026-11-21.md) — 3D 热解**验收判据**（网格括号 C1–C4 + 零交点 + 明确排除项；`scripts/experiments/lbm3d_acceptance.py` 可复跑判定）
