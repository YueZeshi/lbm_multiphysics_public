# 三格式命名与代码格式统一规范（2D / 3D / ax）

决策：**硬切，不留别名**

目的：三个求解器（`LBM2D` / `LBM3D` / `LBM_ax`）对同一角色曾各用一套词汇，改一处要改两遍
（同一角色在 2D/3D 各有一份逐字相同的实现，同一修法要写两遍 + 两套位级验证）。本文件定下
**唯一规范词表**、每个旧名的去处、以及每类改动需要什么证据。

---

## 1. 为什么基准这样选（三者取最优，各取哪一块）

| 取哪一支的最优 | 理由 |
| --- | --- |
| **管线角色名 = ax** | ax 做过一次成体系的改革（AGENTS「管线函数不带文献名」），规范名 = `⟨streaming⟩_⟨role⟩` 且角色动词统一（`step` / `macro` / `init` / `prepare` / `collide` / `stream`），文献名只留在 oracle 模块与注释里的 Eq. 号 |
| **标量子步名 = 2D∩ax 的既有共识** | 2D 与 ax 已经在用同一对名字（`step_ab_scalar_sources` / `step_ab_macro_scalar`），**3D 才是异类**（`macro_scalar_dense` / `step_scalar_macro_kernel`）⇒ 并过去是两票对一票，不是新发明 |
| **一致表面 = 2D/3D 的 `common/_protocols.py`** | 三者同名函数几乎全在外层（`export_checkpoint` / `_ckpt_load_*` / `check_python` / `log_info`），说明 run-loop 表面已由 audit 统一并有 `tests/core/test_solver_protocol.py` 钉住 ⇒ 统一只在**物理内层**补课，不重做外层 |
| **格式（ruff）= 现配置 + 逐条解除抑制** | 目前 N802/N803 是被 `ignore` 压着的，存量违规仍在；「统一」必须包含把抑制变成规则，否则新表会被旧名继续稀释 |

## 2. 规范词表（角色 → 唯一名）

模式：`⟨streaming⟩_⟨role⟩_⟨object⟩[⟨variant⟩]`，全小写，BGK/MRT 写作 `_bgk` / `_mrt`，
`@ti.func` 内联助手带前导下划线；文献/GPU 术语只出现在 docstring 与注释。

| 角色（每步的执行时刻） | ax（基准） | LBM2D 旧名 | LBM3D 旧名 | 统一后 |
| --- | --- | --- | --- | --- |
| AB 流体 collide+stream（含流 BC、流宏量） | `ab_step_fluid` | `step_ab_fluid` + `step_ab_fluid_BGK/_MRT` | `step_kernel` | `ab_step_fluid`（核体 `_ab_step_fluid_bgk` / `_ab_step_fluid_mrt`） |
| 流宏量恢复 | `ab_macro_from_G` | `macro_fluid` | `macro_flow_sparse` | `ab_macro_from_f` / `_macro_flow_point`（存储名随格式：ax 是 `G`，2D/3D 是 `F`） |
| 纯固体格 TS collide+stream | — | `step_ab_solid_stream` | `step_solid_streaming_kernel` | `step_ab_solid_stream` |
| 标量源 + collide+stream | `step_ab_scalar_sources` | `step_ab_scalar_sources` | 融在流体核内（`_css_scalar_collide_source`） | `step_ab_scalar_sources` / `_ab_scalar_collide_source` |
| 标量宏量（G→g→S + 化学/源） | `step_ab_macro_scalar` | `step_ab_macro_scalar` | `step_scalar_macro_kernel` + `macro_scalar_dense` | `step_ab_macro_scalar` + `_macro_scalar_dense` |
| 步尾流 BC（NEE/ES/REG + sync） | — | 内联在 `_step_ab` | `step_bc_tail_kernel` | `step_ab_bc_tail` |
| NEE 后重算 rho/v | — | `sync_macro_from_f` | `sync_macro_from_f` | **已一致**，不动 |
| AB 单格流体助手 | — | `step_flow_point_BGK`（docstring 自称 AA/ET 共用） | `_css_fluid_point` | `_ab_fluid_point`；2D 那一支按实际角色改 `_flow_point_bgk`（AA/ET 共用体） |
| AA 编排 | `_step_aa`（ax 在 `step` 内） | `_step_aa` | `step_aa_kernel` | `_step_aa` |
| AA 两相位 | `aa_step_local_reverse` / `aa_step_neighbor_scatter` | `step_AA_kernel_BGK/_MRT`（单 pass） | `step_aa_flow_kernel` / `step_aa_scalar_kernel` | `aa_step_*`（去 `_kernel` 尾巴；变体在名字里） |
| AA 宏量 | `aa_macro_from_twisted` / `aa_macro_from_comp` | — | `aa_macro_recovery` + `aa_macro_{g_copy,fluid,solid}_kernel` | `aa_macro_recovery`（编排）+ `aa_macro_{g_copy,fluid,solid}`（去 `_kernel`） |
| SLBM | `_step_slbm` | `_step_slbm` + `_slbm_step_kernel_BGK/_MRT` | `slbm.step` + `slbm_{scalar_collide_stream,scalar_macro}_kernel` | `slbm_*`，一律去 `_kernel` 尾巴 |
| 固相标量宏量（AA/SLBM） | — | — | `macro_at` | `_aa_macro_point` |

**「去 `_kernel` 尾巴」的边界**：只有当**不存在同名 Python 编排入口**时才能去。仓库既有约定
是「拆 kernel 时编排入口名不变」（3D 的 `aa_macro_recovery` 拆三段、AB `step_kernel` 拆三段
都写明「编排入口名不变」），所以 `<role>` 包装 + `<role>_kernel` 是成对出现的。若去尾，
`@ti.kernel` 与同名包装落在同一个类体里 ⇒ **后定义的包装遮蔽先定义的核**，类属性只剩包装、
其内部调用变成自递归。`compileall` 与 ruff 都不报（语法合法、名字存在），只有 AST 级重复
def 扫描能抓 ⇒ 该扫描列为每批改名的强制门（§4）。

## 3. 硬切策略（不留别名，但要响亮）

- **内部符号**（`@ti.func` 助手、solver 私有方法）：直接改名，不留别名——仓库内调用点
  由脚本逐词替换 + `grep` 归零验证，外部无人依赖。
- **公开 API**（构造参数、`set_*` 方法、config 键）：改名 + **命名拒绝**。旧名不静默
  回落到新名，而是 `ValueError`/`TypeError` 指名「旧键 X 已改名 Y」并给出处——沿用仓库
  红线（`drho_cap` 键的「命名拒绝」先例）。
- **config 键**：`--check-config` 与加载器都要认新键并拒绝旧键；声明
  `basic.units` 的算例由迁移脚本逐键改写 + manifest 幂等校验（`units` SI-first 迁移
  已经建过这套工具，沿用）。
- **归档数字**：改名本身不动 fused kernel 的语句序列 ⇒ 位级可证（见 §4）。但**硬切后
  旧脚本/旧复现命令当场断**，归档腿的逐位复现路径 = `git archive` 改名前的树
  （先例：legacy 格式删除时明确记载「归档 legacy 数字不可再复现（逃生舱随格式删除）」）。

## 4. 不变性合同：哪类改动需要什么证据

| 改动类别 | 位级安全性 | 必须跑的证据 |
| --- | --- | --- |
| **合并之后**（任何一次 merge，不论有无冲突） | 文本零冲突**不代表语义零伤害** | 全仓 `ruff check`（默认含 **F821**）+ `tests/misc/test_merge_orphan_call_scan.py`（覆盖面含被删的**导入符号**，不只定义名）+ 对方 ref 上新增/改判的门**必须在合并树上重跑**。 |
| 每批改名的强制门（不分类别） | — | **AST 重复 def 扫描**（同一 class body 里出现两个同名 `def` = 遮蔽，Python 不报错）+ `compileall` + ruff 违规 profile 与基线逐项相同 + 旧名全仓归零 `grep` |
| 纯符号改名（不动任何一条语句、不新增/删除赋值） | 安全（Taichi 按名内联，发射顺序不变） | 隔离树 = 改名前 HEAD；3D 四腿 + 2D 两腿 `scripts/experiments/lbm3d_species_form_bitwise_ab.py` / `lbm2d_species_inlet_bitwise_ab.py` + ax `scripts/experiments/ax_bitwise_ab.py`，SHA256 全等 + 活性自检 |
| 把重复实现搬进 `common/`（跨模块移动代码） | **不安全**（同一函数落到不同内联位置/寄存器分配可移 ulp） | 上一条全部位级腿 + 2D/3D 全家回归 + ax 快道 |
| 同一格式内部把整块方法体搬进同目录新模块（逐字节复制、不改一条语句） | **分类上属于「不安全」**；同类搬动实测可为位级惰性，但仍按不安全类别取证 | 隔离树 = 拆分前 HEAD；`scripts/experiments/ax_bitwise_ab.py` 三格式 ×（thermal-only / chem 零速率 / chem 真烧失）SHA 全等 + 活性自检；ax 快道 + 标量 slow 门逐模块 |
| `_bchandler` 家族表驱动化（真重构 kernel） | **不安全** | 位级腿 + `scripts/audit_ax_cases.py` 全量 + OF 锚点重对标（`scripts/cases/of_macro_tga_anchors.py`）|
| 大小写/camelCase 公开 API 改名 | 不改数值，改接口 | 纯 Python 配置面（`test_species_diffusion_config` + `test_check_config_validation` + `test_case_factory`）+ 三格式 checkpoint 往返 `test_checkpoint_restart` |

规矩沿用：**声明「逐位」必须绑码树 commit**；活性指标先过（静止的场两棵树哈希「平凡相同」不算证据）。

**「改完跑 lint」不等于「合并完跑 lint」**：合并树上的全仓 ruff 与对方新增门是同一件事的
两半，缺一不可——前者抓被删的导入符号，后者抓语义。

## 5. 分批执行与状态

| 批次 | 内容（含必须带的门） | 状态 |
| --- | --- | --- |
| A1 | 3D 管线词汇并入统一表 + 2D/3D 大写变体小写化 + 去 `_kernel` 尾巴（纯改名，`ax` 零触碰）。强制门 = AST 重复 def 扫描 + `compileall` + ruff 违规 profile 与基线逐项相同 + 旧名全仓归零（口径 = **可执行面与活文档**；`tests/docs/experiments/*.md` 的 dated 记载按仓规不回写，由 §2 映射表解读）。 | **已落地**；位级证据与道次读数见 `docs/devlog/2026-09/2026-09-29.md` 的命名统一条 |
| A2 | 三格式模块职责头：每个模块 docstring 标题块后加 `Role:` / `Callers:` 两段（列 0 起、正文 4 空格缩进）；只更正**读代码后证伪**的陈旧职责段（不顺手润色）。三道常驻门：`scripts/experiments/module_role_inventory.py --check`（自证文件数，扫不到即 `NO TEETH` exit 1）、`scripts/experiments/module_role_header_audit.py`（头块点名的标识符必须活着，0 ghost）、`scripts/experiments/ast_docstring_only_diff.py <rev>`（docstring + 注释 only；基线须取**即将并入的对方 ref**）。 | **已落地**；读数、三道齿与勘误清单见 `docs/devlog/2026-09/2026-09-29.md` 同条 |
| A3 | 解除 ruff N802/N803 抑制（按文件分阶段），把违规变成 0 或显式 `# noqa` + 理由 | 待做 |
| A4 | ax 分层：把 D2Q5 温度/物种标量层从 `AxialFlowSolver` 整体搬进 `LBM_ax/_step_sources.py::AxialScalarSolver`，由 `AxialEvolution` 组合为 `self.scalar`（回应「flow 类不该带温度/化学场」的 TODO）。拆缝仪器 = `scripts/experiments/ax_scalar_layer_split.py`（逐方法体字节比对 + 双侧方法清单）；调用点面门 = `scripts/experiments/ax_scalar_layer_call_surface_scan.py`；强制门 = AST 重复 def 扫描 + `compileall` + ruff 违规 profile 与 HEAD 基线逐项相同 + F821/F811 归零。 | **已落地**；位级证据、道次与合并树复验见 `docs/devlog/2026-09/2026-09-30.md` |
| B1 | 2D/3D 重复的 mass_fraction 物种输运层抽进 `common/_species_transport.py`；ax 开放面闭合接同一套词汇 | 待做（需 kernel 位级证据） |
| B2 | BC setter 词表统一：2D `set_T_BC*` / 3D `set_TF_BCs*` / ax `set_TF_BC*` → 一套（含 `set_*_BC_value` 的单/复数与 `specie/species` 混用） | 待做（公开 API 硬切） |
| B3 | `_bchandler` 面循环脚手架表驱动化（2D/3D 各写的 4/6 面 pass） | 待做（P3，最贵） |
| B4 | checkpoint 键与 metadata 字段对齐（`ckpt_format` / `streaming` / `flow_format` / `species_form` / `scalar_stream_mode` 一套命名 + 版本门） | 待做 |
| C1 | 构造参数 camelCase → snake_case（`isThermal` / `isChemical` / `streaming_model` …）+ config 键同步 + 全量 configs 迁移 | 待做（破坏面最大，最后做） |

`tests/core/test_solver_protocol.py` 是这套统一的执行机构：每落地一批，就把新的规范名
加进 Protocol 与一致性门，否则改名会被下一次「顺手用回旧名」侵蚀。
