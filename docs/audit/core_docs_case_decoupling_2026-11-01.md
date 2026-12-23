# 核心文档与具体算例解耦（2026-11-01）

> 证据台账：2026-11-01 把核心文档里与具体算例绑定的内容（算例名、一次性读数、事故叙述、已失效的
> 脚本/路径引用）搬出正文、正文只留通用契约时，逐条记下「原句 → 处理 → 证据落点」。
> 规则见 `CONTRIBUTING.md`（R68 证据入库、R71 分层写、R72 日期与口径、R73 路径）；本文件不是新规则，
> 也不是新承诺，只用于复核搬运没有伤到契约。原句均逐字取自搬运前的版本，可用
> `git show <sha>:<path>` 复核（搬运前的树：`d0544ffd`）。

范围：`CONTRIBUTING.md`/`CONTRIBUTING.zh.md`、根层 README/PROJECT/DESIGN（含 `.zh.md`）、三语入口
`docs/README_{zh,en,fr}.md`、`docs/` 下
dev/config/api/design/theory/tutorials/CONVENTIONS/reference/llm 通用文档，以及 `docs/INDEX*.md`。
dated 报告（`docs/devlog/`、`docs/audit/`、`tests/docs/experiments/`、dated design 文档）按 R72
保持原样，继续作为证据。


## 1. CONTRIBUTING.md / CONTRIBUTING.zh.md（规则文件只留规则、为什么、怎么查）

范围：仅 `CONTRIBUTING.md`、`CONTRIBUTING.zh.md`。动作只有两种：**搬走证据**（删除）或**换成通用措辞**（改写）；
未新增规则、未改技术结论、未改命令有效性。所有被搬走的原文仍逐字保存在 git 历史
`git show c0be4389:CONTRIBUTING.md`（重建前最后一版，含全部历史叙事与读数），Lead 汇总见
`docs/audit/core_docs_case_decoupling_2026-11-01.md`。

### CONTRIBUTING.md

- 原句（可截断）："> 旧版（626 KB / 7018 行，106 个 `##` 节）逐字保存在 git 历史里：`git show c0be4389:CONTRIBUTING.md`"
  → 处理：改写为 "> 旧版全文（重建前最后一版，含全部历史叙事与读数）逐字保存在 git 历史里，取法见 §11；"
  → 证据落点：git 历史 `c0be4389:CONTRIBUTING.md`；分节处置 `docs/archive/AGENTS_2026-10-18_migration.md`

- 原句（可截断）："历史读数不得当现状引用（旧版把 250/119/131、153/236/322、252/142 三组过期计数当事实，全部作废）。"
  → 处理：改写为 "历史读数不得当现状引用；旧版曾把几组过期计数当事实，全部作废。"
  → 证据落点：git 历史 `c0be4389:CONTRIBUTING.md`；计数现状用 `git ls-files` / 各门自报分母复跑

- 原句（可截断）："（旧版 626 KB 因此只被注入前 10 %，等于一半规则没生效）。超预算时先归档历史节，再加规则。"
  → 处理：改写为 "（旧版因此只被注入前一小段，等于一半规则没生效）。超预算时先归档历史节，再加规则。"
  → 证据落点：git 历史 `c0be4389:CONTRIBUTING.md`（文件体量）

- 原句（可截断）："*为什么*：核显机与独显机同一算例墙钟差 7.9×，性能结论不可跨机搬运；旧版写死的「4 GB / 8 GB」预算反而误导。"
  → 处理：改写为 "*为什么*：同一算例的墙钟读数随机器显著不同，性能结论不可跨机搬运；硬件预算必须现场探，不得写死阈值。"
  → 证据落点：git 历史 `c0be4389:CONTRIBUTING.md`；现状用 `scripts/detect_arch.py` 现场复探

- 原句（可截断）："*为什么*：`ebdb5083` 的融合提交让 AA 孪生实现缺了 `_wall_mrt`/`_collide_mrt` 的 `row` 参数，编译期与 ruff 全放行，只在内核首步炸。"
  → 处理：改写为 "*为什么*：融合提交曾让孪生实现漏掉一个必选参数（`_wall_mrt`/`_collide_mrt` 的 `row`），编译期与 ruff 全放行，只在内核首步炸。"
  → 证据落点：git 历史 `c0be4389:CONTRIBUTING.md`、`git show ebdb5083`；守门 `scripts/dev/ti_call_arity_scan.py`

- 原句（可截断）："*为什么*：09-29 的入流面闭合缺陷就改了两遍又漏掉 ax。"
  → 处理：改写为 "*为什么*：同一缺陷曾改了两遍又漏掉 ax。"
  → 证据落点：git 历史 `c0be4389:CONTRIBUTING.md`；三格式矩阵 `scripts/experiments/extract_kernel_formulas.py census`

- 原句（可截断）："`dt` **不是自由旋钮**：改 `dt` 必须同步折入入流 LU 值，否则入流翻倍（见过 `ρ → 6.7e10`）。"
  → 处理：删除尾部括注 "（见过 `ρ → 6.7e10`）"；规则句保留为 "…否则入流翻倍。"
  → 证据落点：git 历史 `c0be4389:CONTRIBUTING.md`

- 原句（可截断）："*为什么*：8b2f0fb4 翻默认时 IBM 通道未跟随，2D IBM 工况 NaN 两个月。"
  → 处理：改写为 "*为什么*：翻默认值时 IBM 通道曾未跟随，2D IBM 工况长期 NaN。"
  → 证据落点：git 历史 `c0be4389:CONTRIBUTING.md`、`git show 8b2f0fb4`

- 原句（可截断）："禁止硬编码 `1−ω/2`——实测会把 Cd 3.5 读成 0.46。"
  → 处理：改写为 "禁止硬编码 `1−ω/2`——硬编码会让水动力读数错一个量级。"
  → 证据落点：git 历史 `c0be4389:CONTRIBUTING.md`；主题报告 `tests/docs/experiments/2d_force_weight_derivation_2026-09-14.md`

- 原句（可截断）："（面和只是线积分，实测只到环加权的 0.011…0.027 倍，**不能**与 Stokes/HS 数值比）"
  → 处理：改写为 "（面和只是线积分，与环加权差一个量级以上，**不能**与 Stokes/HS 数值比）"
  → 证据落点：git 历史 `c0be4389:CONTRIBUTING.md`

- 原句（可截断）："φ4 粗格拖曳读数偏高（3D 球 D=10 读 4.9 vs Clift-Grace 2.58 = +77 %；ax 球 +18…40 %，两尺互差随加密 15.7 %→4.6 %）⇒ 定量对标需 D ≥ 40。"
  → 处理：改写为 "φ4 粗格的拖曳读数系统偏高、两把尺的互差随加密收敛（见 L07）⇒ 定量对标需 D ≥ 40，粗格读数不作物理结论。"
  → 证据落点：git 历史 `c0be4389:CONTRIBUTING.md`；主题报告 `tests/docs/experiments/ax_drag_exact_integrator_default_2026-09-28.md`

- 原句（可截断）："*为什么*：钳位曾把每个 config 驱动的热算例静默压成 1 K 而有限性测试全绿。"
  → 处理：改写为 "*为什么*：钳位曾把所有 config 驱动的热算例静默压到地板温度，而有限性测试全绿。"
  → 证据落点：git 历史 `c0be4389:CONTRIBUTING.md`；主题报告 `tests/docs/experiments/2d_trange_linear_map_2026-10.md`

- 原句（可截断）："历史腿请求 `D=3e-5` 会坐临界点 ⇒ 1e13 / 1e37 发散。"
  → 处理：改写为 "请求的 `D_lu` 低于地板会坐临界点 ⇒ 读数发散。"
  → 证据落点：git 历史 `c0be4389:CONTRIBUTING.md`；主题报告 `tests/docs/experiments/ax_bgk_tau_measured_floor_2026-10-20.md`

- 原句（可截断）："（D3Q19 单元素越界曾造 1/36 幽灵动量，轨迹 diff 不可见）"
  → 处理：改写为 "（曾因单元素越界造出幽灵动量，轨迹 diff 看不见）"
  → 证据落点：git 历史 `c0be4389:CONTRIBUTING.md`；守门 `tests/flow/test_lbm3d_lattice_table_guard.py`

- 原句（可截断）："（例：`scripts/experiments/ast_docstring_only_diff.py --self-test` 7 探针全 PASS 才算可用）"
  → 处理：改写为 "（例：`scripts/experiments/ast_docstring_only_diff.py` 自带 `--self-test` 探针，全 PASS 才算可用）"
  → 证据落点：git 历史 `c0be4389:CONTRIBUTING.md`；探针脚本 `scripts/experiments/ast_docstring_only_diff.py`

- 原句（可截断）："「幅值级门」不等于「看得见该缺陷」（3D 多孔双计用缺省 NEE 的幅值门恒绿）。"
  → 处理：改写为 "「幅值级门」不等于「看得见该缺陷」（缺陷被缺省边界模型遮住时幅值门恒绿，见 L05）。"
  → 证据落点：git 历史 `c0be4389:CONTRIBUTING.md`；限制条目见本文件 L05

- 原句（可截断）："*为什么*：绿腿可能从未执行被测闭合（30 步 positivity 全绿，却在面值断言处炸）。"
  → 处理：改写为 "*为什么*：绿腿可能从未执行被测闭合（positivity 全绿，却在面值断言处炸）。"
  → 证据落点：git 历史 `c0be4389:CONTRIBUTING.md`

- 原句（可截断）："且哈希必须包含「被移动的那块场」（曾漏物种场 ⇒ 判据是空命题）。"
  → 处理：改写为 "且哈希必须包含「被移动的那块场」（漏掉被移动的场 ⇒ 判据是空命题）。"
  → 证据落点：git 历史 `c0be4389:CONTRIBUTING.md`；工具 `scripts/experiments/ax_bitwise_ab.py`

- 原句（可截断）："**本文件不得出现带日期的日志条目**（旧版正是这样长到 626 KB 的）。"
  → 处理：删除尾部括注 "（旧版正是这样长到 626 KB 的）"
  → 证据落点：git 历史 `c0be4389:CONTRIBUTING.md`

- 原句（可截断）："反例：旧文引用 `docs/<已删目录>/`（历史路径，真实目录是 `docs/reference/`）、引全仓 0 个入库 PDF（`.gitignore` 明确 local-only）、`configs/my_case.yaml`（被 gitignore）。"
  → 处理：改写为 "三类不可引用：已删/已改名的历史路径（现状以 `git ls-files` 为准）、不入库的外部文件（PDF 是 `.gitignore` 的 local-only）、被 gitignore 的本地配置（`configs/my_case.yaml`）。"
  → 证据落点：git 历史 `c0be4389:CONTRIBUTING.md`；现状用 `git ls-files` 复跑

- 原句（可截断）："「Development History」类节不得在本文件回潮（旧版正是这样长到 626 KB 的）。同一份日志不要留两个可编辑副本（旧 `docs/archive/AGENTS_HISTORY.md` 已改为指路桩）。"
  → 处理：改写为 "「Development History」类节不得在本文件回潮。同一份日志不要留两个可编辑副本（`docs/archive/AGENTS_HISTORY.md` 已是指路桩）。"
  → 证据落点：git 历史 `c0be4389:CONTRIBUTING.md`；`docs/archive/AGENTS_HISTORY.md`

- 原句（可截断）："| L01 | 2D 单缓冲 AA 的 NEE 边界时序偏差（壁面 0.3–0.7 %；Route B 后放大到 ~5.0 %）——单缓冲架构内不可修 |"
  → 处理：改写为 "| L01 | 2D 单缓冲 AA 的 NEE 边界时序偏差（壁面敏感读数可达百分比级偏置）——单缓冲架构内不可修 |"
  → 证据落点：git 历史 `c0be4389:CONTRIBUTING.md`；主题报告 `tests/docs/experiments/2d_nee_wall_root_cause_2026-09-15.md`

- 原句（可截断）："| L03 | MRT + IBM 在涡街工况（Re ≥ 100）失稳：umax ~4.3×U0 后 NaN@6.5k |"
  → 处理：改写为 "| L03 | MRT + IBM 在涡街工况（Re ≥ 100）失稳：速度过冲后 NaN |"
  → 证据落点：git 历史 `c0be4389:CONTRIBUTING.md`

- 原句（可截断）："| L04 | 3D `porous + fixedValue` 容量口径 `rho/R = 1.3889`，静止下静默 39 % 偏置（xfail 挂账） |"
  → 处理：改写为 "| L04 | 3D `porous + fixedValue` 容量口径与 2D 不一致，静止工况静默偏置（xfail 挂账） |"
  → 证据落点：git 历史 `c0be4389:CONTRIBUTING.md`；xfail 腿在 `tests/` 的 3D porous+fixedValue 门

- 原句（可截断）："| L05 | …（2D 已删） | 可见于 NEBB/ES 腿，NEE/REG 隐形；定态幅值约 −33 % |"
  → 处理：改写为 "| L05 | …（2D 已删） | 可见于 NEBB/ES 腿，NEE/REG 隐形；定态幅值有系统偏差 |"
  → 证据落点：git 历史 `c0be4389:CONTRIBUTING.md`

- 原句（可截断）："| L06 | 3D Bouzidi 长期不可编译（13/16 参缺陷） | **已在较早版本修复**，冒烟腿 `tests/flow/test_lbm3d_bc_model_smoke.py` 覆盖每种 `BC_MODEL` 各 1 步 |"
  → 处理：改写为 "| L06 | 3D Bouzidi 参数表缺陷曾长期不可编译（已修复） | 冒烟腿 `tests/flow/test_lbm3d_bc_model_smoke.py` 覆盖每种 `BC_MODEL` 各 1 步 |"
  → 证据落点：git 历史 `c0be4389:CONTRIBUTING.md`；冒烟门 `tests/flow/test_lbm3d_bc_model_smoke.py`

- 原句（可截断）："| L07 | ax IBM 粗格 φ4 界面拖曳偏高（+18…40 %，两把尺互差随加密 15.7 %→4.6 %）；标记级滑移异质 |"
  → 处理：改写为 "| L07 | ax IBM 粗格 φ4 界面拖曳偏高于真值，两把尺互差随加密收敛；标记级滑移异质 |"
  → 证据落点：git 历史 `c0be4389:CONTRIBUTING.md`

- 原句（可截断）："| L09 | WSL 内存预算（4 GB / 8 GB）不再适用于开发：已迁 Windows 原生 | … | —（历史归档；`CONTRIBUTING.zh.md` 已同步） |"
  → 处理：改写为 "| L09 | WSL 内存预算不再适用于开发：已迁 Windows 原生 | … | —（历史归档） |"
  → 证据落点：git 历史 `c0be4389:CONTRIBUTING.md`

- 原句（可截断）："| L13 | 2D MRT 壁面闭合的二阶外推失效：ghost mode 松弛率被 floor 到 ≥ω（`37cbbf17`）后，Poiseuille 壁面偏置从 −0.33 % 退化为 −0.85 %（R² 0.99992，节点 u_max −1.14 %） |"
  → 处理：改写为 "| L13 | 2D MRT 壁面闭合的二阶外推失效：ghost mode 松弛率被 floor 到 ≥ω 后，Poiseuille 壁面偏置显著退化 |"
  → 证据落点：git 历史 `c0be4389:CONTRIBUTING.md`、`git show 37cbbf17`

- 原句（可截断）："| L14 | `dev2d` 的 `combustion_front` 锚点（0.2193 m/s）早于 `1e09d6c2`「Trange 线性映射而非钳位」：钳位移除后 Arrhenius 源不再被节流，pin 版读数 2.705 m/s、T_max 4813 K |"
  → 处理：改写为 "| L14 | `combustion_front` 锚点是钳位时代定的：钳位移除后 Arrhenius 源不再被节流，锚点读数整体跑高、不再对应当前口径 |"
  → 证据落点：git 历史 `c0be4389:CONTRIBUTING.md`、`git show 1e09d6c2`；主题报告 `tests/docs/experiments/3d_clamp_removal_blocked_2026-10.md`

- 原句（可截断）："| L15 | pin 版两个应用算例不再可构造：`pyrolysis_particle` 的 `initialCondition.solid.zone` 覆盖 0 格（`_load_poro_solid` 拒绝），`pyrolysis_layer` 的 chemical BC 未给 type（`_load_chemical_bc` 报 ValueError） |"
  → 处理：改写为 "| L15 | pin 版两个应用算例不再可构造：一个的 `initialCondition.solid.zone` 覆盖 0 格（`_load_poro_solid` 拒绝），另一个的 chemical BC 未给 type（`_load_chemical_bc` 报 `ValueError`） |"
  → 证据落点：git 历史 `c0be4389:CONTRIBUTING.md`；主题报告 `tests/docs/experiments/ax_3d_pyrolysis_parity_2026-10-09.md`

- 原句（可截断）："环内自解流量约驱动标称的 3.7 %，剖面被压平（`uz_max/u_mean_driven` = 1.688 对解析 2.0，−15.6 %）"
  → 处理：改写为 "环内自解流量占驱动标称的可观份额，剖面被压平（`uz_max/u_mean_driven` 明显低于解析 2.0）"
  → 证据落点：git 历史 `c0be4389:CONTRIBUTING.md`；门 `tests/axisym/strict/test_guo2009_directed_z_bc.py`

- 原句（可截断）："| 旧版 AGENTS 全文（626 KB 逐字） | git 历史：`git show c0be4389:CONTRIBUTING.md`（重建前最后一版） |"
  → 处理：改写为 "| 旧版 AGENTS 全文（逐字） | git 历史：`git show c0be4389:CONTRIBUTING.md`（重建前最后一版，含历史叙事与读数） |"
  → 证据落点：git 历史 `c0be4389:CONTRIBUTING.md`

### CONTRIBUTING.zh.md

- 原句（可截断）："- 历史：重建前的 7018 行叙事在 `git show c0be4389:CONTRIBUTING.md`；旧版→新版逐节迁移索引见 `docs/archive/AGENTS_migration.md`；"
  → 处理：改写为 "- 历史：重建前的旧版全文在 `git show c0be4389:CONTRIBUTING.md`；旧版→新版逐节迁移索引见 `docs/archive/AGENTS_2026-10-18_migration.md`；"（去掉行数计数；迁移索引路径对齐主版真实文件）
  → 证据落点：git 历史 `c0be4389:CONTRIBUTING.md`；`docs/archive/AGENTS_2026-10-18_migration.md`（`Test-Path` = True）

- 原句（可截断）："**同一键在代码/文档/配置里的默认值必须一致**（已知反面案例见 L09）。"
  → 处理：改写为 "**同一键在代码/文档/配置里的默认值必须一致**（见主文件 R55）。"（L09 已不含默认值反例，指针改指承载该规则的 R55；未新增规则）
  → 证据落点：`CONTRIBUTING.md` R55（默认值以代码为准）

## 2. 根层文档与 docs/theory、docs/tutorials

范围：`README.md`、`PROJECT.md`、`PROJECT.zh.md`、`DESIGN.md`、`DESIGN.zh.md`、
`docs/theory/README.md`、`docs/tutorials/README.md`。以下每条都是「原文有、现已搬走/改写」的条目。

证据落点说明：`docs/audit/core_docs_case_decoupling_2026-11-01.md` 由 Lead 新建并汇总本 fragment；
`docs/devlog/2026-11/2026-11-01.md`、`docs/devlog/2026-10/2026-10-30.md`、`tests/docs/experiments/`
均已存在。

### README.md

- 原句（可截断）："Grid-independence and cross-format comparison tooling (thin-layer, porous-sphere
  ax-vs-3D). Conclusions are per-study and reported under `docs/audit/`; this README does not carry
  their readings."（改写前为："Thin-layer grid-independence studies (`scripts/*thin_layer*`) and
  ax-vs-3D porous-sphere comparison (`scripts/cases/compare_porous_sphere_ax_3d.py`). `DX=0.25 mm
  suffices for conversion timelines, but local axis temperature, peak temperature and product split
  are still NOT grid-independent` — reported under `docs/audit/`."）
  → 处理：删除网格无关性读数与具体网格尺寸，只留「工具存在 + 结论属单项研究」。
  → 证据落点：docs/audit/core_docs_case_decoupling_2026-11-01.md

- 原句（可截断）："## Coverage (10/10 pyrolysis formats) ... All pass at T=783K, 500 steps, 30×30 grid,
  zero NaN."
  → 处理：改为 "## Format matrix" + "The matrix lists the supported format combinations. Whether a
  combination is green is a test-lane question — see `tests/` and `CONTRIBUTING.md` §7, not this README."
  → 证据落点：docs/audit/core_docs_case_decoupling_2026-11-01.md

- 原句（可截断）："| `scripts/probe/ax_poiseuille_profile_fit.py` / `ax_slbm_poiseuille_experiment.py` |
  Axisymmetric Poiseuille / SLBM analysis (pytest collected 0 items from them under their old
  `tests/axisym/test_*.py` names) |"
  → 处理：改写为 "Axisymmetric Poiseuille / SLBM analysis — **manual probes** (`__main__` scripts with
  no `def test_`, so no lane runs them)"（去掉「某次收集到 0 项」的历史读数）。
  → 证据落点：docs/devlog/2026-11/2026-11-01.md

- 原句（可截断）："Hardcoding `1−ω/2` mis-scales the recovered force by that factor and returns a wrong
  drag coefficient."（改写前为："Hardcoding `1−ω/2` reads Cd 3.5 as 0.46."）
  → 处理：删具体 Cd 读数，保留机制（错一个因子 ⇒ 读错 Cd）。
  → 证据落点：docs/audit/core_docs_case_decoupling_2026-11-01.md

- 原句（可截断）："The three probe scripts were `tests/flow/test_ibm_*.py` until they were renamed; a
  probe named `test_*.py` is not a gate, which is how the `8b2f0fb4` IBM NaN went undetected for two
  months."
  → 处理：改写为 "so **no test lane runs them** — a probe named `test_*.py` is not a gate (`CONTRIBUTING.md`
  R59). The guards above are the ones that run."（删 commit 号与「两个月」事故时长）。
  → 证据落点：docs/devlog/2026-11/2026-11-01.md

- 原句（可截断）："That copy carried a 2019 third-party copyright notice, which was removed in commit
  `3051dbbc` (2026-10-30) after confirming that no source file in this repository is derived from
  Lettuce..."
  → 处理：改写为 "That copy carried a 2019 third-party copyright notice, which was removed after
  confirming that no source file in this repository is derived from Lettuce (independent Taichi
  implementation and module layout)."（删 commit 号与日期，保留 provenance 链接）。
  → 证据落点：docs/devlog/2026-10/2026-10-30.md

- 原句（可截断）："**Stable baseline:** `main` — 2D/3D solvers with thermal + chemistry + porous
  coupling, validated by the Park pyrolysis benchmark suite."
  → 处理：改写为 "validated against canonical pyrolysis benchmarks (readings in `docs/audit/` and
  `tests/docs/experiments/`)"（不再把某个具体机制套件当作验证论据）。
  → 证据落点：docs/audit/core_docs_case_decoupling_2026-11-01.md

### PROJECT.md

- 原句（可截断）："| Chemical reactions | ✅ | ✅ | Arrhenius, Park 6-rxn, T638, etc. |"
  → 处理：改写为 "| Chemical reactions | ✅ | ✅ | Arrhenius mechanisms, configurable |"（机制常量是
  case 数据，不钉具体机制名与工况）。
  → 证据落点：docs/audit/core_docs_case_decoupling_2026-11-01.md

- 原句（可截断）："| Sparse grid | ✅ | ✅ | `ti.root.pointer` block-sparse, 50-80% memory savings
  (high solid fraction) |" / "| Sparse consistency | ✅ | ✅ | sparse=dense bitwise, max|diff|=0 |"
  → 处理：改写为 "memory scales with the empty fraction of the grid" / "sparse and dense runs agree
  bitwise (gate)"（删实测百分比与 max|diff| 读数）。
  → 证据落点：tests/docs/experiments/

- 原句（可截断）："| LBM2DInput | User configuration interface (65+ setter methods) |"
  → 处理：改写为 "(setter surface)"（删易变计数）。
  → 证据落点：docs/audit/core_docs_case_decoupling_2026-11-01.md

- 原句（可截断）："| Poiseuille flow | 2D AB BGK | flow-rate error < 1% |" /
  "| Lid-driven cavity | 2D/3D AB + AA | stable for Re=100-1000 |" /
  "| Bouzidi curved wall | 2D AB BGK | no NaN after 200 steps |"
  → 处理：Result 列换成 Gate 列（`tests/flow/test_lbm2d_poiseuille.py`、`test_lid_driven_cavity.py`、
  `test_lbm2d_bouzidi_aa.py`）+ 一句 "Numeric pass bands belong to the gates; this overview does not
  restate them."
  → 证据落点：tests/docs/experiments/

- 原句（可截断）："| T638_4mm | 638K isothermal pyrolysis | `configs/<case>.yaml` | ..." /
  "| Tube furnace pyrolysis | Three-layer asbestos+biomass |"（Pryolysis Cases 表，含
  `park_6rxn_calibrated`、`OF_cylinderCONV`、`T879_volrad`、`tube_furnace_biomass`）
  → 处理：整表删除，改为通用段：case 是 `configs/` 下的 YAML 数据（`git ls-files configs`），本
  overview 不钉 case 名/工作点/读数。
  → 证据落点：docs/audit/core_docs_case_decoupling_2026-11-01.md

- 原句（可截断）："### Tube Furnace Pyrolysis / **Physical setup**: tube furnace 0.12m × 0.03m with
  three layers. / **Multi-temperature experiments**: 600K, 700K, 800K, 900K / **Park 6 reaction
  mechanism**: （A/b/Ea 六行表）/ **Results**: T(K) | Runtime | Mass conservation 600 ✅(pending) ..."
  → 处理：整节删除，替换为 "### Reaction mechanism"：Arrhenius 动力学（A、b、Ea、化学计量、deltaH）由
  case 文件给出，机制常数是配置数据。
  → 证据落点：docs/audit/core_docs_case_decoupling_2026-11-01.md

- 原句（可截断）："### 2D Performance ... | Poiseuille (200×50) | 10,000 | AB BGK | CPU | ~150 |"
  "| Tube furnace (240×60) | 14,400 | AA BGK | GPU | ~1200 |" "### 3D Performance ... | Cavity (100³) |
  1,000,000 | AB MRT | GPU | ~3200 |" "### Backend Comparison | CUDA GPU | 5-8× |" ... "| Metal | 2-4× |"
  → 处理：三张表整段删除（MLUPS 定义公式保留），改为「吞吐随机器/后端/网格变化，用
  `python scripts/detect_arch.py` 现场探、在目标机上自测；CPU 为参考后端」。
  → 证据落点：docs/audit/core_docs_case_decoupling_2026-11-01.md

- 原句（可截断）："**Fixed** (8 items): 1. 22 star imports → explicit imports ✅ ... 8. ALL_CAPS→snake_case
  rename (301 changes in 18 files) ✅"
  → 处理：Fixed 清单整段删除（"301 changes in 18 files" 等易变计数），只留 "Audit reports, and the
  item-by-item findings behind them, live under `docs/audit/`."
  → 证据落点：docs/audit/

- 原句（可截断）："See skill `reference/lbm-optimization-ideas` (9 search rounds, 41 directions)."
  → 处理：改写为 "See skill `reference/lbm-optimization-ideas` for the catalogue of directions."
  → 证据落点：docs/audit/core_docs_case_decoupling_2026-11-01.md

- 原句（可截断）："## Case Gallery | Park 6-rxn calibration | ... | `configs/park_macro_ax_m3_<T>_asphere_dry.yaml` |"
  → 处理：整表删除，改为通用段（calibration / isothermal / convection / radiation / layered furnace /
  ideal gas / temperature scans 作为类别，实际文件用 `git ls-files configs` 列）。
  → 证据落点：docs/audit/core_docs_case_decoupling_2026-11-01.md

- 原句（可截断）："# Verify mode (10000-step quick test) / lbm -c config.yaml --verify -v 1"
  → 处理：改写为 "# Verify mode (lightweight diagnostics)"（删具体步数）。
  → 证据落点：docs/audit/core_docs_case_decoupling_2026-11-01.md

### PROJECT.zh.md

- 原句（可截断）："git clone <仓库> && cd /mnt/d/yzs/lbm"
  → 处理：改写为 "git clone <仓库> && cd lbm_multiphysics"（删本机 WSL 绝对路径）。
  → 证据落点：docs/audit/core_docs_case_decoupling_2026-11-01.md

- 原句（可截断）："lbm -c config.yaml --slbm         # 简化 SLBM 求解器 (~10× GPU 加速)" /
  "SLBM（不存分布函数，~10-15× GPU 加速）"
  → 处理：改写为 "（GPU 带宽受限时收益最大）" / "带宽受限 GPU 上收益最大"（删机器性能倍数）。
  → 证据落点：docs/audit/core_docs_case_decoupling_2026-11-01.md

- 原句（可截断）："标记：`flow`, `scalar`, `slbm`, `regression`, `slow`（共 693+ 个，43 个标记为 slow）。"
  → 处理：改写为 "标记：`flow`, `scalar`, `slbm`, `regression`, `slow`。用例数量随树变化，不在此处写死
  ——用 `pytest --collect-only -q` 现取（`CONTRIBUTING.md` R72）。"
  → 证据落点：docs/audit/core_docs_case_decoupling_2026-11-01.md

- 原句（可截断）："| 1 | Poiseuille 流 (BGK/MRT) | flow | ✅ |"（基准用例表的状态列，5 行全 ✅）
  → 处理：删除状态列，并补一句「是否通过取决于测试道次，见 `tests/` 与 `CONTRIBUTING.md` §7；本页不记门次/读数」。
  → 证据落点：tests/docs/experiments/

- 原句（可截断）："make test-all                        # 全部测试（跳过 slow）"
  → 处理：改写为 "make test-all                        # 全量（含 slow，串行 runner）"（原注释与
  Makefile 不符：`test-all` = 串行 runner + `-m "slow or not slow"`，跳过 slow 的是 `test-fast`）。
  → 证据落点：Makefile（`test-all` / `test-fast` 两个 target 的定义）

### DESIGN.md

- 原句（可截断）："**Benchmark (CPU x64, 1000×400):** 75 MLUPS (BGK), 76 MLUPS (MRT)."
  → 处理：改写为 "**Throughput:** not a design constant — measure it on the machine and the case at
  hand (see `PROJECT.md` §Performance). The buffer traffic above is why AA or SLBM usually win on GPU."
  → 证据落点：docs/audit/core_docs_case_decoupling_2026-11-01.md

- 原句（可截断）："**GPU-recommended.** No extra buffer. **Benchmark:** 126 MLUPS (+68% vs AB)."
  → 处理：改写为 "**GPU-recommended.** No extra buffer: one fused kernel and no F buffer is what makes
  it beat AB on large grids."（删读数与百分比，保留机制）。
  → 证据落点：docs/audit/core_docs_case_decoupling_2026-11-01.md

- 原句（可截断）："**Benchmark:** 126 MLUPS (BGK), 84 MLUPS (MRT)."
  → 处理：改写为 "**Bandwidth-oriented:** stores ρ and u only (4 floats/cell) instead of a distribution
  set, so it wins when the run is memory-bound."
  → 证据落点：docs/audit/core_docs_case_decoupling_2026-11-01.md

- 原句（可截断）："- D2Q9: 59 nonzero / 81 entries, d'Humières convention, verified at import time (max
  error 2.22e-16)"
  → 处理：改写为 "... d'Humières convention — the matrix check is a test-lane assertion, not an
  import-time side effect"（同时消掉与 PROJECT.md「Matrix validation moved from import-time to tests/」
  的矛盾，并删 2.22e-16 读数）。
  → 证据落点：tests/docs/experiments/

- 原句（可截断）："→ scalar mass loss of 36%/10K steps." / "**Result:** 36% → ~2% mass loss over 10K steps."
  → 处理：改写为 "→ scalar mass drifted away without bound over a long run." 与 "**Result:** scalar mass
  loss drops from a run-invalidating drift to a residual inside the conservation band the gate asserts
  (`CONTRIBUTING.md` R32). The measured band belongs to the report that produced it, not to this design note."
  → 证据落点：docs/audit/core_docs_case_decoupling_2026-11-01.md

- 原句（可截断）："| LBM3D/_boundary.py | 1,240 lines | **697 lines** | **-44%** | / | LBM2D/_boundary.py |
  718 lines | **493 lines** | **-31%** |"
  → 处理：表格删除，改为「重构的行数是所跑那棵树的快照（`CONTRIBUTING.md` G1）；结构结论是 axis-helper 模式」。
  → 证据落点：docs/devlog/2026-11/2026-11-01.md

- 原句（可截断）："File: 354 lines → **149 lines** (-58%)."
  → 处理：改写为 "File: one module, two template functions instead of twelve near-copies."
  → 证据落点：docs/devlog/2026-11/2026-11-01.md

- 原句（可截断）："The former sub-grid particle model (`src/LBM/particle/`, `ParticleBag`) was removed in
  (commit 89d8030)." / "Template: `configs/dpm_settling_2d.yaml`."
  → 处理：前者改写为 "has been removed — see the devlog for the change."；后者改写为 "Template: start
  from a DPM case under `configs/` (`git ls-files configs`)."
  → 证据落点：docs/devlog/2026-11/2026-11-01.md

- 原句（可截断）："There is no `docs/theory/` knowledge base; do not recreate one.  Theory,
  implementation audits and source materials live in: ..."
  → 处理：改写为指路 `docs/theory/README.md`（该文件真实存在，且被 `docs/` 索引层引用），其余四条
  `docs/audit/`、`docs/dev/`、`docs/reference/`、`tests/docs/experiments/` 保留。
  → 证据落点：docs/theory/README.md（目录本体；矛盾记录见 docs/audit/core_docs_case_decoupling_2026-11-01.md）

- 原句（可截断）："- 3D `step_aa_kernel` (284 lines) → 3 `@ti.func` sub-functions / - Shared IO mixin:
  `_shared_io.py` eliminates ~400 lines × 2 ... - **Project total:** 21,088→20,561 lines (-527 lines,
  -2.5%, now ~25,184) ... - **Mass conservation fix:** ... (36%→2% loss)"
  → 处理：逐条删行数与项目总行数、删质量守恒读数；保留重构本身的条目。
  → 证据落点：docs/devlog/2026-11/2026-11-01.md

### DESIGN.zh.md

- 原句（可截断）："无需额外缓冲区。**GPU 推荐**——RTX 4060 上比 AB 快 20-46%。"
  → 处理：改写为 "无需额外缓冲区。**GPU 推荐**——省掉 F 缓冲区与多余的 kernel 启动，这是它在大网格上
  胜过 AB 的原因；具体倍数随机器与网格而变，现场测法见 `PROJECT.md` §Performance。"（删机器型号与倍数）。
  → 证据落点：docs/audit/core_docs_case_decoupling_2026-11-01.md

- 原句（可截断）："在带宽受限 GPU 上比完整 LBM **快 ~10-15 倍**（1000×400 网格：8743 vs 452 MLUPS）。"
  → 处理：改写为 "每格只存 4 个量，带宽受限 GPU 上收益最大；具体倍数随机器与网格而变，现场测法见
  `PROJECT.md` §Performance。"
  → 证据落点：docs/audit/core_docs_case_decoupling_2026-11-01.md

- 原句（可截断）："单个 `apply_NEE_flow_face(face, ...)` 替代 8 个重复的逐面函数。代码量减少约 60%。"
  → 处理：改写为 "单个 `apply_NEE_flow_face(face, ...)` 取代 8 个重复的逐面函数——一个逐面入口 +
  编译期面分派，而不是 8 份近似副本。"
  → 证据落点：docs/devlog/2026-11/2026-11-01.md

- 原句（可截断）："旧版嵌入式颗粒亚网格模型（`ParticleBag`）已于 移除，不应作为当前能力使用。"
  → 处理：改写为 "旧版嵌入式颗粒亚网格模型（`ParticleBag`）已被移除，不应作为当前能力使用。"（原句
  在日期被剥离后留下语法空洞，补成通顺句）。
  → 证据落点：docs/devlog/2026-11/2026-11-01.md

- 原句（可截断）："**AOS → SOA** 迁移已在 LBM2D 中完成。... 结果：+9-20%（AA 大网格）。AB 和化学密集型
  场景增益较小。"
  → 处理：改写为 "收益在 AA 大网格上最明显，AB 与化学密集型场景增益较小；具体幅度随机器与网格而变。"
  → 证据落点：docs/audit/core_docs_case_decoupling_2026-11-01.md

- 原句（可截断）："- 3D `step_aa_kernel`（284 行）→ 3 个 `@ti.func` 子函数 / 共享 IO mixin：
  `_shared_io.py` 消除 2D/3D 各约 400 行重复"
  → 处理：删行数，保留结构结论。
  → 证据落点：docs/devlog/2026-11/2026-11-01.md

### docs/theory/README.md

- 原句（可截断）："1. **瞬时分母**（`alpha = k/(cp*rhos)`，rhos 随 FIX 存量下降 630→95.3）：粒子中心格
  t∈[150,200]s 内 `alpha` 从 1.65e-7 飙到 1.40e-6 m²/s（**8.5×**），sqrt(alpha*t) 在 300 s 达 20.5 mm >
  12.7 mm 颗粒半径 ⇒ 颗粒提前「热薄」，中心跟随外壳温度。"
  → 处理：改写为 "`rhos` 随 FIX 存量下降；炭化过程中 `rhos` 大幅下降，`alpha` 随之上漂一个量级，
  `sqrt(alpha*t)` 的增长使颗粒中心在算例末段提前「热薄」、跟随外壳温度——实测读数属于产生它的算例，
  见 `docs/audit/`。这不是 OF 行为。"（保留否决理由，删工况时长/具体数值）。
  → 证据落点：docs/audit/core_docs_case_decoupling_2026-11-01.md

- 原句（可截断）："2. **矩阵密度** `rhos/solid`（对体相有效 k 双重计 `(1-ε)`）：同点 `alpha = 9.92e-8`
  （**1.67× 偏小**，静默加倍固相阻力）。"
  → 处理：改写为 "同点 `alpha` 偏小 `1/solid` 倍（静默加倍固相阻力）。"（9.92e-8 是具体格点读数）。
  → 证据落点：docs/audit/core_docs_case_decoupling_2026-11-01.md

- 原句（可截断）："再按固相分数缩放 k 是双重计数（实测 `alpha` 掉 1/solid=1.67×）。"
  → 处理：改写为 "再按固相分数缩放 k 是双重计数（`alpha` 掉 `1/solid` 倍）。"
  → 证据落点：docs/audit/core_docs_case_decoupling_2026-11-01.md

- 原句（可截断）："**表达不了该项**。879 K 实测径向传导阻力 OF 比本仓高 **2.18×**（charred shell
  `1-φ=0.10..0.14`）。"
  → 处理：改写为 "在炭化壳层（`1-φ` 很小）的工况下实测 OF 的径向传导阻力显著高于本仓（读数属于该工况，
  见 `docs/audit/`）。"
  → 证据落点：docs/audit/core_docs_case_decoupling_2026-11-01.md

- 原句（可截断）："切勿「修正」调用方而除以单元格体积：`1/dx³ = 1e9`（生产网格）。"
  → 处理：改写为 "切勿「修正」调用方而除以单元格体积：那个因子随网格加密放大（`1/dx³`）。"（1e9 是
  特定生产网格的读数）。
  → 证据落点：docs/audit/core_docs_case_decoupling_2026-11-01.md

- 原句（可截断）："在 `omega=1.990` 下为 **+5.9e-8/步**，系统性、随步数线性。TS 快照每步把该余量导入
  体积账 ⇒ 闭系库存漂移 **+5.84e-8/步 = +5.89e-3 / 1e5 步**（径向算子 oracle 的全部 raw RMS/amp=0.0120
  残差；去漂后达 f32 地板 3e-4）。"
  → 处理：改写为 "（每步偏差正比于 `omega*2.98e-8`，系统性、随步数线性）... 闭系库存按此速率线性漂移，
  其量级与径向算子 oracle 的原始残差同阶（去漂后才落到 f32 地板）。"（保留解析式
  `1+2.98e-8`，删某次 omega 与漂移读数）。
  → 证据落点：docs/audit/core_docs_case_decoupling_2026-11-01.md

- 原句（可截断）："绝热 Bessel 特征模衰减到解析率，err 3.2e-4（旧「0.88..0.99 算子」读数是 pre-units-fix，
  已撤回）。"
  → 处理：改写为 "绝热 Bessel 特征模衰减到解析衰减率（旧的「0.88..0.99 算子」读数是 pre-units-fix 的，
  已撤回）。"（3.2e-4 是探针读数）。
  → 证据落点：tests/docs/experiments/

- 原句（可截断）："把反射 `q3` patch 进 replica 会双重计数，曾试过并**回退**（均匀场误差 40×、轴流通
  符号翻转）。"
  → 处理：改写为 "（均匀场被显著高估、轴流通符号翻转）"（40× 是那次试点读数）。
  → 证据落点：docs/audit/core_docs_case_decoupling_2026-11-01.md

- 原句（可截断）："实测：均匀 sub-Trange 态、四面临绝热，未守卫 **-158.7 K / 20 步**，守卫 **+10.3 K**
  （环体积加权库存两者皆守恒 ⇒ 伪径向泵，非能量泄漏）。"
  → 处理：改写为 "探针实测（均匀 sub-Trange 态、四面临绝热）：未守卫在几十步内把温度推向负值，守卫后
  保持正；环体积加权库存两者皆守恒 ⇒ 伪径向泵，非能量泄漏。"
  → 证据落点：tests/docs/experiments/

- 原句（可截断）："弱可压压力载体须吸收全部不平衡 ⇒ 热腿过载（`rho_max→2.6`，t≥783 K NaN）。"
  → 处理：改写为 "（`rho_max` 冲高，热腿进入 NaN）"（783 K 是具体算例温度）。
  → 证据落点：docs/audit/core_docs_case_decoupling_2026-11-01.md

- 原句（可截断）："- `expansion` 进密度是**错账**：在 688 K 撤回 81.3% 局部气体却无流补位。"
  → 处理：改写为 "- `expansion` 进密度是**错账**：它会撤回局部气体却不给流场补位（实测读数属于产生它的
  算例，见 `docs/audit/`）。"
  → 证据落点：docs/audit/core_docs_case_decoupling_2026-11-01.md

- 原句（可截断）："**幅度警告**：在其构建腿（u_max 0.285 vs 0.3 limiter）只改结果 **1.4e-5**——281/16200
  格带 Darcy 阻力且最快 20 格 `coefDarcy=0` ⇒ 容量构造上为 1。"
  → 处理：改写为 "在构建它的算例里，修正量被容量构造性稀释——带 Darcy 阻力的格子只占很小一部分，最快的
  那些格子 `coefDarcy=0` ⇒ 容量构造上为 1，因此改动只落在很小的量上。具体读数属于该算例（见
  `docs/audit/`）。"（保留 `scripts/experiments/ax_expansion_drive_census.py` 指路）。
  → 证据落点：docs/audit/core_docs_case_decoupling_2026-11-01.md

### docs/tutorials/README.md

- 原句（可截断）："```bash\n# Create virtual environment\nuv venv .venv\n\n# Activate it\nsource
  .venv/bin/activate  # Linux/Mac\n# or\n.venv\\Scripts\\activate  # Windows\n\n# Install dependencies\nuv sync\n```"
  → 处理：改写为 "`make setup`（唯一入口：建 venv + `uv sync` + 依赖自检）+ 保留激活步骤"（`uv venv`
  被 `CONTRIBUTING.md` §2 R02 明确禁止——会绕过 `uv.lock`）。
  → 证据落点：CONTRIBUTING.md §2（安装表：`make setup` 唯一入口）

- 原句（可截断）："- Python 3.9+"
  → 处理：改写为 "- Python 3.12 (the exact pin lives in `pyproject.toml` under `requires-python`)"
  （`pyproject.toml` 实为 `requires-python = "==3.12.*"`）。
  → 证据落点：pyproject.toml（`requires-python`）

- 原句（可截断）："**Last Updated**:  \n**Version**: 0.7.0"
  → 处理：整段删除（空日期 + 与 `pyproject.toml`/`PROJECT.md` 的 `0.2.0` 冲突的版本号），改为一句
  「维护性说明（版本 pin、运行说明）跟着代码与 `CONTRIBUTING.md` 走，本页只描述 notebook，不是树快照」。
  → 证据落点：pyproject.toml（`version = "0.2.0"`）

## 3. docs/dev 通用指南 A（边界条件、checkpoint、单位、文档规范）

范围（只这 5 个文件）：
`docs/dev/boundary-condition-system.md`、`docs/dev/boundary-condition-theory.md`、
`docs/dev/checkpoint_restart_guide.md`、`docs/dev/units_guide.md`、`docs/dev/doc-conventions.md`

格式：`## <原文件相对路径>` + 逐条 `- 原句（可截断）："..."` / `→ 处理：...` / `→ 证据落点：...`。
"原句"一律逐字摘自改动前的 HEAD 版本，可用 `git show HEAD:docs/dev/<file>` 复核；
本文件只作搬运凭证，不是新规则、不是新承诺。

---

### docs/dev/boundary-condition-system.md

- 原句（可截断）："> 重建依赖分布函数，对 SLBM 不适用。SLBM 宏量级 BC 由 `tests/flow/test_lbm2d_slbm_flow.py` 验证（Step 4）：Poiseuille R²=0.99996、wallu=0、BC_FLOW 全类型 2000 步有限。"
  → 处理：改写为覆盖范围（"Poiseuille 剖面回归、壁面无滑移、各 `BC_FLOW` 类型的有限性"），删读数与步数
  → 证据落点：`git show HEAD:docs/dev/boundary-condition-system.md`；读数归 Lead 汇总 `docs/audit/core_docs_case_decoupling_2026-11-01.md`

- 原句（可截断）："**AA 变体（）**：`apply_NEBB_flow_face_AA` … 验证：`tests/flow/test_lbm2d_nebb_aa.py`（16 项）。"
  → 处理：去空括号 `（）`；删测试计数"（16 项）"
  → 证据落点：同上（R72：不写易变计数）

- 原句（可截断）："**AA 变体（）**：REGULARIZED_AA / BOUZIDI_AA 均已实现 … 验证：`tests/flow/test_lbm2d_regularized_aa.py`（28 项）、`tests/flow/test_lbm2d_bouzidi_aa.py`（18 项）。"
  → 处理：去空括号；删"（28 项）/（18 项）"
  → 证据落点：同上

- 原句（可截断）："（`_boundary.py:235` 的 `ti.static(self.bc[2] != BC_FLOW.periodic)` 守卫）"
  → 处理：去掉未绑 commit 的行号 `:235`（R72：行号引用必须绑 sha）
  → 证据落点：`git show HEAD:docs/dev/boundary-condition-system.md`

- 原句（可截断）："### 4.2 LBM3D 边/角点（推广， 进行中）"
  → 处理：改写为"（3D 推广）"，删进度状态与残留逗号
  → 证据落点：同上

- 原句（可截断）："周期流把出口扰动带至入口角 → ρ 漂移 1-12% → 弱可压缩 EOS 耦合 → 流场 NaN。"
  → 处理：读数改为定性（"ρ 漂移逐步放大 → 弱可压缩 EOS 耦合 → 流场 NaN"）
  → 证据落点：同上；读数归 Lead 汇总

- 原句（可截断）："## 7. 验证（LBM2D BGK 基准，）"
  → 处理：去空逗号（"（LBM2D BGK 基准）"）
  → 证据落点：同上

- 原句（可截断）："| `tests/debug_lbm_ax_ab_poiseuille_profile.py` | 流场 inlet/outlet (LBM_ax AB) | ✅ 稳定，u_max 命中解析值 |"
  → 处理：删除该行（脚本已不在仓库；doc-links 的 known-missing 因此减 1）
  → 证据落点：`git show HEAD:docs/dev/boundary-condition-system.md`；脚本生命周期见 `docs/devlog/2026-11/2026-11-01.md`

- 原句（可截断）："| `tests/debug_lbm2d_bgk_scalar_bc.py` | 标量 Dirichlet | ✅ 热/冷 BC 精确命中，单调线性，AB+AA |"
  → 处理：删除该行（脚本已不在仓库）
  → 证据落点：同上

- 原句（可截断）："| `test_diffusion_accuracy.py::TestGaussianDiffusionBGK` | 标量周期扩散 | ✅ 4/4 (AB+AA × 500/2000 步) |"
  → 处理：结果列改为"✅ AB/AA 两条路径"，删 `4/4` 计数与步数组合
  → 证据落点：`git show HEAD:docs/dev/boundary-condition-system.md`

- 原句（可截断）："标量 Dirichlet 验证数值（`_tn` 归一化）：热端 `s_BC=0.8540` → 命中 0.8540 / 冷端 `s_BC=0.0540` → 命中 0.0540 / 剖面单调、min=0.0540、max=0.8540"
  → 处理：改写为验收判据（"两端 `s_BC` 精确命中、剖面单调、min/max 落在两端 BC 值之间；AB 与 AA 同判"）
  → 证据落点：`git show HEAD:docs/dev/boundary-condition-system.md`；具体数值归 Lead 汇总

- 原句（可截断）："`tests/debug_lbm2d_bgk_scalar_bc.py` — 最小复现 + 断言。运行：`uv run python tests/debug_lbm2d_bgk_scalar_bc.py`"
  → 处理：整段删除（脚本不存在；且仓库禁用 `uv run`）；保留契约"`set_s_BC_value` 必须传物理 K"
  → 证据落点：同上

- 原句（可截断）："传已归一化值会二次归一化导致 BC 漂移（本测试曾因此 FAIL）。"
  → 处理：删掉"（本测试曾因此 FAIL）"这段某次运行的历史
  → 证据落点：同上

- 原句（可截断）："> 本文后续引用的 `tests/debug_*` ad-hoc 调试脚本已在仓库清理中被移除。"
  → 处理：改写为不点具体脚本模式名的迁移说明（保留"验证职责归 pytest 套件"这一条通用信息）
  → 证据落点：同上

### docs/dev/boundary-condition-theory.md

- 原句（可截断）："> 项目：`D:/yzs/lbm`（Taichi 多物理场 LBM 框架）"
  → 处理：改为"本仓库（Taichi 多物理场 LBM 框架）"，删本机绝对路径
  → 证据落点：`git show HEAD:docs/dev/boundary-condition-theory.md`

- 原句（可截断）："以及本轮（任务 2）修复的缺口与验证。"
  → 处理：删任务编号，改写为"已修缺口的定位与验证判据"
  → 证据落点：同上

- 原句（可截断）："## 3. 标量边界归一化原理（本轮修复核心）"
  → 处理：去"（本轮修复核心）"这一轮次标记
  → 证据落点：同上

- 原句（可截断）："Zou/He 速度与压力边界（…AB/AA 均有； 起 LBM2D AA 支持 `apply_NEBB_flow_face_AA`）"
  → 处理：修顺为"LBM2D AA 由 `apply_NEBB_flow_face_AA` 支持"（原句"； 起"是此前删日期留下的残句）
  → 证据落点：同上

- 原句（可截断）："## 4. 本轮修复清单（任务 2）" + 五个小节标题的 "（🔴→✅）" / "（🟡→✅）"
  → 处理：标题改为"## 4. 已修缺口与实现要点"，删全部状态 emoji 与任务号（留"修复 1…5-8"编号，因 §5 矩阵按编号引用）
  → 证据落点：同上

- 原句（可截断）："**验证**：`tests/debug_lbm3d_scalar_bc_smoke.py`（10×4×4 最小网格，BGK，AB/AA；温度 + 双物种 + 压力驱动流 ρ_out=0.85），见 §6。"
  → 处理：改写为验证判据（"温度与多物种在 AB/AA 下均精确命中边界值、剖面单调"）
  → 证据落点：同上

- 原句（可截断）："**验证**：`tests/scalar/test_species_bc_rho_normalization.py`（AB+AA+一致性，3 项 PASS）。"
  → 处理：保留现役 pytest 路径，删"3 项 PASS"
  → 证据落点：同上

- 原句（可截断）："**验证**：`tests/debug_lbm_ax_aa_flow_bc.py` 与 `tests/debug_lbm_ax_ab_flow_bc.py`（BGK/MRT × pressure/velocity，各 4 项 ALL PASS）。"
  → 处理：改写为判据（"z 面压力/速度两类 BC 在 BGK/MRT 两种碰撞下均稳定命中"）
  → 证据落点：同上

- 原句（可截断）："**问题**：`tests/debug_lbm3d_diag_x1.py` 显示物种 S_A 剖面 x=1/x=8 恰好 0、边界邻格 ΣG_comp 为负、Yall≤1e-20 → S=0；温度对照正常。"
  → 处理：改写为定性症状（"物种 `S` 剖面在首步后整片塌到 0、`ΣG_comp` 为负、`Yall` 趋近 0"）
  → 证据落点：同上

- 原句（可截断）："**验证**：`tests/debug_lbm3d_diag_x1.py` 600 步：A.S 单调光滑 [0.7→0.3]、边界精确命中、raw_S 全正、边界 raw = S_BC·ρ（0.5883=0.7×0.84043；0.255=0.3×0.85）、Yall=ρ 精确成立。完整冒烟 `tests/debug_lbm3d_scalar_bc_smoke.py` 6000 步 ALL PASS"
  → 处理：改写为判据（"剖面单调光滑、边界精确命中 `S_BC`、`raw_S` 全正、边界 `raw = S_BC·ρ`、`Yall = ρ`"），删读数等式与步数
  → 证据落点：同上

- 原句（可截断）："**问题**：`tests/debug_lbm3d_aa_long.py` 显示 AA thermal-only 在两种配置下均长程发散：Case A（inlet/outlet + TF fixedValue）~75-100 步发散（rho max=97.8、TF 塌陷）；Case B（全周期流场 + TF fixedValue）~120-150 步也发散（vmax=28.7）。12 步短程内 TF pin 正常（TF.S[0]=0.4 恒定）"
  → 处理：改写为定性诊断（"两类配置均长程发散：inlet/outlet 配置 `rho` 溢出、`TF` 剖面塌陷；全周期配置速度过冲后失稳；短程 `TF` pin 正常"）
  → 证据落点：同上

- 原句（可截断）："1. **内核 even 步无条件周期环绕**（`_evolution.py` 原 L220 读 / L306 写）"
  → 处理：去掉未绑 commit 的行号（"`_evolution.py` 的 even 读/写两支"）
  → 证据落点：同上

- 原句（可截断）："LBM2D 注释明确记载同一现象（"velocity overshoot → NaN in ~14 steps"）。"
  → 处理：改写为"（"velocity overshoot → NaN"）"，删注释里的步数读数
  → 证据落点：同上

- 原句（可截断）："4. **inlet 用 5 方向 NEE 而非 ES 全 19 方向**：LBM2D `_bchandler.py` L187-210 明确注释"
  → 处理：去行号（"`_bchandler.py` 明确注释"）
  → 证据落点：同上

- 原句（可截断）："判断——Case B 的 TF fixedValue 不能被跳过）；`_nee_3d_face_x/y/z`（AB NEE）同步加 periodic 跳过（已回归验证：`debug_lbm3d_scalar_bc_smoke.py` AB+chem 6000 步仍 ALL PASS，见 §6）。"
  → 处理：去 Case 代号与死脚本名/步数（"周期流场配置上的 TF fixedValue 会被跳过…AB+chem 路径仍稳定"）
  → 证据落点：同上

- 原句（可截断）："**验证**：`tests/debug_lbm3d_aa_long.py` 两 case 2000 步稳定（Case A rho 收敛 0.850、TF 剖面单调 0.4→0.0、vmax 收敛；Case B 全周期 rho=1.000 恒定）；`tests/debug_lbm3d_aa_thermal_smoke.py` 6000 步 ALL PASS；`tests/debug_lbm3d_aa_inlet_probe.py`（INLET_V=0.05）内部 vx≈0.012 持续稳定（0.001 时稳态 v≈0.0002 低于打印精度）；AB 对照 `tests/debug_lbm3d_ab_flow_vel.py` 显示 AB 同样 inlet 面宏量 v=0"
  → 处理：改写为判据（长程稳定 + inlet 面确有动量注入 + AB 对照无回归）；保留"A​B 的 inlet 面宏量速度为 0 是既有行为"这一条通用信息
  → 证据落点：同上

- 原句（可截断）："| LBM2D | AA | NEE / NEBB / BOUZIDI / REGULARIZED AA（ 全 BC 覆盖）…"
  → 处理：去括号内多余空格（"（全 BC 覆盖）"）
  → 证据落点：同上

- 原句（可截断）："## 6. 验证记录" 表内的 7 行 ad-hoc 脚本记录：`tests/debug_lbm_ax_ab_flow_bc.py` / `tests/debug_lbm_ax_aa_flow_bc.py` / `tests/debug_lbm3d_scalar_bc_smoke.py`（含"ALL PASS（AB+chem + AA thermal，6000 步；`/tmp/lbm3d_smoke4.log`）"）/ `tests/debug_lbm3d_aa_long.py`（"两 case 2000 步稳定（修复前 ~100-150 步发散）"）/ `tests/debug_lbm3d_aa_thermal_smoke.py` / `tests/debug_lbm3d_aa_inlet_probe.py`（"INLET_V=0.05"、"内部 vx≈0.012 持续稳定"）/ `tests/debug_lbm3d_ab_flow_vel.py`
  → 处理：整表缩减为现役 pytest 一行（`tests/scalar/test_species_bc_rho_normalization.py`，结果列删"3 passed（93s）"），并补一段说明 + 判据口径（边界 `Σg` 命中、剖面单调、长程有限性、`Yall=ρ`）
  → 证据落点：`git show HEAD:docs/dev/boundary-condition-theory.md`；数据与日志路径归 Lead 汇总

- 原句（可截断）："（`tests/scalar/test_diffusion_accuracy.py`），本任务聚焦 BGK 路径。"
  → 处理："本任务"改为"本文"
  → 证据落点：同上

- 原句（可截断）："> 本文引用的各类 `tests/debug_*` ad-hoc 调试脚本已在仓库清理中被移除。"（迁移横幅）
  → 处理：改写为不点脚本模式名，并声明 §6 只列现役用例
  → 证据落点：同上

### docs/dev/checkpoint_restart_guide.md

- 原句（可截断）："| Medium (10k-100k) | Every00 steps | Good compromise |"
  → 处理：补回被删残的数字，"Every 5000 steps"（与同页 50000 步示例的 5000 间隔一致）
  → 证据落点：`git show HEAD:docs/dev/checkpoint_restart_guide.md`

- 原句（可截断）："Checkpoints can be large (~1 GB per million cells × 10 steps):"
  → 处理：改为定性（size grows with cell count × saved fields；在本机 run 目录实测）。原式量纲也不成立（"每百万格 × 10 步"），故不保留数字
  → 证据落点：同上；原数字归 Lead 汇总

- 原句（可截断）："### Example 1: Long-running Pyrolysis Simulation … endTime: 24000          # 240 seconds at DT=1e-3 … interval: 2000        # Save every 2000 steps (=2 seconds physical) … path: ./runs/pyrolysis_2d/checkpoint … lbm -c pyrolysis_2d.yaml --restart auto"
  → 处理：标题改"Long-running Simulation Split Across Sessions"；config 名泛化为 `my_config.yaml`（与本页其它示例一致）、目录 `./runs/my_config/checkpoint`；删"240 seconds"（24000×1e-3=24 s，原文算术不一致）与"=2 seconds physical"
  → 证据落点：`git show HEAD:docs/dev/checkpoint_restart_guide.md`

- 原句（可截断）："lbm -c case_high_A.yaml --restart modified_case_start.npz / lbm -c case_low_A.yaml … / lbm -c case_medium_Ea.yaml …"
  → 处理：改为中性 `case_variant_1/2/3.yaml`（`A`/`Ea` 是热解动力学的指前因子/活化能，属具体算例族）
  → 证据落点：同上

- 原句（可截断）："## 📊 Performance Impact / ### Checkpoint Overhead Estimates" 表："| 10,000 cells | 1000 | ~0.1s | ~0.5% | / | 100,000 cells | 1000 | ~0.5s | ~2% | / | 1,000,000 cells | 1000 | ~3.0s | ~10% |"
  → 处理：整表删除，改为定性（成本 ∝ checkpoint 体积 × 文件系统 I/O，与硬件相关，须在本机实测；间隔取到占总墙钟很小比例）
  → 证据落点：同上；本机实测数字归 Lead 汇总

- 原句（可截断）："# Show checkpoint status / lbm -c config.yaml --check-config --dump-ckpt-info"
  → 处理：`--dump-ckpt-info` 在 `src/cli.py` 不存在，改为 `lbm -c config.yaml --check-config`（保留"重启前校验配置"的有效命令）
  → 证据落点：`src/cli.py` 的 argparse 定义（`git grep -- "--check-config" src/cli.py`）

### docs/dev/units_guide.md

- 判定：**0 条算例绑定**。第 60-77 行的"Example Calculation"（D=2 mm、u=0.094 m/s、ν=1.5e-5 m²/s）是纯算术演算，
  没有说出任何 config 文件名、没有引用某次运行读数、没有机器性能数字；把它删成空壳会毁掉唯一的完整换算演示，
  换成别的数字则属凭空造数（`0.094` 恰好也是 `configs/jet_2d_line_2mm_slot_15mm_chan.yaml` 的入口速度，
  但文中并未指向该文件）。故保留原数字，只清两处死指针：

- 原句（可截断）："**Related**: [`velocity_profile.md`](../config/velocity_profile.md), [`YAML_best_practices.md`](../config/YAML_best_practices.md), [`MAINTENANCE.md`](../MAINTENANCE.md)"
  → 处理：删 `MAINTENANCE.md` 项（docs/MAINTENANCE.md 不存在）
  → 证据落点：`Test-Path docs/MAINTENANCE.md` = False；`git ls-files docs | Select-String MAINTENANCE` 空

- 原句（可截断）："*See also: docs/CLEANUP_SUMMARY.md for project status*"
  → 处理：删除该行（docs/CLEANUP_SUMMARY.md 不存在，且"项目状态"指针本身不属于单位换算指南）
  → 证据落点：`Test-Path docs/CLEANUP_SUMMARY.md` = False

### docs/dev/doc-conventions.md

- 原句（可截断）："| 带日期的报告 | `name_YYYY-MM-DD.md` | `ax_low_force_grid_diagnostics.md` |"
  → 处理：示例改为真实且符合 `name_YYYY-MM-DD.md` 的文件 `format_formula_unified_audit_2026-09-30.md`（原示例既无日期也不存在）
  → 证据落点：`Test-Path docs/audit/format_formula_unified_audit_2026-09-30.md` = True；旧示例只在 `_tmp/`、`temp-data/` 的旧工作树里出现（`glob **/ax_low_force*`），当前树无此文件

- 原句（可截断）："语言主版/摘要的历史残桩与逐节处置，见 [`docs/archive/AGENTS_migration.md`](../archive/AGENTS_migration.md)。"
  → 处理：链接与文字目标改为真实文件 `docs/archive/AGENTS_2026-10-18_migration.md`
  → 证据落点：`Test-Path docs/archive/AGENTS_2026-10-18_migration.md` = True；`AGENTS_migration.md` = False（CONTRIBUTING.md 头部的 §11 索引也指向后者）

---

### 交付时一并上报（未改，超出本范围）

1. `docs/dev/checkpoint_restart_guide.md` 页尾 References 指向
   `runner.py::checkpoint_handling` 与 `_shared_io.py::export_checkpoint`：
   前者在 `src/LBM/run/runner.py` 不存在，后者实际在
   `src/LBM/LBM2D/_io_output.py:56`、`src/LBM/LBM3D/_io_output.py:58`、`src/LBM/LBM_ax/_io.py:2899`。
2. 同一文件 §Advanced Usage 里的 `parallelMode`/`aggregateDir`/`incremental`/`threshold`/`compress`/
   `triggeredBy`，以及 §Compatibility 里的 `format_version`/`solver_version` 键，在 `src/` 里查不到读取点；
   §Troubleshooting 的 `saveAllFields` 同样未见。属"文档承诺了未实现的键"（R55/R16 类问题），
   与去算例绑定不是同一件事，留给单独一轮处理。
3. `docs/dev/units_guide.md` 第 283 行 `tests/docs/experiments/*` 用通配符引用目录内文件，
   与 R73"示例路径必须真实存在"的口径偏软（当前是 glob 命中，门通过）。

## 4. docs/dev 通用指南 B（错误参考、验证、依赖、ax 指南、稀疏场、守恒、DPM、分支）

> 范围：error_reference / validation_guide / dependency-envelope / lbm_ax_axisymmetric_guide.zh / sparse-macro-fields / conservation_audit_method / dpm-experimental-decision / branch-management.zh
> 口径：只搬走「具体算例名 / 具体 config 文件名 / 某次运行读数 / commit 号+日期当论据 / 特定机器性能数字」；保留通用契约与流程。
> 未 commit；命令里的有效路径一律未改。

### docs/dev/error_reference.md

- 结论：**0 hit，全文未改**。核查方式：`configs/` 与 `.yaml` 只命中占位符命令 `lbm -c my_config.yaml`；`park|jet|wool|bessel|sphere|case|算例|触发|trigger`、日期 / 7-8 位 hex / `MLUPS|实测|measured`、`%|×|≈` 三组正则均无算例绑定叙述。错误条目本身已是「错误类型 + 触发条件 + 修法」形态。
  → 处理：不改
  → 证据落点：无（本文件本来就通用）

### docs/dev/dependency-envelope.md

- 原句："最后复核： ｜ 维护者：Sylvain (ZeshiYUE)"
  → 处理：改写为 "维护者：Sylvain (ZeshiYUE)"（日期被剥掉后只剩空标签）
  → 证据落点：文件 header；复核时间按 R72 不进活文档
- 原句："## 2. 版本矩阵（ 实测通过）"
  → 处理：改写为 "## 2. 版本矩阵（以 `uv.lock` 解析结果为准）"
  → 证据落点：`uv.lock` 本身是唯一事实源
- 原句："### 依赖分组（ 起）"
  → 处理：改写为 "### 依赖分组"
  → 证据落点：分组变更以 `pyproject.toml` 为准
- 原句："## 3. 验证记录（）／环境：Windows / CPython 3.12.12 / uv 0.9.18。**复核完成于从零重建的 `.venv`**（）：删除 `.venv` 后执行单条 `uv sync`，得到的环境与整理后的环境**逐一同版本**——`uv.lock` 外包 **0 个**、版本差异 **0 个**（实装 131 个 vs lock 的 139 个是全平台并集；缺的 8 个是 macOS/Linux 专属：appnope、pyobjc-core…）。重跑 `uv sync` 幂等（仅输出 `Audited 131 packages`），下表全部验证项已在全新环境重跑。"
  → 处理：整节改写为 "## 3. 验证方法（升级后照此复核）" + 一句 "**本节给的是「方法 + 通过条件」，不是历史读数**：升级后重跑这张表，读数写进当次 devlog，不回写本节。"；环境行改为 "Windows / CPython 3.12 / `uv`（版本以 `uv --version` 现场为准）"。删掉的读数：`CPython 3.12.12`、`uv 0.9.18`、`实装 131 vs lock 139`、缺 8 个包清单、`Audited 131 packages`
  → 证据落点：一次性复核读数与包计数（R72 不写易变计数）；复跑方法保留在本节表内
- 原句："| 版本导入 | … | 17/17 OK |"、"| cadquery | … | OK（体积精确 0.5236/0.7854/6.0/0.2618） |"、"| pyvista | …（50560 体素）… |"、"| taichi 真实算例 | LBM2D 圆柱绕流（200×80，Re=100，STL 几何经 pyvista 体素化）跑 300 步 | OK，f32 无 NaN，`vmax` 稳定 |"、"| VTK 输出链路 | … | OK（16000 点，`solid/rho/velocity`） |"、"| CLI + config 接口 | … | 3/31 通过；28 个失败**全部**是同一配置契约问题 |"、"| 静态检查 | … mypy：门禁范围 **3 个既有错误**（`GEO/STL.py:327`、`run/runner.py:433/435`）… |"、"| 冷装复现 | … 131 包与主环境逐一同版本；耗时 **~24.5 min**（含镜像），不是卡死 |"
  → 处理：整表换为「验证项 | 方法 | 通过条件」三列，判据改成通用形态："无 ImportError，版本与 `uv.lock` 一致"、"往返数据一致"、"几何生成无异常"、"读回成功、体素数非零"、"取 `configs/` 下任一算例跑若干步 … f32 无 NaN、`vmax` 有限"、"点与场齐全"、"失败项全部归因到已知契约问题（§4），不是 Import/版本故障"、"只在门禁范围内报既有错误，本次不新增"、"与主环境逐一同版本"。删掉阅读：`17/17`、`0.5236/0.7854/6.0/0.2618`、`50560 体素`、`200×80 Re=100 300 步`、`16000 点`、`3/31…28 个失败`、`GEO/STL.py:327`/`run/runner.py:433/435` 行号、`131 包`、`~24.5 min`
  → 证据落点：单次复核读数属一次性证据；行号引用按 R72 须绑 commit，故移除
- 原句："## 4. 已知与依赖无关的问题（本机既有）" 与 "1. **28 个 config 未通过 `--check-config`**：全部是同一契约"
  → 处理：标题去 "（本机既有）"（改为 "## 4. 已知与依赖无关的问题"，正文那句 A/B 结论改写为 "均已用 A/B 对照确认与依赖版本无关"）；条目改为 "**部分 config 未通过 `--check-config`**：失败**全部**是同一契约"
  → 证据落点：config 计数随语料增长（R72 / R51），失败机制保留
- 原句："2. **`thick_particle_2d --verify` 早期失败** `mass_fraction species transport invalid (flags=32)`：在 numpy **2.1.3（升级前版本）下复现完全相同的失败**，确认为算例侧问题。" 与 "numpy 2.1.3 与 2.5.3 表现不同、卡点不同"
  → 处理：改写为 "2. **`--verify` 报 `mass_fraction species transport invalid (flags=32)`**：在升级前后的 numpy 版本下复现完全相同的失败，确认为算例侧问题，不是依赖引入。" 与 "只是卡点随 numpy 版本漂移"
  → 证据落点：具体算例名与具体版本对搬走；A/B 结论（与依赖无关）保留
- 原句："4. **`init_field3` 多通道分支必然越界**：`common/_io.py:491` 对 3 维数组执行…"
  → 处理：删行号，保留 "`common/_io.py`"（无包前缀，避免造出不存在的 src/LBM/common/_io.py 路径 token）
  → 证据落点：行号须绑 commit（R72）
- 原句："6. ~~`tests/axisym/strict/` 等文件存在 `ruff` 既有告警…~~ **已于 修复**，`make lint` 现在退出码 0：`test_native_guo2009_poiseuille.py` 补上 `import numpy as np`（此前 7 处 `F821` 使它被 `xfail` 掩盖、断言其实从未执行）；4 处 `F841` 不是删变量而是**补齐断言** ——`test_native_guo2009_eq46.py` … `test_native_guo2009_wall_contract.py` / `..._wall_distribution.py` … `test_porous_contracts.py` 原来用 `np.ones` 冒充… 注意 `make lint` 的门禁范围是 `src/ tests/`；`scripts/` 仍有 16 个既有告警（14 × `F841`、2 × `I001`，全在分析/probe 脚本里）。"
  → 处理：整段替换为 "6. **`scripts/` 仍有既有 `ruff` 告警**（`F841` / `I001`，全在分析/probe 脚本里）：`make lint` 的门禁范围是 `src/ tests/`，这些不在门禁范围内，也不随依赖升级变化。"（另 `0xC0000005` 改为 "Windows 退出码非零，POSIX 下表现为 127/SIGSEGV"；`cadquery-ocp 7.9.3.1.1 / cadquery 2.8.0` 改为 "新旧环境的 `cadquery-ocp` / `cadquery` 完全一致"）
  → 证据落点：一次性修 lint 的事故叙述属 devlog 素材（R71/G3）；门禁范围这条通用事实保留
- 原句："### 已移除的包（ 环境清理）"、"### 已移除的包（ 全量核查：声明了但零使用）"、"对 `src/ tests/ scripts/ frontend/ examples/`（491 个 `.py`）做了逐包导入扫描"、"`torch` 2.9.1、`torchvision` 0.24.1 | **卸载**（约 385 MB）。… pyproject 早在 5d712a8 就已移除"、"移除后重新 `uv lock` + `uv sync`：**139 → 136 个 lock 包，实装 131 → 128**"
  → 处理：标题去空括号；删 `（491 个 .py）`、`（约 385 MB）`、`5d712a8`（改 "`pyproject.toml` 早已移除该声明"）、`139 → 136 个 lock 包，实装 131 → 128`（该行以逗号收尾后接原句后半段）
  → 证据落点：文件数/包数/体积是一次性读数（R72）；`uv lock` + `uv sync` 流程保留
- 原句："写「numpy 2.5 下 f32 算例 200 步 NaN，不可放宽」。该归因是**误判**：那次 200 步 NaN 的真实原因是速度单位约定分裂（…）。实测 numpy 2.5.3 下 f32 算例稳定（见 §3）。"
  → 处理：改写为 "写「numpy 2.5 下 f32 算例 NaN，不可放宽」。该归因是**误判**：真实原因是速度单位约定分裂（…）。按 §3 的验证流程在 numpy 2.5.3 上复核，f32 算例稳定。"（§3 已不含读数，故不再写 "见 §3" 指向测算结果）
  → 证据落点：运行步数与 "实测" 读数属一次性证据；误判机制（单位分裂 → Ma 2.4）作为通用教训保留

### docs/dev/validation_guide.md

- 原句："thermalFluid: {type: fixedValue, T: 688}    # OR other BC types"、"      T: 688                  # Physical temperature in Kelvin"
  → 处理：两处改写为 `T: 300`（示例占位值）
  → 证据落点：688 是 ax688_* 类算例的炉温，属算例绑定；示例只需一个物理温度量级
- 原句："Memory Usage Estimate: 1.2 GB (OK, < 4 GB limit)"
  → 处理：改写为 "Memory Usage Estimate: 1.2 GB (OK)"
  → 证据落点：4 GB 是某台机器的 WSL 内存预算，已不适用（AGENTS L09：Windows 用 `make preflight` 实测）
- 原句："Store validated configs in:\n```\nconfigs/validated/\n├── pyrolysis_basic.yaml\n├── combustion_simple.yaml\n└── porous_flow_2d.yaml\n```\n\nUse naming convention: `[physics]_[geometry]_[dimension].yaml`"
  → 处理：整块改为 "Validated configs live under `configs/`; name them `[physics]_[geometry]_[dimension].yaml` so the physics, geometry and dimension are readable from the filename alone. One-off working copies stay in the gitignored `configs/my_case.yaml`."
  → 证据落点：configs/validated/ 这棵树在仓库里不存在（三份具体算例名也是编的）；`configs/` + 命名契约 + gitignore 的 `configs/my_case.yaml`（AGENTS R48）是通用信息

### docs/dev/lbm_ax_axisymmetric_guide.zh.md

- 原句："适用分支：`feat/ax-strict-axisym`"
  → 处理：删除该 header 行
  → 证据落点：分支名按 R01/§9 现场查 `git branch -a`，不写死在文档；该分支已并入 `develop`（ax 只有一种流格式，AGENTS R40）
- 原句："## 6. 论文/经典案例复现顺序　### Case D：Womersley 脉动圆管（动态基准，研究项）　- 参考：Lee 等，*An axisymmetric incompressible lattice BGK model for simulation of the pulsatile flow in a circular pipe*，DOI：…"
  → 处理：标题改为 "## 6. 经典基准与复现顺序"，开头补 "按「先纯流动、再耦合」的分层顺序推进，每层先立判据再跑；历史读数查 `docs/devlog/` 与 `tests/docs/experiments/`，本节只给顺序与验收口径。"；Case A/B/C/D → 6.1/6.2/6.3/6.4；Womersley 内容保留为 6.2（删 "Case D" 名与 Lee 等 DOI 引用）
  → 证据落点：Case 标签与单篇文献引用属算例绑定；基准序列与验收顺序（`ω→0` 收敛 → 扫 Womersley 数、3 时间 × 3 径向分辨率）是通用方法学，全部保留
- 原句："- 代码：`tests/axisym/test_ax_poiseuille_theory.py`　- 设置：`nr=40, nz=20, ν=0.2, Fz=2e-5`，轴线 + 外壁 + 轴向周期。"
  → 处理：改写为 "- 门：`tests/axisym/strict/test_guo2009_poiseuille_acceptance.py`、`tests/axisym/strict/test_native_guo2009_poiseuille_convergence.py`　- 设置：轴线（`BC_FLOW.axis`）+ 外壁（bounce-back）+ 轴向周期，驱动力取均匀轴向体力 `Fz`。"；同段 pytest 命令由 `tests/axisym/test_ax_poiseuille_theory.py` 改为 `tests/axisym/strict/test_guo2009_poiseuille_acceptance.py`（同带 `-m slow -q`）
  → 证据落点：旧路径在仓库里不存在（已在 doc-links 基线）；`nr=40, nz=20, ν=0.2, Fz=2e-5` 是单次验收夹具读数，收敛研究由 `..._poiseuille_convergence.py` 承担
- 原句："- 配置：`configs/park_open_paper_ax.yaml`。　- 入口脚本：`scripts/run_zuk_macro_tga_ax.py` 或 CLI 配置路径。　- 报告：`tests/docs/experiments/park_paper_ax_vs_3d.md`。　- 论文 R6 `tar→gas` 的 `A=4.28e6` 在 3 mm、45 s 的 LBM 工况会使 tar 几乎完全裂解；这是原始参数与颗粒尺度/驻留时间不匹配的复现现象，不应把校准结果冒充论文参数。"
  → 处理：改写为 "### 6.3 热/化学耦合路径（论文原始参数）" + "- 用论文原始参数（不做校准）跑通一条可复现路径，并保存完整日志与配置。　- 原始参数、校准参数、网格和物理时间**分开记录**，校准结果不得冒充论文参数。　- 运行前确认温度场在 `init_simulation` 前填充（§4），并遵守大网格预检（`make preflight`）。"
  → 证据落点：`configs/park_open_paper_ax.yaml` 与具体入口脚本/报告路径（后两条在 doc-links 基线里是已知缺失）属算例绑定；`A=4.28e6 / 3 mm / 45 s` 是单参数读数。通用契约（原始 vs 校准分开记录、`init_simulation` 前填温度、预检）保留
- 原句："- 配置：`configs/park_open_paper_ax.yaml` 与对应 3D 配置。　- 对比：`TS_surface`、转化率、char/tar/gas 产率和质量守恒。"
  → 处理：改写为 "- 同一工况在 ax 与 3D 上比 `TS_surface`、转化率、char/tar/gas 产率和质量守恒。"
  → 证据落点：具体 config 名属算例绑定；对比量与"同一工况"等价性要求保留
- 原句："- [ ] 当前分支为 `feat/ax-strict-axisym`，工作树无意外修改。" 与 "本分支已包含流动粘度补偿、MRT 松弛同步…"
  → 处理：改写为 "- [ ] 当前分支与任务匹配，工作树无意外修改（AGENTS R01）。" 与 "当前 ax 实现已包含流动粘度补偿、MRT 松弛同步…"
  → 证据落点：分支名不写死（R01）；"本分支" 指代落在具体分支名上，改为实现主体
- 原句："| `set_visc_cyl_correction(True)` | 完整圆柱粘性源 | 在 `nr=40` 过校正约 −27%，不能用 magic coefficient |"
  → 处理：改写为 "| … | 网格偏粗时过校正明显，不能用 magic coefficient |"
  → 证据落点：`nr=40` 与 `−27%` 是单次网格读数；结论（不许用 magic coefficient）保留

### docs/dev/sparse-macro-fields.md

- 原句："状态:✅ **代码已提交**(`60fa76a`),**验证未完成**(冒烟测试被中断,见 §7)　编写:PenguinHarness lbm_dev1 |"
  → 处理：改写为 "状态:✅ 稀疏场分配已落地,验证覆盖见 §7　编写:PenguinHarness lbm_dev1"（去掉行尾多余的 `|`）
  → 证据落点：commit 号与"某次冒烟被中断"属过程证据；§7 的验证覆盖清单是现状
- 原句："流体处理 → 稀疏数值错误(rho_mean≈0.45)。**已修复**(见提交记录):"
  → 处理：改写为 "流体处理 → 稀疏数值错误。**已修复**:"
  → 证据落点：`rho_mean≈0.45` 是单次读数，"见提交记录" 指向不定 commit
- 原句："验证:nz=6 全矩阵(dense/sparse 数值一致,与 nz=4 基准一致)。"
  → 处理：改写为 "验证:非 blk 倍数 nz 的全矩阵(dense/sparse 数值一致)。"
  → 证据落点：`nz=6`/`nz=4` 是夹具尺寸；要考察的性质（非 blk 倍数 → 走 padding 路径）保留
- 原句："- [x] `scripts/probe/complex_geometry_sparse_matrix.py` 全矩阵（旧名 `tests/flow/test_complex_geometry_sparse.py`；它是 `__main__` 脚本，pytest 两个道次都收 0 项， 移出测试树）\n      (2D/3D/Ax × SPLIT/AA/SLBM × BGK/MRT × dense/sparse,共 36 配置)"、"      (3D rho_mean≈1.015-1.026,2D rho_mean≈1.015-1.017,Ax rho_mean≈1.000/1.031)"
  → 处理：改写为 "- [x] `scripts/probe/complex_geometry_sparse_matrix.py` 全矩阵（`__main__` 脚本，不属 pytest 收集）\n      (2D/3D/Ax × SPLIT/AA/SLBM × BGK/MRT × dense/sparse)"，并删除整行 rho_mean 读数
  → 证据落点：旧路径 `tests/flow/test_complex_geometry_sparse.py` 已不存在（仅在基线里），`36 配置` 与各格式 rho_mean 是一次性读数；矩阵维度组合是通用覆盖要求
- 原句："验证:SPLIT+MRT+chem+temp 500 步 PASS、BGK 化学 500 步 PASS、Lumped 反应 6 测试 PASS、36 配置纯流动矩阵无回归(见下)。"
  → 处理：改写为 "验证:SPLIT+MRT+热化学、BGK 化学、Lumped 反应、纯流动矩阵均无回归(见下)。"
  → 证据落点：步数与测试数是一次性读数；回归覆盖面（四条腿）保留。同节保留 `Struct function get_ch_S27_to_S203 not found` 与 `_LiveSNode` 修法（通用错误签名与修法）
- 原句："### 3D sparse segfault 修复(提交 `bed2ce3`)"、"全矩阵验证中发现 3D SPLIT(AB) sparse step 段错误(EXIT=139),根因与修复:"、"- **验证**:修复后 3D SPLIT BGK sparse 与 dense 数值完全一致(rho_mean=1.0259, vmax=5.21e-02),36 配置全矩阵全部 PASS。"
  → 处理：标题去 "提交 `bed2ce3`"；删 `(EXIT=139)`；验证行改写为 "- **验证**:修复后 3D SPLIT BGK sparse 与 dense 数值完全一致,全矩阵全部 PASS。"
  → 证据落点：commit 号、进程退出码与 rho_mean/vmax 读数是一次性证据；段错误的根因与修法是通用内容，保留
- 原句："**测试方式**:完整 36 配置单进程会触发 LLVM `IMAGE_REL_AMD64_ADDR32NB` 崩溃(环境问题),必须**逐配置独立进程**跑(scratchpad 中 `run_one_3d.py` / `run_one_ax.py` / `run_one_2d.py`,日志 `/tmp/one_*.log`,单配置 JIT 30-90s+)。" 与 "**已知测试尺寸**:2D 64×32×1、3D 48×24×4 均 blk=4 倍数 → 无 padding,`_check`/`_logical_arr` 裁剪不触发但保留稳健。" 与 "**注意**:`uv.lock` 是用户未提交文件,提交时不要动它。"
  → 处理：改写为 "**测试方式**:全矩阵单进程会触发 LLVM `IMAGE_REL_AMD64_ADDR32NB` 崩溃(环境问题),必须**逐配置独立进程**跑;单配置 JIT 需要几十秒量级。"、"**测试尺寸注意**:现有夹具尺寸都是 blk 的倍数 → 无块 padding,`_check`/`_logical_arr` 的裁剪路径不被触发但保留稳健。"，并删除 `uv.lock` 那条注意
  → 证据落点：临时脚本名、`/tmp` 日志路径、`30-90s+` 与具体夹具尺寸属一次性/临时物；"逐配置独立进程"这条流程约束保留。`uv.lock` 提交注意事项属当日工作区状态，不是通用规则
- 原句："见 CONTRIBUTING.md「稀疏流场」节与 `tests/core/test_sparse_silent_errors.py`。要点："
  → 处理：改写为 "见 `tests/core/test_sparse_silent_errors.py`。要点："
  → 证据落点：`CONTRIBUTING.md` 现无「稀疏流场」节（重建后只留 §11 索引），指向该节会落空；门的路径保留

### docs/dev/conservation_audit_method.md

- 原句："# LBM 守恒缺陷定位与修复方法论（ ax 物种质量守恒实战整理）"
  → 处理：改写为 "# LBM 守恒缺陷定位与修复方法论"
  → 证据落点：标题只承诺方法论；"实战整理" 属来源叙述，已在下方来源段交代
- 原句："来源：ax 生产热解算例物种质量预算 +0.16%/50 s 系统性生成的定位与修复（`feat/ax-axis-fv-chain` @170c7fd；完整技术记录见 `tests/docs/experiments/ax_coupling_audit.md` §11）。"
  → 处理：改写为 "来源：ax 生产热解算例的物种质量预算出现系统性漂移后的定位与修复。完整技术记录（分阶段台账、逐格定位与读数）见 `tests/docs/experiments/ax_coupling_audit_2026-09-15.md` 与 `docs/devlog/`。"
  → 证据落点：漂移读数与分支/commit 属一次性证据；旧路径 `tests/docs/experiments/ax_coupling_audit.md` 不存在（基线内），真实同名带日期文件存在，`docs/devlog/` 是 R71 指定的日志落点
- 原句："守恒审计必须**全域积分**。本次最大的一次误报（"−99% 质量损失"）是测量窗口只算颗粒内格点——tar 扩散出颗粒是物理，不是泄漏。"
  → 处理：改写为 "最大的一次误报是"质量大量损失"——测量窗口只算颗粒内格点，而 tar 扩散出颗粒是物理，不是泄漏。"
  → 证据落点：`−99%` 是单次误报读数；误报机制（窗口不含扩散出口）是通用教训
- 原句："`step_ab_scalar_sources`（强梯度下 d(G) 最高 +8.8e-4/步），"
  → 处理：改写为 "`step_ab_scalar_sources`（强梯度下该阶段的 d(G) 为最大），"
  → 证据落点：该读数是单次分阶段审计的数字；"哪个阶段最大"的结论保留
- 原句："与真内核同输入跑同一步（仓库既有范式：`wall_pair_probe`——生产内核零接触，诊断走独立只读内核）。" 与 "**全部泄漏格 = 轴线行 (0,j)，量级 = 局部 H 的 1-2 ulp**。" 与 "方向相关 → 行级系统性正偏（+2e-6 H/行·步，与总漂移速率吻合）。"
  → 处理：改写为 "（范式：生产内核零接触，诊断走独立只读内核）"；"量级 = 局部 H 的 ulp 级"；括号内只留 "与总漂移速率吻合"
  → 证据落点：仓库里没有 `wall_pair_probe` 脚本（只剩 archive 审计文档），点名会指向不存在物；`1-2 ulp`、`+2e-6 H/行·步` 是单次量化读数，"ulp 级" 才是可复用的量级判据
- 原句："把反应源 `r·dS` 整个取消了（wood→tar 只交付 4%，stiff 预算 −96%）——交付不是误差。"
  → 处理：改写为 "（反应交付被当成误差扣掉、预算大幅失真）——交付不是误差。"
  → 证据落点：`4%`/`−96%` 是单算例读数；"把交付当误差扣掉"是通用错法
- 原句："3. **残余瞬态要定性而不是消灭**。修复后仍剩前 ~8 步一次性 +0.083% 瞬态（cell-sharp IC settle + 惰性初始化重播种），之后完全冻结——"
  → 处理：改写为 "修复后仍剩一次性的开机瞬态（cell-sharp IC settle + 惰性初始化重播种），之后完全冻结——"
  → 证据落点：`~8 步`/`+0.083%` 是单夹具读数；"一次性开机瞬态"是通用性质
- 原句："1. 零输入夹具：漂移增长率归零（M3：+0.085→+0.097% 增长 → 平坦）；2. 有反应预算夹具：总账 ≤ 门限（本例 stiff 0.3%，含未修的开机瞬态）；3. 生产全跑预算：端到端数字（+0.162% → +0.009%，残差回落不累积）；4. 宏观中性：修复前后关键产出逐位/打印精度一致（TS_c 795.5 K 不变）；"
  → 处理：改写为 "1. 零输入夹具：漂移增长率归零（M3 的漂移曲线由增长转平坦）；2. 有反应预算夹具：总账 ≤ 门限（容差由该夹具的差分量化地板给出，含未修的开机瞬态）；3. 生产全跑预算：端到端残差回落不累积（读数入实验报告，不写回本文）；4. 宏观中性：修复前后关键产出逐位/打印精度一致；"
  → 证据落点：全部百分比与 `TS_c 795.5 K` 都是单次验收读数；容差来源（差分量化地板，AGENTS R32）与四条判据保留
- 原句："## 5. 本次全套工具（复现入口）"、"| `scripts/probe/probe_replica_audit.py` | 逐格三点 replica 探针 |"、"| `scripts/probe/peak_cmp/ax_timeseries.csv` | 生产预算时序 |"
  → 处理：标题改为 "## 5. 工具（复现入口）"；删这两行；表后补一句 "逐格三点 replica 探针按 §1 L5 的范式现写，不设常驻脚本。"
  → 证据落点：`probe_replica_audit.py` 已不存在（在 doc-links 基线里）；`ax_timeseries.csv` 是某生产算例的时序数据（`scripts/probe/peak_cmp/`），属算例读数而非通用工具。其余两行（分层夹具、逐阶段重放）与回归门保留

### docs/dev/dpm-experimental-decision.md

- 原句："日期:（决策）| 晋升:（feat/dpm）| 决策人: PM（lbm 项目组）" 与 "来源: R5 审计项（原快照报告已随 文档清理删除，本文件是该项现存的唯一记录）"
  → 处理：改写为 "决策人: PM（lbm 项目组）" 与 "来源: R5 审计项（原快照报告已随文档清理删除，本文件是该项现存的唯一记录）"
  → 证据落点：日期与分支 `feat/dpm` 被剥掉后只剩空标签（`日期:（）`/`晋升:（）`）；"随 文档" 的双空格同时修掉
- 原句："## 决策（）" 与 "## 达成情况（，feat/dpm）"
  → 处理：改写为 "## 决策" 与 "## 达成情况"
  → 证据落点：空括号是剥日期/分支名的残留
- 原句："反弹/逃逸/捕获、单向/双向耦合）且有示例价值；`89d8030` 的教训是删除后遗留死引用。"
  → 处理：改写为 "…且有示例价值；删除实现会留下死引用，所以保留。"
  → 证据落点：commit 号当论据；教训本身（删实现留死引用）是保留决定的理由
- 原句："`tests/dpm/test_dpm2d_coupling.py` — Stokes 终端沉降误差 0.5%（<5% 达标）+ 双向耦合对称性测试。"
  → 处理：改写为 "…— Stokes 终端沉降误差在 5% 判据内 + 双向耦合对称性测试。"
  → 证据落点：`0.5%` 是某次读数；判据 `<5%` 是通用门槛（R63）
- 原句："`configs/dpm_settling_2d.yaml` + `tests/dpm/test_dpm_config.py` 3 例。" 与 "`examples/DPM/` 5 个示例仍是 Python API 直接实例化"
  → 处理：删除 `3 例` 与 `5 个示例`，路径全保留
  → 证据落点：计数随语料变化（R72）；`configs/dpm_settling_2d.yaml`、`examples/DPM/`、`tests/dpm/test_dpm_config.py` 都真实存在，保留
- 原句："出域后 active/速度状态冻结不一致。修复前 `dpm_settling_2d` 模板建议 `wallBC: escape` 或缩短 duration。"
  → 处理：改写为 "修复前沉降类模板建议 `wallBC: escape` 或缩短 duration。"
  → 证据落点：具体模板名把规避建议绑到单个算例；"沉降类模板" 保留适用面

### docs/dev/branch-management.zh.md

- 原句："最后更新： ｜ 维护者：Sylvain (ZeshiYUE)"
  → 处理：改写为 "维护者：Sylvain (ZeshiYUE)"
  → 证据落点：日期被剥后只剩空标签；维护者信息保留
- 原句："是历史遗留（改名前的旧名 + 不存在的第二条远程），见到即按本文件更正（见 devlog `e--8`）。"
  → 处理：改写为 "…见到即按本文件更正。"
  → 证据落点：`e--8` 是日期被剥离后的残号，指不到真实 devlog 条目；R79 的远程事实本身完整

## 5. docs/config、docs/api、docs/CONVENTIONS、docs/reference、docs/llm

范围：`docs/config/*.md`(13)、`docs/api/*.md`(10)、`docs/CONVENTIONS/PATHS.md`、
`docs/reference/pyrolysis_kinetics_schemes.md`、`internal doc (unpublished)`、`internal doc (unpublished)`。
判定口径 = `_tmp/decouple_brief.md`：算例名/config 名当示例、某次运行读数、日期/commit 当论据、单机性能数字 → 搬走；
键语义/类型/默认值/合法值/互斥配对/错误文案/API 签名/目录约定/参考数据通用口径 → 保留。

---

### docs/config/YAML_best_practices.md

- 原句（可截断）："Recommended directory structure: `configs/` ├── benchmarks/ # Reference cases (stable) │ ├── poiseuille_2d.yaml │ └── cylinder_wake.yaml ├── studies/ # Research variations (active) │ ├── parameter_scan/ │ │ ├── low_re.yaml │ │ └── high_re.yaml │ └── optimization/ ├── production/ # Production-ready cases └── archive/ # Deprecated but preserved"
  → 处理：改写为通用形态 "configs/<case>.yaml / configs/studies/<study>/<leg>.yaml / my_case.yaml(gitignored)"，并加一句 "Placeholders only: never hard-code a specific case filename into prose or into a reusable snippet"
  → 证据落点：目录实测 —— `configs/studies` 存在，configs/benchmarks / configs/production / configs/archive 均不存在（`Test-Path` = False）；真实顶层形态见 `CONTRIBUTING.md` §2 `make run CASE=configs/<case>.yaml`

### docs/config/thermal.md

- 原句（可截断）："（ 定案，2D/3D 与 LBM_ax 一致）"
  → 处理：删除悬空括号（上个任务删日期留下的空壳），改写为 "（定案，2D/3D 与 LBM_ax 一致）"
  → 证据落点：无需外部证据（纯排版残迹）

- 原句（可截断）："① 瞬时分母 rhos——热解使 rhos 随 FIX 存量下降（879 K 腿实测 630→95.3），α 被抬高最多 6.6×、颗粒提前变"热薄"；② … （688 K 梯度腿 1.38× 偏陡、879 K te50 83 s vs 实验 140 s）"
  → 处理：删除读数与算例标签，改写为 "瞬时分母 rhos——热解让 rhos 随 FIX 存量下降，分母变小 ⇒ α 被抬高、颗粒提前变"热薄"" / "对体相有效 k 双重计数 (1−ε)，梯度场被读陡"；段尾补指路句
  → 证据落点：`docs/devlog/2026-10/2026-10-23.md`（L127 记 frozen apparent density 播种 630 + 双负控：rhos 630→95.3 D 不动、solid 0.6→0.3 D 不动）

- 原句（可截断）："**缺省 auto（ 起）**"
  → 处理：删除悬空括号 → "**缺省 auto**"
  → 证据落点：无需外部证据（纯排版残迹）

- 原句（可截断）："`zukEq22`（2026-10-25 之前 `S/V=a_s·λ/dx` 的旧口径，总功率随 1/dx 增长，只用于复现存档腿）/ `continuous`（… 是 park3 六温腿用的口径）"
  → 处理：删日期与算例家族名 → "`zukEq22`（旧口径 `S/V=a_s·λ/dx`，总功率随 1/dx 增长，只用于复现存档结果）"；`continuous` 删去尾句
  → 证据落点：键语义本身保留（`src/LBM` 侧 `bandEnergyBook` 分派不变）；口径历史见 `docs/devlog/2026-10/2026-10-23.md`

- 原句（可截断）："历史读数：879 K/100 s 下 `solid` 转化率 42.5→1.4 %、带内最高温 878→633 K；净吸收量增加 66%，并非等净输入单变量A/B"
  → 处理：删除读数 → "两种分摊只改带内分布、不改带内总量，任一极端都不等于 OF；量化读数见 … e-2026-10-29-01"
  → 证据落点：`docs/devlog/2026-10/2026-10-29.md`（`<a id="e-2026-10-29-01">`，L25 记 42.5 %→1.4 %、878.3→632.7 K、874→1447 J/+66 %；L3/L5 有 2026-10-31 勘误横幅）

- 原句（可截断）："但历史 879 K/100 s 腿净吸收增加 38%，并非等累计输入的单变量A/B，不能单独归因于穿透深度"
  → 处理：删除读数 → "改的只是功率在穿透深度内的分布，不能单独归因于穿透深度。量化读数见 … e-2026-10-29-03"
  → 证据落点：`docs/devlog/2026-10/2026-10-29.md`（`<a id="e-2026-10-29-03">`，L76-78 记 4.53→8.78 W、873.9→1204.6 J/+38 %）

- 原句（可截断）："宏观-TGA 对标（Zuk）用「强换热 100 + 弱辐射 13」（configs/park_macro_3d*_sep.yaml）"
  → 处理：删除具体 config 文件名与数值 → "取「强气固换热 + 弱表面辐射」这一组合时，两个键要分别显式给，不要靠继承"
  → 证据落点：`surfaceSV` / `exchangeSurface` 两键语义仍在同文件表格内；该 sep 腿族只作历史标定，见 `docs/devlog/2026-09/2026-09-08.md`

### docs/config/geometry.md

- 原句（可截断）："与 `voxel_stl` 的 `(rx, ry, rz)` 应用顺序一致（ 修复了此前 `zyx` 顺序导致的错向）"
  → 处理：删除悬空括号 → "…应用顺序一致，修正了此前 `zyx` 顺序导致的错向"
  → 证据落点：无需外部证据（纯排版残迹）

### docs/api/solver-2d.md

- 原句（可截断）："统一命名（）：`AB`=双缓冲，`AA`=单阵列交替，`SLBM`=无分布函数。"
  → 处理：删除悬空括号 → "统一命名：…"
  → 证据落点：命名权威定义在 `docs/design/solver_naming_unification.md`

- 原句（可截断）："| AB | 0 | 碰撞→流→宏量（3 kernel, 更稳定, ~12 MLUPS） |" / "| AA | 1 | 单阵列交替模式单 kernel 遍历（更快, ~20 MLUPS, CPU 偶见 NaN） |"
  → 处理：删除单机性能读数 `~12 MLUPS` / `~20 MLUPS`，保留 kernel 数与稳定性/NaN 语义
  → 证据落点：MLUPS 是逐机指标，`docs/config/output.md:40` 只定义其含义；跨机不可搬运见 `CONTRIBUTING.md` R02

### docs/CONVENTIONS/PATHS.md

- 原句（可截断）："`lbm -c configs/jet_2d_line_2mm_slot_15mm_chan_window.yaml --check-config`"（CLI 示例，注释写"示例 config 均为真实文件"）
  → 处理：改写为 `lbm -c configs/<case>.yaml --check-config`，段前注释改为 "`<case>` 一律换成 configs/ 下真实存在的文件名"；引注补一句"通用写法用 `configs/<case>.yaml` 这种占位形态，不要把某个具体算例文件写进通用说明"
  → 证据落点：`configs/jet_2d_line_2mm_slot_15mm_chan_window.yaml` 确实存在（占位写法与该文件无绑定冲突，R48/R73 仍成立）

- 原句（可截断）："`make run CASE=configs/jet_2d_line_2mm_slot_15mm_chan_window.yaml`"
  → 处理：改写为 `make run CASE=configs/<case>.yaml`
  → 证据落点：`CONTRIBUTING.md` §2 命令表同形写法

- 原句（可截断）："> Last updated: ｜ 维护者：Sylvain (ZeshiYUE)" 与文末 "Last updated:"（值为空）
  → 处理：改写为 "Last updated 见 `git log -1 -- docs/CONVENTIONS/PATHS.md`"（头/尾各一处），尾部补空行分开 Author
  → 证据落点：日期已按 R72 从活文档移除，取法改用 git 历史（`git log -1 -- docs/CONVENTIONS/PATHS.md`）

### docs/reference/pyrolysis_kinetics_schemes.md

（整篇重写：177 行 → 154 行。保留 §1 参数出处表、§2 四方案 A/Ea/ΔH 表与单位口径、Table 2 化学计量推导、
`D0_drying` 惰性理由、§4 Park 原文引用与「限幅项不在反应网络」结论、§5 温度级/endTime/实验目标。）

- 原句（可截断）："§0 现状一句话：T-scan 家族 + `park_open_*` 正在跑…"
  → 处理：删除，改为抬头脱钩契约（"本文只记方案本身…哪些配置用了哪个方案、某次扫描跑了哪一档、读数是多少，一律不在这里登记"）
  → 证据落点：`docs/devlog/`（一次性读数）与 `tests/docs/experiments/`（算例报告）

- 原句（可截断）："§3 「哪个文件用哪个方案」六行表：`configs/ax_ofcp_T*.yaml` → proposed、`configs/park_open_*.yaml` → …、`configs/park_macro_*` → …"
  → 处理：整表删除，换成「本仓反应块命名（`M1..M3` / `P1..P5` / `R1..R6`）」方案表 —— 换方案时只替换 `chemicalProperties.reactions` 一块
  → 证据落点：反应块命名来自 `configs/` 语料本身（`git grep -l "M1_wood_to_tar" -- configs`），清单随 `configs/` 演进不再二次登记

- 原句（可截断）："§5 单腿墙钟读数（633 K→3476.69 s … 六腿串行 ≈ 3.4 h）"
  → 处理：删除全部墙钟数字（单机性能读数）
  → 证据落点：同类六腿墙钟叙事在 `tests/docs/experiments/ax_baseline_u01_tscan_2026-10-24.md`（13:02 起跑、预计收尾）与 `docs/devlog/2026-10/2026-10-28.md`（879 K 腿墙钟 4738.3 s）

- 原句（可截断）："§5 paperprop 一档的物性清单（k=0.0258 W/mK 等）"
  → 处理：删除（属某算例的 config 正文），保留「物性归各算例自己声明」一句
  → 证据落点：`configs/` 下各 `*_paperprop.yaml` 的正文；provenance 见 `docs/devlog/2026-09/2026-09-19.md`

- 原句（可截断）："§6 本轮 park5 就是这么做的：`build_park5_tscan.py` → `run_park5_tscan.py`，日志在 `_tmp/park5_logs/`"
  → 处理：删除算例名/脚本名/`_tmp` 路径，改为 5 条通用纪律（生成器进 `scripts/experiments/`、断言恰好命中一次 + 去注释 diff、同一驱动器串行 + `sampling.clear: true` 会抹别人数据须硬停、活性 canary、`scheme` 维度出图）
  → 证据落点：`scripts/experiments/tscan_data.py`、`scripts/experiments/plot_tscan_family.py`（真实存在，保留为口径载体）

- 原句（可截断）："§7 产物清单（六腿配置 / 生成器 / 驱动器 / 数据 / 报告）+ `park6` 运行名冲突事故"
  → 处理：整节删除，改为「产物的登记位置」三行（`configs/`、`scripts/experiments/`、`tests/docs/experiments/`），并写明「本文不重记清单（R72 不写易变计数）」
  → 证据落点：`tests/docs/experiments/park6_tscan_2026-10-30/README.md`、`docs/devlog/2026-10/2026-10-30.md`（R6/park6 相关记载）

- 原句（可截断）："`park2010.txt:566-573`" 与 "2026-10-30 补充"（含 4.79 pp / 22.15 K 等读数表）
  → 处理：删除行号锚（复制件为 local-only 且不入库，R73/R77）与带日期的补充段读数；保留 Park 引文原句与「限幅项在热耦合与物性…不在反应网络」的结论
  → 证据落点：引文原文在 Park 2010 讨论二次焦油分解一节（PDF local-only，R77）；读数对照见 `docs/devlog/2026-10/2026-10-30.md`

- 原句（可截断）："勘误：`ax_park6_tscan.md` / `ax_exotherm_peak_accepted.md` 里的旧称"
  → 处理：删除两个失效引用（真实文件是带日期后缀的版本），只留「按参数表，五反应唯一对应 Table 3 model-1」
  → 证据落点：`tests/docs/experiments/ax_park6_tscan_2026-10-16.md`、`tests/docs/experiments/ax_exotherm_peak_accepted_2026-10-15.md`（均真实存在）

- 原句（可截断）："§6 `_tmp/park5_logs/`、`wood_sphere_ax_calibrated.yaml` 等路径"
  → 处理：删除（前者不进版本控制，后者文件不存在）
  → 证据落点：`_tmp/` 被 `.gitignore` 忽略（`CONTRIBUTING.md` R05）；`wood_sphere_ax_calibrated.yaml` 在 `configs/` 下无同名文件

### internal doc (unpublished)

- 原句（可截断）："**Last Updated**:  "（值为空）
  → 处理：改写为 "**Last Updated**: 见 `git log -1 -- internal doc (unpublished)`"
  → 证据落点：日期已按 R72 移除，取法改用 git 历史

### internal doc (unpublished)

- 原句（可截断）："**Last Updated:**  "（头部与文末各一处，值为空）
  → 处理：改写为 "**Last Updated:** 见 `git log -1 -- internal doc (unpublished)`"
  → 证据落点：日期已按 R72 移除，取法改用 git 历史

- 原句（可截断）："All template outputs save to `configs/` directory: configs/ ├── jet_2d_basic.yaml ├── jet_2d_2mm_x15mm_window.yaml ├── jet_2d_parabolic_inlet.yaml ├── jet_ax_15mm_r150mm.yaml └── porous_bed_3d.yaml"
  → 处理：删除虚构输出清单，改写为「输出路径由 `-o` 决定；模板自带 `default_output` 时缺省落到 `configs/`，部分模板输出名按参数动态生成」，并指向 `TEMPLATES`
  → 证据落点：`scripts/templates.py`（`default_output` 实测：`jet_2d_basic`/`jet_2d_parabolic_inlet`/`porous_bed_3d` 有值，`jet_2d_slot` 为 None「Dynamic based on params」）

---

### 0 命中（已核查、判定为通用信息，不改）

| 文件 | 判定 |
|---|---|
| `docs/config/multiphysics.md` | 509 行全文读过：只有 Park/Guo/Liu 文献引用 + 工程参数区间，无算例绑定 |
| `docs/config/basic.md` | 示例 `name: pyrolysis_test` 非真实 config，属字段值示例 |
| `docs/config/output.md` | L40 只定义 MLUPS 指标含义（非读数） |
| `docs/config/bc.md` `chemical.md` `flow.md` `geometry.md`(除上文 1 处) `ic.md` `index.md` `minimal.md` `velocity_profile.md` | grep `configs/` / 算例族名 / 日期 / MLUPS / 腿 全 0 命中 |
| `docs/api/app.md` `chemistry.md` `cli.md` `enums.md` `index.md` `sampling.md` `scalar.md` `slbm.md` `solver-3d.md` | 无算例绑定；`cli.md`/`sampling.md` 的 `case.json`/`case.yaml` 是通用占位 |
| `docs/api/solver-2d.md:122` | `log_info` 说明里的 MLUPS 是指标名，保留 |

### 待 Lead 处理（越界，未改）

1. `docs/config/YAML_best_practices.md` §5 的 `from LBM.config._io import write_yaml` 是失效示例
   （src/LBM/config/_io.py 不存在；`def write_yaml` 全仓只在 `src/cantera_tool/ck2yaml.py:1881`）。
   属代码/示例正确性，不在本 cluster 的解耦范围内。
2. `docs/devlog/2026-10/2026-10-30.md:8` 用 "`docs/reference/pyrolysis_kinetics_schemes.md:72`" 作行号锚；
   本 cluster 重写该文件后，`:72` 已指向 §3.3（内容仍在 §3.2）。按 R72 devlog 不回写，建议 Lead 加指路横幅。
3. 全仓其它目录（`docs/dev/`、`docs/audit/`、`docs/design/`）仍有上个任务删日期留下的悬空括号
   （如 `docs/dev/boundary-condition-system.md:224`「（ 已支持）」），不在本 cluster 范围。

## 6. docs/design 非 dated 契约文档

> 范围：`docs/design/README.md`、`docs/design/solver_naming_unification.md`、
> `docs/design/evolution_refresh_device_only.md`、`docs/design/ax_nonisothermal_variable_density.md`。
> 只搬证据、留契约；公式与变量定义一律保留。条目合计 71 条（8 / 13 / 17 / 33；
> 部分条目把同一节的同类多句合并记录，删除的原始行数远多于 71）。
> 批次汇总落点：`docs/audit/core_docs_case_decoupling_2026-11-01.md`（Lead 新建）。
> 设计文档中的证据指路只使用**已存在**的 dated 文件（`docs/devlog/` / `tests/docs/experiments/`）。

### docs/design/README.md （hits: 8）

- 原句："> 最后更新： ｜ 维护者：Sylvain (ZeshiYUE)"
  → 处理：删除「最后更新」项（日期已空），保留维护者
  → 证据落点：docs/audit/core_docs_case_decoupling_2026-11-01.md

- 原句："> **入库时的实测结论（）**：此前手工导出的**浅色版** SVG 早于一次配色修正——`q=0` 取 `#4B56E8`，与高权重方向同色，导致三行图例的前两行无法区分；其内容也与脚本不一致（`d3q19` 的立方体辅助线用的是旧投影）。本次一律**按脚本重新生成**全部 16 个文件；深色版与原导出逐字节相同，浅色版为修正后产物。复核办法：重跑脚本，比对 `manifest.json` 中记录的 md5。"
  → 处理：整块删除；保留「不要手改 SVG」句，并把 md5 复核法并进 §3.4 段落
  → 证据落点：docs/audit/core_docs_case_decoupling_2026-11-01.md

- 原句："> 本节原为「实现前必读」的差距清单。首页代码已于 落地并并入 `develop`，故改写为实现记录 + 仍然有效的边界约定。"
  → 处理：改写为「首页代码已落地并并入 `develop`；本节记录实现与仍然有效的边界约定。」（去空白日期与「原为…故改写」的沿革叙述）
  → 证据落点：docs/audit/core_docs_case_decoupling_2026-11-01.md

- 原句："⚠️ `GET /api/system/info` 要跑 GPU 探测，**本机实测 >5s**。"
  → 处理：改写为「耗时明显长于普通请求」（去掉本机读数，保留为什么分三态）
  → 证据落点：docs/audit/core_docs_case_decoupling_2026-11-01.md

- 原句："### 4.4 落地与验证记录（）" ＋ "- 分支 `feat/console-home` 提交 `e648c624`（8 文件 / +533 −6），已并入 `develop`。"
  → 处理：整节改写为「4.4 验证入口」；删 commit/分支/改动行数
  → 证据落点：docs/audit/core_docs_case_decoupling_2026-11-01.md

- 原句："门禁全绿：`npm run typecheck` · `build`（JS 430.50 kB / CSS 28.72 kB）· `i18n:check`（引用 363 · EN 445 · FR 445）· `i18n:check-bare`（ERROR 0；WARN 106 为既有基线）；`frontend/check_connectivity.py` 8/8 PASS。"
  → 处理：只保留门命令清单（typecheck / build / i18n:check / i18n:check-bare / check_connectivity），删 bundle 体积、i18n 计数、8/8 读数
  → 证据落点：docs/audit/core_docs_case_decoupling_2026-11-01.md

- 原句："首页文案三语齐全（zh / en / fr）；中文键在声明处登记、只在渲染处调用 `t`。"
  → 处理：保留（移到 4.4，作为 i18n 契约；不算删除，仅去「落地记录」框）
  → 证据落点：—

- 原句："**尚未做浏览器可视化验证**（本机无 playwright / agent-browser，未安装）。"
  → 处理：改写为「浏览器可视化验证另需人工或工具完成：静态门绿不等于版式已验证。」（去本机环境细节）
  → 证据落点：docs/audit/core_docs_case_decoupling_2026-11-01.md

### docs/design/solver_naming_unification.md （hits: 13）

- 原句："制定日期： · 分支：`refactor/solver-format-unification` · 决策：**硬切，不留别名**"
  → 处理：删除空的制定日期与分支名，只留「决策：**硬切，不留别名**」
  → 证据落点：docs/audit/core_docs_case_decoupling_2026-11-01.md

- 原句："（实例： 的入流面闭合缺陷，`apply_mass_fraction_fixed_AB` 在 2D/3D 各有一份逐字相同的实现，同一修法写了两遍 + 两套位级验证）"
  → 处理：改写为「（同一角色在 2D/3D 各有一份逐字相同的实现，同一修法要写两遍 + 两套位级验证）」；删空白日期与具体函数名实例
  → 证据落点：docs/devlog/2026-09/2026-09-29.md（命名统一条开头的 09-29 入流面闭合实例）

- 原句："ax 在 已做过一次成体系的改革（AGENTS「管线函数不带文献名」）"
  → 处理：改写为「ax 做过一次成体系的改革」（去空白日期）
  → 证据落点：docs/audit/core_docs_case_decoupling_2026-11-01.md

- 原句："三者同名函数 45 个几乎全在外层（`export_checkpoint` / `_ckpt_load_*` / `check_python` / `log_info`）"
  → 处理：删计数 45，改写为「三者同名函数几乎全在外层」
  → 证据落点：docs/devlog/2026-09/2026-09-29.md（L460 仍记 45 个的原始读数）

- 原句："目前 N802/N803 是被 `ignore` 压着的，实测 185 处非法函数名 + 343 处非法形参名；"
  → 处理：改写为「目前 N802/N803 是被 `ignore` 压着的，存量违规仍在；」
  → 证据落点：docs/audit/core_docs_case_decoupling_2026-11-01.md

- 原句："**「去 `_kernel` 尾巴」的边界（本轮实测撞出来的规则）**：… 本轮把 `_slbm_source_step_kernel` 一并去掉后缀，结果 `@ti.kernel` 与同名包装落在同一个类体里 ⇒ **后定义的包装遮蔽先定义的核**，类属性只剩包装、其内部调用变成自递归。"
  → 处理：删「本轮实测撞出来」与具体符号 `_slbm_source_step_kernel`，改为一般机制句（「若去尾，`@ti.kernel` 与同名包装落在同一个类体里 ⇒ …」）
  → 证据落点：docs/devlog/2026-09/2026-09-29.md（L471-L488 的同一事故全文）

- 原句："**config 键**：`--check-config` 与加载器都要认新键并拒绝旧键；153 个声明 `basic.units` 的算例由迁移脚本逐键改写 + manifest 幂等校验"
  → 处理：删「153 个」，改写为「声明 `basic.units` 的算例由迁移脚本逐键改写」
  → 证据落点：docs/audit/core_docs_case_decoupling_2026-11-01.md

- 原句："| ax 内部把整块方法体搬进同目录新模块（`LBM_ax/_flow.py` → `LBM_ax/_step_sources.py`，逐字节复制、不改一条语句） | **分类上属于「不安全」，实测位级惰性**（搬动改变了宿主类的模块归属，但每个 `@ti.func` / `@ti.kernel` 体内的语句序列逐字节一致） | 隔离树 = 拆分前 HEAD；`scripts/experiments/ax_bitwise_ab.py` 三格式 ×（thermal-only / chem 零速率 / chem 真烧失）= 9 腿 SHA 全等，**且每个格式的 burning 腿必须与 zero-rate 腿不同**（活性自检）；ax 快道 + 标量 slow 门逐模块 |"
  → 处理：去具体模块路径与「9 腿」，改写为「同一格式内部把整块方法体搬进同目录新模块（逐字节复制、不改一条语句） | **分类上属于「不安全」**；同类搬动实测可为位级惰性，但仍按不安全类别取证 | …SHA 全等 + 活性自检…」
  → 证据落点：docs/devlog/2026-09/2026-09-30.md（A4 拆分与位级证据条目）

- 原句："`scripts/audit_ax_cases.py` 全量（137 config）+ OF 锚点重对标"
  → 处理：删计数 137
  → 证据落点：docs/audit/core_docs_case_decoupling_2026-11-01.md

- 原句（A1 状态列，节选）："**已落地，待道次绿即提交**；位级证据 = 6 腿 vs `0bfc759d` 隔离树逐位相同（3D 四腿 + 2D 两腿，活性自检全过）；… 36 个符号 / 42 个文件 / 235 行原地替换…剩余 21 处提及全部位于 `tests/docs/experiments/*.md`…⚠ 落地过程中该扫描抓到一处**真遮蔽 bug**…"
  → 处理：状态列压缩为「**已落地**；位级证据与道次读数见 `docs/devlog/2026-09/2026-09-29.md` 的命名统一条」；内容列保留强制门与「归零口径 = 可执行面与活文档」
  → 证据落点：docs/devlog/2026-09/2026-09-29.md（A1 段）

- 原句（A2 状态列，节选）："改动面 = 40 files / +501 / -79…读数 = 40 模块 / 6099 live identifiers / **0 ghost**…基线绑提交前 HEAD = `e73a3ef9`…`--self-test` 7 探针…⚠ 该门首版只剥**模块** docstring…证伪并更正的旧记载…**合并树复验（并入 `gitee/develop@a6934811`；读数绑 baseline `c1b73852` ⊕ `a6934811`…**…道次 = …PASS 40 / SKIP 54 / FAIL 0…"
  → 处理：状态列压缩为「**已落地**；读数、三道齿与勘误清单见 `docs/devlog/2026-09/2026-09-29.md` 同条」；内容列保留三道常驻门与各自的判据（含「基线须取即将并入的对方 ref」）
  → 证据落点：docs/devlog/2026-09/2026-09-29.md（A2 段，含合并树复验全文）

- 原句（A4 状态列，节选）："`_flow.py` 3471 → 1528 行；拆缝仪器…**代码面 0 命中**，dated 报告 3 处不回写…位级证据 = 9 腿 SHA 全等…道次 = ax 快道 40 passed / 0 failed + **标量 slow 道 8 模块 42 passed / 0 failed**（首跑那枚红 = …`dbf72774` 引入…）；**合并树复验** = 并入 `gitee/develop@09faf1ed`（合并提交 `ec8c79c0`…"
  → 处理：状态列压缩为「**已落地**；位级证据、道次与合并树复验见 `docs/devlog/2026-09/2026-09-30.md`」；内容列保留拆缝仪器、调用点面门与强制门
  → 证据落点：docs/devlog/2026-09/2026-09-30.md（A4 段）

- 原句：整节 "## 6. 合并树语义伤害的实例（，本规范落地当天抓到）"——含 "`99cc256f`（合 `gitee/develop@18882bbc`）文本**零冲突**…**3 failed**：`NameError: name 'BC' is not defined    src/LBM/LBM_ax/_io.py:1263`…合并基 `fffa5a76`…本分支在 `2e7e6c52` 那轮 lint 清理时删了它…develop 的 `bedca6d8` 新增了它的第一处使用…修复 = 恢复导入（1 行）。"
  → 处理：整节删除；把结论句「改完跑 lint ≠ 合并完跑 lint / 两半缺一不可」并入 §4 合并行，把「孤儿扫描须覆盖导入符号」并入该行证据
  → 证据落点：docs/devlog/2026-09/2026-09-29.md（L489-L502 同事故全文，含 NameError 与各 commit）

### docs/design/evolution_refresh_device_only.md （hits: 17）

- 原句："日期 · 分支 `feat/ax-evo-refresh-device-only` · 仪器 `scripts/experiments/ax_perf_profile.py` 剖析报告 `tests/docs/experiments/ax_perf_profile.md`"
  → 处理：删日期与分支；剖析报告路径修正为真实存在的 `tests/docs/experiments/ax_perf_profile_2026-10.md`（原 token 是 known-missing）
  → 证据落点：docs/devlog/2026-10/2026-10-01.md（device-only 条）

- 原句："生产算例实测 **步时 9.35 → 3.71 ms（2.52×），MLUPS 0.298 → 0.751**，每步 14 次数组往返归零。"
  → 处理：删除；§0 只保留「删除 numpy 路径 + 等价性口径」
  → 证据落点：tests/docs/experiments/ax_perf_profile_2026-10.md（步时 9.35 ms / 5.214 ms 逐函数表）

- 原句："`coefDarcy` 在 **X≠0 时最大相对差 9.0e-8（1 ulp）**，X=0 时逐位相同"
  → 处理：改写为「最大相对差 1 个 f32 ulp」（保留量级契约，去精确读数）
  → 证据落点：docs/devlog/2026-10/2026-10-01.md（9.045e-8 原文）

- 原句："（`LBM.common._udf` 记录的病灶：阻力路径内联 UDF ⇒ `rho → 1e17`，确定性、与 adv_opt/cache 无关；`_flow.py` 里那次 UDF 分支 2000 步内把 rho 推到 1e17）"
  → 处理：改写为「阻力路径内联 UDF ⇒ `rho` 飞到 1e17 量级，确定性、与 adv_opt/cache 无关」；删「那次分支 2000 步」
  → 证据落点：docs/audit/core_docs_case_decoupling_2026-11-01.md

- 原句："| 逐步实测耗时 | **5.21 ms/步（55.8 %）** | **0.052 ms**（**~95×**） |" 与 "| 数组往返 | 11×`to_numpy` + 3×`from_numpy` / 步 | **0** |"
  → 处理：删耗时行；数组往返行改为「每步多次 `to_numpy` / `from_numpy` | **0**」
  → 证据落点：tests/docs/experiments/ax_perf_profile_2026-10.md（5.214 ms / 55.8 % / 11 次+3 次原文）

- 原句："那条证明一直以「opt-in 开关 + 单夹具门」的形式躺着，代价是默认路径继续慢 2.7×。"
  → 处理：改写为「代价是默认路径继续慢一个量级」
  → 证据落点：docs/devlog/2026-10/2026-10-01.md（8.81→3.29 ms / 2.68×）

- 原句：整节 "## 4. 实测收益（`ax688_diag_surf_ofgas`，41×68 = 2788 格，16 核 x64/f32）" 的网格阶梯表（9.35/3.71/2.52×/0.298/0.751；81×136、161×272、321×544）与 "改造落地后再用**默认路径**各跑一遍得到 8.808 → 3.294 ms = **2.68×**、MLUPS 0.316 → 0.846" 与 "生产网格上它比整个流场碰撞核（0.31 ms）还贵 17 倍"
  → 处理：整节改写为「4. 收益的形状」：只留 launch-bound 机制（收益随网格变小而放大、刷新不是可忽略簿记），读数指向剖析报告
  → 证据落点：tests/docs/experiments/ax_perf_profile_2026-10.md（逐函数表与生产网格 41×68 读数）

- 原句："原门只覆盖 1 个夹具（`park_macro_ax_m3_688_zukrad_sep`，且**冻结了化学**⇒ X 恒为 0…）"
  → 处理：删夹具名，改写为「原门只覆盖一个夹具，且**冻结了化学** ⇒ X 恒为 0」
  → 证据落点：docs/devlog/2026-10/2026-10-01.md（"夹具的一个反直觉事实"条含该 config 名）

- 原句："它们的逐月活路径是 `LBM2D/_evolution.py:270` / `LBM3D/_evolution.py:261` 调 `maybe_refresh_evolution`。"
  → 处理：删行号（R72：行号必须绑 commit），保留文件名
  → 证据落点：docs/audit/core_docs_case_decoupling_2026-11-01.md

- 原句：" 的事故：无包络的整域写把无木壁面格 `solid → 0`，壁面热路死掉、TS 冻在 300 K。"
  → 处理：改写为「无包络的整域写会把未被覆盖的壁面格 `solid` 清零，壁面热路死掉、温度冻在初始化值」（去空白日期与具体 300 K）
  → 证据落点：docs/audit/core_docs_case_decoupling_2026-11-01.md

- 原句："所以这一项在 2D/3D 上的**加速比会明显低于 ax 的 2.5×**（nx·ny 大一个量级 ⇒ 同样的固定往返被摊薄）"
  → 处理：删「的 2.5×」
  → 证据落点：tests/docs/experiments/ax_perf_profile_2026-10.md

- 原句："（`_tmp/perf/evo_inject_ab.py`，pre/post 两棵树各跑一遍）"
  → 处理：改写为「（隔离树 A/B，pre/post 各跑一遍）」；去 `_tmp/` 本机路径
  → 证据落点：docs/audit/core_docs_case_decoupling_2026-11-01.md

- 原句："`coefDarcy` **最大相对差 9.045e-8（= 1 个 f32 ulp）**"
  → 处理：改写为「最大相对差 = 1 个 f32 ulp」
  → 证据落点：docs/devlog/2026-10/2026-10-01.md（9.045e-8 原文）

- 原句：§7 第三层 7 个配置表（`ax688_diag_surf_ofgas`、`park_macro_ax_m3_688_zukrad_sep`、`ax688_diag_analyticSphere`、`ax688_long_strictzh_drho`、`thin_layer_tube_ax_udf_full`、`thin_layer_tube_ax_udf_poro`、`thin_layer_tube_ax_udf_darcy`）× 30 步
  → 处理：删表，改写为「跨配置家族（生产腿 / 解析球 / drho 质量源 / 多区 mask / 仅孔隙 / 仅 Darcy）各跑 30 步，逐位全等」；比对字段保留
  → 证据落点：docs/devlog/2026-10/2026-10-01.md（"夹具反直觉事实"条）＋ docs/audit/core_docs_case_decoupling_2026-11-01.md

- 原句："**（电池自身的局限）**：这 7 个配置在 30 步内 `solid` 逐位不动…"
  → 处理：改写为「这些配置的 wood / intermediate / char 三者都标了 `is_solid`…」（去计数）
  → 证据落点：docs/devlog/2026-10/2026-10-01.md

- 原句："必须在旧树（`feat/ax-…` 的父提交）上跑。"
  → 处理：改写为「必须在旧树（改造前的父提交）上跑」
  → 证据落点：docs/audit/core_docs_case_decoupling_2026-11-01.md

- 原句："5. ax 生产尺寸下每颗 kernel 有 **~47 µs 的固定地板**（三个工作量差 10× 的核 self time 相同）。任何「逐 kernel 优化」先减 launch 数…"
  → 处理：改写为「每颗 kernel 有**固定的 launch 地板**（工作量差一个量级的核 self time 相同）」
  → 证据落点：tests/docs/experiments/ax_perf_profile_2026-10.md

### docs/design/ax_nonisothermal_variable_density.md （hits: 29）

- 原句："Author: Sylvain (ZeshiYUE) with Qoder | Date: | Branch: `feat/ax-nonisothermal-coupling`"
  → 处理：只留 "Author: Sylvain (ZeshiYUE)"（去空白日期、分支与协作者署名）
  → 证据落点：docs/devlog/2026-10/2026-10-02.md（非等温耦合条）

- 原句："判决仪器（本文所有数都是它打出来的，不是推出来的）"
  → 处理：改写为「判决仪器（本文的量级与判决都来自这些仪器，不是推出来的）」
  → 证据落点：docs/audit/core_docs_case_decoupling_2026-11-01.md

- 原句：§1 六腿 SHA 表（T=305 K 均匀 / T=900 K 均匀 / T 径向 305→900 斜坡 / `eos: compressible` / `eos: incompressible` / 声明 `type: sutherland`），值 `ef6d28f12be4c211` / `575e7e7e3e2892af` / `2.339075e-04`
  → 处理：删表，改写为「六个彼此无关的**状态**…给出**同一组 v/rho 哈希**」（保留判决逻辑，去哈希与 umax 读数）
  → 证据落点：docs/devlog/2026-10/2026-10-02.md（六状态哈希与 umax 原文）

- 原句："对照腿（仪器的牙）：同一夹具、`drho≠0` 且 `pyroMassSourceTCalib` armed vs OFF：`rho_sha` 由 `f8b2ead56afbfb9d` 变到 `b83791d46da8143c`，umax 6.067e-4 → 7.196e-4 ⇒"
  → 处理：改写为「`rho` 哈希与 `umax` 都随之改变 ⇒ 这套腿能看得见一条活通道」（去哈希与数值）
  → 证据落点：docs/devlog/2026-10/2026-10-02.md（同段）

- 原句：普查表证据列 "`LBM2D/_flow.py:94 viscosity` 读 `get_TF`；`LBM3D/_evolution.py:2155` 同"、"`LBM2D/_flow.py:113 kinetic_viscosity` 读 `eos`"、"`LBM_ax/_flow.py:731 ab_inject_pyro_mass` 读 `TF_v_ref/TF_S`"、"LIVE(6) / LIVE(4)"
  → 处理：删行号（R72）与读数计数（LIVE(6) → LIVE），保留文件与符号名
  → 证据落点：docs/devlog/2026-10/2026-10-02.md（L151-L154 原文含行号）

- 原句："量级表（`ax_nonisothermal_scales.py` 读生产配置 `park_macro_ax_m3_688_asphere_dry_ofgeom_h300_ofalign_kt.yaml`）"
  → 处理：删具体 config 文件名，改写为「理想气体 N2 阶梯的量级表（`ax_nonisothermal_scales.py`）」
  → 证据落点：docs/devlog/2026-10/2026-10-02.md（"该耦合什么"条含该配置名）

- 原句："⇒ 声明的 `viscosity: 1.5e-5` 是**冷 gas 的运动粘度**（比值 1.07 佐证），炉温下孔隙气的 ν 应是它的 4.5 倍、μ 是 1.88 倍。我们全部归档 ax 腿都在冷值上跑。"
  → 处理：保留前半（物理口径），删「我们全部归档 ax 腿都在冷值上跑」
  → 证据落点：docs/devlog/2026-10/2026-10-02.md

- 原句：压强容量代码块内 "capacity ratio (c_phys/c_lat)^2 = 1.532e+07        <- 与 AGENTS 记载的 ~1.5e7 独立复现"
  → 处理：删注释「<- 与 AGENTS 记载的 ~1.5e7 独立复现」（AGENTS 现无此记载，属陈旧交叉引用）
  → 证据落点：docs/devlog/2026-10/2026-10-02.md（1.532e7 原文）

- 原句："这解释了 的 `darcy 6e10` NaN 结案（「压强载体饱和」）：**不是参数没调好，是载体选错了**。"
  → 处理：改写为「这解释了「高 Darcy 压强载体饱和」那类 NaN 结案：**不是参数没调好，是载体选错了**」（去空白日期与具体档位名）
  → 证据落点：docs/devlog/2026-10/2026-10-02.md（"2026-09-29 darcy 6e10 NaN 结案"原文）

- 原句："Boussinesq 是这份分裂的一阶截断，而本算例的展开参数不小" 与 "它的两个假设在本算例都破"
  → 处理：两处「本算例」改为「这里」
  → 证据落点：—

- 原句："（Zuk h_conv=2 vs Park 实测 20 W/m²K，AGENTS §25.5 已记）"
  → 处理：删「AGENTS §25.5 已记」（该节号在现行 AGENTS 中不存在）
  → 证据落点：docs/devlog/2026-10/2026-10-02.md（h_conv 句）

- 原句：C3 量级 "实测体积流 5.90e-6 m³/s = **0.067×** imposed（8.83e-5），而产气项 0.42×"
  → 处理：改写为「按本节末的公式估算，只到 imposed 流量的几个百分点；产气项是它的数倍」
  → 证据落点：docs/devlog/2026-10/2026-10-02.md（C3 数值原文）

- 原句："**未实现**（076ccbf9 提出的下一刀）；与 C1 是**不同旋钮**，见 §6"
  → 处理：改写为「**未实现**（此前台账登记的下一刀）」（去 commit 号）
  → 证据落点：docs/devlog/2026-10/2026-10-02.md

- 原句："C3 的实测做法（写成公式，免得下次当定律抄）：`Q_exp = V_void · ln(T₁/T₀) / τ_heat`，`V_void` = 管容积 − 球体积 = 2.639e-3 m³，`τ_heat` 从归档采样 `TF_center` 量出（316.3 → 619.5 K 用 364 s），ln 比 = 0.814 ⇒ 5.90e-6 m³/s。产气项用 `wood.S` global_integral 的峰值 10 s 割线 2.303e-5 kg/s（×0.80 折成气）÷ ρ_g(688 K)。**这是「热膨胀不是主嫌疑」的判决证据**，也推翻了动手前先验的猜测。"
  → 处理：保留公式与量法骨架，删全部读数；补「逐项读数见 `docs/devlog/2026-10/2026-10-02.md`」
  → 证据落点：docs/devlog/2026-10/2026-10-02.md（含 5.90e-6、0.067×、0.42×）

- 原句："## 4. 本轮落地：C1 的 μ(T) 单点接线"；"24 个流体位点继续直读标量 `LBM.visco`"；"（与 2D/`_flow.py:93`、3D/`_evolution.py:2154` 同式），24 个位点全部改读它"；"9 项"
  → 处理：标题去「本轮」；「24 个」删（改「流体位点」）；行号删（保留 `LBM2D/_flow.py` / `LBM3D/_evolution.py`）；「9 项」删
  → 证据落点：docs/devlog/2026-10/2026-10-02.md（L156-L166 原文含 24 位点与行号）

- 原句："0. **核内直读**：… 取出来 —— ν_lu = 0.050000（rel 8.9e-8），同时打印出 `visco` 仍是构造默认 **1/6**（就是当年整场偷偷用的那个数）。"
  → 处理：删「ν_lu = 0.050000（rel 8.9e-8）」；保留「同时打印 `visco` 仍是构造默认 1/6」
  → 证据落点：docs/devlog/2026-10/2026-10-02.md（口径教训段含 0.050000 / 8.9e-8）

- 原句："* 增益 —— ν 故意 +0.1 % ⇒ 通量必须按 1/(1+1e-3) 动（实测 gain ≈ −0.9，容 5e-3）；" 与 "地板 —— ν 只差**一个 f32 ulp**（相对 7.45e-8）就已让 `u_max` 动 **2.011e-4**、让环加权通量动 **1.42e-4**（放大约 **1900–2700×**），且方向**非单调**…两条路径的 ν 恰好差 1 ulp（核内 0.0500000045 vs f32(0.05)=0.0500000007），所以 1e-4 级阈值会把**正确**的接线判红——第一版就是这样红的…"
  → 处理：改写为「ν 故意加一个小量 δ ⇒ 通量必须按 `1/(1+δ)` 动（容差 5e-3）」与「ν 只差一个 f32 ulp 就已让 `u_max` 与环加权通量动到 1e-4 量级（放大上千倍）…」；保留「阈值必须落在地板之上 / 腿内自标定 ≥10×」的契约
  → 证据落点：docs/devlog/2026-10/2026-10-02.md（口径教训段）

- 原句："2. **温度响应**（闭式预言）：同夹具两档 T 的 Darcy 端速比 = `μ(900)/μ(305)` = **2.2502**，容 2%（门实测通过）。普查台面独立复现：通量比 **2.2326**，对闭式差 **0.78 %**"
  → 处理：改写为「= `μ(T_hi)/μ(T_lo)`（Sutherland 闭式），容 2%；普查台面独立复现同一闭式」
  → 证据落点：docs/devlog/2026-10/2026-10-02.md

- 原句："1b. **换算因子跨网格**…：`dt/dx²` = 1 与 250 两网格、都把 ν_lu 锚在 0.05。原写「同 ν_lu 必同流」⇒ 红在 15 %，追下去发现 **CONSTANT 模型给同样的 15 %**（A42，既有，见 §7）"
  → 处理：删具体网格数与 15 % 读数，保留「两网格的 `dt/dx²` 不同、都把 ν_lu 锚在同一个值…CONSTANT 模型给出同样的偏差」
  → 证据落点：docs/devlog/2026-10/2026-10-02.md（A42 段含 dt/dx²=250 与 13 %/15 %）

- 原句："位级证据：`ax_bitwise_ab.py` 双树…——腿集从 3 条扩到 6 条，新增的 `poro darcy` / `poro+chem burning` / `AA thermal` 三条是**原来根本没有被编译**的分支…" 与 6 腿 SHA 代码块（bab3648ad7ed0cb3 / a2e23f02a38e6d3d / b37b24e6bfcbd18d / aa5cc5ad8f60ef30 / 090d5fbcc8d5b2eb / f16a99000cb682bb）与 "6/6 全等且 6/6 有限"
  → 处理：删代码块与计数，保留「腿集必须覆盖被改写到的每个分支」的六腿名与 liveness 要求
  → 证据落点：docs/devlog/2026-10/2026-10-02.md（六腿 SHA 原文）

- 原句：§5 全节："`ax_sutherland_ab_legs.py` 从 `_ofalign_kt` 派生两腿… As = 1.3376e-6, Ts = 170 -> nu_lu(305 K) = 0.075000… x1.876 / x2.215…" 与读数表（TF_wall / TF_ann / TF_gap / TF_surface / TS_surface / TS_center；const @200 s 687.4 K 等）与 "物料侧 @200 s：wood **+0.50 %**…日志 vmax 峰值 1.104e-1 → 1.228e-1（**+11.2 %**…）" 与 "最大 |Δ| = 3.1 K，而壳面亏空是 82 K（076ccbf9 的三点壳面判决）"
  → 处理：整节改写为定性判决（μ(T) 不是该腿的热学杠杆；A/B 原理上不能否证 C5；vmax 残余属压力/密度再分配），读数指向 devlog；删表、As/Ts、ν_lu 比值、11.2 %、82 K、commit
  → 证据落点：docs/devlog/2026-10/2026-10-02.md（单旋钮 A/B 段）

- 原句："**浮力量级两方独立同向**：本文 Ra(ΔT=100 K, 688 K, L=40.3 mm) = 1.439e4，076ccbf9 记 Ra = 12462 ⇒ 同一量级"
  → 处理：改写为「两支独立估算给出同一 Ra 量级」；去 commit 与数值
  → 证据落点：docs/devlog/2026-10/2026-10-02.md

- 原句："C5 = 多孔区标量输运所携带的速度口径（… 688 K 段 ε 0.4→0.84 时这个倍数从 2.5 走到 1.2）"
  → 处理：删括号内 ε 区间与倍数走向，保留 ÷ε 定义
  → 证据落点：docs/audit/core_docs_case_decoupling_2026-11-01.md

- 原句："- 本文 C2/C3 与他们无关亦不冲突：C2 是 12% 的容量基准，C3 实测只到入口流量的 0.067×。"
  → 处理：改写为「C2 是容量基准偏差，C3 不是一阶来源」
  → 证据落点：docs/devlog/2026-10/2026-10-02.md

- 原句："- **C2 的 12%**：κ_eff 多项式把 `ρ=1` 当成 1 kg/m³，而 `ρ_g(305 K)=1.119 kg/m³`。"
  → 处理：标题改「**C2 的容量基准偏差**」；「1.119」改「约为 1.1」
  → 证据落点：docs/devlog/2026-10/2026-10-02.md

- 原句："5 条配置显式声明 `compressible`，注释里已写明惰性" 与 §8 "5 条配置显式声明 `compressible`"
  → 处理：两处改写为「部分配置显式声明 `compressible`」
  → 证据落点：docs/devlog/2026-10/2026-10-02.md（未做条含 5 条）

- 原句："① 纯平流夹具…（解析 oracle 型 (a)，倍数已知 1/ε = 2.5 @ε=0.4）；② OFF 腿位级不变（`ax_bitwise_ab.py` 的 6 条腿，含 poro/AA 分支）…**预期它才是动 82 K 的那一刀**"
  → 处理：删「= 2.5 @ε=0.4」、「6 条」、82 K；保留 1/ε 与全腿、活性自检
  → 证据落点：docs/devlog/2026-10/2026-10-02.md

- 原句："- **A42：ax 流体不是格尺度不变的（本轮由新腿暴露，既有，机理未定位）**。两网格同 ν_lu=0.05、同 LU 体力/同 LU Darcy、`r_lu` 一致，只把 `dt/dx²` 从 1 改成 250 ⇒ 环加权通量差 13 %、`u_max` 差 1.2 %、平均密度漂移差 90 倍（0.981934 vs 0.999780）。"
  → 处理：改写为「（既有，机理未定位）…只改 `dt/dx²` ⇒ 环加权通量、`u_max`、平均密度漂移都不一致」；保留「CONSTANT 与 SUTHERLAND 的比值到 1e-4 相同」的归因判据
  → 证据落点：docs/devlog/2026-10/2026-10-02.md（A42 段含 13 %/1.2 %/90 倍原文）

- 原句："而 Trange 是线性映射、允许外推出 T<0 的冷瓣（ 定案）"
  → 处理：删空白括号「（ 定案）」
  → 证据落点：docs/audit/core_docs_case_decoupling_2026-11-01.md

- 原句："- **旗级 A/B 里 vmax +11.2 % 未归因**（const 1.104e-1 → suth 1.228e-1，全程稳定 1.112–1.119）。引用它之前需要一条单独的压力/密度再分配归因腿；本轮只报数不解释。"
  → 处理：改写为「**旗级 A/B 里 `vmax` 的残余偏差未归因**。引用它之前需要一条单独的压力/密度再分配归因腿；本轮只登记不解释。」
  → 证据落点：docs/devlog/2026-10/2026-10-02.md（含 1.104e-1→1.228e-1）

- 原句："用户于 提出「格子密度不是物理密度、压强不能直接由密度换算」的质疑"
  → 处理：删空白日期，改写为「用户提出「…」的质疑」
  → 证据落点：docs/devlog/2026-10/2026-10-02.md

- 原句："（该因子在 736 K canonical 腿实测在 0.85…1.10 ⇒ 产气源 ±10–15 %）"
  → 处理：改写为「（该因子在 canonical 腿上并不等于 1 ⇒ 产气源有同量级偏差）」
  → 证据落点：docs/devlog/2026-10/2026-10-02.md

- 原句："`LBM_ax/_step_sources.py:691-692` 还有一个 opt-in 站点"
  → 处理：删行号，保留文件名
  → 证据落点：docs/audit/core_docs_case_decoupling_2026-11-01.md

## 7. 三语 docs README（`docs/README_zh.md` / `docs/README.en.md` / `docs/README.fr.md`）

范围：三份同构的文档入口 README；命中 12 处（zh）/ 9 处（en）/ 9 处（fr），其中 3 处是三语共有的
结构性问题（不在仓库里的 `main` 分支、机器绝对路径、失效链接）。除下表外，安装/依赖/快速开始/CLI/
目录树内容判定为通用信息，未改写。

### docs/README_zh.md

- 原文摘录：`## 开发状态与稳定性说明（）`
  → 处理：删掉空括号（前序日期剥离残留）。
  → 证据落点：本节标题无需日期或占位（R72）。
- 原文摘录：`- **稳定基线**：`main` 分支 —— 2D/3D 求解器（热 + 化学 + 多孔耦合），已通过 Park 热解基准测试套件验证。`
  → 处理：改为「集成分支 `develop`……发表用读数见 `docs/audit/` 与 `tests/docs/experiments/`」。
  → 证据落点：仓库没有 `main`（分支模型见 `docs/dev/branch-management.zh.md`、`CONTRIBUTING.md` R78）；基准读数按 R68/R72 落在 dated 报告。
- 原文摘录：`- **当前分支 `feat/ax-strict-axisym` 处于活跃开发中……**`
  → 处理：删分支名，改为「当前分支处于活跃开发中（分支名单与合并模型见 `docs/dev/branch-management.zh.md`）」。
  → 证据落点：分支名单不写死在活文档（`CONTRIBUTING.md` R01/R78）。
- 原文摘录：`- 薄层管炉网格无关性检验与多孔球 ax/3D 对比工具（`scripts/*thin_layer*`、`scripts/cases/compare_porous_sphere_ax_3d.py`，审计报告见 `docs/audit/`）。结论仅为初步：DX=0.25 mm 已满足转化时间线，但轴向局部温度、峰值温度与产物分配仍未达网格无关。`
  → 处理：改为「网格无关性检验与跨格式（薄层、多孔球 ax/3D）对比工具。结论按研究逐项给出并记录在 `docs/audit/` 与 `tests/docs/experiments/` 下，本文不携带其读数。」
  → 证据落点：具体读数与算例名不再进活文档（R68/R72）。
- 原文摘录：`- 仅当特性晋升到 `main` 后才属于稳定契约。`
  → 处理：改为「稳定契约以当前测试道次（`make test-fast` / `make test-slow`）与 `CONTRIBUTING.md` 的规则为准；特性晋升按发布流程进行。」
  → 证据落点：`CONTRIBUTING.md` R58/R78、§2 命令表。
- 原文摘录：`- **meshio / rtree** —— 已移除（ 核查：全项目零导入）`
  → 处理：删掉空括号里的孤立空格。
  → 证据落点：句子本身（全量导入扫描结论）保留。
- 原文摘录：`### 从源码安装（以下命令以 WSL 为例；Windows PowerShell 请使用对应的 `D:\yzs\lbm` 路径）：` + 代码块 `cd /mnt/d/yzs/lbm` / `uv sync`
  → 处理：标题改为「### 从源码安装（在仓库根目录执行，Windows / Linux 一致）：」，代码块改为 `make setup`，并补一句「安装后自检：`make test-fast`」。
  → 证据落点：`CONTRIBUTING.md` R02（唯一安装入口 `make setup`）与 R73（活文档不写机器绝对路径）。
- 原文摘录：`> 项目**不依赖 torch / torchvision**（已于 5d712a8 从依赖中移除）。`
  → 处理：删 commit hash，保留「已从依赖中移除」。
  → 证据落点：依赖口径以 `pyproject.toml` / `uv.lock` 为准（R09）。
- 原文摘录：目录树 `│   │   │   └── __init_.py       # LBM2DSolver 组合类`
  → 处理：修正为 `__init__.py`。
  → 证据落点：`src/LBM/LBM2D/__init__.py`。
- 原文摘录：目录树 `│   ├── ref/                      # 论文 PDF 与本地提取文本`
  → 处理：改为 `│   ├── reference/                # 参考笔记（论文 PDF 本地保存，不入库）`。
  → 证据落点：`CONTRIBUTING.md` R77（PDF 不入库）与真实目录 `docs/reference/`。
- 原文摘录：目录树 `├── CONTRIBUTING.md                     # 开发者指南与架构约定（英文，.zh.md 为摘要）`
  → 处理：改为「中文主版，`.zh.md` 为摘要」。
  → 证据落点：`CONTRIBUTING.md` R74（`CONTRIBUTING.md` 例外：中文主版）。
- 原文摘录：`> 控制台的代码地图……见 [`dev/console-architecture.md`](dev/console-architecture.md)。`
  → 处理：链接改指 `../frontend/DEVELOPMENT.md`。
  → 证据落点：docs/dev/console-architecture.md 已不存在；现文件为 `frontend/DEVELOPMENT.md`（`make doc-links` 可复核）。

### docs/README.en.md

- 原文摘录：`## Development status and stability (2026-08-31)`
  → 处理：删日期。
  → 证据落点：R72（活文档不背一次性日期）。
- 原文摘录：`- **Stable baseline**: the `main` branch — 2D/3D solvers (thermal + chemistry + porous coupling), validated against the Park pyrolysis benchmark suite.`
  → 处理：改为 integration branch `develop` + 「publication readings live in `docs/audit/` and `tests/docs/experiments/`」。
  → 证据落点：同 zh 第 2 条。
- 原文摘录：`- **The current branch `feat/ax-strict-axisym` is under active development; …**`
  → 处理：删分支名，指向 `docs/dev/branch-management.zh.md`。
  → 证据落点：同 zh 第 3 条。
- 原文摘录：`- Thin-layer tube-furnace mesh-independence checks and porous-sphere ax/3D comparison tooling (`scripts/*thin_layer*`, `scripts/cases/compare_porous_sphere_ax_3d.py`; audit reports under `docs/audit/`). Conclusions are preliminary only: DX=0.25 mm …`
  → 处理：改为通用「Mesh-independence checks and cross-format comparison tooling … conclusions are per-study and reported under `docs/audit/` and `tests/docs/experiments/`」。
  → 证据落点：同 zh 第 4 条。
- 原文摘录：`- A feature is part of the stable contract only once it has been promoted to `main`.`
  → 处理：改为以当前测试道次与 `CONTRIBUTING.md` 为准。
  → 证据落点：同 zh 第 5 条。
- 原文摘录：`### Installing from source (the commands below use WSL as an example; on Windows PowerShell use the corresponding `D:\yzs\lbm` path):` + `cd /mnt/d/yzs/lbm` / `uv sync`
  → 处理：标题改为「### Installing from source (run from the repository root; Windows and Linux alike):」，命令改 `make setup`。
  → 证据落点：同 zh 第 7 条。
- 原文摘录：`> The project **does not depend on torch / torchvision** (removed from the dependencies in 5d712a8).`
  → 处理：删 commit hash。
  → 证据落点：同 zh 第 8 条。
- 原文摘录：目录树 `__init_.py` / `ref/` / `CONTRIBUTING.md`（英文描述）/ `dev/console-architecture.md` 链接
  → 处理：与 zh 同步修正为 `__init__.py` / `reference/` / 中文主版 / `../frontend/DEVELOPMENT.md`。
  → 证据落点：同 zh 第 9–12 条。

### docs/README.fr.md

- 原文摘录：`## État de développement et stabilité (2026-08-31)`
  → 处理：删日期。
  → 证据落点：同 en 第 1 条。
- 原文摘录：`- **Base stable** : la branche `main` — solveurs 2D/3D (couplage thermique + chimie + poreux), validés par la suite de référence de pyrolyse de Park.`
  → 处理：改为 branche d'intégration `develop` + 读数指向 `docs/audit/` 与 `tests/docs/experiments/`。
  → 证据落点：同 zh 第 2 条。
- 原文摘录：`- **La branche courante `feat/ax-strict-axisym` est en développement actif ; …**`
  → 处理：删分支名，指向 `docs/dev/branch-management.zh.md`。
  → 证据落点：同 zh 第 3 条。
- 原文摘录：`- Vérifications d'indépendance au maillage du four à tube en couche mince et outillage de comparaison ax/3D de sphère poreuse (…) ; Les conclusions ne sont que préliminaires : DX=0.25 mm …`
  → 处理：改为通用「Vérifications d'indépendance au maillage et outillage de comparaison inter-formats … les conclusions sont propres à chaque étude et consignées sous `docs/audit/` et `tests/docs/experiments/`」。
  → 证据落点：同 zh 第 4 条。
- 原文摘录：`- Une fonctionnalité ne fait partie du contrat stable qu'après avoir été promue sur `main`.`
  → 处理：改为以当前测试道次与 `CONTRIBUTING.md` 为准。
  → 证据落点：同 zh 第 5 条。
- 原文摘录：`### Installation depuis les sources (les commandes ci-dessous utilisent WSL en exemple ; sous Windows PowerShell, utilisez le chemin `D:\yzs\lbm` correspondant) :` + `cd /mnt/d/yzs/lbm` / `uv sync`
  → 处理：标题改为「### Installation depuis les sources (à exécuter depuis la racine du dépôt, Windows comme Linux) :」，命令改 `make setup`。
  → 证据落点：同 zh 第 7 条。
- 原文摘录：`> Le projet **ne dépend pas de torch / torchvision** (supprimé des dépendances en 5d712a8).`
  → 处理：删 commit hash。
  → 证据落点：同 zh 第 8 条。
- 原文摘录：目录树 `__init_.py` / `ref/` / `CONTRIBUTING.md`（英文描述）/ `dev/console-architecture.md` 链接
  → 处理：与 zh 同步修正。
  → 证据落点：同 zh 第 9–12 条。

### 0 命中（已核查、判定为通用信息，不改）

- 三份文件的「核心功能 / 技术栈 / 安装依赖列表 / 快速开始 / CLI 命令说明 / 目录结构其余条目 / 引用」
  在本次口径下不含具体算例绑定：`Park 2010 参考数据` 属参考数据出处（正式出处见
  `docs/reference/pyrolysis_kinetics_schemes.md`），保留。

### 门（原始读数）

- `scripts/check_doc_links.py`：`scanned 94 files, 1141 path tokens, 463 unique` / `known 61` /
  `OK: all tokens resolve or are known; 61 known missing`（三语 README 改动未引入 NEW MISSING；
  新增的 `../frontend/DEVELOPMENT.md` 相对链接可达）。
- `git diff --stat`（本簇）：`docs/README.en.md 30 +-`、`docs/README.fr.md 30 +-`、`docs/README_zh.md 34 +-`。

## 勘误（同日补记，2026-11-01）

- 本台账在 dev A 与配置文件两簇里把「单算例」入口写成 `make run CASE=configs/<case>.yaml`，并据此在
  `CONTRIBUTING.md` §2「单算例」行与 `docs/CONVENTIONS/PATHS.md` 的 `ModuleNotFoundError` 修复示例里沿用
  了这个写法。核查结论：当前 `Makefile` **没有** `run:` / `verify:` 目标——实测目标清单为
  annotations / check-complexity / ci / clean / doc-links / hooks / lint / precache / preflight /
  setup / test / test-affected / test-all / test-all-serial / test-chemistry / test-console / test-e2e /
  test-fast / test-flow / test-slbm / test-slow / test-sweep / test-thermal / test-unit / typecheck /
  validate（26 个），两个 make 目标从未存在于本仓库。
- 单算例的真实入口是 CLI 本身：`lbm -c configs/<case>.yaml`（`pyproject.toml` 的
  `[project.scripts] lbm = "cli:run"`）；`--check-config`（`-k`）只校验配置即退出，`--verify` 是
  轻量诊断（不写 VTK），二者都不是 make 目标。大网格预检的 `make preflight CASE=...` 是真实目标。
- 处置：改 `CONTRIBUTING.md` §2 该行与 `docs/CONVENTIONS/PATHS.md`；本台账上方被引用的「原句」逐字不动
  （R72）。另登记一个门覆盖缺口：`scripts/check_doc_links.py` 只解析文件路径，`make <target>` 这类
  裸命令它看不见，因此「怎么查」里的 make 目标名只能靠人工/Makefile 对照核验。
