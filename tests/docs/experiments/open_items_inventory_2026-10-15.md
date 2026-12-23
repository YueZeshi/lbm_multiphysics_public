# 全库待解决问题汇总（open-items inventory） —

本文件回答一个问题：**仓库的注释与文档里，还有哪些登记为「未做 / 未解决 / 已知限制」的事情是真的还没解决。**

## §0 为什么要有这份文件（本次审计的第 0 条发现）

`glob **/{*todo*,*TASK*,*backlog*,*open*,*known*,*limitation*,*roadmap*}*.md` 的结果里**没有任何一份开放项索引**：`docs/archive/PLAN_roadmap.md` 是归档件，其余命中全是内容含 "open" 的实验报告。开放项实际散落在四处——

1. `CONTRIBUTING.md` 的「登记未做 / 未做 / 待做」段（全文 118 节）；
2. `docs/design/*.md` 的任务批次表与判据台账（如 `solver_naming_unification.md` §5、`numerical_guard_triage_plan.md`、`ax_idealgas_density_pressure_ledger.md`）；
3. 各实验报告的 §7/§10「registered / not done」；
4. `tests/**/*.py` 的 xfail / skip 登记。

所以本文件是**索引**，不是新证据：每一行都指向原始登记处与（若已核）代码行号。

## §1 口径与计数

- **三路切片审计**（report-only，未改任何文件）+ 我对最高影响项的亲自复核。
- **判别口径**：一条「当前时态的事实陈述」若与代码/台账矛盾，或它所登记的缺陷已被修（**STALE**），才是问题；dated 记载、预登记、`LEGACY/RETIRED/已退役/已删/作废` 注记**不算**——本仓刻意保留它们。
- 计数：

| 切片 | OPEN | CLOSED（勿再当开放项） | STALE（登记已过期） | 其它 |
|---|---|---|---|---|
| `CONTRIBUTING.md`（全文 118 节） | **69** | 21 | — | 1 UNCLEAR |
| `docs/**/*.md`（`docs/audit` 49 份 + `docs/dev` 6 份） | **45** | 11 | — | 4 UNCLEAR |
| `tests/**/*.py` 登记（106 条 real registration） | **26** | — | **21** | 59 ENV-DEPENDENCY |
| `tests/docs/experiments/**`（本线） | 见 §7 | — | — | 切片审计进行中 |

- 登记构成（tests）：`XFAIL_STRICT` 16 / `XFAIL` 12 / `SKIP` 28 / `SKIPIF` 6 / `IMPORTORSKIP` 36 / module-level `SKIP` 8；另有 20 处**变量介导**的 `_WIP` skip（9 个模块）与 2 处 `_TAU_125_PARKED`。⇒ strict-xfail 登记共 **17** 条。
- 标记列约定：**✅我核**＝我亲自读代码确认；**已核**＝审计员核到代码行；**待核**＝只有文档记载。

## §2 最高影响（前六条，全部 ✅我核）

### 2.1 ⚠ A23：3D 多孔阻力**双重计数**仍在代码里 —— 2D 的裁定从未移植到 3D

- 位置：`src/LBM/LBM3D/_evolution.py:1738-1741`
  ```python
  elif ti.static(self.poro_model == PORO_MODEL.DARCY):
      Dc = self.coefDarcy[i]
      c = 1 + eps * self.kinetic_viscosity(i) * Dc / 2
      self.v[i] /= c
  ```
  与碰撞里的 Guo 力（`src/LBM/LBM3D/_evolution.py:2287-2308`）**并存**。2D 在 已判「单通道」并删掉宏观恢复那一半（实测 AB/NEBB −45 %）。
- 登记：`CONTRIBUTING.md:399-410`；实测台账 `docs/audit/format_formula_unified_audit.md:369-419`（NEE `u=9.9537e-4` / REG `9.1585e-4` / ES `6.4206e-4`，`ratio ES/NEE = 0.645` 对预登记 0.6667 差 3.3 %）。
- 后果：NEBB/ES 腿定态幅值 `u = F/(1.5β)` = **−33.3 %**；默认 **NEE 腿看不见它**，所以既有幅值门 `tests/**/test_lbm3d_vv_ladder.py::TestPorousDarcyAmplitude3D`（缺省 NEE）恒绿。
- 下一步：删该块 + 补 NEBB/ES 双腿 + 双树位级 A/B。
- 📌 **方法论教训**：审计文档写的是机理名 `v /= 1+β/2`，代码里的局部量叫 `c`。**按名字 grep 会漏，必须按形状 grep**（`/= c`、`/= c0 +`）。本次我第一遍按 `beta` 搜得出「找不到」的错误结论，靠 `CONTRIBUTING.md` 切片对质才纠正。

### 2.2 `emissivityUdf` 的物理温度**恒为 0**

- 位置：`src/LBM/common/_evolution_udf.py:187-190`（`tr = TS.Trange` → `t_phys = tr[0] + s * (tr[1] - tr[0])`）。
- `TS.Trange` 初值 `src/LBM/LBM2D/_thermal.py:66` `self.Trange = [0.0] * 2`；**全库唯一写入点**是 `src/LBM/common/_shared_io.py:1055-1058`（`set_solid_capacity_NASA7`）⇒ 普通配置下 `t_phys ≡ 0`，ε(T) 永远取冷端分支。
- 为什么没被发现：Park 的 ε(T) 在 T→0 恰好给 ≈0.6 ≈ 种子值，位级 UDF 测试因此看着正常。
- 登记：`docs/audit/EVOLUTION_UDF_TOOLING_BUG_AUDIT.md:89-106`（行号已陈旧，见 §8.3）。
- 修法：`t_phys = TS.v_ref + s * TS.v_scale` + 一条「TS=600 K 时 ε ≠ 冷端值」的断言。

### 2.3 checkpoint 重启**静默关掉全部演化特性**

- 位置：`src/LBM/run/runner.py:377-393` —— restart 分支只调 `import_checkpoint`（:381），演化 setter 在 `else`（:387-393）；任何 `*_io.py` 的 checkpoint 路径都不存取 `_evo_mask`。
- 后果：重启后 `poro_evo` / `darcy_udf_on` / `emis_udf_on` 恒 False，孔隙/达西/发射率冻结在快照值，**而化学继续吃固体** —— 仿真「看起来正常」。
- 登记：同 §2.2 文档 `:62-83`。
- 修法：在 `import_checkpoint` **之前**重放演化 setter。

### 2.4 ρs 除数冻结：刷新永远触达不到 campaign 腿（AGENTS 自称「本轮最大未决项」）

- 位置：`src/LBM/LBM_ax/_core.py:516-543`（代码注释自己写着 open item）。
- 机理：刷新写落在 `if env:` 而 `env = _evo_mask > 0`；`_evo_mask` **只由** `set_porosity_evolution` / `set_darcy_udf` 写（`src/LBM/app.py:1156/1172`），而整个 `ax_ofcp_T688_*` 家族**两个都不声明** ⇒ 刷新每步都跑却**什么都不写**。
- 实测（ probe，config `configs/ax_ofcp_T688_rhosfix.yaml`）：`_evo_mask>0` = **0 格** vs `solid>0` = 281 格；敲掉 30 % 固相 FIX 物种再走两步 ⇒ `rhos moved: False, max|drhos| = 0`，而固相之和掉了 1.43×。
- 量级：`rhos / Σ(solid FIX)` 在 t=1201 s 于基线 `ckpt_ofcp_T688` 读 **4.048**、`ckpt_ofcp_T688_rhosfix` 读 **4.418**（15 腿散布 4.01–4.56）。**所有 campaign 腿的三个热书都除以这个数。**
- 登记：`CONTRIBUTING.md:6613-6621`、`:6670-6671`。
- 下一步：给「不声明演化区」的配置一个 mask 源，然后归档腿 A/B。`DSH_AX_REFRESH_RHOS=0` 只是回到 前行为，**不是修复**。

### 2.5 A42：ax 流体**不是格尺度不变的** —— 直接关系我们所有 ax 归档读数的可信度

- 登记：`CONTRIBUTING.md:5161-5172`。
- 实测：同夹具、同 `ν_lu = 0.05`、同 LU 体积力与 LU Darcy 系数、`r_lu = i+0.5` 两网格一致，**只把 `dt/dx²` 从 1 改成 250**（dx=2e-3, dt=1e-3）⇒
  - 环加权通量差 **13 %**（A/B = 0.869873）；`u_max` 差 1.2 %；
  - **平均密度漂移差 90 倍**（A = 0.981934 vs B = 0.999780）。
- 归因排除：与 μ(T) 接线无关（CONSTANT 与 SUTHERLAND 给出到 1e-4 相同的比值）。**机理未定位**，候选 = 「把物理 dx/dt 当格子量用」那一族的残留。
- 判据台：`scripts/experiments/ax_lattice_scale_invariance_probe.py`（一条命令复现，含 `assert visco == 0.05` 自证）。测试侧 `tests/axisym/test_ax_mu_of_temperature.py:233-261` 只**打印不判**（constant 0.869873 vs Sutherland 0.869750）。
- ⚠ 生产腿用 `DX=1e-3 / DT=5e-3`（`dt/dx² = 5`），与探针的 1 与 250 都不同 ⇒ **归档腿受多少污染未评估**。这是本次清单里唯一一条**可能移动既有结论**的开放项。

### 2.6 A21：多反应腿上 `drho` 只到物种层净产气的 **48.8 %**

- 登记：`CONTRIBUTING.md:3826-3832`（任务 #31）。
- 读数：同一生产腿 `Σ_t drho·dV = 1.08323e-07` vs `Σ_t Σ_{非惰气} dS_k·dV = 2.21846e-07`。
- 已排除：±1e-4 钳位（触钳步次 0.0000 %）、`sp_isInert[ni]` 索引空间（运行时全等）、A19（流层按承诺精确注入）。单反应夹具恒等式**精确**（0.000e+00 / 5.2e-24），生产腿在 10000 步（两条 tar 反应未点火）时也是 1.0000 ⇒ **偏差在「气体被消耗」的反应点火时出现**。
- 首要嫌疑：`src/LBM/LBM_ax/_chemical.py:588-606` 的 `total_gas` 装配 × `_scarcity_scale` / `S_rem`。

## §3 跨格式口径分歧（同一角色三份算术）

| 项 | 位置 | 后果 | 核 |
|---|---|---|---|
| 一个 `visco` 四套 ω（2D/3D BGK 上限 1.8；ax strict BGK 无上限且带 ρ；ax MRT 有上限不带 ρ；3D SLBM 是 `w_pull` 不是 1/τ） | `docs/audit/format_formula_unified_audit.md:485-487` | 扩散率下限三个值：2D `0.0042735` / ax 物种 `0.0042735` / **3D 物种 `0.013889`**（D3Q7 的 cs²=1/4）；3D/ax 的 TF/TS 无上限而物种有 ⇒ 同一场两族撞不同地板 | 待核 |
| 3D `darcy_force` 混用**动力** μ 与**运动** ν | `src/LBM/LBM3D/_evolution.py:2289`(μ) `:2293`(ν) `:2307`(ν) `:2312`(μ)；2D 已统一在 `src/LBM/LBM2D/_flow.py:210` | `ideal_gas` 下换多孔模型 ⇒ 阻力口径差 1/ρ | 已核 |
| `kinetic_viscosity` 的 ρ 除法条件 2D ≠ 3D | `src/LBM/LBM2D/_flow.py:113-114` vs `src/LBM/LBM3D/_evolution.py:2182-2183` | 2D 对任何 `eos != INCOMPRESSIBLE` 都 `nu /= rho`，3D 只在 `IDEAL_GAS` ⇒ `vanderwaals` 腿上两者 τ 与 Darcy 率差 1/ρ | 已核 |
| MIXTURE 粘度地板差 10× | `docs/audit/ax_to_2d3d_migration_triage.md:663-669` | 3D 从 `visco = 0.1`（LU）起手，2D 从 `0.0` | 待核 |
| **G3** 3D 缺标量零阶矩闭合（Guo 容量梯度源之后） | `docs/audit/CROSS_FORMAT_SCALAR_GAP_TABLE.md:97` | 3D 标量没有对零阶矩的复位约束（`g_comp[0]` 在 `LBM3D/` 只读不写：`_bchandler_scalar.py:95/114/213`） | 已核 |
| **G15** 2D **完全没有**标量开放出口闭合 | 同表 `:362`、`:368` | 2D 标量出流走 `zeroGradient` 回退（`src/LBM/LBM2D/_scalarField.py:292-293`、`:326-327` 自认「unimplemented」）⇒ 波反射 | 已核 |
| **G5/G8/G11/G12/G16/G18/G20/G21 等 15 条**（G4–G14、G16、G18、G20、G21） | 同表 `:130,161,173,195,219,248,272,294,315,336,408,439,489,498` | 例：G5 = 2D 气相辐射只在 AB 有，AA/SLBM 静默丢失；G8 = 3D AA 背着**死**的 `h·ΔT·dt` 源站；G20 = `mass_fraction_porous` 在 ax 被拒 | **待核**（审计员未逐条回代码；同表 §7 还有一份作者自标的 UNVERIFIED 清单 `:596`） |
| **A25** `drho` 有六份实现 | 同审计 `:499-503` | 同一角色六种写法 | 待核 |
| **A27** 二阶 NEE 只在 AB-BGK | 同审计 `:494-497` | 其它格式边界静默降为一阶 | 待核 |
| **A28** ax plain 的 z-wall 静默周期 | 同审计 `:489-492` | 声明的壁面按周期跑，无报错 | 待核 |
| **A29** ax SLBM docstring 声称 r-ratio 重标定、代码没有 | 同审计 `:509-520` | 文档/代码在物理约定上分叉 | 待核 |
| **F-9** `CONTRIBUTING.md:745` 引用了一个不存在的 `_axis_readout_authoritative` | 同审计 `:505-507` | 幽灵符号（文档面，可直接改） | 待核 |

## §4 守恒与能量账

| 项 | 位置 | 内容 | 核 |
|---|---|---|---|
| PLIC 割格焓不闭合 | `docs/design/numerical_guard_triage_plan.md:1948-1949` | 守恒的是 `Σ(r·T)` 而非 `Σ(ρc·T)`，薄割格按邻居**满容量**重加权 ⇒ 固相每步多得 **13~32 %** 能量。正解 = 换输运量或界面调和，**改守恒** | 待核 |
| **A22** strict 多孔阻力吃种子矩 | 同计划 `:1945` | 均匀 ρ 模随步数漂移；3 腿；属 r=0 闭合重推导 | 待核 |
| strict 轴行/入口角 NaN 家族 | 同计划 `:1946-1947` | 生产 dx + 高 τ 下轴行 ρ 崩塌 / 角点 NaN，两条都做过 pre-merge A/B ⇒ 既有项 | 待核 |
| Dirichlet 半格偏移 ≈15 % 幅值 | 同计划 `:1950` | 收敛性已钉住，剩的是幅值 | 待核 |
| 2D 变热容导热不守恒 | `CONTRIBUTING.md:3208-3214` | 变 cp 时能量账不闭合 | 待核 |
| **A13** 3D SLBM Sigma-rho 漂移 `2.233e-04` | `tests/flow/test_slbm3d.py:5`（docstring 登记，**无门**） | 比 AB/AA 差 4 个量级，而门限**按格式分级**把 2.233e-04 吸收掉 | 待核 |
| **A16/A17/A18** 3D 热解门登记 | `tests/flow/test_lbm3d_pyrolysis_front_gates.py:152/229/286` | A17 = `uv` 早于 Guo 偏移 ⇒ 密度源；A18 = 平衡态硬编码 `ti.f32` 而算例是 f64；A16 = 固→气显焓没有对应项 | 待核 |
| X-clamp 删除的**位级影响未量化** | `docs/audit/static_inspection.md:107-109` | `ti.min(specie.S[i],100.0)` / `ti.max(cm,1.0)` 已删，快道无回归，**极端浓度/热容工况需归档算例复跑** | 待核 |
| 3D 不重算固相分数 | `CONTRIBUTING.md` (G2 已修为删除覆盖版，但 3D 唯一写点是 `src/LBM/LBM3D/_initialize.py:54`) | 与 §2.4 同族 | 待核 |
| ax ideal-gas 台账 **§10 四项 [未做]** | `docs/design/ax_idealgas_density_pressure_ledger.md:382-389` | E1/E2/E3 三个判据台（作者自定**第一优先**）、`_rho_phys` docstring 的 "exactly one site" 修正、`pyroVolumeProjection`/`pyroVolumeExpansion` 的开关决策；另 `:5,11,149,196` 的 C2/C4/C5 口径未判决 | 待核 |

## §5 测试登记：26 OPEN / 21 STALE / 59 ENV-DEPENDENCY

### 5.1 最大的一族 STALE：`_WIP` 停车政策已被证伪，腿从未重跑

- 登记原文：「WIP: ax 非 AB+BGK 组合（AA/MRT/SLBM）暂不支持—— 决策」。
- 规模：**7 个整模块** module-level skip（`tests/axisym/strict/test_guo2009_mrt.py:12`、`mrt_bgk_limit.py:12`、`mrt_convergence.py:13`、`porous_four_format_parity.py:11`、`porous_long_time_diagnostic.py:10`、`porous_mrt_bgk_limit.py:25`、`porous_mrt_brinkman.py:13`）+ 行内 WIP skip 若干（`strict/test_guo2009_poiseuille_acceptance.py:92`、`strict/test_guo2009_wall_mass_projection.py:110`、`tests/axisym/test_ax_config_path.py:122`、`test_ax_exchange_scalar.py:206`、`test_ax_species_transport_conservation.py:76/101`）+ **20 处变量介导** `_WIP`（9 个模块）。
- 今天的反证（✅已核）：`LBM2DAxialSolver(..., streaming_model=AA, collision_model=BGK)` **能构造**，`...AB + MRT` **也能构造**；`tests/axisym/strict/test_guo2009_format_contract.py:17-30` **在跑**并断言 `set_strict_flow(True)` 对 AB **与 AA+MRT** 都成功（只有 SLBM 抛）；`strict/test_guo2009_aa_single_buffer_taichi.py:69-93` 在跑 AA-vs-AB 且按 MRT 参数化。
- 注意：「现在会通过」**未被验证**（停车的腿从未重跑）。仓库自己的 `tests/axisym/test_ax_aa_lane_parking_gate.py` docstring 已记录该裁定被取代，并把「解停车」列为下一条工作线（**SLBM 优先**）。

### 5.2 自证的 STALE（证据就在登记文本里）

- `tests/axisym/test_ax_thermochem_clamp_gates.py:152`：`xfail(strict=False)`，而它**自己的 reason** 写着「 合并树观测…本腿 XPASS——spread 已 < 1 K」 ⇒ 一道由红转绿的腿因为标记非 strict 而**什么都不报**。
- `tests/core/test_math.py:21/:29`：登记的成因「vectors_to_euler convention differs」**从未被触发** —— 该腿传的是三个标量，第二向量为 `0.0` ⇒ 范数为 0 ⇒ 函数提前 `return np.zeros(3)`。真正的双向量调用给 `[0, -1.5708, 0]` / `[0, 0, 1.5708]`。
- `tests/core/test_eq.py:10`：模块级 skip，而它唯一的测试体是 `pass`。
- `tests/core/test_wood_sphere_calib_assets.py:84`：「calibrated config not written yet」，但 `configs/wood_sphere_ax_calibrated.yaml` **已存在**。
- `tests/flow/test_lbm3d_conservation_gates.py:232-233`：死掉的 `_xfail` helper + 未用的 `_A11` 关闭件常量。

### 5.3 环境依赖（59 条）里唯一真正缺失的依赖

- 36 处 `importorskip` 在本机**全部休眠**（`taichi`、`pyvista`、`cadquery`、`pymupdf`/`fitz`、`PIL.Image`、`visualization_tool`、`fastapi`、`LBM.LBM_ax._io` 都能 import）；**探针唯一失败的是 `httpx`**，而 `tests/**` 下**没有任何 httpx 守卫** —— 那个决策在 `frontend/server/tests`，仍欠用户裁决。
- 今天**会 skip** 的一条：`tests/misc/test_te_convention_parity.py:63,:80`（归档数据缺失，`_tmp/ax_ladder` 不在）。
- `tests/misc/test_extract_reference_text.py:54` 自认「pymupdf is not a declared dependency … SKIP here is NOT the instrument passing」。
- 有一类「触发即宣告自己没内容」的门：`tests/axisym/test_ax_strict_multiphysics_conservation.py:330`（「该门在此夹具上无内容」）、`tests/misc/test_ax_dead_field_census.py:166`、`tests/misc/test_cantera_tool.py:65`（其断言 `len(mechanism_files) >= 0` 是空命题）。

### 5.4 道次事实（默认道收集数）

- 模块总数 **321**，其中 **89 个 slow-only**（axisym 57/120、scalar 15/27、flow 13/53、core 2/65、misc 1/48）。
- 默认道（`-m "not slow"`）收集：`axisym 354/721`（367 deselected）、`core 740/796`、`flow 241/484`、`misc 552/556`、`scalar 57/255`、`reference 41/41`、`dpm 4/6`；`tests/correctness` 与 `tests/docs` **没有测试**。
- ⇒ 「说测试通过」必须标明道次；slow 主导是**按模块**的，不是按目录的。

### 5.5 测试登记里另外几条真 OPEN

```text
tests/axisym/strict/test_guo2009_axis_symmetry.py:133        pop 不镜像对称（设计使然）
tests/axisym/strict/test_guo2009_porous_source_channel.py:99 \
  + test_guo2009_porous_source_channel_thermal.py:136,174      A22 残差：种子矩阻力 ⇒ 均匀 ρ 漂移，焓 +0.104*amp，签名仍一阶
tests/axisym/strict/test_guo2009_slbm_accuracy_gate.py:94      ax SLBM+BGK 比 AB 差 8.4–18.8×，定位到 LBM_ax/_slbm.py 的柱面径向加权
tests/axisym/test_ax_physical_units_scalar.py:75               生产 dx 下轴行的 FLOW 密度崩塌
tests/axisym/test_ax_scalar_outflow.py:90                     夹具按 legacy 流格式标定，strict 默认下红
tests/axisym/test_ax_species_anticapture.py:134                均匀 Y + 密度台阶漂移 4.38e-2
tests/axisym/test_ax_variable_sound_speed.py:154               FieldsBuilder 不能同进程建两个求解器（仪器限制）
tests/axisym/test_ax_variable_sound_speed.py:334               热/冷符号翻转，预测被**证伪**
tests/core/test_strict_stl_aggregate_grid.py:80                子格闭合分量保持**未实现**
tests/flow/test_3d_drho_velocity_limiter.py:76                 AA 闭盒 drho NaN@1882（A12），机理未定位
tests/scalar/test_lbm2d_chemistry.py:512                       park_validation helper 在 3e04f036 被拆掉 ⇒ strict 下 import 即红
tests/axisym/test_ax_radiation_closure.py:145                  固相多得 13–32 % 能量（与 PLIC 同族）
tests/flow/test_lbm2d_nebb_aa.py:143,158                       AA+Zou/He NaN / 通量不守恒（架构性）
tests/flow/test_streaming_mrt_convergence.py:76,96,100         3D AA+BGK R² 不达标 / NaN@3000
```

## §6 绕不过去的一类：**已发表但未复核的读数**（证据债）

不是物理缺陷，但会让别的结论站不稳：

1. ax **整条快道从未在本批跑完**（`CONTRIBUTING.md:6446-6451` 等自认「本批结束时正在后台跑…读数待补」）；「PASS 45 / FAIL 0」是**算术推算不是读数**（`CONTRIBUTING.md:572-574`）。
2. `tests/axisym/test_ax_temperature_mapping.py` 占快道墙钟 **77.3 %**（7959.5 s）那条**没有同机 A/B**（`CONTRIBUTING.md:577-583`）；「93 号长腿变慢」未归因（`:631`）。
3. `_tmp/flow_only_ab_run.py` **已被删** ⇒ 两个已发表的数**无法复核**（`CONTRIBUTING.md:5387-5389`）。
4. radfix 的「修前对照」被共享输出路径毁掉（守卫装了但未执行；`CONTRIBUTING.md:6672-6675`）。
5. 有一条归档读数与重跑**不一致**（`ax688_diag_surf_darcy` 的 syngas 积分；`CONTRIBUTING.md:5689-5696`）。
6. Site-E 20.4 K 的双树 A/B **从未测**；`_tmp/parity/` 的指标还在临时目录（`CONTRIBUTING.md:6195-6199`）。
7. μ(T) A/B 的 `vmax +11.2 %` **未归因**（`CONTRIBUTING.md:5141-5142`）。
8. 6 个 census 工具会 `rglob` 整个工作树（含未跟踪残留）（`CONTRIBUTING.md:5665-5669`）；P4 门**不能照字面上**（30 条里 25 条假红；`:610-617`）。
9. **归档腿受 A42（§2.5）污染的程度未评估**。

## §7 待办批次、清单与「正在进行」

### 7.1 明确的批次表

- `docs/design/solver_naming_unification.md` §5（`CONTRIBUTING.md:330-332` 指向）：A1/A2/A4 已落地；**A3、B1、B2、B3、B4、C1 全部待做**（spec doc 行 99-105）。B1 需 kernel 位级证据；**B3 会真动 kernel 语句序列** ⇒ 除位级腿外必须过 `scripts/audit_ax_cases.py` 全量与 OF 锚点重跑。
- 合数退役批 **P1b / P2 / P4 / P6 / P7** 仍待办且**有顺序**（`CONTRIBUTING.md:4785-4795`）；P7 在 `:5727/5824/6507/6545` 复现，是重新归档的漏斗（8 条 kt 腿仍停在半值 0.005）。
- `AX_CLAMP_REPAIR_LEDGER.md`（仓库根，**26 个未勾选框**）**未被 AGENTS 引用**，是 沙箱期工作日志，至少 B7（`pyroMassSourceTCalib`）已退休 ⇒ 判为 **1 条 UNCLEAR**，用前需逐框核。

### 7.2 与本轮热解线直接相关

- 736 K **没有加密梯度**（688 K 有 11 条腿、散布 35.4 K）；网格已被排除为主因（refine_dx2 +3.0463 K vs parent +0.4430 K，占缺口 5.2 %），但「736 K 上的 dx 收敛性」从未测量。
- 登记未跑的两条腿：`sampling_ofcp_T736_exo_rad0`、`sampling_ofcp_T736_exo_scheme_h0`（目录仍不存在）。
- park5 产物质量闭合只有 **98.2 %**（0.095 g / 1.75 % 去向未追）。
- 切格能量账审计未做（肩部 0.47–0.91 K 目前只登记为 dx=1 mm 表面层数值特征，**不是**代码缺陷）。
- 633 K park5 的峰不可测（需 `endTime ≳ 2500 s`）。
- 736 K 缺放热峰的**机理未归因**（点火裕度整条撤回后只剩排除项：网格/钳位/水汽/换热系数）。

### 7.3 正在进行 —— **别重复劳动**

- **park6 六反应扫描**：`tests/docs/experiments/ax_park6_tscan.md`（22:58 新建），两个 python 进程在跑（实测 879 K 到 495/500 s、831 K 到 595/600 s、783 K 刚起步）。它的 §4.3 已前置登记两个主嫌：**热容随温度**（参考 `cp_w = 1500 + 1.0·T`、`cp_c = 420 + 2.09·T + 6.85e-4·T²`，736 K 时 2236/2329 J/kgK vs 本仓常数 2400/1500）与**物种摩尔质量**（参考 tar 0.110、gas 0.038 vs 本仓 100/100）。存量基线 +12.258 K vs 实验 +58.57 K ⇒ **残差 4.78×**。§4.1 预登记 Q1–Q5（Q1 预测放热预算 369/233/161/115/85/64 J @633→879 K，对比 park5 实测 ≤2 J）。

## §8 已关闭 —— **不要再当开放项**（三片合并，共 32 条）

1. **F-15/A36 3D Bouzidi 元数不匹配**：`src/LBM/LBM3D/_bchandler.py:605-621` 现为 **16 参**（含 `e19, w19, bc_is_pressure_inlet`），三个调用点各传 16 参（`_boundary.py:674-683`，另 `:695`/`:716`）；冒烟腿 `tests/flow/test_lbm3d_bc_model_smoke.py` **已存在**（`58e7a180` 落地，`9336ed58` 记成本并裁到 5 条腿）。⚠ 但 `CONTRIBUTING.md:388-397` **仍把它记为待修/待补**，全文没有一处记载它已完成 ⇒ 该段是陈旧登记（见 §9）。
2. **F-2/A24 IBM SLBM 力权重 1.91×**：已修（实测斜率 0.99944 / 0.85003，对核内 `1−0.5·min(5.98ν,0.95)` = 0.8505）。
3. **§3.50 D / F-3 stale-tau**：被 粘度口径修正**结构性消掉**（两处 `tau_paper` 都是 `3.0*self._mu_lu(i,j)`），并由 `tests/axisym/test_ax_tau_rho_independence.py` 钉住。
4. **Trange 钳位**（G1）：/03 三格式解钳，门 `tests/core/test_trange_linear_map_3d.py` 禁止再引入。
5. **G2 3D 从不重算固相分数**：已删 3D 覆盖版。
6. **BUG-01 预热清空生产 VTK 目录**：由 `mode` 门修好（`app.py:06` 只在 `mode == "production"` 时 `rmtree`；`run_case` 默认 `mode="verify"`）。
7. **`test_ax_pyro_volume_projection.py` 2 failed 登记**：`pyroMassSourceTCalib` 已于 退休。
8. **`plain_rejects`**： 已翻极性（plain 格式整体移除，`set_plain_flow` 恒抛并指名原因）。
9. **G19 ax 物种 property model 静默 no-op**：`LBM_ax/_io.py:3461-3479`/`:3481-3494`/`:3498-3505` 三处已改成 raise。
10. **A11**（）、**`%TEMP%`/tmp_path 家族**（）、**§3.51 C.1/C.2**（BGK ω 地板守卫、`_info.py` 横幅）、**§6 item 3/4**（阶梯不变性门已补、`Trange: [0,1]` 四道守卫）、**ax `enthalpy_mole` AttributeError**（不可达：ax NASA7 物种加载期即拒）、**2D 缺密度地板 / 3D 缺 wall_mask 门 / 3D 缺 Guo 容量梯度**（均已被证伪）等。

## §9 我这一轮新增/更正的结论

1. **本文件本身**：仓库此前没有开放项索引。
2. **A23 的状态**：我第一遍按变量名 `beta` grep 得出「代码里没有」的错误结论，`CONTRIBUTING.md` 切片对质后确认为**仍在代码里**（局部量名是 `c`）。教训：**按形状 grep，不按名字 grep**。
3. **`CONTRIBUTING.md:388-397` 陈旧**：把已修（`58e7a180`）的 3D Bouzidi 缺陷写成现在时、并把已交付的冒烟腿记为待补。
4. **`CONTRIBUTING.md` 的编码损坏计数是测错的**：实测 **142 处**（U+9225 128 + U+6402 8 + U+87FB 6，**全部在 `src/LBM/LBM_ax/_io.py`**）；`路`(U+8DEF) 100 次里 **62 次**是合法的「路径」。原文「252 处 / 176 处集中 / `_reaction_base.py` 14 / `_flow.py` 5 / `app.py` 5」不可复现，已就地更正。
5. **UDF 审计文档的行号全体陈旧**：修 bug 时要顺手改引用 —— BUG-02 → `run/runner.py:377-393`（不是 356-372）；BUG-03 → `LBM2D/_thermal.py:66` / `common/_shared_io.py:1055-1059`（不是 :58/:822）；BUG-04 → `app.py:1129/1161/1174`（不是 953-981）；BUG-06 → `LBM_ax/_io.py:254-255`（不是 204-209）。
6. **`docs/audit/static_multiphysics_review.md:6` 自认整篇未验证**（「未运行仿真或测试…实际误差幅度待回归确认」）⇒ 其中的发现一条都不能提升为 OPEN。
7. **`docs/audit/` 有 49 份 `.md`**，本次是按标记命中读上下文，不是逐份通读 ⇒ 没有命中标记的段落未覆盖。

## §10 需要你裁决的

| 项 | 出处 | 为什么不能由我决定 |
|---|---|---|
| **strict 与 plain 只留一个正确格式** | `CONTRIBUTING.md`（）；`docs/design/ax_development_retrospective.md` | 物理范围决策：删 Zhou2008 涉 19 个文件、含 50k 步双格式验收，不得由改名或拆分批次顺带执行 |
| **agent 是否把 `httpx` 纳入 console 依赖组** | `CONTRIBUTING.md:311-315` | 110 条 HTTP 腿现在是 **SKIP 不是绿** |
| **ax `open-z-scalar` 二阶默认是否 ON** | `CONTRIBUTING.md:5838-5883` | 34 条腿跑在截断闭合上 |
| **`pymupdf` 是否声明为依赖** | `tests/misc/test_extract_reference_text.py:54` | 影响参考文本抽取腿 |
| **11 个中毒 `_tmp/` 目录** | `CONTRIBUTING.md:530-534` | `takeown`/`icacls` 被拒 ⇒ **需要提权 shell**（已量 11 found / 0 removed / 11 left） |
| **是否提交当前工作树** | — | 148 个已跟踪改动 + 88 个未跟踪项；另有并行会话在同树推进（HEAD `edf9db7a`） |

## §11 `tests/docs/experiments/**` 切片（本线那一片，78 OPEN / 13 CLOSED / 1 UNCLEAR）

审计员 `af772ed5-5d2a-474b-b2ea-08b2f278448f`：标记 grep 命中 250/320，读出 **81 个 `§未做/§登记/§仍开放/Registered/known limitation` 段头**，然后读完优先族（热解/T-scan/放热）与约 45 份近期报告。它**逐行读过**下表；文末另列出**未打开**的约 25 份（有段头、在 30 天窗口内）——那部分**不是**「已关闭」，是**未覆盖**。

**最高的四个下一步动作（按杠杆排序，审计员的判断）**：① 跑 `exo_rad0`（已前置登记、便宜、判别最大的一条边界损失杠杆）；② 给「没有演化区」的 config 一个 mask 源并做归档腿 A/B（ρs 除数缺陷，唯一直接压住中心热点的活缺陷）；③ 归因 879 K 气相过冲 **1.86×** 与 θ 跳跃界面 ~10 % 缺口；④ 建带源质量账门与 TF 流体体积热容门（两者现在**全仓无门**）。

### 11.1 直接压在本线判定上的

| # | 项 | 位置 | 原文/读数 | 状态 |
|---|---|---|---|---|
| 1 | **ρs 冻结除数缺陷仍活在所有战役腿上** | `ax_exotherm_peak_accepted.md:135-138` | 「该缺陷**仍活在所有战役腿上**（refresh 到不了它们，理由是代码自己写明的 reach limit）」；每个反应增量在转化后期小 ~4×（`C_model/C_true` 3.47–4.70×） | OPEN |
| 2 | 气相过冲它自己的 Dirichlet 入口（相邻行） | `ax_tscan_overlay.md:330-334, :392-394` | 「**Not attributed, and it does not touch the solid-centre criterion**」；879 K 新腿是归档腿的 **1.86×**（+9.43 vs +5.06），两腿同时差在固相物性集与四项修复 ⇒ 比值未归因 | OPEN |
| 3 | TF 多孔格热容未乘流体体积分数（3 处） | `ax688_flow_attribution.md:101-104` | `_step_sources.py:1977/1984`、`_chemical.py:602/867` 皆按**全格**体积；TS 侧有矩阵密度修正，TF 侧没有 | **口径已存在但默认关 → §14.5** |
| 4 | C5 平流速度口径在 TF 侧从未端到端量过 | `gas_expulsion_carrier.md:75-77` | `v_raw` 而非 `v_raw/ε`（`_step_sources.py:633`）；`specieAdvectionPore` 的 A/B 只测了 species（上限 1.8 %） | OPEN |
| 5 | 带源质量账闭合门仍缺（验收判据 3 未成立） | `pyrolysis_requirements_to_format.md:110-112` | 气体账 101.7–103.5 % vs 锚点 99.65 % | OPEN |
| 6 | 投影位级 A/B 腿不在 `ax_bitwise_ab.py` 里 | `ax_projection_source_demand_production.md:68-69` | 10 条腿**不含**投影腿 ⇒ 投影路径无位级惰性证据 | OPEN |
| 7 | 重启**不是逐位的** | `radfix_leg_verdict.md:402-405` | 1000–1035 s 重叠段 `max\|pre-kill − restarted\| = 1.28e-3 K` (A) / `1.13e-3 K` (B) ⇒ 阻断任何「重启精确」的声明 | OPEN |
| 8 | ~2 % 出口账亏空未裁决 | `radfix_leg_verdict.md:144-149` | 两个产物都比化学计量预测少 ~2 %，同向同量，而 char（由反应定义）精确 | OPEN |
| 9 | 1.58 % 质量闭合是**账本陈述**不是核内守恒 | `radfix_leg_verdict.md:207-208` | — | OPEN |
| 10 | 每步恒定、逐胞等比例的质量增益**未定位** | `ax_pyro_mass_boundary_verdict.md:73-78` | — | OPEN |
| 11 | 高 k + 低 `A_is` 角上 4 条腿 NaN 未诊断 | `wood_sphere_experiment_calib.md:166-175` | 总是该组合，轴行 (0,7)/(0,1) MPa 级 NaN | OPEN |
| 12 | strict AB 静止初态 **0 号行每步净失质量** | `of_macro_tga_benchmark.md:5061-5066` | 总质量 289→282.8（第 1 步 −1.1 %）→236（100 步），`ρ_min` 0.817→0.149；连一条通过的 Brinkman V&V 夹具也漏（−1.8 %/500 步） | OPEN |
| 13 | 辐射恒温器**未被排除**（`exo_rad0` 登记未跑） | `ax_exotherm_missing_peak.md:163-168` | 我们与实验的边界损失差 15 倍（G_rad 0.145 W/K vs 实验 G_conv 0.0101 W/K） | OPEN |
| 14 | `solidCond`/`thermalDiff` 灵敏度从未做 | `ax_exotherm_peak_accepted.md:130-131` | 两条未关断的恒温通道之一 | OPEN |
| 15 | 实验曲线的**下降段**无模型对应物 | `ax_exotherm_peak_accepted.md:153-154, :298` | 688 K decline **46 K** | OPEN |
| 16 | park5 放热池数字是**下界不是预算** | `ax_park5_tscan.md:666-668, :690-691` | tar 在 ~0.6–10 s 内被消耗 ⇒ 采到的 tar 峰 0.12 g 低估生成的 ≈0.4 g（`∫Q_rxn` 列不受影响） | OPEN |
| 17 | 老腿（）跑在四项修复之前 | `ax_exotherm_missing_peak.md:231-232` | 绝对读数**不可与 canonical 混引** | OPEN（引用纪律） |
| 18 | 读数的码树 **≠ 任何 commit**；`_tmp/` 仪器未升格；整批未提交 | `ax_exotherm_peak_accepted.md:287-290, :292-299` | 引用数字时须绑工作树状态，不写「某 commit 逐位可复现」 | OPEN |
| 19 | 3D/ax `thick_particle_ax_dt5e4` 的 20.4 K 位移未归因 | `ax_3d_pyrolysis_parity.md:27-39` | 上游候选已指为 `31fc35e6`，判它只需两棵树各跑一次（ax 腿 40000 步 ≈ 220 s） | OPEN |
| 20 | 3D p7cal 腿 t=131 s 炸（限幅器 + 热失控） | `ax_pyro_version_attribution.md:111-112` | 该 3D 腿无法进对比 | OPEN |

### 11.2 跨格式与 3D 结构缺口（同一角色两套算术）

```text
3D AB NEE 改 5 入流口径      cross_format_alignment.md:407   3D AB 重写全部 19（3D AA/2D AB 只写入流）
3D 不重算 solid              :405                                       3D 只有初值（2D 每步 3 次、ax 核内从 rhos 重算）
2D 无标量开放出口闭合        :409                                       2D 的 zeroGradient 面是零通量壁
Guo F/2 宏量半步进 2D/3D     :412                                       仓库没有钉住「上报速度」约定的门 ⇒ 先立门再改
2D vs 3D NEE 角格守卫分歧    :123-125                                   2D「两面都非周期才盖章」vs 3D AA「任一面非周期就盖章」
3D 割格质量记账夹具缺失      :493-495                                   底噪 +0.05 %/200 步盖过该效应
3D 周期+体驱+BGK 底噪        :486-487                                   +0.05 %/200 步，正是现有守恒门读到的量级
陈旧位级门 test_r4_kernel_merge_bitwise   :261-268                      aa_bgk_mixed / et_bgk_mixed / et_mrt_mixed 三条腿在 HEAD 上就红
2D/3D Arrhenius <300 K LUT 平台  2d_trange_linear_map.md:80-82  ax 已修，2D/3D 仍带（T<300 K 速率虚高）
2D/3D omega 响亮拒绝阈值     lbm2d_historical_review.md:116-117  应为实测边缘 ~1.94 而非推导界 1.9996
3D 侧同一扇窗未测            :118                                        44 处共用读取点中 3D 占 15 处
守恒门是否拆进快道           :119 + :121-122                             性能预算决策；slow 道全量本轮未跑
_mrt_source_moments/`_thermal_pressure_acc` cs² 未缩放   ax_variable_sound_speed_status.md:124
θ 跳跃界面局部应力/热流非严格同算子   :114-117                            热解算例 ~10 % 量级
Stefan flow 无守恒门 + `_stefan_vmax=0.1` 未标定   tdw_idealgas_stefanflow.md:135-140   峰值表面速度 ~0.17 lu，钳位可能正压在该峰
`eos` 旗标不被任何 ax 流体核读        ax_pyro_projection_source_demand.md:296-297, :656
膨胀取值范围（孔隙气 vs 整个气相柱）   :647-648                              裁定项，决定膨胀臂能否进归档
投影单位链闭合（+1.215 = Σ r_i d_i）  :645-646
armed 投影腿钉在 VELOCITY_LIMIT 六千步后才炸   :650-651
投影稳定域门未建 + DT=1e-3 ON/OFF 双腿未跑   ax_pyro_volume_projection_dt_envelope.md:125-129
正解路径（体积源 + 不可压投影）未做   ax_thermal_expansion_vs_flow.md:64-73
共享 `reaction_with_kr_analytical` 在 ax 上不可调用   ax_elementary_via_shared_base.md:155-158
同 A 跨格式差 ~750 倍速率            :159-160                              浓度归一化不同
点火薄层做不到（每相一个标量热初值）  :161-162
生物质固相热扩散率撞 D2Q5 地板（低 26.5×，被抬高）  :163-164
AX 径向传导 vs 完整圆柱 Fourier 系统偏差   ax_multiphysics_theory_iteration.md:51-57
极端浓度纯位移守恒兼容性              :52
非零反应热的 AX TS/TF 路由缺独立理论验收   :53                          正是 58 K 问题核心的那条路由
thermal+chem+porous+radiation 组合闭环缺小网格定量测试   :54
AX checkpoint species schema / FIX 状态校验缺失   :55
```

### 11.3 其余（读过的报告里，按文件锚点）

```text
_bc[0] 被 ax AB 忽略（轴/壁/对称给逐位相同剖面）  slbm_lattice_control.md:336-347
BGK 地板守卫可被直接赋值绕过（两条夹具正因绕过而通过）  ax_face0_bc_refusal.md:97-113
栅格器覆盖不到最外径向行（需要管壁固体的几何会静默留 1 格通道）  jet_setup_root_cause.md:127-135
    【 升级为结构性缺陷清单】ax_geometry_missing_row_census.md：
    代码事实（_io.py:403 传 Lr/Lz；stl_reader.py:42-44 用 np.round(x/dx)、:275 返回
    voxel_array[1:-1,1:-1,1:-1]；_io.py:422-427 padding 缺行留在最后）；暴露面 24 个 zone
    / 21 配置（1-cell gap 14 + COVERED 10，后者全靠 overshoot 绕法）；实测墙环 8 格非 9 格、
    LAST row solid=0/darcy=0、open at 240/240；流动侧 0.0516% 环加权 |M|（漏流否决）。
    【 温度侧结案】`fixedValue 873 K` 无条件盖章在最外行（void），base/patched
    两臂 row68 皆 873 K、真实墙行 60-67 皆 NaN、wall-ring 能量逐位相同；A/B 用
    `DSH_AX_REFRESH_RHOS=0` 冻结 rhos 后隔离了几何效应，仍无法给出热偏置物理幅度。
    早先「C2 热短路成立」维持作废；新发现独立缺陷：真实墙行 TS_S=NaN（与缺行无关，
    ref 未给 wall 声明木材 FIX，porous-solid TS 播种未对墙生效），另开专项。
    修法候选 (a) StlReader ax 改格心板 / (b) 几何网格补 nr 行；硬门槛 audit_ax_cases.py
    全量 + OF 锚点 A/B ⇒ 独立批次。已推翻的中间结论：_strict_geometry.py:90-94 曾被读成
    「径向 node / 轴向 cell-centre 混合约定」，实为两轴皆 cell-centred（几何中心与
    r_field/z_field 最大差 1.7e-18 m / 0.0 m；_tmp/ax_strict_grid_convention.py）。
【 新增 OPEN】ax `outlet_convective` 未接入 NEBB/ZH 闭合 ⇒ 不守恒质量 + 末列「收口」伪影
    _flow.py:2330-2334 的缺失种群重建只对接 inlet/inlet_flow/outlet，不含 outlet_convective
    ⇒ 无密度锚。实测（configs/ax_jet_R15mm_bore_r2_5mm.yaml，u_jet=0.068 m/s，57600 步）：
      outlet_convective：Q/Q_in 沿程 0.995→0.849 单调掉 15%；出口 r_half 从 10.56 mm
        （z=110 mm 的 4.06 mm → 末列）塌回 2.44 mm（= 喷口半径），中心线 0.0137→0.0645
        （= 入口速度）⇒ 末列把射流反向收拢成入口喷口剖面（收口），即审计 §8 预言的同型缺陷。
      outlet（= outlet_pressure + ZH）：Q/Q_in 沿程 0.995→0.992 平坦；rho [0.9936,1.0985]
        且 step2000→56000 不漂；出口为充分发展层流：中心线/平均 = 2.00（抛物线精确解）、
        r_half = 10.56 mm（理论 0.707R = 10.6 mm）。
    ⚠ 工况限定（与既有记载的分工，勿互相推翻）：高能射流（u_jet=1.2 m/s / 2 mm bore）下
      outlet/outlet_pressure 会「吸收射流」（rho→0、全场静止），故 ax_jet_15mm_pipe_2mm_inlet.yaml
      与 ax_jet_poro_bed.yaml 仍须用 outlet_convective 保活性 —— 代价是压降不可定量。
      ⇒ 凡要求质量守恒/压降定量的 ax 开口流优先 `outlet`；高能射流存活优先 outlet_convective。
    修法（未做，需独立批次）：按 ax_open_face_nebb_derivation.md §6 同法补
      「给定 u（零梯度外推）+ 反解 rho」闭合；硬门槛 audit_ax_cases.py 全量 + OF 锚点 A/B。
    ax 上该 BC 无物理门，仅 tests/core/test_config_robustness.py::test_outlet_convective_is_expressible
    （配置解析检查，非物理）。
只有 HIGH 面能做标量开放出口，face 2 无孪生（对 configs/studies/jet_bed_case1_ramp.yaml 是活缺陷）  ax_zface_mirror_asymmetry.md:216-222
突扩压力爆掉（阻塞 plenum 移除的正是它）           ax_inlet_segmentation_and_solid_layer.md:95-101
分段入口 BC（逐格 bc_v）未实现                    :102-103
锥角未收敛 + 数值误差源未定位（需 DX 与 u_lu 同时收敛；最细臂 0.025 mm/48 万格仍不够）  jet_cone_angle_retraction.md:159-173
tube 臂未在 f64 跑（~10 min，1.15e-04 目前只是论证）  ax_jet_direction_symmetry.md:92-94
【 关闭】受限圆射流沿程 ~22% 质量盈余「准稳态内部源」        jet_surplus_verdict.md
   判决 = 未完成的瞬态填充残差（域内存量 -0.0066% 钉住 + 稳态探针 1.25 流动周期时跨度 0.2366%）；
   同案撤销「21% 归因速度入口 ES 泄漏」的量化嫌疑（结构性判断仍成立）。
   远场通量绝对水平仍不作定量依据，理由改为「定态未到（需 >= 3 个流动周期 ~1.1e7 步）」。
sink 模式无通量归一化检查，5 % 未归因          ax_sink_bigface_in.md:99-111
3D BC 路径不对称（HIGH 面 pressure_inlet 被覆写 / 仅 face-0 预置 / AA-vs-AB NEBB 角格规则 / SLBM 成对周期 / 2D 仅 face-0 密度钳制 / ax `int(Lx/dx)+1` 给 45 mm 900 格 / 2D NEBB+速度入口 ~200 步非有限）  lbm3d_bc_path_repairs.md:116-133
slow 道陈旧审计：4 个模块被卡 + 缺 dispatch witness + 7 个数值漂移模块  ax_slow_lane_stale_audit.md:130-137
AA/MRT/SLBM 腿在另外 18 个模块里停车；共享的轴区发散未归因  ax_aa_lane_unparking.md:157-180
OMEGA_SCALAR_MAX 未改；3 个 config 已在实测边缘之外；146/162 config 在标量边缘 1 % 内  ax_scalar_omega_accuracy_edge.md:90-98
二阶 OBC、逐步清单恒等门、2D/3D TF/TS 开放面重建   ax_openface_seed_ab.md:136-145
性能路线：swap_G/swap_scalar_G 是全量拷贝核（0.168+0.297=0.465 ms/步，10 %）  perf_optimization_roadmap.md:56-91
干燥族：产物账 1.4→0.9 未归因；混合物 κ/cp 仍只有 N2；37 个 config 的 DT/DX 是字符串   ax_pyro_drying_product_physical.md:58-59, :76-82, :90-93
sum_field 是 f32 平坦求和；物种存储约定无门且记载互相冲突   ax_pyro_n2_inert_fix.md:67-76
~60 个 config 带 `moisture => N2`；湿腿把水汽真的变成 N2   :80-83
ax688/投影：开口面 Dirichlet φ=0 在 >10000 步的合适性未评估；Neumann 变体未做  ax_projection_source_demand_production.md:63-76
辐射修复在纸物性上的真 A/B 不存在（一条腿删了另一条的输出；守卫已装未执行）  radfix_leg_verdict.md:209-213
rhos 刷新到不了 15 条 ax_ofcp_T688_* 腿（该批最大未决项）  ax_ofcp_t688_param_benchmark.md:187-188
ax_pyro_tga_ramp60 §7（5 项）                  ax_pyro_tga_ramp60.md:211-218
ax_thick_particle_isothermal §5（3 项，冷启动腿未重跑）  ax_thick_particle_isothermal.md:149-156
ax_pyro_mass_conservation_audit 遗留（3 项；+5 % 流账超注入没有配置键）  ax_pyro_mass_conservation_audit.md:93-99
cli --verify t=25 s 硬顶 + `_run_verify` GBK UnicodeEncodeError + `_gbk_print_scan.py` 看不见 logger  ax_pyro_version_attribution.md:116-124
audit_ax_cases.py 的「OK」= 平凡判据不是守恒     of_macro_tga_benchmark.md:3406-3410
三个 test_*.py 是 __main__ 脚本（0 收集）           :3411-3415
dx=dt=1 盲区（面半径量纲、1/(6r) vs 1/(6 r_lu)、G 的米因子）  :3416-3419
极大值原理家族没有幅值/守恒孪生腿                 :3423-3426
probe_conservation_audit.py 是唯一焓账却在测试道外，且 w=2πr·dx³ 多乘一个 dx  :3427-3430
test_ax_temperature_mapping::test_trange_is_mapping_not_clamp 跑 120000 步却没标 slow  :3431-3433
自基线 oracle 被当结论引用                        :3420-3422, :3434
docs/ref/ 8 份 PDF 对 grep/AST 门不可见；抽取脚本仍在 _tmp/  lbm_combustion_thermal_porous_borrowing.md:10-19
三个未采用的结构性文献选择（Rong 2010 孔隙进平衡 / Liu 2014 源进矩空间 / 密度预条件 + cumulant MRT）  :5-6
LBM_ax/_io.py 142 处编码损坏不修（存心）           stale_conclusion_audit.md:222-223
dated-exemption 8 份 + 本审计只覆盖注释/文档语义（没有重跑任何物理腿）  :224-230, :234
```

**未覆盖（有段头但我没打开，不是已关闭）**：`ax_macro_tga_of_benchmark.md`（巨大）、`ax_interface_eigenmode.md`、`ax_flux_form.md`、`ax_h300_furnace_sweep.md`、`ax_sphere_seed_artifact.md`、`ax_vv_ladder.md`、`ax_scalar_subcycle.md`、`ax_coupling_audit.md`、`ax_bgk_park879.md`、`lbm2d_cylinder_vv.md`、`ibm_3d_ax_wiring.md`、`ax_thermal_defects_derivation.md`、`ax_directed_z_open_face_zou_he.md`、`ax_ab_mrt_moment_source_derivation.md`、`ax_scalar_closure_handover.md` 等。

## §12 修复顺序（按影响 × 可修性排序， 起执行）

排序原则：**先真缺陷、后陈旧件、再验证债**；每一项都必须有「修前读数 → 修后读数」的判据，凡改物理者先做双树位级 A/B；需要裁决或属研究级的不动，只登记阻塞条件。

| # | 项 | 影响 | 修法 | 证据要求 | 状态 |
|---|---|---|---|---|---|
| **A1** | **A42 ax 流体非格尺度不变**（`CONTRIBUTING.md:5161-5172`，`dt/dx²` 1→250 时通量差 13 %、密度漂移差 90×） | 最高：所有 ax 生产腿（含本线全部热解读数） | 机理未定位 ⇒ 第一动作是**定位**，不是改 | 已有探针 `scripts/experiments/ax_lattice_scale_invariance_probe.py`；需把「只打印不判」的 `tests/axisym/test_ax_mu_of_temperature.py:233-261` 补成有齿判据 | 进行中 |
| **A2** | **A21 `drho` 只到物种层净产气的 48.8 %**（`CONTRIBUTING.md:3826-3832`；1.08323e-07 vs 2.21846e-07） | 高：ax 产气源直接压在本线 | 首要嫌疑 `src/LBM/LBM_ax/_chemical.py:588-606` 的 `total_gas × _scarcity_scale/S_rem`；先否定/肯定该嫌疑 | 单反应夹具恒等式（已精确）+ 点火时偏差的定点读数 | 待做 |
| **A3** | **A23 3D 多孔阻力双重计数**（`CONTRIBUTING.md:399`；定态 u = F/(1.5β) ⇒ −33.3 %） | 高（3D 多孔全族） | 删 `_ab_macro_flow_sparse` 的 DARCY 恢复整除（`src/LBM/LBM3D/_evolution.py:1738-1741`）与 AA 对应处（`:443-444`）；DARCY_HIGH 不动（其注释已写明靠恢复修正防双计数） | 双树 A/B 证 NEE/REG **位级惰性**；NEBB/ES 腿从 0.645×NEE 升到 ≈NEE；扩 `tests/flow/test_lbm3d_vv_ladder.py::TestPorousDarcyAmplitude3D` 覆盖 NEBB/ES | **已完成**（DARCY 分支）。修前/修后读数与预登记判决见 **§13**；`ab_nee` digest 逐位不变，`ab_reg` 0.930304→1.000171、`ab_es` 0.642007→1.000241；既有幅值门 3 passed（241.5 s）。**SPHERICAL / DARCYFORCHHEIMER 未动**（其 `c0+sqrt(c0²+c1v)` 是半隐式非线性反演，与力通道的关系需单独审计，登记在 §13.5） |
| **A4** | `emissivityUdf` 物理温度恒 0（`TS.Trange` 初值 `[0,0]`，唯一写入点在固相热容 setter） | 中高：UDF 几何近似整条路径失效 | 在 UDF 路径显式写 Trange，或改为读物理温度 | 一次 UDF 辐射腿的修前/修后读数 | **已完成**：`src/LBM/common/_evolution_udf.py:187-190` 改 `t_phys = TS.v_ref + s * TS.v_scale`；`tests/vector/test_evolution_udf.py` 扩到 **5 passed**；种回证明门有齿（同 `S` 下 `(0.92,0.92)` 与 `(0.7,0.92)` 不再同值，UDF 差 **0.095**） |
| **A5** | PLIC 割格焓不闭合（薄割格按邻居满容量重加权 ⇒ 固相每步多得 13~32 %） | 中高 | 需重新推导界面权重（研究级） | 守恒的是 `Σ(rT)` 还是 `Σ(ρcT)` 必须先裁定 | 待做（可能落 E） |
| **A6** | TF 多孔格热容按**全格**体积（3 处：`_step_sources.py:1977/1984`、`_chemical.py:602/867`） | 中：气相能量账 | 乘流体体积分数，与 TS 侧矩阵密度修正对齐 | 先立「多孔区平流速度口径」门（现全仓无门），再做端到端 TF 热容腿 | **实现+门已完成 → 剩默认裁决，见 §14.5** |
| **A7** | strict AB 静止初态 **0 号行每步净失质量**（100 步 −18 %） | 中：关掉 strict AB 的最小静止夹具 | 候选 = `+1/(6 r_lu)` 轴几何项 | 逐步 0 行质量账 + 通流夹具 | **受阻 → §14.4** |
| **A8** | 3D 不重算 `solid`；2D 无标量开放出口闭合；Guo `F/2` 半步进 2D/3D | 中 | 3D 重算 solid 需独立项目；2D 出口需用例；`F/2` 须**先立上报速度约定门**再改 | 各自门先立 | 待做 |
| **B1** | 陈旧测试登记与死代码：`test_math.py:21/29`（成因从未触发）、`test_eq.py:10`（唯一测试体是 `pass`）、`test_wood_sphere_calib_assets.py:84`（config 已存在）、`test_ax_thermochem_clamp_gates.py:152`（自己的 reason 写着 XPASS）、`test_lbm3d_conservation_gates.py:232-233` 死 `_xfail`、三个 `__main__` 假测试文件、`test_ax_temperature_mapping` 12 万步未标 slow | 中：给套件恢复信号 | 就地更正/翻极性/标 slow；不放松任何物理判据 | 每项一处 `pytest -q` 读数 | 待做 |
| **B2** | 陈旧登记文本：`CONTRIBUTING.md:388-397`（3D Bouzidi 已修却写成待修）、`CONTRIBUTING.md:990-999`（`test_ax_pyro_volume_projection` 2 failed 因 `pyroMassSourceTCalib` 退休失效） | 中：防后来者按陈旧借口绕路 | 就地更正 + 指路 | 与已落地提交对质 | **已完成**：`_tmp/fix_agents_stale.py` 按断言计数改 2 处（`:388-397` 改为 `58e7a180` 已修 + `tests/flow/test_lbm3d_bc_model_smoke.py` 已交付；`:990-999` 标注 `pyroMassSourceTCalib` 退休）；CRLF 安全，dry-run PLAN → `--apply` |
| **C1** | 验证债：ax 快道从未在本批跑完（「PASS 45/FAIL 0」是算术）；`exo_rad0` / `exo_scheme_h0` 登记未跑 | 高（让已发表结论站得住） | 实际跑，落读数 | 道次读数落盘 | 待做（等 park6 扫描让出 CPU） |
| **D** | 需用户裁决：strict/plain 只留一个、`httpx` 依赖组、`open-z-scalar` 二阶默认、`pymupdf` 声明、11 个中毒 `_tmp/`、是否提交 | — | 不动 | — | 待裁决 |
| **E** | 研究级：体积源 + 不可压投影、二阶 OBC、PLIC 界面权重重推导、A42 的正解 | — | 登记 | — | 不在本轮 |

## §13 A23 修复证据（3D 多孔阻力双重计数，）

### §13.1 缺陷与两个站点

3D 的 DARCY 阻力同时出现在**两个通道**里：

1. **碰撞通道（力的正解）**——`darcy_force` 的 DARCY 分支把阻力作为 Guo 力注入：
   `F += -eps * kinetic_viscosity(i) * coefDarcy[i] * v[i]`（`src/LBM/LBM3D/_evolution.py:2291-2293`，
   由 `force(i)` 在 `:2195-2206` 汇总后进碰撞）。
2. **恢复通道（第二阻力，本次删除）**——宏观恢复里再除一次 `(1 + β/2)`，`β = eps*ν*K`：
   * AB：`_ab_macro_flow_sparse`，`Dc = self.coefDarcy[i]` / `c = 1 + eps * self.kinetic_viscosity(i) * Dc / 2` /
     `self.v[i] /= c`（原 `:1738-1741`）
   * AA：`aa_step_flow` 的同一处 `v /= 1 + eps * self.kinetic_viscosity(idx) * self.coefDarcy[idx] / 2`（原 `:443-444`）

定态预测：两个通道都算 ⇒ `u = F/(1.5β)`；只留力通道 ⇒ `u = F/β`。差 = **−33.3 %，且与 β 无关**。

可见性由边界模型决定：`sync_macro_from_f`（不含整除，`_evolution.py:2102-2117`）只在 **NEE / REGULARIZED**
步尾被调用，AA 在**全周期面**下没有边界格可覆盖 ⇒ NEE 腿隐形、REG/ES/NEBB 腿入账。
`DARCY_HIGH` 本来就**没有**恢复分支，其行内注释已写明「再除 (1+rate/2) 会双计数」——本次删除
正是把同一条理由推广到 DARCY。

2D 先例（同源裁定，`tests/flow/test_darcy_ladder_2d.py` 的 docstring）： 力权重修正后
力通道已精确，恢复整除成为第二阻力；NEE 被 sync 掩盖（−0.04 %），NEBB/ES/REGULARIZED 实测 **−45 %**；
修复 = 删掉恢复整除。2D 的 AB 路径现在**完全没有**该整除（只有力，`src/LBM/LBM2D/_flow.py:215-218`）。

### §13.2 修前读数（一腿一进程，`scripts/experiments/lbm3d_porous_drag_channel_probe.py`）

夹具：12×8×8 全周期、`eps = 0.5`、`ν_lu = 0.1`、`K = 20.0` ⇒ **β = eps·ν·K = 1.0**、
`F = 1e-4`、60 步（β=1 时 ~20 步即定态：60 步的 digest 与 400 步、6000 步**逐位相同**）。
`u_ana(single) = F/β = 1.000000e-04`；`u_pred(doubled) = F/(1.5β) = 6.666667e-05`。

| 腿 | u_mean | / (F/β) | / (F/1.5β) | 判决 | digest_v |
|---|---|---|---|---|---|
| `ab_nee` | 1.000129e-04 | **1.000129** | 1.500193 | 单通道，完好 | `c9f03b6792933ff7` |
| `aa_nee` | 1.000091e-04 | 1.000091 | 1.500137 | 单通道，完好 | `88ccd3387faf9a64` |
| `ab_reg` | 9.303044e-05 | **0.930304** | 1.395457 | 入账（−7.0 %） | `a23d7ad3064c56b9` |
| `ab_es` | 6.420071e-05 | **0.642007** | 0.963011 | 入账（−35.8 %，= 2/3 预测的 96.3 %） | `996880daf4c9d328` |
| `ab_nebb` | — | — | — | 本轮**未取到**：该腿每进程 35+ 分钟（Taichi 编译/步进成本），见 §13.5 | — |

**独立互证**：`CONTRIBUTING.md` 记录的 实测（另一套参数、另一支仪器）为
NEE `9.9537e-4`（= F/β 的 0.9954）、REG `9.1585e-4`（0.9158）、ES `6.4206e-4`（= F/1.5β 的 0.9631，
`ES/NEE = 0.645` 对预登记 0.6667 差 3.3 %）。本轮 ES 读 **0.642007 / 1.000129 = 0.6419**，
与那次的 0.645 在 0.5 % 内一致 ⇒ 两次独立测量同源同量级。

### §13.3 修法（两个 hunk，只删整除，不动力通道）

* AB：删 `elif ti.static(self.poro_model == PORO_MODEL.DARCY):` 整个分支（与 `DARCY_HIGH`
  「有意缺分支」同形），并把该函数里原有的 DARCY_HIGH 注释扩写成 DARCY / DARCY_HIGH 共用理由 + 读数。
* AA：同样删 DARCY 分支，并在 `poro` 块首行加注释说明「有意无分支」及 `v_collide` 已在之前取过
  （故**碰撞用的速度不受本改动影响**，符合 `:433` 的既有约定）。
* **未动**：`SPHERICAL` 与 `DARCYFORCHHEIMER` 的 `c0 + sqrt(c0² + c1·v)` 反演；`DARCY_HIGH` 的隐式力。
* 注释里写入全部修前/修后读数与预登记判决（仓规：判决证据落在版本控制里）。

### §13.4 修后读数与预登记判决

修前**预登记**（写进代码注释）：① 两条 NEE 腿 digest 必须**逐位不变**；② REG / ES 必须升到 ~1.0。

| 腿 | 修前 / (F/β) | 修后 / (F/β) | 变化 | digest_v 修前 → 修后 | 判决 |
|---|---|---|---|---|---|
| `ab_nee` | 1.000129 | **1.000129** | 0.000 % | `c9f03b6792933ff7` → `c9f03b6792933ff7` | ✅ 逐位不变（回归守卫） |
| `aa_nee` | 1.000091 | 1.000259 | +0.017 % | `88ccd3387faf9a64` → `9c70c0bf192118a7` | 变了但两条都 ≈1.0 |
| `ab_reg` | 0.930304 | **1.000171** | **+7.52 %** | `a23d7ad3064c56b9` → `56938b14a95131e1` | ✅ 升到 1.0 |
| `ab_es` | 0.642007 | **1.000241** | **+55.8 %** | `996880daf4c9d328` → `0a281cca60630742` | ✅ 升到 1.0 |
| `ab_nebb` | — | 见 §13.5 | — | — | 后台运行中 |

`ab_nee` 逐位不变是对的方向性证明：该腿本来就被 `sync_macro_from_f` 覆盖，删除整除对它**必须**惰性；
而 REG/ES 的升幅正好是该腿此前欠的 −7.0 % / −35.8 %。

**既有门无回归**：`pytest tests/flow/test_lbm3d_vv_ladder.py -k "PorousDarcyAmplitude3D and not beta_one"
-m "slow or not slow"` = **3 passed / 25 deselected / 241.50 s**（AB 幅值腿 + SLBM 拒绝腿 + Forchheimer 二次根腿）。

**新门（本轮补，`tests/flow/test_lbm3d_vv_ladder.py`）**：`test_darcy_amplitude_is_single_channel_at_beta_one`
按 `BC_MODEL.{NEE,NEBB,ES,REGULARIZED}` 参数化、取 `K = 20.0`（β = 1.0，原来那个夹具的 β = 0.1
只把双计数压到 4.76 %，正好卡在 5 % 容差之下 ⇒ **恒绿的幅值门看不见该缺陷**）。
判据 = `rel < 0.02` 对 `u_ana = fx/(eps*ν*k)`。该模块整体带 `pytest.mark.slow`，不进快道。

### §13.5 未完成 / 登记

1. **`ab_nebb` 修后读数**：该腿每进程 35+ 分钟（同夹具的 NEE/REG/ES 只需 9–28 s），后台任务 `pwsh-833` 在跑；
   `CONTRIBUTING.md` 那条实测已给出修前的 `ES/NEE = 0.645`，本次给了修后 ES → 1.0，故 NEBB 属**冗余确认**而非缺口。
2. **`SPHERICAL` / `DARCYFORCHHEIMER` 是否同病**：它们的恢复分支是半隐式非线性反演
   `c0 + sqrt(c0² + c1·v)`，与线性 DARCY 的 `(1+β/2)` 不是同一件事——若力通道也已做同样的反演，
   则同样是双计数；若力通道是显式力，则该反演可能是**必要的**隐式稳定化。**需单独审计**（读
   `darcy_force` 的 `DARCYFORCHHEIMER` / SPHERICAL 分支 + 一条 β 分层读数），本轮不做。
3. **`aa_nee` 的小变化未解释**（+0.017 %）：AA 在全周期面下没有边界格，`sync_macro_from_f` 不覆盖它，
   故理论上应显示整除的 −33 %，实测却一直是 1.000091。说明 AA 通道里该整除**没有作用于所读的 v 场**
   （或另有站点写回）。方向无害（修前修后都正确），但**机理未归因**，登记。
4. **归档 3D 多孔腿的影响面未评估**：删整除会让所有 DARCY 腿的 u 抬升 ~7 %（REG）到 ~56 %（ES）。
   本仓 3D 多孔归档中若有 DARCY+NEBB/ES 腿，其读数需重跑；本轮**未做**扫描（grep 现有 3D 多孔 configs
   并列出受影响腿 = 下一步）。

## §14 A21（`drho` 对物种层 dS）再调查 + 两处新发现（）

### §14.1 恒等式在现场是**精确**的（逐步抽样，冷段已到 5000 步）

仪器 `_tmp/a21_identity_probe.py`：逐步、**pre-step** 采样（与
`scripts/experiments/ax_a19_production_footprint.py:104-109` 同相位），
在 `configs/thick_particle_ax_dt5e4.yaml` 上打印 `drho·dV`、`Σ_{非FIX} sp_dS·dV`、
`Σ_{非惰气} sp_dS·dV` 与三者累积量。读数：

| 步 | `drho` / `Σ_{非FIX} dS` | 累积比值 `Σdrho / Σ_{非惰气}dS` |
|---|---|---|
| 2 … 6 | 逐位相等（相对差 1.5e-8） | 1.0000 |
| 500 / 1000 / 1500 / 2000 | 逐步相等（3.7e-10 … 2.8e-9） | 1.0000 |
| 3000 / 4000 / 5000 | 逐步相等（9.7e-9 … 1.7e-9） | 1.0000 |

⇒ 在这个可及的步数区间里，`drho` 与物种层 dS 的**构造恒等式精确成立**，
A21 登记的 0.488 不是「同一步两本账」的分裂。两本账在跳步子步上还是一起被清的
（`src/LBM/LBM_ax/_step_sources.py:2251-2274`：活跃步调 `update_dS`，跳过步把
`sp_FIX_dS`、`sp_dS`、`drho` 一起置零）。

**全程复跑结果（`--steps 40000` = 该腿自带 `endTime: 20.0` s / `DT: 5e-4` 的**全程**）**：
`first divergence = None` —— 40000 步里每一步都相等（相对差最大 2.2e-8），
`cum_prom = cum_nonFIX = cum_noninert = +7.75930e-08`，比值精确 **1.0000**；
末步逐物种 dS 显示 `tar` 仍是**净生成**（+1.13e-11）⇒ `tar⇒char` / `tar⇒syngas`
**到腿末仍未点火**。

因此这次复跑覆盖的**正是登记里已声明为 1.0000 的区间**（登记说 10000 步未点火），
**不构成对 A21 的否证**；A21 声称的破裂区间（tar 被消耗之后）本轮**未覆盖**。

两点必须随引用写清：

1. **登记的 `Σ_t drho·dV = 1.08323e-07` 与本轮同名义跑的 `+7.75930e-08` 差 1.40×**
   ⇒ 登记的跑次不是这个步数区间（或代码已变）。引用该数字时必须注明步数区间，
   否则两次读数无法对齐。
2. 登记的物种侧 `2.21846e-07` 是 `1.08323e-07` 的 **2.05×**，而本轮同一区间两本账
   **逐位相等** ⇒ 破裂只可能发生在点火之后；**判 A21 必须跑到 tar 被消耗**。

**点火区间**：`_tmp/a21_identity_ignite.log` 是 `--steps 300000`（t = 150 s）的
延长跑，带 `first divergence` 检测（第一步破裂处打印逐物种 dS）与累积比值列；
判据前置：若差额来自**惰性载气的负源**（`drho` 含 N2、而注册口径的 `s_noninert`
排除了 N2），则比值会掉到 1 以下且差额恰等于 `Σ_t dS_N2·dV`。

### §14.2 账本划分的 docstring 是错的（已修）

`src/LBM/LBM_ax/_chemical.py:16-17` 原写「FIX species (Wood, Interm, Char, **N2**)」，
把惰性载气归到固相账。同一探针打印的现场划分是
FIX = (wood, intermediate, char)、non-FIX = (**N2**, tar, syngas) 且 `N2 inert=True`：
划分跟**声明的相态**走（`type: solid` → FIX），N2 是 `type: fluid` ⇒ 非 FIX。
已改为按相态描述并写入实测读数与出处（避免下一个人再按「固定名单」推理）。

### §14.3 【新】工作树 `src/LBM/run/runner.py` 有一条只在直连 `_load_all()` 时炸的回归

- `runner.py:347` 现为 `load_time_and_output_control(cfg, lb, log, mode=self.mode)`；
  **HEAD 的同一行是** `load_time_and_output_control(cfg, lb, log)`（无 `mode=`，已用
  `git show HEAD:src/LBM/run/runner.py` 核对）；`self.mode` 只在 `run()`（`:229`）里赋值。
- `git diff --stat HEAD -- src/LBM/run/runner.py` = **+37 / −5**（属并行会话的未提交改动）。
- 后果：任何**绕过** `run()` 而直接调 `_load_all()` 的调用者都会
  `AttributeError: 'SimulationRunner' object has no attribute 'mode'`。
  已确认打中版本控制里的常驻仪器 `scripts/experiments/ax_a19_production_footprint.py:65`。
- 本次探针以 `runner.mode = "production"` 绕开并写明理由。**修复方向（择一）**：
  `SimulationRunner.__init__` 里给 `self.mode` 一个默认值，或把 `mode` 参数改回可选。
  **未改**：那 4 个文件是并行会话的在制品，动了会与它冲突；登记待其收尾后一并处理。

### §14.4 A7（strict AB 静止态 0 号行每步失质量）的处置 = **受阻，研究级**

登记处 = `tests/docs/experiments/of_macro_tga_benchmark.md:5061-5082`（§19.2）。
本轮**未修**，原因是登记本身把闭合条件写成了一条独立推导，而不是一个可以点的开关：

- **现象**：均匀静止初态（17×17、solid=0.6、ν=0.06、各向同性 drho 源块）下 strict AB 流每步在
  0 号行净失质量——总质量 289→282.8（第 1 步，−1.1 %）→236（100 步），`ρ_min` 单调 0.817→0.149、
  整行均匀（j=0/8/16 同值），`u_r = +0.086` 从静止凭空出现。
- **登记里已排除**：四组 «EI/代数 × superficial/1/ε» 全漏（互差 0.07 %）；同开关跨边界逐位相同
  ⇒ 行为者**不是任何面**，是 0 号行自身机制；与孔隙/ν 无关（NOporo 更糟）；
  **已过验收的 Brinkman V&V 夹具也漏 500 步 −1.8 %**（该门只读速度剖面、从不查质量 ⇒ 恒绿）。
- **机制候选**：strict 宏量恢复的 `+1/(6 r_lu)` 轴修正（`strict_raw_velocity` docstring：边界章不带
  反演像 ⇒ 轴行读回虚假 +0.25 LU 径向种子并撞 `VELOCITY_LIMIT`；`_flow.py:1328-1343`）。
- **阻塞条件（具体）**：登记原文要求的是「轴线闭合推导」（同文件 `:5081-5082`），即**先证明**
  离散轴对称轴行的守恒关系该怎么写，再改恢复式；改法会动**所有 strict 腿的宏量口径**，
  必须配位级 A/B + 全量归档重跑 ⇒ 属研究级分支，不是本批可收口的改法。
- **可做的第一步（登记，本轮未做）**：把这条泄漏做成**常驻门**——静止夹具断言 0 号行质量守恒
  （现状红），修完转绿；门比散文登记更容易被后来的改动触发。
- **影响面**：生产腿不显形（ρ_axis 1.01–1.03 稳定 42 万步）⇒ 它**不阻塞任何已发表读数**，
  只封死「静止态最小探针」这条路线。

### §14.5 A6（TF 多孔格热容）复核定论：**口径早已实现、只差默认值裁决**

登记（本轮之前的读法）说「TF 侧没有乘流体体积分数」——**这条在当前的树上不成立**，逐项核对：

| 面 | 现场事实 |
|---|---|
| 唯一实现 | `src/LBM/LBM_ax/_step_sources.py:104-107`：`fluid_capacity` 在 `ti.static(lbm._fluid_capacity_volumetric)` 为真时乘 `ti.max(1.0 - solid, 0.0)` |
| 站点覆盖 | `_step_sources.py:105`（LTNE 交换气相侧 = 登记点名的 `:1977/1984`）、`_step_sources.py:709`、`_chemical.py:897`（气相反应热与出生焓伴生项 = 登记点名的 `:602/867`） |
| 开关 | `src/LBM/LBM_ax/_core.py:502` `self._fluid_capacity_volumetric = False`（**默认关**）；setter `src/LBM/LBM_ax/_io.py:1261-1291`；config 键 `basic.fluidCapacityVolumetric`（`src/LBM/config/_config_loader.py:144/1851-1859`，非 ax 格式响亮报错） |
| 门 | `tests/axisym/test_ax_fluid_capacity_volumetric.py` = **9 passed / 24.38 s**（ 复跑）。三条腿：OFF 与存档表达式逐式等价、ON 按 `eps = 0.4` 收缩、ON 真的动到 `TF_dS`；**每臂独立进程**，因为该旗标读在 `ti.static` 下（同进程翻旗标会拿同一条已编译内核） |
| 已有读数 | `ofcp_T688_capvol`（ON 臂）**+6.056 K @560 s**，基线 `paperprop` +8.031 K @590 s（`tests/docs/experiments/ax_exotherm_peak_accepted.md:94`、`tests/docs/experiments/ax_tscan_overlay.md:595`）⇒ 打开它让气相**更冷**、离实验 +34 K **更远** |
| 现成夹具 | `configs/ax688_gascapvol_{on,off}_probe.yaml`、`configs/ax_ofcp_T688_capvol.yaml`、`configs/ax_ofcp_T688_capvol_tort3.yaml` |

**本轮做了什么**：① 把该门的失败信息补上子进程 `returncode`（原先只报 "produced no reading"，
子进程静默死亡时无法判因）；② 独占复跑取得 24.38 s 的绿读数；③ 把核对表写进索引。

**为什么没翻默认值**：这是**物理口径裁决**，不是缺陷修复。打开它改变所有多孔归档腿的气相能量账
（本族孔隙约占 40 % 格 ⇒ 全格记账把气相热容高估 `1/eps`、气相升温偏慢），而现有唯一端到端读数
（+6.06 vs +8.03 K）显示它把中心温度推得**更远**离实验。仓规（AGENTS「默认路径 = 历史兼容层」+
ax 复盘根因 A）要求翻默认必须配位级 A/B + 归档腿重跑，并写下**退役条件**；在没有一条
「打开后与实验更近」的读数之前翻默认，等于换一个未必更好的默认。
⇒ 登记为 **D 类（需用户裁决）**；阻塞条件 = 「必须先有一条能说明默认该取哪边的端到端判据」。

**顺带一条仪器脆弱性（已记）**：本次首次运行该门读到 **9 errors / 3.64 s**，子进程 `returncode`
与 stderr 均为空（静默死亡），而当时并行跑着两个 Taichi 进程（park6 扫描 + 本任务的 A21 长跑）；
**独占重跑即 9 passed**。⇒ 该门的子进程与其它 Taichi 进程共享 JIT 缓存，**并发下会静默失败**；
引用其读数时必须写明「独占运行」（与 AGENTS 的 Taichi 串行纪律同族）。
