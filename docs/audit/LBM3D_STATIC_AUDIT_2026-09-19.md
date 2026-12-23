# LBM3D 静态全量审计（）

分支：`feat/lbm3d-dev` @ 4a3f093a。方法：**纯静态**（三路独立审查 + ruff 全规则 +
定向 grep），零 JIT/零测试执行（两生产仿真正在后台运行，不争抢资源）。
范围：`src/LBM/LBM3D/**`（优先）、`common/**`、`config/**`、`app.py`/`runner.py`
编排层。发现均为静态审查级结论——**修复前须补验收测试**，编号沿用仓库惯例
（新 S 系列 = static audit；M/F/H 状态沿用既有文档）。

## 0. 机械扫描摘要

- `ruff --select F,E9 src/LBM`：**0 错误**（无真语法/运行期错误）。
- `ruff --select E,W`：326 条，255 为 E501 行长、E701/702 单行多语句风格；
  2 条 E711（`== None`）经核实为 `ti.static(self.inertSpecie != None)`
  **编译期** Python 比较（LBM2D `_evolution.py:765`、`_step_sources.py:640`），
  非 kernel 运行期 None 比较——误报，不改。
- 扩展规则（B/A/ARG/PIE/RET/SIM/PERF/RUF）2855 条，风格级，与
  轮结论一致（ARG 形参多为 Taichi 接口必需，按仓文化不动热路径）。

## 1. 新发现 —— P1（静默物理错误 / 生产路径命中）

### S1 [P1→已修] restart 丢失 per-zone porousModel → 内核静默换阻力模型
- `app.py:939-941`（`porousModel: darcy` → `set_poro_Darcy` 才置 `poro_model=DARCY`）；
  `LBM3D/_io.py:950-953`（`_ckpt_load_poro` 只恢复 coefDarcy/coefForchheimer，不恢复
  poro_model）；`LBM3D/_core.py:367`（构造默认 `PORO_MODEL.SPHERICAL`）；
  `_evolution.py:404-412`（`ti.static(poro_model==...)` 编译期冻结）；`runner.py:307-311`
  （restart 分支不重放 solid IC）。
- 影响：新跑 poro_model=DARCY；restart 会话若配置无顶层 porousMedia 节（Park macro
  家族正是如此，`park_macro_3d_688_zukref.yaml:143`）则 poro_model 停留 SPHERICAL，
  `ti.static` 编译出 Ergun `perm(eps)` 分支——恢复的 coefDarcy 不被消费，**阻力物理
  静默改变**。
- 修复：export 写入 poro_model（或 restart 后重放 solid IC 的 porousModel 派生），
  `_ckpt_load_poro` 校验一致。

### S2 [P1→已修] checkpoint 不含 wall_mask / porous_fraction → restart 后多孔阻力块整体失效
- 分配 `LBM3D/_core.py:201-202`；消费门 `_evolution.py:402`（`porous_fraction>0` 整个
  阻力块的门）、`:381,924,950,1031,1048`、`_initialize.py:202,318-330`；导出/导入清单
  `_io.py:634-755/830-890` 无此二字段。
- 影响：restart 后两字段全零——阻力/体积修正全跳过；PLIC 分数固体的壁格
  （solid<1 靠 wall_mask 挡）被当流体。全静默。
- 修复：export/import 增 `wall_mask`、`porous_fraction`（稠密场直接 to/from_numpy）。

### S3 [P1→已修] SLBM 流场 kernel 单遍原位拉取：同 kernel 读邻居宏量+写本格
- `_slbm.py:120-135,273-276`：`rho_nb=rho[nb]`（nb=idx−e19[q]，clamp）随后同 kernel
  `rho[idx]=rho_new; v[idx]=limit_velocity(...)`。
- 影响：与 1bed638d 已修的 SLBM **标量**竞态同族（CPU x-序调度下 +x 拉新值、
  −x/−y/−z 拉旧值 → 方向不对称），流场侧未拆两遍 kernel。
- 修复：比照 `slbm_macro_recovery` 拆两遍（影子缓冲 rho_old/v_old），或 docstring
  明示接受原位语义（若是 SLBM 论文算法的刻意项）。

### S4 [P1] `initialCondition.solid` 的 type / porousModel 未知值静默跳过
- `app.py:887-896`：type 分派无 else——`poro` 拼错或 `porous_media=false` 时整条
  solid IC 静默忽略；`app.py:939-947`：porousModel 只认 darcy/darcyForchheimer/ergun
  （ergun 为 pass），写成 `darcy_forchheimer`/`spherical` → 不设任何阻力系数、零告警
  （零阻力）。
- 修复：两处补 else-raise；两节拼写统一（`darcyForchheimer`/`darcy_forchheimer` 均收）。

## 1.1 S1/S2 修复记录（，第一批）

- `LBM3D/_io.py` export：新增 `poro_model`（int8 标记，仅 poro 时）与
  `wall_mask`/`porous_fraction`（稠密场，无条件）。
- `import_checkpoint`：poro_model 缺失 → warning（旧档）；值不同且当前为
  SPHERICAL 默认 → 采信 checkpoint 并 info；显式配置冲突 → readable
  ValueError（拒绝静默切换 ti.static 分支）。wall_mask/porous_fraction 带
  形状校验恢复，缺失 → warning。
- 回归：`test_3d_checkpoint_roundtrip_poro_model_and_geometry`（S1 场景：
  restart 会话默认 SPHERICAL → 从 checkpoint 恢复 DARCY）、
  `test_3d_checkpoint_poro_model_conflict_rejected`、
  `test_3d_legacy_poro_checkpoint_warns_and_loads`（旧档兼容 + 三重警告）；
  `_field_dict_3d` 收集器扩入新键（主 roundtrip 覆盖）。13/13 passed。

## 2. 新发现 —— P2（跨模式语义分歧 / 配置健壮性）

| # | 发现 | 证据 | 说明 |
|---|------|------|------|
| S5 已修 | TF/TS/chem **delay 三模式不一致**：AA 真生效，AB 完全忽略，SLBM 被宏量订源穿透 | AB `_evolution.py:1144-1235,1640-1683` 无 delay 门；SLBM `_slbm.py:473,508` 有门但 `_evolution.py:796-837,884-910` 宏量重订无门；AA `_step_sources.py:122,170,289` 有效 | 同配置 `set_TF_delay(100)` 三模式行为不同。修复：门收敛到订源/消费单一层 |
| S6 已修 | SLBM 从不更新 `rhos`（固相密度），换热分母停留初值 | `_slbm.py` 全文无写入；AB `_evolution.py:1560-1617` 每步更、AA `_step_sources.py:290-296` 每步更 | wood 烧损后 dTS 分母不降，与 AB/AA 换热路径随进程发散 |
| S7 已修 | SLBM 粘度单位错配：NONE 模型把物理 ν 当 LU；Sutherland/MIXTURE 静默旁路 | `_slbm.py:528-530`（`visco[None]` 直存）；`_core.py:144` NONE 存物理值；`_evolution.py:1751-1752` AB/AA 运行时才 ×dt/dx² | dx=1e-4 时 τ 差 5 个量级（被 OMEGA_BGK_MAX 掩盖）。修复：按 viscosity_model 分支转换或显式拒绝 |
| S8 已修 | AA `_aa_source_terms` 换热门缺 `solid<1`（H7 家族"修一处漏一处"残留） | `_evolution.py:335` vs AB `:1657`、`macro_at:650`、SLBM `_slbm.py:477` | 当前为死存储（`aa_macro_solid_kernel:592` 清零重订），一旦时序调整即成隐式恒温热库回归。补双门或删死存储 |
| S9 | AA 标量 kernel 缺 `wall_mask` 门，AB 有 | `_evolution.py:489-500` vs AB `:1031,1048` | wall_mask≥1 且 solid<1 的格跨模式冻结/演化不一致。先确认 wall_mask≥1⇒solid≥1 不变式（`_shared_io.invert_solid:193-203` 暗示可不含） |
| S10 已修 | ax-only 键在 2D/3D 静默死：`scalarStreamMode`/`load_axis_closures`/`solidCp` | `_config_loader.py:742-743,764-765,636-637`；`runner.py:244-245` | 与 9a058671 已修的 coolEnhance 同类三处漏网——补 warning |
| S11 已修 | thermal/species 各 type 拼写走"warning+落任意构造默认"（capa=100、cond=0.1/0.2） | `_config_loader.py:539-543,560-564,607-611,628-632,804-805,832-836,851-855`；`app.py:169,195` | radiation 家族已 raise，这些模块应对齐 |
| S12 已修 | species `unit` 拼错静默按 MOLE 换算 | `_config_loader.py:783-787,858-864`；`_shared_io.py:875-876`；内核 `ti.static(sp.unit==MASS)` 恒 False | `mole-base`（少个 d）类错误无告警 |
| S13 已修 | validator 缺 radiation/porous 节一致性 + `radiation⇒temperature` 依赖检查 | `_config_validator.py:371-379`；`LBM3D/_core.py:298`（`lb.radiation=isR and isT`）vs loader 以 isR 驱动 | `radiation:true, temperature:false` + radiationProperties 节 → AttributeError（报错不友好） |
| S14 已修 | solid `thermalDiff.type: Prandtl` 解析无消费无警告；validator 词表漂移 | `_config_loader.py:587-594`（无 else 落 CONSTANT）；`_config_validator.py:60,32` | 补 else-raise；validator 词表从 loader 派生 |
| S15 | `build_case(temperature=True)` 默认 inlet 面静默 0 K Dirichlet | `_case_factory.py:113-115` 不写 inlet thermal 节；`_shared_io.py:724-731` preset 已置 fixedValue；`s_BC` 默认 0.0 每步盖章 | 入口物理温度 0 K 零告警。修复：inlet/outlet_convective 面补 `thermalFluid fixedValue: 300` |

## 2.1 第二批修复记录（，config 健壮性批量）

- **S4**：`_load_solid_ic` 未知 type → ValueError；`poro` 且 module 关 → 显式
  warning；`porousModel` 未知拼写 → ValueError（存量配置仅 darcy，安全）。
- **S10**：`scalarStreamMode`/`dragSeedCompensation`/`wallMassProjection`/`solidCp`
  在无能力求解器上 → 显式 warning（键存在才触发）；runner.py 的 hasattr 预筛
  移除（否则 loader 警告永不触发）。
- **S11**：fluid thermalDiff 补 else-raise；conductivity/capacity（fluid+solid）、
  species thermodynamic/diffusitivity/viscosity 的 warning-continue → raise。
- **S12**：`_specie_unit` 收紧（未知前缀 raise，去 default 回退），热力学与
  reaction 的 unit/kinetics 统一走它——存量配置全部 mass-based，安全。
- **S13**：validator 补 radiation⇒temperature 依赖、radiation 无
  radiationProperties 节、type/surfaceAreaMode 词表、porous 无 solid IC 警告。
- **S14**：solid thermalDiff 无分支 → else-raise；validator 词表按节分派
  （fluid 含 Prandtl、solid 不含），conductivity 词表移除无实现的 Prandtl。
- 存量配置清点：全部相关配置仅用 constant/derived/darcy/mass-based——零破坏。
- 回归：`tests/core/test_static_audit_fixes.py`（17 项）；既有 78 项
  config/validator/factory 测试全绿。

## 2.2 第三批修复记录（，跨模式语义批量）

- **S5**：delay 门收敛到订源层——AB `macro_at` + `macro_scalar_dense` 双路径、
  SLBM `_slbm_macro_temperature` + `_slbm_macro_ts_solid` 四处订源同门；
  化学延迟在 `Reactions.update_dS` 层门控（镜像 H9 静默步写零——dS 是赋值
  语义，裸跳过会让碰撞重放陈旧 dS）。delay=0 逐位等价（生产配置全部 0）。
  教训：macro_at 与 macro_scalar_dense 的订源块几乎逐字相同，首次替换命中
  了 macro_at 而漏掉真实运行路径——靠 delay=1e9 探针（dS 仍非零）定位。
- **S6**：SLBM rhos=ΣFIX 在 `_slbm_macro_chemistry`/`_slbm_macro_ts_solid`
  更新（镜像 AB），wood 烧损后换热分母随进程下降。
- **S7**：SLBM 粘度同步按模型二分（NONE 物理→×dt/dx²，CONSTANT 预转换 LU；
  Sutherland/MIXTURE 需逐格 nu → 显式拒绝）。dx=dt=1 夹具逐位不变。
- **S8**：AA `_aa_source_terms` 换热门补 `solid<1`（死存储移除，镜像 AB H7 双门）。
- **S18**：AA `_aa_chemistry_point` inert 不再计入 rhos（ ΣFIX 重订的残留）。
- **S19**：`solid_diff_coefficient` DERIVED 分母加 `ti.max(rhos, tol)`。
- **F15**：`enthalpy_mole(i)` → `enthalpy_mole(T_rxn)`（TS/TF 按固相反应物选择）。
- **S9 未修（挂起）**：AA 标量分派缺 wall_mask 门——需先证明
  wall_mask≥1 ⇒ solid≥1 的几何管线不变式（`invert_solid` 联动翻转暗示
  可以不蕴含），确认前不动语义。
- 回归：`tests/core/test_static_audit_fixes2.py` 6 项（delay 门双态、SLBM
  nu 换算/拒绝、SLBM rhos、AA rhos、S19 有限性）。6/6 passed。
  夹具教训：①TS/TF.S 必须在 init_simulation 前填（AGENTS 顶部陷阱）；
  ②LU 网格夹具 X 与 dx 同单位（X=0.004+dx=1 → nx=0 构造崩溃）；③rhos=0
  会触发 tol 防护把 dS 推到钳制区——换热测试必须设物理 rhos。

## 2.3 第四批修复记录（，S3 SLBM 流场竞态 + 卫生项）

- **S3 [P1→已修]**：SLBM 流场影子缓冲——`SlbmSolver3D` 分配 `_rho_pre`/
  `_v_pre`；每步 BC 盖章后 `_snap_macro_pre_kernel` 快照；BGK/MRT cell
  func 的本格/邻居拉取全部读快照、活场只写不读（与调度序解耦；cell func
  不再需要活场参数）。
  回归：方向对称性测试（中心高斯扰动 10 步后 `|rho(x)−rho(nx−1−x)|<1e-5`，
  修复前该测试因镜像轴+竞态双重失败）；`test_slbm3d.py` 10/10（BGK/MRT
  多步 + 50 步稳定）。
- **S16**：AB 纯流算例跳过 `step_solid_streaming_kernel`/
  `step_scalar_macro_kernel` 空发射（镜像 AA 门控；`step_bc_tail_kernel`
  是流动 NEE 盖章，保持无条件）。
- **S23**：删除 3D `TS.rhoSolid` 死字段（全仓库零消费者）。
- **S25**：thermalDiff constant 缺 value → 可读 ValueError（fluid+solid）。

## 2.4 化学模块量纲专项审计（，符号化单位链逐环节推导）

单位链：config unit/molemass → SPECIE_UNIT 存储 → batch_arrhenius → φ 浓度
→ update_dS/reaction_with_kr_analytical → _route_reaction_heat → 2D/3D/ax
温度消费。全链单位推导与"验证干净"清单见本次审计记录（摘要如下）。

**[P1] ax NASA7 cp 三处漏乘 R**：`_chemical.py:433-442`（_effective_solid_cp）、
`_flow.py:3392-3405`/`:3421-3434`（solid/fluid capacity model）把 Cp/R 多项式
原始值直接当 J/(kg·K)——2D/3D 共享分支 M3 已修 ×R，ax 三处漏（docstring
还谎称"matches common branch"）。一行 YAML `capacity: {type: NASA7}` 即在
ax 踩中：温升放大 ~250-600 倍。修复需先定 NASA7 数据口径（见 #7）。

**[P2] reaction 的 `unit`/`kinetics_unit` 是死参数**：活路径（update_dS 解析
积分）两者均不消费——deltaH 无条件按 J/kg 处理（用户写 mole-based 意图
的 -3e5 J/mol 会被当 J/kg，反应热差 ×M）；且三个入口默认值互相矛盾
（config mole-based / Reaction 签名 MASS+MOLE / ax MASS+MASS）。
**[P2] 死代码 legacy `reaction`/`reaction_with_kr` 仍带已知错误（±36×）的
ref_mmass 换算**——谁恢复显式 Euler 路径即复活；应标注 DEAD。

**[口径分歧] F21 第二病灶**：共享 `_route_reaction_heat` TF 支用 lattice rho
（2D 物理 = rho·rho0）——2D 格内气相反应热与换热/辐射约定互差 ×rho0
(+18.5%)；修 F21 若只改 2D 一侧会把一致性改坏（需统一"物理气相密度"
访问器）。
**[口径分歧] 2D 化学读温相位差一步**：3D 已修 T 恢复前移（+5.09% 量化），
2D 仍先 update_dS 后恢复 T——同工况 2D/3D 转化率系统性偏离。
**[口径分歧] ax fixDH=False 恒 CONSTANT 焓**（NASA7 未接入、静默回退
config 原始 enthalpy 值）vs 2D/3D enthalpy_mole(T)——同 config 两格式变/常焓。
**[口径分歧] NASA7 口径三格式分裂**：物种级完整（×R 再 ÷M）、2D/3D 场级
×R 后直接当 J/kgK（隐含 M=1 kg/mol 基）、ax ×1——同一份数据三格式差
M 倍/R 倍。修复前置条件 = 钉死"场级 NASA7 = kg 基"约定。

**[隐式假设-记录]**：drho_cap"kg/m³"实为 lattice 基（3D，物理 ×1.185）vs ax
物理基，2D cap=1e30；2D 浓度形式固相格 S 广播语义只在 rho≈1 闭合；
molemass=0 无守卫（÷0 → h×1e12）；3D `_evolution.py:1265` "normalized units"
注释已过期（use_raw_S 后是绝对浓度，代码对注释错）；species NASA7 分支
静默忽略 unit 键 + 先 capacity(MASS) 后 NASA7 的顺序陷阱。

**验证干净**：molemass 入口 ÷1000 全链一致；Arrhenius/LUT/1T 插值与
TF/TS 选择三格式同构；物种级 CONSTANT/POLYNOMIAL/NASA7 × MOLE/MASS
全组合自洽；analytical 消耗链 kg/m³ 闭合；稀缺缩放同量纲；TS 支反应热
归一化三格式一致；3D T 恢复前移/F15/F12/M3 修复在新证据下均成立。

**修复优先级**：#1 ax NASA7 ×R（前置 #7 口径决定）> #4 F21 共享路由 >
#2/#3 死参数/死代码 > #5/#6 跨格式统一 > 文档类。

## 2.5 第五批修复记录（，3D 挂起项批量 + H8 实现）

范围：用户指定的"3D 相关挂起项"。ax 侧项（化学专项 #1 NASA7 ×R）、2D MRT
力注入、S20 之外的 REFIX 生产复跑均不在本批。

- **S9 [已修]**：AA 标量/宏量内核补 wall_mask 门。核实结论：蕴含不变式
  **不成立**——`app._merge_geometry_roles`/`_load_concrete_solid` 按
  `occupancy>1e-12` 打 wall_mask，wall zone 的 PLIC 部分格（0<solid<1）
  wall_mask=1，故守恒式确为 OR。修复 = `step_aa_scalar_kernel` 对
  wall 格强制纯固体语义（solid_local=1 + 零流速；纯固体格逐位不变——IC
  只写 solid<1 格、invert_solid 清零 v），`aa_macro_fluid_kernel`/
  `aa_macro_solid_kernel` 分区谓词改 OR（镜像 AB/SLBM）。
  **修复中发现 AB 自身 quirk（新发现，未动）**：AB wall 格 TF 不碰撞、
  不订源，但仍被邻居 TF 流送写入（`_css_fluid_streaming` 对
  solid[ip]<1 一律写 TF）——"被动流送缓冲"，与 AA/SLBM 纯固体语义仍
  有出入；改 AB 会触及 wall 几何生产配置，留独立语义项。
  回归：`tests/core/test_s9_aa_wall_mask_gate.py`（AA wall 格 TF 逐位
  冻结 / TS 导热 / 对照多孔格演化）。
- **S17 [已修]**：AA 物种 BGK ω 上限——`_aa_specie_collide` BGK 分支
  `tau_eff = max(tau, 1/OMEGA_BGK_MAX)`（镜像 AB 两处 cap；TF/TS 两侧
  皆无钳维持不变）。核实结论：cap 生效时有效 D **升高**到
  (1/1.8−0.5)/4≈0.0139（D3Q7 τ=4D+1/2），即"静默改变配置扩散率"的
  方向是抬高小 D 物种。两处互相矛盾的过期注释已修正
  （`bgk_collide_D3Q7` 的"3D/ax parity"注释与 AB 内联"matching"注释）。
  回归：`tests/core/test_s17_aa_species_omega_cap.py`（AA 高斯斑峰值
  衰减 vs 钳后解析理论 ±5%；未钳理论相距 2.8×）。
- **S22 [文档化关闭]**：核实两侧各自内部自洽——BGK 的 feq 与 drho 源
  同用偏移 u*（guo_shift 时 u 在循环前重赋值），MRT 的碰撞目标与 drho
  源同用物理 u；跨格式 O(F·drho) 系统差不单侧改，已在两个碰撞函数的
  drho 注入点写明口径。
- **S21 [文档化关闭]**：`viscosity` docstring 改为按模型写明口径
  （NONE/SUTHERLAND 物理→LU、CONSTANT 预转换、MIXTURE=LU 地板 0.1+
  ΣS·μ_i 且非化学恒返回地板、返回值是 LU 动力粘度、/ρ 只在
  kinetic_viscosity 且仅 IDEAL_GAS）。零行为变更。
- **S24 [已修]**：`_apply_surface_convection` 缺省魔法数（Nu=7.1/
  charLen=0.026/k_f=0.0258，300K 常压空气量级）生效时显式 warning，
  指引写 surfaceH。
- **S26 [已修]**：`load_porous_config` 尾部静默路径显式化——未知键
  warning（typo 守卫）、`darcy`/`forchheimer` 键存在但求解器无对应
  coef 场时 warning（镜像 runner S10 注的同族模式），并写明两套系数
  口径（porousMedia.darcy=LU 整场填充 vs initialCondition.solid.darcy=
  物理 m⁻² mask 加权 ×dx²）不可互换。
- **M5 [已修]**：稀疏 `_activate_point` TS 平衡态零速度播种（稠密
  init_kernel 同款；此前预激活后二次激活会用 IC 流速给固体 TS 种出
  伪对流起始扰动）。纯稀疏路径、生产配置首次激活 v=0 无差。
- **化学专项 #3 [部分关闭]**：legacy `reaction`/`reaction_with_kr`
  docstring 标注 DEAD（±36× ref_mmass 缺陷 + enthalpy_mole(i) 错参；
  仓库内唯一"调用"是注释掉的 print），`update_dS` docstring 的过期
  指引改指 `reaction_with_kr_analytical`。F15 活性路径 2.2 批已修，
  核实无残留。**#2 死参数（unit/kinetics_unit 三入口默认值矛盾）仍开放**。
- **H8 [已实现]**：见 REFIX §13；实现记录与验收结果附于该文档。
- **S20 [挂起，前置条件明确]**：AA NEE 角点重建需要 ①AA 面函数先落
  角点宏量（ρ/v）②相位感知槽位盖章（BC 每步一次、只覆盖下一相位
  的读取槽；`apply_corner_equilibrium_3d` 的 even 分支写邻居 LR 槽
  恰合奇相、odd 分支写本格 q 槽恰合偶相，但 even 分支的
  `_periodic_3d` 无条件回绕会在非周期角点污染对面格，需域内守卫）
  ③AA-NEE 验证夹具。无验收不动脆弱路径，维持挂起。
- **M1/M2(BGK eos 因子)/S27 [维持开放]**：未复核/需设计决策，本批不动。

**Taichi 新陷阱（本批实测）**：`if ti.static(False) and <运行时条件>:`
的混合 BoolOp **不会**静态消除块体（块体内引用编译期不存在的字段即
炸，如 isRadiation=False 时的 `TS.radiation_surface`）；正确写法是把
纯 Python 静态链整体包进一个 `ti.static(...)`、运行时条件嵌套内层 if。
仓库先例 `ti.static(self.radiation) and solid>0` 之所以存活，只是其
块体恰好总能编译。

## 3. 新发现 —— P3（精度/卫生）

| # | 发现 | 证据 |
|---|------|------|
| S16 已修 | AB 每步空转发射 `step_scalar_macro_kernel`/`step_solid_streaming_kernel`（249b482f 只门控了 AA） | `_evolution.py:201-204` vs AA `:529-532` |
| S17 | 物种 BGK ω 上限 AB 有（OMEGA_BGK_MAX）AA 无（刻意 3D/ax parity 注释） | `_evolution.py:1190,1204` vs `_collision.py:322` |
| S18 已修 | AA `_aa_chemistry_point` 把 inert S 计入 `rhos`，AB 不计（换热分母差 ~0.25%） | `_step_sources.py:335-339` vs `_evolution.py:1615-1617` |
| S19 已修 | `solid_diff_coefficient` DERIVED 分支除以未防护 `rhos[i]`（rhos=0 → D=inf → ω=0 静默冻结导热） | `_thermal_base.py:124-130`（同文件 `:171` 有 `ti.max` 防护可对照） |
| S20 | AA NEE 无 8 角点平衡重建（AB 有），角点靠 clamp 零梯度读 | `_boundary.py:230-256` vs `_evolution.py:503-518`、`_boundary.py:343-354` |
| S21 | `viscosity` 各模型单位口径互相矛盾（NONE 物理、CONSTANT 预转换、MIXTURE 基底 0.1；eos /ρ 只对部分模型有意义） | `_evolution.py:1747-1776`；`set_viscosity` docstring 自称 LU 却又 ×dt/dx² |
| S22 | MRT 的 drho 源用未偏移 u、BGK 用偏移 u（guo_shift 交叉项 O(F·drho) 系统差） | `_collision.py:96,111` vs `:204` |
| S23 已修 | 3D `TS.rhoSolid` 死字段（分配无消费者；`add_rho_solid` 写的是 `lb.rhos`） | `LBM3D/_thermal.py:59`；`_shared_io.py:184-190` |
| S24 | `_apply_surface_convection` 魔法默认（Nu=7.1/charLen=0.026/k_f=0.0258）静默生效 | `app.py:955-958` |
| S25 已修 | `thermalDiff.type=constant` 缺 value 校验（None 进 setter → 内核编译期 TypeError 不指回 config） | `_config_loader.py:519-521,590-592` |
| S26 | `load_porous_config` 的 darcy/forchheimer 键 hasattr 静默（预防性） | `_config_loader.py:473-480` |

## 4. 既有开放项复核（static_multiphysics_review F 系列 + REFIX M 系列）

**已修确认**：M3（NASA7 ×R，`_thermal_base.py:149-164`）、M4 两阶段、F03/F04/F10
（ti.max 防护）、F11、F17（三格式化学隔步门）、F18、F20、C2（方法在位，文档行号
漂移到 `_shared_io.py:1053`）。

**部分修复**：M2（MRT 矩空间力项已闭合 `_collision.py:206-236`；BGK 的 eos/rho 因子
AA≠AB 仍开放，见新发现 S27）；F02（反应侧 raw_S 已统一；采样/出口通量仍 S·rho 加权
`_shared_io.py:306-308`）；F09（heatCapK 默认 0 守恒；归一化 [0,1] 钳仍在）；F12
（2D 面通量量纲已修；入口符号旧约定 + source_integral tick 外推仍漏脉冲）；F15
（进度×摩尔已修；**活性路径 `enthalpy_mole(i)` 传格点索引当温度**——`_reaction_base.py:316`，
CONSTANT 焓掩盖、NASA7 物种即触雷，建议修复时加断言）。

**仍开放（维持文档判定）**：M1（AA v_collide 用未修正速度，仅代码注释声明）、M5
（稀疏 `_activate_point` TS 平衡态用流速度 `_initialize.py:364`）、H8（TF 侧辐射
未实现，与 §13 设计一致）、F01/F05/F06/F08/F13/F14/F16/F19/F21。

**新发现（既有清单延伸）**：
- S27 [P3] AA-BGK feq 缺 INCOMPRESSIBLE eos 分支（`_collision.py:104` 恒 IDEAL 形式）
  vs AB 内联有（`_evolution.py:1105-1114`）——M2 的未记录延伸。
- 文档措辞：thermal.md/§13 称 3D 配 `fluidExchangeSurface` "静默失效"，实际有
  "ignored" 日志（app.py:1311-1322）——建议措辞统一为"显式告警不消费"。

## 5. 文档 vs 代码抽查

一致 ✓：enums.md RADIATION_MODEL（逐值）、thermal.md §6 键表（无死键漏键）、
app.md build_case 参数表（`name/arch/precision` 三参数未列，非错误）、CONTRIBUTING.md
抽查 4 条（surfaceAreaMode auto / scalarStreamMode=16 / guo_shift=True /
steadyState 缺省关）。

## 6. 已验证干净（重点复核未发现问题）

1. AA 两遍拆分（flow/scalar）无竞态；SLBM 标量两遍拆分在位。
2. AB 流体/固体流送写目标互斥（每 (格，方向) 槽唯一写者）。
3. AB NEE 盖章时序（step_bc_tail_kernel 在标量宏量后）完好。
4. H4/H5/H6 物理面三模式齐备（面感知回绕、TS 纯流体反弹、纯固体 dS 重订+注入）。
5. 辐射消费点三模式覆盖一致；`solid_radiation` 量纲链（S/V·dx 存储、用时 /dx →
   dt/capacity/rhos/v_scale）全消费点一致。
6. FIX 物种消耗相位三模式一致（无一步滞后）。
7. H9 化学隔步门在位（静默步写零源）。
8. Taichi 反模式：kernel 内无 `is not None`、无 import、static-if 变量均预声明、
   无空行/return 违例。
9. F10 Rosseland 防护（ti.max）正确且 f32 安全域。
10. 速度/温度护栏三模式齐备（limit_velocity + T 钳 [0,1]）。
11. 不支持组合显式拒绝在位（SLBM×阻力/动壁/固几何、未实现辐射模型、darcy-high、FUNC）。
12. checkpoint 覆盖 TS_emissivity/radiation_surface/Tambient/exchange*/ramp/chem_subcycle，
    rosseland 标志经 loader 重推导无损；原子写 + 格式标记校验在位（**但见 S1/S2**）。

## 7. 修复优先级建议

1. **S1+S2（checkpoint 家族）**：直接命中 Park macro 生产家族 restart 路径、失败
   全静默，修复成本低（两个场 + 一个枚举进 npz + 校验）。
2. **S4+S10-S14（config 健壮性批量）**：与 9a058671 的 radiation 收紧同模式，机械性强。
3. **S3（SLBM 流场竞态）**：需两遍 kernel 重构 + D_eff/方向对称验收（镜像 1bed638d）。
4. **S5-S9（跨模式语义）**：逐项带验收测试（delay 用 0-D 镜像、rhos 用烧损夹具）。
5. F15 的 `enthalpy_mole(i)` 错参：一行修复 + 断言，优先级实际上高于其 P3 编号
   （NASA7 物种焓一开即错）。

—— 审计完成。所有 P1/P2 修复落地时必须按仓库惯例携带回归测试；本文档为
静态审查结论，不构成行为回归的证据。

## 2.6 第六批修复记录（，"已有文档汇报问题"全量清点批）

范围：对 CONTRIBUTING.md 与 docs/audit 全部"挂起/开放/未修/待"条目做清点与处置。
分支 feat/doc-issues-batch（基于 develop@9452aee8）。

### A. 已修（代码 + 回归）

- **化学专项 #1 [P1] ax NASA7 ×R**：三处漏乘修复（`_chemical._effective_solid_cp`、
  `_flow._solid_capacity_model`、`_flow._fluid_capacity_model`）。前置口径 #7 定案：
  **场级 NASA7 数据 = kg 基**（×R 后直接当 J/(kg·K)，隐含 M=1 kg/mol）——与
  2D/3D 共享分支（M3）一致；ax docstring "no ×R matches common solid branch"
  为错误声明，已纠正。
- **化学专项 #5a 2D 读温相位**：2D AB `step_ab_macro_scalar` 温度恢复前移
  （update_dS 读当前步恢复的 T，镜像 3D 同款修复）；恢复是 G_comp 纯函数，
  split 函数内二次恢复幂等逐位同值。2D AA/SLBM 路径复核本已正确。
  三个 2D 化学夹具（produces_tar/priority/tar_zero_d）手工填 S 后补
  `init_kernel` 重播种——#5a 语义下 update_dS 读 G 恢复的 T，与生产路径
  一致（夹具教训条目的同类）。
- **化学专项 #6b ax fixDH=False 焓**：NASA7 物种按反应相温度运行时求
  `enthalpy_mole(T)`（与速率同相位：has_solid_reactant→TS）；元组携带
  (is_nasa7, is_mass) 编译期标志；CONSTANT/POLYNOMIAL 保持预烘焙值逐位不变。
- **化学专项 #2 unit 死参数**：fixDH=True + unit=mole-based 显式告警
  （活性路径 deltaH 一律 J/kg，mole 意图差 ×M）。**F14（摩尔按质量计量）/
  F16（多反应物零库存产产物）已由 develop 侧 elementary 动力学闭合**
  （mole 化学计量 ξ·ν_j·M_j + 浓度折叠零库存归零）；非 elementary 多反应物
  保留显式 RuntimeWarning（降级声明）。
- **S27**：`bgk_collide_D3Q19` 补 eos 参数与 INCOMPRESSIBLE 分支（feq 速度项
  不乘 ρ、Guo 项不乘 ρ），并补齐 IDEAL Guo 项的 ρ 因子（AB 内联一直有、
  AA 共享漏——ρ≈1 时二阶小）。AA 调用点传 self.eos。
- **F06 竞争反应联合解析积分**：同一首反应物的非 elementary/非 LMH 支路
  K=Σk_r、总消耗 phi·(1−exp(−K·dt))、按 k_r/K 分配（`add_reaction` 时
  `_rebuild_competition_groups` 预计算；组元组直接携带 Reaction 对象——
  ti.static 不接受 list[ix] 下标表达式）。单支时联合式与逐支式恒等，既有
  生产配置逐位不变；LMH/elementary 保持逐支 + 稀缺缩放兜底。回归
  `test_f06_competing_reactions`：审计精确反例（k·dt=ln2 双支，旧实现
  A=0/B=C=1/2，联合解 A=4^{-n}、B=C=(1−A)/2、质量守恒）。
- **F05 drho cap 一致性**：cap 触发时同步缩放全部物种 dS 与反应热（缩放
  移到 `_route_reaction_heat` 之前），ledger 闭合；2D drho_cap=1e30 不受影响。
- **F08 保能解析换热**：q = ΔT·h·dt·(1−exp(−a))/a，a = dt·h·(1/Cf+1/Cs)；
  能量严格守恒（同一 q 两侧入账）、任意 a 单调衰减（旧显式 a>1 反向过冲、
  a>2 发散）；a≪1 一阶同值。8 站点：3D×3（macro_scalar_dense/macro_at/
  _slbm）、2D×2（split_macro_temperature/AA sources）、ax×3（含 mode-21
  mirror）；共享 helper `common/_thermal_base.analytic_exchange_heat`。
  回归 `test_f08_exchange_stability`（a=0.5/3.0：守恒+单调+收敛到能量加权
  平衡温度 T*）。
- **F13 失败状态传递**：CLI 退出码 1（此前丢弃 runner 返回值）；run_case
  失败抛 RuntimeError；mass 报告分相记账（`_species_mass_totals`：FIX 密度
  vs 非 FIX raw_S/S·rho，旧混合 total 的守恒百分比是假守恒）。回归
  `test_f13_failure_propagation` 4 项。
- **F02 采样统一**：use_raw_S 求解器的 `<Specie>.S` 采样解析到 raw_S 并跳过
  ρ 加权（`_species_s_is_fraction` helper；旧 S·rho = phi·rho/Yall 假质量）。
- **F19 2D 固格挥发物库存**：流送只扣实际逸出量（rest 方向/纯固邻格方向/
  越界分量此前无条件清零丢失），未逸出库存写回 S 下一步重广播；接收端
  覆盖语义保持（已记录的竞态修复）。回归 species_conservation 3/3。
- **Forchheimer 2D 腿**（AGENTS 待办）：`test_darcy_ladder_2d`
  补力通道二次根解析稳态 ±5%（AB/AA/ET）+ 2D SLBM×Forchheimer 显式拒绝
  （2D setter 补 NotImplementedError 守卫，镜像 3D）。
- **2D MRT 力注入（AGENTS 顶部"未修"条目）**：核实**已修**——
  `force_weight_mrt = 1.0`（guo_shift 下全力源）+ gold 回归
  （test_force_momentum_gold 6/6，d⟨u⟩/dt=g ±0.5%）。AGENTS 记载过时，已刷新。
  同节 `guo_full_force`/`set_force_full_weight` API 已不存在（被 guo_shift
  语义吸收），AGENTS 条目同步修正。

### B. 已修（ 第七批，原"根因锁定"项闭环）

- **AB+MRT thermal 0.0492→0.1754（非单调）→ 已修**：根因
  **607d6e45**（NEE 壁面二阶 fneq 外推晋升默认）——Guo 式全 fneq 线性
  外推假设 BGK 单松弛结构，MRT 多模态松弛下 stamping 在热壁算例指数
  生长伪电流（探针：max|v| 7.7e-6@100 → 1.4e-1、ρ 摆幅 0.31；BGK 两种
  模式 v≡0 不受影响）。修复 = 分派处 `collision_model == BGK` 编译期
  门控：BGK 保持二阶（vv2d 流幅 −1.14%→−0.28% 保留），MRT 回退一阶
  （其 Poiseuille 幅值代价回落一阶水平）。**验收：validate_physics
  AB+MRT thermal RMSE=0.0492 ≤0.05、monotonic=True ✓**。回归
  `test_nee_wall_second_order_mrt` 3 项（静息+线性剖面/显式 False 逐位
  一致/BGK 路径不变）。

### C. 裁决（部分项已由第七批升级为已修，见各条目内注）

- **M1（AA v_collide 未修正速度）**：与 多孔阻力单通道裁决同源
  ——碰撞用动量速度 + Guo 力通道承担拖曳，修正后速度仅是孔隙速度报告
  约定；2D/3D 阶梯 AA 腿（−0.01%/±2%）背书。**裁决：有意约定，关闭。**
- **F21（2D rho 口径）→ 已统一（ 第七批）**：2D 换热/气相辐射
  4 站点去掉 rho0，TF 热归一化统一 lattice rho（与 2D 自身反应热
  `_route_reaction_heat`、DERIVED 扩散及 3D 交换/辐射族同口径）——审计
  能量残差 0.156·dH 消除。回归 `test_f21_tf_ledger`：纯换热窗
  C_f·ΔTf + C_s·ΔTs = 0（±2%；修复前 +18.5% 残差，判别充分）。
  **注**：2D 热化学基准数值随口径移动（park 2D 家族 te 需按新口径复核
  ——口径统一正是 F21 的本意）；跨格式物理密度基准换算仍属化学量纲
  审计 #5/#6（全格式统一项）。
- **F01（开放出口物种反弹）→ 已修（ 第七批）**：3D AB 流送
  OOB 分支按面记 flow BC（`_species_outlet_drop`，init_python 烘焙）——
  outlet 面的越界非 FIX 物种 population **删除**（质量真离开域）而非
  反弹回存；zeroGradient 振幅 pin 用流送后的 raw_S，与删除自洽。flow f
  与 TF 维持反弹（范围纪律：只改物种出流语义）。回归
  `test_f01_outlet_species_outflow`：出口算例质量单调下降 + wall 对照
  恒定 + 无 NaN。回流/双向出流腿与分布级 ledger 记账列为后续增强。
- **AB wall 格 TF 被动流送 quirk（§2.5 发现）**：AB wall 部分格 TF 无碰撞
  无订源但被邻居流送写——与 AA/SLBM 纯固体语义的出入只影响 wall 角色
  切割格的 TF 导出读数，无动力学反馈（流/标量管线都跳过它们）。
  **裁决：保持 AB 现行为（wall 几何生产配置零扰动），quirk 已文档化。**
- **S20（AA NEE 角点）→ 已实现（ 第七批）**：
  `apply_corner_equilibrium_aa` 相位感知槽位盖章（es=偶 → 重写邻居 LR
  槽，es=奇 → 重写本格 q 槽；越界/周期域内守卫；`active` 门控——全周期
  域"角点"是周期缝内部点，写 feq 抹掉局部非平衡，零扰动）。实测：
  力驱动通道 AA-NEE vs AB 剖面偏差 **77.24%（无角点处理基线）→ 51.2%
  （角点重建后）**——方向正确；剩余差距是 AA-NEE 壁面模型本身的深层
  局限（AGENTS：AA 适用于周期域），非角点所能闭合。回归
  `test_s20_aa_nee_corners`（<65% 防回归钉 + AA 周期套件零扰动：
  memory/S17/S9 全绿）。
- **H8 §13.5③ park_open 对照**：parkphys 生产跑已完成（vtk_3d_688_parkphys*），
  对照执行与报告撰写为独立生产任务，非代码问题。

### D. 验证

新增回归：test_f06_competing_reactions、test_f08_exchange_stability、
test_f13_failure_propagation、test_darcy_ladder_2d（+4 腿）、
test_nee_wall_second_order_mrt、test_f21_tf_ledger、
test_f01_outlet_species_outflow、test_s20_aa_nee_corners、
2D 化学套件（17+1xf）。既有回归：config/validator/audit-fixes/
species-conservation/force-gold/lmh/gas-phase/checkpoint/
poiseuille/AA-memory 全绿。

### D. 第七批（ 续）：#5/#6 跨格式统一实现 + park 2D 复核 + H8③ 调查

**#5/#6 统一访问器（已实现）**：`common/_thermal_base` 新增
`volumetric_heat_capacity_fluid/solid`（= cp·ρ lattice，ρ_ref=1 kg/m³ 定案）
+ mixin 包装 `TF/TS.volumetric_heat_capacity(i)`；消费点转换 = 共享
`_route_reaction_heat`（TF/TS）、3D 交换/辐射归一化（macro_scalar_dense/
macro_at/_slbm 全部 dS 分母）、2D 换热/辐射。ax 保持自身容量模型
（`_solid/_fluid_capacity_model`，×R 已由 #1 修），格子 rho 口径一致，
跨格式统一由 parity 测试锚定。回归 `test_cross_format_tf_convention`
（2D↔3D 同 LU 参数换热响应 parity ±0.2%）+ molemass>0 显式拒绝
（`add_species`；此前 ÷1e-12 防护 → 反应热虚增 ~1e12 倍的静默错误配置）。

**park 2D 家族复核（已执行，归因完成）**：`park_macro_2d_m3` 600s 全程
在 F21/访问器新口径下重跑——**te(wood≤10%)=140s、char_final=0.0575**。
归因：同一配置在 9452aee8（本批之前）重跑 **char=0.0575、vmax 与本批
逐位一致（16 位）**——即本批全部修复（F06/F21/#5a/F08）对该基准
**零影响**（m3 的 k·dt≪1 下联合积分≈逐支、a≪1 下解析≈显式）；char
0.1905（ 报告）→ 0.0575 的偏移来自**远程 LBM2D 改造**
（力注入/动量/物种流送系列变更，先于本批入库）。历史报告数值需按
该批次重校——非本批回归。审计 #5/#6 的"密度换算"子项：三格式热
归一化已统一 lattice rho；`drho_cap` 的 lattice/物理基差异以文档口径
记录（3D 1e-4 lattice ≈ 物理 1.19e-4，量级不变）。

**H8 §13.5③ park_open 对照（受新增缺陷阻塞，调查状态固化）**：
- 基线腿完成 ✓（45000 步，TF_center→875.9K，tar/syngas 出流采样齐备，
  且 F01 真出流修复后出流通量=真实离开质量）。
- fex 腿（fluidExchangeSurface=5.0）气相崩溃：TF→300K 地板、物种
  清零（tar 1.68e-8→2.4e-25）。探针链：①radiation_surface/流体份额
  场值正确；②无 NaN 源于 H8 块算术（常量替换后仍爆）；③wake 格
  TF.dS **指数增长 1e-4→71→361→9.8e3→6e9（5 步）→NaN**，260 格
  @step5、入口侧纯流体区——与块内解析上限（≤1e-2）矛盾，疑似
  macro_scalar_dense 内核竞态类问题（同族：AB 融合 kernel 竞态史）。
  基线腿无此现象（H8 off→无 NaN 二分确认）。
- 已落地：气相辐射专属场 `TS.fluid_radiation_surface`（与固体辐射面
  分离，F07 双计消除）+ checkpoint 持久化 + H8 测试夹具更新。
- **失稳根因已定位并修复（非竞态）**：H8 块读了**未钳制的局部恢复和
  `Tf`** 进 `physical_value(Tf)⁴`——G_comp 任一瞬态漂移经 T⁴ 四次方
  放大 → 真失控（step5 内 1e-4→6e9→NaN）。2D 参照块读的是钳制后的
  **存储值** `TF.S[i]`（免疫）。修复 = 三站点改读 `TF.S[i]`（镜像 2D
  原文）。修复后 fex 腿稳定：TF_center 877.7K（+1.8K 尾流升温 ✓）。
- **H8③ 对照结果（45000 步双腿）**：fex vs baseline——tar 出流
  7.48e-8 vs 6.56e-8 kg（+14%）、syngas 出流 2.42e-8 vs 1.94e-8
  （+25%）、气相流出 syngas 份额 22.8%→24.5%（R6 相对加速 ✓）；
  tar 出流绝对值上升 = 尾流升温同时改善输运逸出（裂解与逸出竞争，
  份额判据为准）。分析器 `scripts/experiments/analyze_h8_park_open.py`。
- 顺带修复：`GEO/STL.py` 冲突标记（stash-pop 误提交未入库、仅工作树
  残留——2D CLI 全链导入 SyntaxError 的真凶）；
  `park_macro_2d_m3` 入口速度 2 分量补零（loader 对 v_BC 分量数补齐）；
  conductivity.type 未识别断言契约升级为 error 级（develop 基线既有
  失败）。

### E. 全量序列化扫描（，190 模块）

**结果：184/190 通过；6 失败模块中 4 已修复、1 环境崩溃、1 既有深回归。**

| 模块 | 处置 |
|---|---|
| core/test_radiation_surface_sv | 已修：H8 loader 的 `lb.TS` 访问补 getattr 守卫（stub 无 TS） |
| core/test_strict_stl_aggregate_grid | 已修：子格闭合组件契约 strict xfail（dx=0.20 容量守卫按设计拒绝，特性未实现；该测试系工作树遗留被 add -A 误扫入） |
| misc/test_config_robustness | 已修：inlet 速度补零改条件式（桩求解器无 v_BC 直通） |
| scalar/test_mrt_chemistry_regression | 已修：×2 夹具重播种（#5a 同族——填充 S 后 init_kernel） |
| misc/test_cad | 环境崩溃（0xC0000409/0xC0000005，套件内双次、独立运行双次通过）——Windows Taichi 已知家族，非模块缺陷 |
| axisym/test_ax_config_path | 既有深回归：quiescent 断言 v<1e-4 失效（v=0.06 BGK/0.22 MRT）。二分定位 **629be2db**（viscous wall gradient stencil：壁面梯度硬零→真实单侧差分）——柱状修正力获得热交换驱动的真实梯度输入后在闭盒放大。629be2db 的 Poiseuille 验收同为用户本人验证工作，方向裁决（保留物理梯度+研究修正力稳定性 vs 回退硬零）待专项；m3 夹具自身的 TC 一致性缺 recalls（ wood 初始 400→wood dS 反应链无反应注册——纯物种输运亦失稳说明非反应驱动） |

全量结论：HEAD 上除 ax_config_path 单模块外全绿（143 项五模块复核通过，
含 xfail）。

**全量重扫新暴露（，并行泳道首次覆盖 slow 标记测试）**：
并行泳道以 `-m "slow or not slow"` 运行（串行运行器默认排除 slow——
strict oracle 家族的 slow 测试从未在扫描中跑过），首次暴露两个**长
standalone 既有失败**（9452aee8 基线同样失败，与本轮全部修复无关）：
- `strict/test_guo2009_mrt_convergence`：收敛判据 NaN（assert x < nan，
  连续复现）。CPU conftest 钉死下仍 NaN——ax strict MRT 收敛数值问题，
  非环境。
- `strict/test_guo2009_species_source`：注入量 0.0256 vs 容差 5.12e-5
  （恰 500× = 1/dt）——疑 dt 记账口径错位。同为 9452aee8 已失败。
二者均属 ax strict oracle 家族（历史上从未进扫描），根因待专项。
**探测工具**：`scripts/detect_arch.py`（nvidia-smi + Taichi CUDA 内核
试跑）——多机开发硬件现场判断；RTX 4060 档位实测推荐 cuda。

### F. 全量基线归因补全（，6 模块 9452aee8 基线验证）

对并行泳道新暴露的全部 13 rc=1 模块在 9452aee8（本批前基线）逐模块
复跑归因，**全部为既有失败**——本批（第四至七批）修复引入数为 **0**。

| 模块 | 9452aee8 基线 | 状态 |
|---|---|---|
| strict/test_guo2009_mrt_convergence | 2 failed (NaN) | 既有 |
| strict/test_guo2009_species_source | 1 failed (500×) | 既有 |
| flow/test_3d_drho_velocity_limiter | 1 failed (NaN@3000) | 既有 |
| flow/test_r4_kernel_merge_bitwise | 4 failed (位级偏差) | 既有 |
| flow/test_validation_poiseuille_3d | 3 failed (NaN@3000) | 既有 |
| flow/test_lbm3d_vv_ladder | 1 failed (H7 exchange) | 既有 |
| flow/test_streaming_mrt_convergence | 11 failed, 9 passed | 既有 |
| scalar/test_ab_bgk_mass_fraction | 2 failed, 31 passed | 既有 |
| scalar/test_ab_bgk_porous_3d | 1 failed, 4 passed | 既有 |
| scalar/test_pure_diffusion | 1 failed, 8 passed | 既有 |
| scalar/test_scalar_boundary_cross_format | 4 failed, 3 passed | 既有 |

**scale_mrt Taichi 作用域修复**：`_css_fluid_point` 的 `scale_mrt`
赋值在 `if ti.static(MRT):` 分支内、`mrt_collide_D3Q19` 调用在另一
同名分支内——Taichi 1.7.4 编译 MRT 分支时因变量作用域跨块报
Name not defined。修复 = 预声明 `scale_mrt = 0.0` 后再进分支赋值。
vv_ladder MRT 扩散测试修复后 22/23 通过（唯一余留 = H7 既有）。


### G. species_source 根因闭环 + ax 组合支持矩阵 WIP（）

**`strict/test_guo2009_species_source` 已修复**（§E/§F 的"恰 500× = 1/dt"
归因是红鲱鱼——实测 Δmass ≈ −1.9e-6 ≈ 0，即源**整量未注入**，与 1/dt 无关）。
根因：`LBM_ax/_core.py` 的 `_chem_source_active` 初始化为 0，而该门控只在每步
**末尾**（`_evolution.py` 三处）才同步为当步 `_chem_active`、供**下一步**碰撞
消费——于是第一步（以及 checkpoint 重启后的第一步，此时恢复的 sp_dS 携带真实
pending 源）的 D2Q5 物种碰撞在 `if _chem_source_active == 0: dS = 0` 处把源丢弃。
生产稳态下首步源恒为零（update_dS 尚未运行）故无害；单步单元测试与重启场景则
各丢一步反应源。修复 = 初始置 1（源场为零时无行为差异，重启时反而恢复正确的
消费语义）。测试 `test_species_source_is_injected_once_as_r_dphi` 转绿。

**ax 组合支持矩阵（用户决策）**：ax 仅 **AB+BGK** 为受支持组合；
AA（strict/plain）、MRT、SLBM 一律 WIP 暂停验收。测试处置：
- 13 个 AA/MRT/SLBM 专属模块整模块 `pytest.mark.skip`（mrt×4、aa_single/dual
  buffer×5、slbm_approx、porous_four_format_parity、porous_long_time_diagnostic）；
- 混合模块的非 AB-BGK 腿参数级 skip（closure、species/transport、darcy AA 对齐、
  zhou2008 AA 验收、forchheimer MRT、wall_mass_projection AA、cross-format ax-AA 等）；
- **契约/拒绝测试保留**（期待 ValueError/NotImplementedError、不运行物理的：
  format_contract、wall_bc 拒绝、closure_parity 拒绝腿、directed_z_bc AA 拒绝）——
  它们守护"不静默降级"约定，与组合成熟度无关；
- `test_smoke_ax_drho` 的 `_COMBOS` 改参数化并逐腿打标；其
  `test_bgk_force_none` 内意外内联的孤儿 SLBM-MRT 代码块（`def` 行丢失的历史
  合并残留）提为独立 `test_slbm_mrt_uniform_rest_state`（WIP skip）。
- 后果：§E 的 mrt_convergence NaN 与 §F 表中所有 ax 非 AB-BGK 既有失败随 WIP
  跳过移出默认视野；AB-BGK 家族的 species_source 已修复归零。

### H. 合并 4343abdd 后全量回归（）

- **合并引入的断裂已修**：d4220d76 给 `_config_loader._load_input_species`
  的 `state: solid` 分支加 `is_solid=True`（ax 固相 FIX 标签），2D/3D 共享
  `SharedIOMixin.set_specie` 不认 → 所有含固相物种的 2D/3D 配置 loader 处
  TypeError（`test_config_driven_run` 抓住）。修复 = 共享
  `add_species/set_specie` 接受并记录 `is_solid`（2D/3D 暂无物理消费者）。
- **并发泳道瞬态失败备忘**：4 泳道满载并发时（3D 重 JIT 同时在编），
  容差边缘模块 `scalar/test_ab_bgk_reaction_closure`、
  `test_ab_bgk_species_conservation` 曾真断言失败且 runner 重试仍败；
  静默机 runner 复跑 + 独立复跑 6 连全过。**泳道内 FAIL 判定若模块不在
  已知失败清单，先静默机复跑再定论**（同 test_cad 的 0xC0000005 纪律）。
- flow slow 轮 5 个失败全部 = §2.7F 基线表既有（3d_drho/vv_ladder/
  r4_bitwise/streaming_mrt/poiseuille_3d），零新增。
