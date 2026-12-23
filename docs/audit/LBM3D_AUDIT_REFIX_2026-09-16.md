# LBM3D 审计复核与首批修复（，分支 `feat/lbm3d-dev`）

> 基线：develop @ eec76046（fix/ax-scalar 合并后）。对
> `LBM3D_FIELD_SOLVER_AUDIT.md`（基于旧分支 feat/ax-strict-axisym @ 69f48bc）
> 的全部条目在当前代码上逐项复核，修复确认仍存活的三项（C1/H1/H9），
> 其余记录在案作为后续 lbm3d 开发的优先级清单。

## 1. 复核矩阵（审计条目 → 当前状态）

| 项 | 审计内容 | 当前状态 | 证据 |
|---|---|---|---|
| C1 | AA+MRT TS 碰撞漏传 `tau` | **存活 → 已修** | `_step_sources.py` `_aa_ts_point` MRT 分支 9 实参对 10 形参；修复 + 冒烟测试（AA+MRT+thermal 首次可 JIT，81 s） |
| C2 | `apply_surface_convection` API 被破坏 | 已解决 | `_shared_io.py:992` 独立方法；`app.py:_apply_surface_convection` 接线 |
| H1 | 3D 物种 BGK 扩散率被 MRO 屏蔽 | **存活 → 已修** | `Specie(ScalarField, SpecieMixin)` 使硬编码 0.1 胜出（2D 基类读 `_D_phys` 不受影响，3D 基类硬编码）；翻转 mixin 顺序 + MRO 结构测试 |
| H2 | D3Q7 BGK 无 TAU_MIN 保护 | 已解决（有意决策） | `_collision.py` bgk_collide_D3Q7 注释：保留物理扩散率、不 cap（与 2D 标量 ω 钳位决策一致）；`_init_mrt_rates`/`omega` 有 TAU_MIN+OMEGA_BGK_MAX |
| H3 | MRT D3Q7 局部 `tau` 未参与碰撞 | **已修（§6.2，b5c28c83）** | `mrt_collide_D3Q7` 通量矩松弛率改用局部 `1/tau(i)`；预设 `s_mrt` 不再遮蔽 PRANDTL/DERIVED/Sutherland/Schmidt |
| H4 | AA 标量非周期面无条件周期回绕 | **已修（§8.2，602f9c1e）** | `_scalar_aa_read_nb`/`_scalar_aa_write_ip` 按标量场自身 `field.BC[face]` 判定：periodic 回绕、非周期读钳内部/写保留本格 |
| H5 | AA TS 缺固液界面反弹 | **已修（§8.1，602f9c1e）** | AA TS 流送目标纯流体时反弹回本格 LR 槽（镜像 AB `_css_stream_ts`）；回归 `test_ts_confined_to_solid` |
| H6 | 纯固体 TS 源项失效 | **已修（§6.3，b5c28c83）** | AA `aa_macro_recovery` 拆三 kernel 后纯固体格重订；SLBM `_slbm_macro_ts_solid` 重订；AB `_css_solid_point` 补 `geq7` 源注入 |
| H7 | 体积换热扩展到 `solid==1` 与冻结 TF 换热 | **已修（§6.1，b5c28c83）** | AB 病灶 `macro_scalar_dense` 改为只对多孔格（`0<solid<1`）订换热；辐射保持 `solid>0` |
| H8 | radiation `solid>0` 限制与配置语义冲突 | 存活（**设计已定，§13**；待实现） | AA/AB 辐射源均绑 `solid>0`；fluid 区辐射交换面静默失效 |
| H9 | 3D 化学隔步调度缺失（interval=N 放大 N 倍） | **存活 → 已修** | 3D 从未移植 2D 的 `_chem_step_counter` 门控；`dt_eff=dt·interval` 每步施加。配置键 `chemicalProperties.subcycle` 对 3D 可达 → 真实风险 |
| H10 | AA 化学源时序不统一/双重推进 | 已解决（ 重构） | `update_dS` 尾部对 dS 是**赋值**非累加；AA 宏量恢复"清零 TF/TS/species dS → 重生成"，第二次调用覆盖第一次 → 净效果一致（残留死计算：`_aa_source_terms` 的 update_dS 结果被抹，浪费一次 batch_arrhenius） |
| H11 | AA inert 组分被宏量恢复覆盖为零 | 已解决 | `isInert` 特判遍布 `_evolution.py`（初始化/点路径/宏量恢复，inert 作余量处理） |
| H12 | analytical reaction 只严格适用一阶单反应物 | 既有文档化限制 | 多反应物有 warning；非本轮范围 |
| H13 | analytical 化学计量缺摩尔质量换算 | 既有文档化限制 | mass-based 配置不受影响；非本轮范围 |
| M1-M5 | AA `v_collide`/Guo 力一致性/NASA7 R/fixDH/稀疏 TS | 未逐项复核 | 中风险；随 H3-H8 一并排期 |

## 2. 本轮修复内容

### 2.1 C1 — AA+MRT TS 补传 tau（`_step_sources.py`）

`_aa_ts_point` 的 MRT 分支补上 `self.TS.tau(idx)`。此前 9 实参对 10 形参：
`dS` 传进 `tau` 位、`e7` 传进 `dS_local` 位……AA+MRT+thermal 首次 JIT 直接
失败。修复后该组合冒烟测试通过（TS/TF/v 全场有限）。

### 2.2 H1 — Specie MRO 翻转（`LBM3D/_chemical.py`）

`class Specie(ScalarField, SpecieMixin)` → `class Specie(SpecieMixin, ScalarField)`，
与同文件 TF/TS（`ThermalFluidMixin, ScalarField`）的 mixin-first 房规一致。

- **安全性**：SpecieMixin 无 `__init__`（super 链仍到 ScalarField）；全部
  `specie.tau/diff_coefficient` 调用点都有 `not specie.fix` 静态守卫，
  FIX 物种（`_init_specie_defaults` 不设 diff 属性）不会触达。
- **⚠ 生产行为变化（有意）**：配置了 `diffusitivity` 的 3D 流体物种
  （如 `thick_particle_3d*.yaml` 的 N2/tar/syngas `1e-5 m²/s`）此前被屏蔽、
  实际跑 0.1 LU；修复后配置真正生效 → D_lu = D·dt/dx²（生产 DX/DT 下
  ~1e-4 LU 量级，气相扩散大幅变慢）。**既有 3D 热解对标数字（ax↔3D
  conv/TS_c 对比、精确体积批次）都是在被屏蔽的 0.1 LU 下产生的**——
  复跑生产算例前，ax↔3D 对标结论须视为悬置。未配置 diffusitivity 的
  物种从隐式 0.1 变为 mixin 默认 `diff=1e-5`（物理单位）≈近零扩散。
- **2D 不受影响**：2D 基类 `diff_coefficient` 读 `_D_phys`（配置路径本来就通）。

### 2.3 H9 — 化学隔步调度移植（`_core.py` + `_reaction_base.py` + `_evolution.py`）

- `_core.py`：chemistry 下新增 `_chem_step_counter`（每步 +1，在
  `step` 尾部统一递增，镜像 2D 的 kernel 内递增语义）。
- `_reaction_base.py::update_dS` 入口（hasattr 守卫，2D/ax 行为不变）：
  安静步（`counter % interval != 0`）**写零 dS 而非跳过**。关键点：
  物种 dS 是赋值语义、无别处逐步清零——裸跳过会让下一步碰撞重复施加
  上一反应步的过期 dS，放大依旧。TF/TS 热源不受影响（宏量恢复每步
  先清零再重生成换热/辐射）。活性步 `dt_eff = dt·interval` 不变——
  N·dt 的反应量集中在每第 N 步施加，总化学时长时间恒等。
- 验收（`tests/core/test_lbm3d_audit_regressions.py::TestH9ChemSubcycle`）：
  AB/SLBM 双腿、interval=1 vs 2 各 12 步，Wood 消耗一致（一阶+恒温下
  解析等价；残差 AB ~2.7% 为 booking/application 滞后的 O(k·dt) 离散
  差异，放大未修复时应为 ~30%+）。修复前行为复现：`b=1.0` 大速率下
  interval=2 单腿全场 Wood 一步耗尽级别的过量消耗。

## 3. 后续优先级（lbm3d 开发路线）

> ** 更新：以下 1/3/4 项已在本日第二批修复（见 §6）；剩余为
> H4/H5（AA 标量边界闭合）、H8、生产复跑与 M1-M5。**

1. **H6-AA（P1）**：纯固体格体积源（辐射/固相反应热/换热）在 AA 下被
   宏量恢复清零且不重生成。修复方向：纯固体分支照 `macro_at` 的
   "清零后重生成"补换热/辐射重生成（或把源生成统一挪到宏量恢复之后）。
   与 ax 侧"纯固体 TS 源项"家族问题同源，修法可互参照。→ 已修（§6.3）
2. **H5+H4（P1）**：AA 标量边界闭合——TS 固液界面反弹 + 按面周期标志
   读写（复用流场 `_aa_read_nb`/`_aa_write_ip` 的 boundary-aware 逻辑）。
   含固算例（多孔热解）在 AA 下的热量/组分误差源头。
3. **H7（P2）**：体积双温换热限 `0<solid<1`；纯固体表面对环境换热走
   独立表面对流模型（与 ax mode 19/20 轴线固格换热推导联动）。→ 已修（§6.1）
4. **H3（P2）**：MRT D3Q7 通量矩松弛率改用局部 `1/tau(i)`（高阶 ghost
   矩保留预设阻尼率）——需要扩散解析验收（Lauren 方腔或纯扩散算例）
   双腿（BGK vs MRT）对标后才翻。→ 已修（§6.2，MRT 扩散腿已过）
5. **H8/生产复跑（P2）**：radiation mask 解绑 solid；H1 生效后复跑
   `thick_particle_3d*` 精确体积批次，重判 ax↔3D 对比基线。
6. **M1-M5（P3）**：逐项复核后处理。

## 4. 测试

- `tests/core/test_lbm3d_audit_regressions.py`（新增）：
  - `TestC1AAMrtThermal`：AA+MRT+thermal 3 步冒烟（修复前 JIT 失败）。
  - `TestH1SpecieDiffusivity`：MRO 结构断言（mixin-first；纯 Python 无 JIT）。
  - `TestH9ChemSubcycle`：AB/SLBM interval 1≡2 等价（各 ~3.5 min，JIT）。
- 全部通过后提交；H1 生产行为变化见 §2.2 ⚠。

## 6. 第二批修复（同日，理论解阶梯驱动）

五维幅值级阶梯（`tests/flow/test_lbm3d_vv_ladder.py`）搭建过程中定位的
三个审计遗留项 + 一个新发现，全部带验收测试落地：

### 6.1 H7 —— 纯固体格假换热（隐式恒温热库）
- **活病灶在 AB**：`macro_scalar_dense` 稠密全格订换热（`solid>0` 含
  solid==1），纯固体格 TF 冻结 → TS 与冻结 TF 交换热量且反向源永不被
  消费。AA/SLBM 的宏量分支天然只订多孔格（分支守卫 solid<1）。
- **修复**：换热门控 `0<solid<1`（AA `_aa_source_terms`/`macro_at`、AB
  `macro_scalar_dense` 三处统一；AA 源订本是死工作——宏量清零后重订）。
  辐射保持 `solid>0`（纯固体体积吸收物理有效）。
- **回归**：`test_pure_solid_no_phantom_exchange`（solid==1 TS 不升温）
  + `test_porous_still_exchanges`（0.9 控制组仍换热）。

### 6.2 H3 —— MRT D3Q7 通量矩忽略局部 tau
- `mrt_collide_D3Q7` 形参 tau 从未参与弛豫，通量矩 (m1-m3) 用初始化时
  `_D_phys` 定值的 `s_mrt[1..3]` → PRANDTL/DERIVED/Sutherland/Schmidt 等
  状态相关扩散模型在 MRT 下失效（CONSTANT 模型数值相同）。
- **修复**：通量矩弛豫率改用局部 `1/tau`；ghost 矩 (m4-m6) 保持预设
  阻尼率（临界阻尼）。
- **回归**：`test_diffusion_theory_mrt`（MRT 高斯扩散腿，D_eff 门 3%）
  ——这是阶梯的首条 MRT 标量验收；状态相关 D 的决定性验收（Schmidt+
  Sutherland 物种、空间变 T）列为后续项。

### 6.3 H6 —— 纯固体格体积源失效（AA/SLBM/AB 三处病灶，全部修复）
- **AA**：`aa_macro_recovery` 纯固体分支清零 TS.dS 后不重订 → 辐射/
  固相反应热/wood 消耗全死。修复 = 分支内重订辐射 + update_dS + FIX
  消费（镜像 macro_at 流体语义）；分支条件扩为 temperature-or-chemistry
  （无温度纯化学算例也覆盖）。
- **SLBM**：`_slbm_macro_ts_solid` 同款缺失，同法修复。
- **AB（新发现）**：`_css_solid_point` 的 TS 碰撞**不注入 TS.dS 源**——
  纯固体格 wood 消耗正常而反应热永不入温（实测签名：wood 400→消耗、
  T 冻结 500 K）。修复 = 碰撞弛豫后补 `g += geq7(k, TS.dS, x,y,z)`
  （镜像多孔 TS 碰撞的源注入）。
- **回归**：`TestPureSolidSourcesH6`——solid==1 纯固体盒放热反应，
  AB/AA/SLBM 三流式 wood 消耗一致（ptp<5%）、T 升温 >30 K。

## 7. 剩余开放项（更新后）
1. ~~**H5+H4（P1）**~~：已修（§8，AB 语义移植到 AA/SLBM，验收测试落地）。
2. **H8**：radiation mask 解绑 solid；H1/化学时序生效后的 `thick_particle_3d*`
   生产复跑，重判 ax↔3D 对比基线（H1 的扩散率行为变化见 §2.2 ⚠）。
3. **SLBM 多孔阻力接线**（现显式拒绝）。
4. **M1-M5（P3）**：逐项复核。
5. H3 的状态相关 D 决定性验收（Schmidt+Sutherland 物种变温扩散）。

## 8. 第三批修复（H5+H4：AA/SLBM 标量边界闭合，AB 语义移植）

「AB 为参照实现 → 迁移 AA/SLBM」的首批落地。AB 参照语义：界面反弹
（`_css_stream_ts`：TS 弹入纯流体目标时写回本格 LR 槽）+ 面感知回绕
（非周期面不跨越）。

### 8.1 H5 —— AA TS 固液界面反弹
- AA `_aa_ts_point` 流送目标为纯流体（solid<=0）时反弹回本格 LR 槽；
  读侧纯流体邻格自读（零梯度）。此前 TS 分布漏入纯流体格并被
  `macro_at` 恢复 → 热量泄漏进不演化 TS 的流体区。
- 顺带补齐镜像面：AA TF/物种流送进**纯固体**（solid>=1）目标同样反弹
  （纯固体不演化输运，AB 在固体目标反弹）——物种质量在界面处不再丢失。

### 8.2 H4 —— AA/SLBM 标量按面周期感知
- 新 helper `_scalar_aa_read_nb` / `_scalar_aa_write_ip`（`_step_sources.py`）：
  按标量场**自身的** `field.BC[face]` 判定——periodic 面回绕、非周期面
  读钳内部邻格 / 写保留本格。镜像流场 AA `_aa_read_nb`/`_aa_write_ip`。
- 接入点：AA `_aa_tf_point`（mode 2）/`_aa_ts_point`（mode 1）/
  `_aa_specie_read`/`_aa_specie_write`（mode 2，签名改为传 field 对象）；
  SLBM `_slbm_scalar_collide_stream` 写目标（TS 反弹保留 + 非周期面反弹）。
- 原 `periodic_index` 无条件回绕：非周期面的读跨越到对面、写污染对面，
  标量 BC 事后无法完全消除。

### 8.3 验收
- `test_ts_confined_to_solid`：AA 固体半域/流体半域，h=0——TS 零泄漏、
  固相质量守恒（修复前漏入流体半域）。
- `test_no_far_face_contamination[AA/SLBM]`：z 面 zeroGradient 时热斑
  不得出现在对面 z=nz-1（修复前 periodic 回绕直接污染）。
- 兼容性：全部既有 AA/SLBM 测试用 periodic 场 BC → 行为逐位不变。

### 8.4 设计说明
- 弹回写本格 LR 槽（keep-at-home）而非丢弃：标量质量守恒，且与
  标量 BC 事后盖章（fixedValue/zeroGradient/convective）兼容。
- 读取自读 = Neumann（零梯度）界面语义，与 h=0 时的物理隔离一致。
- **H8 维持开放（需设计决策）**：流体区辐射需要新物理面（TF 侧
  radiation 源 + 流体发射率/S-V 场），不是机械移植；现记录于 §7。

## 9. 第四批（M3 已修 / M4 修复落地·闭环待查）

- **M3 已修**：`solid_capacity_m` NASA7 分支漏乘气体常数 R（系数为 Cp/R
  无量纲）→ 固体热容小 8.314 倍、`dT = dH/(cp·ρ)` 反应热温响应放大 8.314
  倍。fluid 版已有 `×R`、specie 版有 `×R`+摩尔换算，唯固体遗漏。
  回归：`TestM3Nasa7SolidCapacity`（低温/高温段探针，cp = a0·R 精确）。
  注意：NASA7 固体容量的生产配置（configs/my_case.yaml 等）复跑时温升
  历史会显著回落——属缺陷修复的正确方向。
- **M4 已修（两阶段）**：①`reaction_with_kr_analytical` 非零焓差分支
  `dH += coef·h_mole(i)` 漏乘当步进度且缺摩尔→体积换算 → 改为
  `dH += ds·h_mole/molemass`（ds 已含符号 = coef·consumed，**勿再乘
  coef**——首版修复重复计了计量符号导致只剩 1/3 热量，实测 dH 恰为
  错误公式的精确值而定位）。②闭环仍差 33% → 逐方向追踪发现 `_css_solid_point` 流送
  **缺失 OOB 周期回绕**：周期面边界格（x=nx-1 等）的 +方向 TS 分布被
  静默丢弃、对面首格槽位冻结在初始值——每步只有 4/7 槽位携带新源。
  修复 = 补 OOB wrap/bounce（镜像 `_css_fluid_streaming`）。修复后
  fixDH=False 能量闭环 <10% ✓（skip 已解除）。
  **生产回归教训（同日）**：拆分时把标量宏量（G→g 拷贝）移到了
  `boundary_condition_nee` 的标量面盖章之后 → NEE 的 fixedValue 炉温
  (873K) 每步被宏量拷贝覆盖 → `thick_particle_3d` 颗粒冻结 300K、
  conv=0（基线应为 0.39%@20s）。已恢复原语义顺序：流体 collide+stream
  → 固体 collide+stream → 标量宏量 → BC 尾核（NEE/ES/REG）。**拆分
  融合 kernel 时必须逐步骤核对「面盖章 vs 宏量拷贝」的相对顺序。**
  **fixDH 语义（用户确认）**：True = 用 deltaH 参数；False = 从物种焓
  Σν·h(T) 计算（温度相关的状态量）。

## 10. 环境问题登记（影响 CI 判读）
- Win64 LLVM `IMAGE_REL_AMD64_ADDR32NB` 编译崩溃：**偶发**、ASLR 相关、
  与内核尺寸相关（大融合 kernel 边缘）。本日三次组合运行各随机命中 1-2
  个不同测试（AA H6 / H9 AB / zwall），全部在隔离重跑中通过。判读规则：
  **组合运行失败先隔离重跑再定性**；大 kernel 优先拆分。
- 清 Taichi 离线缓存（`rm -rf /c/taichi_cache/ticache/*`）可排除缓存损坏
  嫌疑，但 ADDR32NB 在干净缓存下仍复现 → 属编译器/内存布局问题。

> **勘误 2026-11-01：OpenFOAM 算例包已迁移。** 本节第 2 条的 OF 算例包不再位于仓库根
> `openfoam/erfc_conduction_1d/`（该目录已随本日整理移除），现位于
> `benchmarks/vv3d/erfc_conduction_1d_openfoam/`，参数字典内容未改，另配
> `benchmarks/vv3d/README.md` 说明用法与对应判决。正文按 R72 不回写。

## 11. OpenFOAM 标准算例差异测试（，热传导核心）

**环境限制**：Docker Hub/全部镜像源被阻（白名单/拒绝/超时/付费墙）、WSL 无
网络（DNS 损坏）→ 本机无法执行 OpenFOAM。按可交付上限执行：

1. **解析解对标（= OpenFOAM laplacianFoam 官方验证同源）**：3D 半无限传导
   `T(x,t)=T0·erfc(x/2√(αt))`，dx=1e-4/dt=1e-5/α=1e-4，300 步。
   **rel-L2(interior) = 0.075%**、max_abs=4e-4、face T=1.0000
   （`TestThermalConductionErfc3D`，已入阶梯）。
   → LBM3D 热传导子求解与解析解一致到 7.5e-4，即与任何正确求解器
   （含 OpenFOAM）的差异上界 ≤ ~0.1% + 其自身误差。
   陷阱记录：①on-grid 壁面约定下分析解 x 必须用 i·dx（+0.5dx 会引入 8%
   假偏差）；②AB 的 fixedValue 标量面需流动面 wall + boundary_condition_nee
   盖章组合。
2. **OpenFOAM 算例包**：`openfoam/erfc_conduction_1d/`（laplacianFoam，
   参数与 LBM3D 逐一对齐，README 含运行与对比方法）——在任何 OpenFOAM
   机器上运行即可完成直接跨代码 diff。
3. **完整热解（cht + Arrhenius）**：需 chtMultiRegionFoam + coded fvOptions，
   属下一步；当前生产算例的解析锚点 = 传导（本节）+ 动力学
   exp(−kt)（阶梯 <2%）+ 换热保留律（§8 97.4%）+ 生产点
   conv 0.39%@20s / TS_c 594.7K（§9 愈合验证）。

## 12. OpenFOAM macro-TGA 差异测试——LBM3D vs OF (Zuk)（）

复现 OF macro-TGA 基准的 **3D 版**（此前仅有 ax 结果，见
`tests/docs/experiments/of_macro_tga_benchmark.md`）：
Park model-3 三反应、25.4mm 多孔木球（ρ=630 表观、porosity 0.4、
h·a=1e5、ε=0.6）、炉温 879/688 K、T 初始 305 K。
配置：`configs/park_macro_3d.yaml` / `_688.yaml`
（40×40×34 mm 域 @ DX=1e-3 = 54.4k cells，DT=1e-3，600 s，
AB+BGK+NEE；DX 较 ax 5e-4 减半至 1e-3 以控制 3D 网格量 54k，
球半径分辨率 12.7 格）。

### 双温度结果（600 s 全程，~4.2 MLUPS）

| 量 | 879K: 3D/ax/OF/Park | 688K: 3D/ax/OF/Park |
|----|--------------------|---------------------|
| char 终态 | **0.173** / 0.172 / 同机理 / **0.17** | **0.211** / 0.199 / 同机理 / 0.27 |
| te (wood≤10%) | **135 s** / ~175 s / 280 s | **380 s** / ~425 s / 591 s |
| TS_c 终态 | 879 K（平衡炉温） | 692 K（平衡 688 炉温） |
| conv 最终 | 1.0000 | 1.0000 |

688K 运行注意：688 配置输出路径未隔离导致 879K 采样明细被 `clear: true`
清掉（关键终态数已预先提取入表）；配置已改为
`sampling_3d_macro_688`/`vtk_3d_688` 隔离。

**结论**：
1. **char 终态 0.173 —— ax (0.172) / 3D (0.173) / Park (0.17) 三方一致**，
   LBM3D 的 macro-TGA 热解基准复现成立。
2. te 135 s 快于 ax 175 s（3D 箱式炉四面 879 K 壁加热 > ax 径向单侧+进口），
   两者同快于 OF 280 s——为已记录的物性简化差异（LBM 单一 cp=1500 vs
   Zuk wood 2400；辐射/换热简化），非本轮回归（ax 对照组同向偏快）。
3. 转化集中于 100–150 s（879K；688K 在 ~350–515 s），TS_c 分别平衡于
   各自炉温——加热-反应耦合链路健康，双温度定性形态与 OF 一致
   （低温转化后移 ✓）。
4. tar/syngas 域内积分终态偏小（879K: tar 0.010/char 0.173）：进口
   0.01 m/s 吹扫使挥发物随出流逃逸，且 3D 配置未（重新）启用 outlet_flux
   采样——char 对比不受影响；tar/gas 产率需启用 outlet_flux 后再对标。

## 13. H8 设计决策（，静态分析定稿；实现排 sep 验证跑之后）

§8.4 遗留的"需设计决策"在此关闭：**流体区辐射是机械移植，不需要新物理面**。
代码事实（逐条核对过）：

1. **场与接线已三格式共用**：`set_radiation_surface`（`common/_shared_io.py`）
   是**累加**语义（`rad_surf +=`），且 `app.py::_load_radiation_props` 尾部对
   所有格式统一执行 `fluidExchangeSurface` → 流体补集 mask 的二次写入——
   3D 的 `TS.radiation_surface`/`TS.emissivity` 已经携带气相辐射数据，
   **内核侧无人消费而已**（这正是"静默失效"的含义）。
2. **移植语义 = 逐字镜像 2D**（`LBM2D/_step_sources.py::_split_macro_temperature`
   的 fluid-radiation 块，:727-744）：`radiation_model == SURFACE_UNIFORM` 且
   `rho > tol` 时，用 **TF 温度**（不是 TS——纯流体格 TS 恒 v_ref，用 TS 会
   恒功率 → 跑飞，2D 注释明确警告）计算
   `q = ε·σ·radiation_surface/dx·(Tamb⁴ − TF⁴)` → `TF.dS`。
3. **3D 消费点**（对齐 H6/H7 修复后的三 kernel 布局）：AB = `macro_scalar_dense`
   （流体格分支）；AA = `aa_macro_fluid_kernel`；SLBM = `slbm_scalar_macro_kernel`
   （流体宏量遍）。三处都在流体格遍历里，与 2D 的摆放等价。
4. **F07（2D 固/气同格双计）暂不扩大**：多孔格（0<solid<1）里 solid 分支与
   fluid 分支都会吃满 `radiation_surface[i]`——2D 现状如此，3D 移植保持同语义
   （"AB 语义移植"约定），孔隙加权分相留作独立语义修正（届时三格式一起改）。
5. **验收测试**（实现时落地）：①`bench_radiation_sb_3d` 加 fluid 腿（气相
   dT/step vs 解析 εσ(S/V)(Tamb⁴−TF⁴)/(cp·ρ)·dt）；②无 `fluidExchangeSurface`
   配置的场轨迹逐位不变（默认关闭零扰动）；③Park park_open_3d 开
   `fluidExchangeSurface` 后 tar/R6 通路对照（2D 报告的动机：尾流 TF 过冷
   压制气相 tar 裂解）。
6. **风险与回退**：默认 `fluidExchangeSurface: 0` → 全部新分支不激活，
   存量配置零影响；activate 后多孔格双计偏高（F07 语义）——标定类算例
   （zukrad 家族）用 surfaceSV 已吸收此效应，需在报告里注明口径。

## 13.1 H8 实现记录（）

按本节设计落地：

- **消费点 ×3**：AB=`macro_scalar_dense`（补 `solid<1` 运行时门，稠密遍
  历下限制在 TF 演化格）、AA=`macro_at`（AA 流体宏量路径）、
  SLBM=`_slbm_macro_temperature`（流体遍专用函数，无需再门 solid）。
  公式与 2D 逐字同构（εσ·radiation_surface/dx·(Tamb⁴−TF⁴) 必须用 TF）。
- **与设计的两点偏差（有意）**：
  1. 分母用 3D 本地口径 `rho[i]`（格子系）而非 2D 的 `rho·rho0`——与
     相邻交换/辐射支路一致（park 族标定口径）；跨格式统一属化学量纲
     审计 #5/#6（F21 族）。
  2. 新增编译期开关 `_fluid_radiation_active`（LBM3DBase 默认 False，
     loader 在 fluidExchangeSurface>0 且消费点在位时置 True）：多孔格的
     `radiation_surface` 恒含固体辐射分量（set_radiation_surface 累加
     语义），仅凭"字段≠0"判断会让存量多孔+辐射配置（park 族）意外激活
     气相辐射，违背本节 §6"默认零影响"。开关由 `ti.static` 编译期消除，
     off 时与旧行为逐位一致。
- **能力探测翻转**：`app._load_radiation_props` 的 fluidExchangeSurface
  分支从"2D-only（`_split_macro_temperature` 探测）"扩为
  `or hasattr(lb, "macro_scalar_dense")`（3D 独有方法，ax 无 → 维持
  显式告警跳过）。
- **Taichi 陷阱记录**：`ti.static(False) and <运行时条件>` 混合 BoolOp
  不消除块体（isRadiation=False 时块体引用不存在的 `TS.radiation_surface`
  即编译炸）；静态链须整体包进单个 `ti.static`，运行时条件嵌套内层 if。
- **验收（§13.5 ①②）**：`tests/core/test_h8_fluid_radiation.py` 5/5——
  AB/AA 流体腿 dT/step vs εσ·S/V·(Tamb⁴−TF⁴)/(cp·ρ)·dt ±5%、加热方向
  符号、开关 True/False 轨迹分叉且 off≈0（f32 噪声 <1e-4 K/step）、
  默认构造 flag=False。§13.5 ③（park_open_3d tar/R6 对照）待生产
  parkphys 跑完成后另行执行。
