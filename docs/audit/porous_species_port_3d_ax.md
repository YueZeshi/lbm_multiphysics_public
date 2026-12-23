# porous 物种输运移植设计：3D 与 ax（P2/P3）

状态：设计文档（）。前置：路线 A 动态密度已在 LBM2D AB BGK 交付并完成 500 步 f32 精度审计（`porous_species_volume_contract.md`）；本文档界定向 LBM3D AB BGK 与 LBM_ax AB BGK 移植 `mass_fraction_porous` 物种输运体系的架构决策与移植面。

## 侦察结论（）

- LBM3D / LBM_ax 均有 porous **流动**基础设施（Darcy/Forchheimer/Guo 力、ckpt、set_poro_Darcy），均**没有** porous **物种**输运体系：无 species_diffusion_form 概念、无 R 库存、无 porous_u 平流、无 gradR 修正。
- 3D 物种语义：g 场直接存浓度（kg/m³），`Yall=Σphi` 是涌现总量，`S=phi/Yall` 归一化，`raw_S` 保原始浓度——**flow rho 参与容量语义**（与 2D porous 契约"flow rho 绝不是容量"冲突）。
- ax 物种存储：`sp_S[k][i,j]` / `sp_FIX_S[k][i,j]`，H=r·g 体积加权分布，交错 r_field=(i+0.5)dx，轴线分区流送。

## 架构决策：双模式并行（A3），不做语义替换

3D/ax 现有 concentration 语义承载全部数值基线（3D 40 项 + ax 套件）与反应/守恒测试——直接替换不可行。移植模式：

1. 新增编译期静态模式 `mass_fraction_porous`（2D 同名同语义），concentration 保持默认不动；
2. porous 模式下 g 场存 C=R·Y（容量库存），R=eps·rho_g 为注入式独立场（`set_porous_transport_fields` 3D/ax 版）；
3. 宏恢复 porous 分支：`S=phi/R`、inert 由 `R−ΣC` 闭包（替换 3D 现有的 Yall 涌现归一——仅 porous 模式内）；
4. 碰撞 porous 分支：`u_coll=porous_u`、τ 按 pore/bulk basis、gradR 通量修正（零阶矩中性强制保持，2D 同构）；
5. 动态密度：宏恢复前 `R += Σ dS_active`、`rho_g=R/eps`（2D 路线 A 语义逐字同构，drho 同源记账已有——3D/ax 的 update_dS 均已写 drho）。

## 3D 移植面清单（P2）

- `_core.py`：porous fields（eps/rho_g/R/q(3 分量)/u(3 分量)）单次分配+原地重灌；`set_porous_transport_fields`（u<1/3 门限按 D3Q7 cs²=1/4 → 界为 <1/4？——**核实**：D3Q7 cs²=1/4，低马赫界应为 |u|<cs=1/2，与 2D D2Q5 的 1/3 不同，移植时按 cs 取）、`set_porous_dynamic_density`、`update_porous_eps`。
- `_evolution.py`：`macro_scalar_dense` porous 分支（r_cap=R、inert 闭包、动态密度前置更新）。
- 物种碰撞（AB `_ab_specie_collide` / AA `_aa_specie_collide`）：porous 分支 u_coll/tau/gradR。
- `_scalarField.py`：BC porous 语义（`_bchandler_scalar` 的 NEE 在 porous 模式下 S=phi/R 语义适配）。
- 测试：3D porous 套件（周期域均匀场守恒、平移、动态密度闭式、门限拒绝），配置基线新增。

## ax 移植面清单（P3，P2 之后）

- 3D 清单全部 + H=r·g 加权下的 C 守恒语义（发/收面 r 加权不变式——轴线分区流送已修复的守恒性质必须在 porous 模式下保持，物种轴线 quirk 为既有边界）；
- (nr,nz) 场形状、r_field 交错的梯度离散（gradR 轴向 2πr 因子与 `_porous_flux_divergence` 的 ax 环权重同源）；
- `set_porous_solid` 的 eps=1−solid_frac 语义衔接。

## 验证纪律

每格式只跑相关测试；3D 注意 JIT 内存预算（多物理 ≤300k 格）与串行编译；新增基线先 f64 独立算子证据再 f32 主求解器门限（精度等级分离不变）。

## ax 侦察补充（P3 前置，）

`step_ab_macro_scalar`（`_flow.py:2528`）的物种宏恢复语义：

- H=r·g 体积加权：`phi = Σ G_comp / r`（r_field 交错，轴格 i=0 镜像 i=1，质量不过轴）；
- `S = phi / rho`——**flow rho 是容量**（与 3D concentration 同款，与 2D porous 契约冲突同源）；
- **inert 是全传输物种**（非余项闭包—— 守恒修复明确废除了 `N2 = 1−Σothers` 余项：Σphi>rho 时余项会吞掉真实惰性质量）。

ax porous 模式的语义适配（与 2D 不同、比 2D 更干净）：

1. `S = phi / R`（R=eps·rho_g 独立容量）替代 `phi/rho`——惰性同样传输（保持 ax 修复语义），不引入余项闭包；
2. 动态密度 R += Σsp_dS（non-FIX 列表）与 2D/3D 同构；R 涨时各物种 phi 不变 → S 摊薄，与 2D "inert 库存不变" 等价但无需归一化约束（ax 的 S 是浓度/容量比，合法超 1）；
3. gradR 柱面差分：r 方向用 r_field 交错值（r_{i±1}），z 方向标准中心差分；体积分布的通量修正仍作用在 g 上（H=r·g 权重不变）；
4. 移植面：porous 场 (nr,nz)、`_porous_R_gradient` ax 版、AB 物种碰撞 porous 分支（u=q/eps 平流 + pore/bulk τ + gradR 修正）、宏恢复分支、轴格语义保持。

## P2 实施记录（，第一轮）

- `_core.py`：`set_species_diffusion_form`（模式声明，AB+BGK+非温度校验）+ 默认 `species_diffusion_form="concentration"`；porous 场注入层（`set_porous_transport_fields` / `set_porous_dynamic_density` / `update_porous_eps`，(nx,ny,nz) 形状、3 分量 q/u、D3Q7 低马赫界 |u|<cs=1/2、div+Nyquist 门限）；`_porous_flux_divergence`/`_porous_flux_checkerboard_ratio` 3D 版；`_porous_R_gradient` @ti.func（2D stencil 同构：中心差分 + 周期 wrap + 固体排除 + 单侧退化；三点远端式留待后续）。
- 内核门控：`_porous_species_mode_active`（模式声明 ∧ 场注入双标志，编译期 static），geq7 的 porous_u 平流分支、`_css_scalar_collide_source` 的 pore/bulk τ + gradR 零阶中性修正（(1−ω/2)·w7·Y·e·∇R）、`macro_scalar_dense` 的 R 容量宏恢复（动态密度前置更新——2D 顺序不变式逐字同构）。
- AA/MRT/温度路径被模式校验拒绝（首版 AB+BGK+species-only）；concentration 路径逐字未动（getattr 默认 False 短路）。
- 测试：`tests/scalar/test_ab_bgk_porous_3d.py`（注入门限、非 AB/MRT 拒绝、均匀周期守恒、动态密度闭式、门控回归），2D porous 16 项回归确认不受影响。

### P2 调试记录：phi 缺陷根因 = 测试 bc 键名错配（）

动态密度闭式测试的 phi 逐级增长缺口（步 n 起 ≈1.02e-5·n²，∝dS 线性、与 ω 无关）
最终定位为**测试配置 bug 而非 solver bug**：

- `build_case` 的 3D 面键是 `_FACES_3D = ["left","right","down","up","forward","back"]`；
  测试误用 `("left","right","front","back","bottom","top")`——`bc.get(face, default)`
  对 down/up/forward 静默回退 `_DEFAULT_BC`（wall）。
- 实测 `lb.bc == [periodic, periodic, wall, wall, wall, periodic]`：z− 面 wall 使
  z=0 格 k=6（e=(0,0,−1)）流送走 bounce（写 G[LR=5][自身]），对侧格 G[6] 槽
  恒为 reinit 初始值（0.125×0.216=0.027，逐位吻合）→ 该格 phi 每步缺 w6·dS，
  经 raw_S=phi/碰撞反馈逐级放大。
- 诊断链（内核 ti.print 分级插桩）：注入后 g 7 方向精确 → G 单方向（k=6 wrap 路径）
  缺 dS·w7 → pre-step 基线 = 初始值（写入从未到达）→ nz=5 对照（缺口随边界移动）
  → DBG 哨兵未触发（wrap 分支未执行）→ 打印 lb.bc 实锤。
- **教训**：build_case 的 bc dict 键名必须用 `_FACES_3D`/`_FACES_2D` 字面键；
  错配键静默回退 wall（半反射域）而非报错——周期性测试首步就应该
  断言 `lb.bc` 全 periodic 或对域内非对称槽做哨兵检查。
- 修复：测试 2 处 `fromkeys(("left","right","down","up","forward","back"), "periodic")`；
  solver 侧 wrap/bounce 流送逻辑经逐路径核对无缺陷（与 2D 同构）。

## P2 复验与两处修正（，随 3D plain mass_fraction 移植收口一起做）

- **编译期门必须单点计算。** plain 形态移植把物种碰撞与宏恢复改读新的共用门
  `_mass_fraction_species_active`，而 `set_porous_transport_fields` 只刷新旧的
  `_porous_species_mode_active`。porous 的惯用顺序是「先 `set_species_diffusion_form`
  后注入场」⇒ 两门不一致时：播种与平流（`_species_init_state`/`geq7`）按 porous，
  碰撞与宏恢复按 concentration —— 半套本构律，`porous_R` 永不按 ΣdS 增长、
  gradR 修正被 `ti.static` 编译掉。正解 = 三枚门（`_porous_species_mode_active`、
  `_mass_fraction_species_active`、`_species_transport_net_active`）集中由
  `LBM3DBase._refresh_species_mode_flags` 计算，setter 与注入路径共用。
  新增门 `test_porous_3d_declare_then_inject_keeps_every_gate_agreeing`。
- **`_porous_R_gradient` 并入 `_capacity_gradient(i, capacity)`。** 容量梯度改为
  每步一格的预计算核 `_prepare_species_transport_step`（与校验网同核，一次启动；写
  `_species_capacity_grad`），理由：3D 的 D3Q7 物种 collide+stream 融合在流核里，
  同核写 `rho[i] += drho`，在核内现算邻居梯度是调度序依赖；且原写法每格每步
  重复 Ns×7 次。⚠ **直接调 `step_kernel` 的夹具必须自己先调预计算核**
  （本模块三处已改；公开 `step` 已自带）。
- **本模块三条输运腿原先不过标量宏量。** 它们调 `lb.step_kernel`（流体
  collide+stream + 流宏量 + 流 BC），从不进 `macro_scalar_dense` ⇒ S=phi/R 与
  Route-A 增长从未发生：动态密度腿诚实报红（HEAD @42fae096 隔离树同读数
  0.7200000286102295，期望 0.725），另两条腿在从未移动的场上恒真。改走公开
  `lb.step` 并按 ledger 契约成对登记 `drho == ΣdS` 后 **6 passed**。
- 多孔低马赫界沿用 D3Q7 `|u| < cs = 1/2`（§23 首版已核实，非 2D 的 1/3）。
