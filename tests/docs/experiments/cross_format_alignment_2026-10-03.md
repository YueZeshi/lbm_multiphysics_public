# 跨格式物理对齐：2D / 3D / ax（）

**触发**：用户指令「对齐 ax 2D 3D 的进展；有的进展只在某些格式上实现了，看看如果物理更准确
的话就在其他格式上也实现一下」。

**结论先行**：审计出 37 项跨格式缺口（标量/热/化学 21 项 + 流动 16 项），其中绝大多数是
「某一格式已有、另一格式更差或没有」。本轮**已落地并有门禁的 6 项**，全部属「更准确的那一侧
已在仓内存在」的可移植族；**登记未做 8 项**（含本轮主动判定风险/收益不划算的），逐条给出
理由与接手条件。

分支 `develop`，基线 `5a9cab3a`。

---

## 1. 审计方法

两路只读审计并行展开，互不重叠：

- **标量/热/化学层**：三格式的钳制清单、负零阶矩载体、辐射、Arrhenius、标量 BC、物种源项、
  轴对称几何修正、能量账本。
- **流动层**：力方案、碰撞、边界、孔隙、限幅、初始化/重启一致性。

产出物（只读审计报告，含 file:line 证据）落在
`docs/audit/CROSS_FORMAT_SCALAR_GAP_TABLE.md`。本文件只记**已执行**的部分与
**判定不做**的部分。

---

## 2. 已落地（每项都有门或读数）

### 2.1 3D 温度恢复去 [0,1] 钳位 —— 12 处

`Trange` 是仿射映射。2D（）与 ax（）早已退役钳位，3D 仍带 12 处：

| 文件 | 行（原） | 路径 |
|---|---|---|
| `LBM3D/_evolution.py` | 668 / 716–717 / 913–914 / 1034 / 1898–1899 / 2003–2004 | AA 固体、AA 流体、SLBM 流体、SLBM 固体、AB 早期恢复、AB 尾部恢复 |
| `LBM3D/_step_sources.py` | 147 / 195 | `_aa_tf_point` / `_aa_ts_point` |

钳位的代价有两本账：恢复态 ≠ Σg（分布与状态字段分账），以及**越带即整流**（仓内实测：注入的
汇有 43 % 被钳位吞掉）。

**先决条件（本轮同时修）**：见 §2.2。没有它，去钳位就是 NaN。

### 2.2 三格式固相体积源的「固相存在」判据 —— `rhos > tol`

这是去钳位被回退的真根因。3D 的固体辐射/换热门是 `solid > 0`：**几何平滑会让 `solid` 留下
~1e-29 的 denormal 残值并通过这道门**，而体积源要除以 `cp·rhos`，`rhos ≈ 1e-26` ⇒ 除以 tol
地板 = 伪物理爆炸（实测 `TS.dS = 6678` → T⁴ 溢出 → NaN@第 4 步）。

2D 的物理判据早就是 `rhos > tol`（`_step_sources.py:761/791/862`），ax 用的是同一族的
`solid > 0`（`_step_sources.py:1821`）**且 tol = EPS = 1e-12 比 2D/3D 的 1e-8 更松** ⇒ ax 暴露面
最大。本轮把这条判据补齐到：

- 3D 八处（`_evolution.py`：AA 固体辐射、AA 流体换热+辐射、SLBM 流体换热+辐射、SLBM 固体辐射、
  AB 换热+辐射）；
- ax 一处（气固换热 + 固体辐射共用的外层门）；
- **2D AA 路径一处**（`_evolution.py` 此前只有 `solid_local > 0`，AB 有门而 AA 没有 = 格式内不一致）。

物理判据本身：**没有固相质量 ⇒ 没有固体表面 ⇒ 没有固体辐射源，也除不出体积热容**。

### 2.3 辐射 T⁴ 溢出安全求值 `quartic_exchange` —— 5 个气相辐射站点

`Ta⁴ − T⁴ = −(T−Ta)(T+Ta)(T²+Ta²)` 是**恒等式**不是近似，每个因子都是 O(T)，中间量永不溢出。
helper 此前只被共享的固体辐射用；5 个气相/固相站点仍在用 `ti.pow(T,4)`：

- `LBM2D/_step_sources.py:805`（AB 气相辐射）
- `LBM3D/_evolution.py` ×3（AA / SLBM / AB 气相辐射）
- `LBM_ax/_step_sources.py:1848`（`Tamb**4 − TS_phys**4`）

### 2.4 3D AA 温度的绝对单位整流 —— 2 处

`_aa_tf_point` / `_aa_ts_point` 此前有 `g < −1.0 → 0` 与 `S < −tol → 0` 两道绝对单位整流。
2D 的 AA 对应路径（`_evolution.py:578-583`）**两道都没有**。按 A11 族裁定（「输运算符一律不钳，
只保留 NaN 垃圾守卫」）移除，保留 `!= itself` 的 NaN 守卫。

### 2.5 ax 气相反应热用模型热容（对齐 2D/3D + ax 自己的换热）

`ReactionsAxial._route_reaction_heat` 读常数 `TF_capacity`，而**同一个求解器**的气固换热读
`CONSTANT/POLYNOMIAL/NASA7` 模型（`_fluid_capacity_model`）⇒ NASA7/多项式热容的算例会静默用错
热容归一化气相反应热。这正是 `solid_capacity_model` 当初为**固相**消灭的同一类缺陷，固相侧 修完一直没镜像到流体侧。

修法与固相同构：新增模块级 `fluid_capacity_model(lbm, T_phys)`，`_fluid_capacity_model` 变成薄
委托，反应热改读它。CONSTANT 路径逐位不变（`max(cp,1.0)` 与 `max(cp,EPS)` 对 cp≈1000 同值）。

### 2.6 ax `viscosityModel: sutherland` 由静默失效改为响亮拒绝

2D/3D 逐格算 `nu(T) = As·T^1.5/(T+Ts)`；ax 的粘度是宿主侧单标量 `self.visco`，**约 20 个核点**
（碰撞 tau、Darcy 阻力、Prandtl 扩散率、SLBM）直接读它，MRT 剪切率还是宿主同步的常数。接受
这个 setter = 300→1300 K 算例在碰撞、阻力、扩散率三处以**常粘度**跑，而 `_info.py:41` 还打印一个
看起来合理的 τ。与仓内已登记的 `"cond"` 属性桥丢失、`conductivity_model` 开关丢失同类。

无任何在役配置使用 sutherland（`configs/` 零命中）⇒ 把「错的答案」换成「响亮的加载期错误」。

### 2.7 2D 气相辐射改读专属场（对齐 3D 的 H8，消掉 F07 双计）

`radiationProperties.fluidExchangeSurface` 给气相自己的辐射表面，但 3D 一直把它写进**独立场**
`TS.fluid_radiation_surface`（H8,），2D 没有这个字段——气相辐射块直接读**累积场**
`TS.radiation_surface`。那个累积场在孔隙格里含两份：固体 S/V 一次、气相 S/V 一次
（`set_radiation_surface` 是 `+=`，`app.py:1768` 把流体份额也加进同一数组）。气相消费整份 =
**F07 双计**，3D 的注释记着实测 ±25 K/step 振荡、气相崩溃。

本轮给 2D 补上同款字段与同款读法（`_thermal.py` 分配 / `_step_sources.py` 消费 / `_io.py`
入档出档，旧 checkpoint 缺键即按全零恢复）。**逐位中性可证**：新场默认全零，而
`configs/` 里唯一使用 `fluidExchangeSurface` 的是 **3D** 的 `park_open_3d_fex` ⇒ 没有任何在役
2D 配置驱动气相份额，存量 2D 辐射数字不可能动。这条中性论证由门 L4 在 `configs/` 上机器复核。

### 2.9 3D AB NEE 角点补上周期守卫（对齐同求解器的 AA 孪生）

3D 的两个流式模式对角点的处理**不一致**：AA（`boundary_condition_nee_aa` → 
`apply_corner_equilibrium_aa`）自（S20）起带周期守卫，AB（`boundary_condition_nee`）
却对 8 个角点**无条件**调用 `apply_corner_equilibrium_3d`。两条路径的面助手都已
`if ti.static(self.bc[face] != BC_FLOW.periodic)` 跳过周期面 ⇒ **全周期域里 AB 的 NEE 遍除了
擦掉 8 个格的平衡态之外什么都不做**，而全周期盒的 8 个"角点"就是周期缝上的普通内部点，
被擦掉的正是该格携带的黏性应力（AA 的 docstring 写的正是这条理由）。

本轮把 8 个调用点全部改走 `_nee_ab_corner_3d`，谓词与 AA 逐字一致：**三面全周期才跳过**。

**逐位影响 = 0**：没有任何在役 3D 配置是六面全周期（`poi3d_force` / `sv3d_plic_radcheck`
只有部分面周期），所以每个角点仍然 active。修掉的是全周期域——那正是标准测试夹具。

**未调和的分歧（登记）**：2D 的守卫是**两面都非周期才盖章**（`LBM2D/_boundary.py:474-478`，
且注释明确说 OR 会「每步擦掉两条缝列的剪切非平衡」），3D AA 是**任一面非周期就盖章**。
两者都是仓内有据的规则，本轮只做「AB 向同求解器的 AA 靠拢」，**没有**把 2D 改成 3D 的口径。

**门的设计走了一次弯路，如实记录**：先用「角点非平衡范数」做行为门，实测未盖章读
**1.45e-08**、盖章读 **6.03e-09**——只差 2.4 倍，都在 `sync_macro_from_f` 的 f32 往返地板上，
任何门限都是猜的（`_tmp/clamp3d/corner_neq_probe.py`）。改用「播种剪切」再试，读数与对照
**逐位相同**，扰动根本没流到角点（`corner_neq_probe2.py`）。根因：盖章只清掉该格的**应力**，
均匀场里应力本来就是零 ⇒ 「这个格是不是平衡态」是错问题；而 AB 流送会用邻居内容覆写角点自身的
分布，任何播种都得精确命中它进角点的那一格。所以最终分两扇门：

**① 源码级 parity**（`tests/flow/test_3d_ab_nee_corner_guard.py`，7 腿 / 0.44 s / 零 JIT）：钉
「AB 编排器不得有裸角点调用 + 8 个角点全部走守卫 + 守卫判三面 + AA 孪生的守卫仍在」，
外加自检腿（种下缺陷片段必须报警、2D 口径的近似形必须被判别出来）。

**② 行为门＝平移对称性**（`tests/flow/test_3d_ab_nee_corner_symmetry.py`，3 腿）：全周期盒 +
与盒可整除的状态 ⇒ 平移对称性是**物理保证**；每个角格与它自己的**半盒平移孪生格**必须一致。
实测标定：

| 量 | 值 |
|---|---|
| 有守卫时角格-孪生格差（f32 地板） | **1.5e-08** |
| 角格非平衡（盖章会抹掉的量） | **1.1e-03** |
| 分离度 | **7.7e+04 ×** |

L1 容差 `1e-6`（高于地板 ~70×、低于信号 ~1000×）；L2 活性腿（角格非平衡必须 > 1e-4）；
L3 敏感性腿（一有壁面，对称性就该破——证明这条门不是恒真）。

**NU_LU 是标定出来的**：`NU_LU=0.08` 时剪切 6 步衰减到 0.007、非平衡掉到 2.6e-06，
**分离度只剩 29×** ⇒ 门不可信；降到 0.02 才拿到 7.7e4×。**信号与噪声地板不在一个数量级
内的门不是门。**

**种回验证**：把守卫的三面周期判断删掉（恢复无条件盖章）⇒ **L1 如期报 6.579e-03**，比容差
高四个数量级，与 L2 预测的「盖章抹掉 ~1.1e-03」一致；复原后两扇角点门 **10 passed**。

**建这扇门时我自己犯了一个几何错误并当场抓到**：初版拿**同一个固定格**去比全部 8 个角格，
且种子用半波长的正弦（对 +4 平移是**反对称**而非对称）⇒ 读出 1.4e-02 的假「不对称」。
正确写法是**每个角格各自 +N/2 取模的孪生格**，种子用波长 = N/2 的余弦。

### 2.10 ax 物种物性模型由静默丢弃改为响亮拒绝（本轮第三个「不静默降级」点）

`SharedIOMixin` 的物种 setter 形状是 `specie = self.species[...]; specie.<attr> = v`。
ax 的 `self.species` 是**一次性代理**列表（`_AxSpecieProxy`）⇒ 赋值落在被丢弃的对象上：
**调用干净返回，内核什么都没拿到**。实测（改前树）：

| 调用 | 改前行为 |
|---|---|
| `set_specie_diff_Schmidt("tar", 0.7)` | 静默返回，`sp__D == [0.0]` |
| `set_specie_capacity("tar", 1000, …)` | 静默返回 |
| `set_specie_NASA7("tar", …)` | 静默返回 |

`sp__D == 0` 不是中性态：物种随后以 `tau = 3·D·dt/dx² + 0.5 = 0.5` 弛豫，即 **ω = 2**，
而配置文件写的是 `Sc = 0.7`。这与仓内已登记的 `"cond"` 属性桥丢失、`conductivity_model`
开关丢失同类；而 **2D 早在 `tests/scalar/test_lbm2d_scalar_model_resolution.py` 就把
Schmidt 这条修过并加了门，ax 没跟上**——正是本轮要找的「某格式已有」。

**选择拒绝而非实现**，理由具体：ax 物种的标量层只消费 `sp__D` 一个属性，**没有物种粘度字段、
也没有 `set_specie_viscosity`** ⇒ Schmidt 的 `D = ν/Sc` 连 ν 都没有；补一个还会引入次序
风险（物种块与 `flowProperties.viscosity` 独立加载，正确的 D 取决于谁后跑）。

**零影响面可证**：`configs/` 里 `type: Schmidt` 与物种 `type: NASA7` **零命中**，所以这是把
「静默跑错」换成「加载期响亮报错」，不移动任何在役数字。**本轮又复核了一遍**（拒绝面扩到 5 个
之后）：扫全部 ax 配置（`axisym: true`）的 `chemicalProperties` 段，**零**使用物种级
`thermodynamic:` / `conductivity:` / `viscosity:`；唯一带物种级物性块的
`configs/compare_3d_pyrolysis.yaml` 是 `dimension: 3 / axisym: false` ⇒ 3D 配置，走 2D/3D
真正实现了的那条路。

门 `tests/axisym/test_ax_species_property_rejection.py`（6 腿）。**种回验证**：把三个 override
改名让共享实现重新接管 ⇒ **4 腿如期失败**（`DID NOT RAISE NotImplementedError`，含「拒绝后
`sp__D` 不得被改动」那条），复原后 6 passed。

（顺带记一条同类 wart：`set_specie_capacity_poly` / `set_specie_conductivity` 在 ax 上抛的是
`AttributeError`——**响亮但不是决定**，是方法摆位事故。本轮不动，登记。）

### 2.11 3D AA 死代码删除（位级中性，逐位证明）

审计说 3D 的 `_aa_source_terms`「显式 `h·ΔT·dt` 被同一步覆盖 + 反应速率每步算两遍」。读代码
确认它**整段都是死的**，已删（`_evolution.py` 的函数体 + `aa_step_scalar` 里的调用点）。

论证：`_step_aa()` 之后**无条件**跑 `aa_macro_recovery()`，而它的两条谓词
（`wall_mask<1 and solid<1` 与其补集）**恰好互补** ⇒ 每个格都被其中一遍覆盖；
`_aa_macro_point` 先把 `TS.dS/TF.dS` 清零（:709-710）、`aa_macro_solid` 先清 `TS.dS`（:664），
再用 F08 的 `analytic_exchange_heat` 重新订源。所以这里订的显式换热与固体辐射**在被消费前
就被覆盖**。

**但它不是双倍注入**：`update_dS` 是**赋值**语义（`common/_reaction_base.py:859`
`species[j].dS[i] = dS_local[j]`），第二次调用只是覆盖第一次 ⇒ 代价是**每格每步多算一遍反应
速率**，不是物理错误。（旧注释只把纯固体分支标成「死存储」，多孔分支被假定是活的——它同样死，
因为多孔格走 `_aa_macro_point`，那里也清零。）

**位级证据**：`_tmp/clamp3d/aa_deadcode_bitwise.py`（AA + 热 + 化学 + 多孔，60 步，
对 `rho / v / TF.S / TS.S / 3 个物种 / solid / rhos` 共 9 个场取 sha256）——
**删除前后 9 个摘要逐位相同**，且 wood 存量变化 **−90.9 %** ⇒ 化学腿确实活着，
「零差异」不是空命题。

### 2.14 2D checkpoint 补构型指纹（对齐 3D 与 ax）

3D（`_io.py:775` / `:893`）与 ax（`_io.py:2756`）都往存档里写两个**编译期**标记，2D 一个都没有：

- **`poro_model`** —— 选 `_flow.py` 的 `darcy_force` 与 SLBM 阻力里的 `ti.static` 分支。restart
  会话若配置没有 `porousMedia` 节，`load_porous_config` 早退 ⇒ `poro_model` 停在 SPHERICAL
  默认 ⇒ **静默把归档的 Darcy / Darcy-Forchheimer / Ergun 阻力换成球阻**（3D 的审计 S1）。
- **`species_form`** —— `concentration` 存 `g=S` 而 `mass_fraction` 存 `g=rho*Y`，**在同一批
  数组名下** ⇒ 跨形式 restart 会把每个种群按错误容量读回。

两者都无法从恢复回来的状态场推导。本轮按 3D 的既有策略移植：会话停在 SPHERICAL 默认（= 从未
派生）时**采信存档**；显式配置冲突时 **raise** 而非静默切换；无标记的旧存档仍可载入，但多孔那条
**改为警告**（原来完全静默）。

门 `tests/core/test_2d_checkpoint_fingerprint.py`（7 腿）。**为什么另起模块而不是并进
`test_checkpoint_restart.py`**：后者是本机 `%TEMP%` PermissionError 家族里的一员（setup 阶段
就挂、求解器根本没构造），把新门放进去等于在本机**永远跑不到**。新模块写 `_tmp/` 下的
工作区相对目录，7 腿全绿。

**审计另一条此时被证伪**：流动层审计称「2D 无密度地板」——**错**，2D 的三处宏量恢复
（`_flow.py:574/626/876`）都有 `ti.max(rho, EPS)`，与 3D/ax 一致。这一项不需要动。

### 2.13 第四枚陈旧门：R4 位级基线重锚（已修）

`tests/flow/test_r4_kernel_merge_bitwise.py` 的三条腿（`aa_bgk_mixed` / `et_bgk_mixed` /
`et_mrt_mixed`）在 **HEAD 上就红**——它存的 2D 流场「合并前基线」已经过期。**先归因再动手**：
把删掉的 `_aa_source_terms` 原样放回去，仍然红；在 `git archive HEAD` 纯净树上跑，**同样**红
（三重归因，第三重与本轮 9 场位级 A/B 一致）。

**差异量必须量出来再决定**：实测 `max|df| = 5.0e-16`（`f_comp`）、`8.9e-16`（`rho`）、
`3.3e-16`（`v`），float64，**相对 1.1e-15 … 2.6e-14 = 1–3 ulp**。夹具跑在
`default_fp=ti.f64` 的逐格核上、**无跨格归约** ⇒ 真正的核改动会移动 O(1e-2)，不可能是
O(1e-16)。这是 AGENTS 已登记的「LLVM 语句序列漂移」，不是物理差。旁证：失败集里包含
`et_*` 腿，而 ET 根本不碰 AA 标量路径。

该门自己的 docstring 已写明处理方式（、 各做过一次重锚，并注明
「不同平台 codegen 重排浮点就重新锚定」）。按这个先例把六个夹具全部重锚到当前树，并在
docstring 里记下锚点、实测 ulp 漂移与归因。

**重锚后仍是有齿的门**：把夹具里**一个** `rho` 值扰动 **1e-12** ⇒ 该腿如期报
`diverged from pre-merge baseline`；复原后 **6 passed**。⇒ 「重新锚定」没有把这扇门变成
恒真检查——它仍然是逐位回归探测器，只是不再被一个 1-ulp 过期的快照卡死。

**顺带又抓到一枚陈旧门**：`tests/flow/test_r4_kernel_merge_bitwise.py` 的 `aa_bgk_mixed` /
`et_bgk_mixed` / `et_mrt_mixed` 三条腿在 HEAD 上就红（`merged kernel diverged from pre-merge
baseline`），它存的「pre-merge 基线」已经过期——**ET 腿根本不碰 AA 代码却同样红**，这是旁证。
三重归因：①把删掉的 `_aa_source_terms` 原样放回去，`aa_bgk_mixed` **仍然**红；②在
`git archive HEAD` 纯净树上跑，**同样**红；③与本轮 9 场位级 A/B 的结论一致。
⇒ 这是第四枚需要处理的陈旧门（前三枚：`test_lbm2d_scalar_bc_audit` 的 B2 腿、
`test_lbm3d_conservation_gates` 的热 blob 腿、`test_dead_solver_calls`），
**本轮未修**（修它要重新生成 R4 合并的基线快照，属独立批次）。

### 2.12 把本轮的结论钉成常驻门（不变量，而不是散文）

散文会过期，AST 不会。本轮把两条结论做成全仓门：

**① 任何格式都不得再出现裸的四次方**（`tests/core/test_no_raw_fourth_power.py`，6 腿 / 0.88 s /
零 JIT）：扫 `src/LBM` 全树的可执行 AST，命中 `x ** 4` / `ti.pow(x, 4)` 即失败。理由是
`Trange` 是仿射映射 ⇒ 温度可以合法越带，而 f32 的 `T**4` 在 ~4e4 K 溢出 ⇒ 辐射源计算的是
**两个四次方之差** ⇒ `Inf − Inf = NaN`——这正是 3D 去钳位当初被卡住的那条路。自检腿种下
两种拼写 × 两种指数写法必须都被抓到；负向腿确认 `T**2`、`ti.pow(T,3)`、字符串里的 `x ** 4`
不误报。

**② ax 物种物性拒绝面补齐到 5 个**（`test_ax_species_property_rejection.py` 6 腿 → **8 腿**）：
`set_specie_capacity_poly` 与 `set_specie_conductivity` 此前在 ax 上是**缺失**（抛
`AttributeError: 'LBM2DAxialSolver' object has no attribute ...`）——响亮，但是**方法摆位事故**
不是决定：消息既不点格式也不给替代。现在与三个兄弟同款抛 `NotImplementedError`。零影响面
（无在役配置用这两个键），并把 2D 的对等腿补进 L2（2D 确实实现了全部 5 个）。
L3 的 `conductivity:` 扫描**故意不做**——该拼写在 `thermalPropertiesFluid/Solid` 下也出现，
那是 ax 支持的相物性，平铺正则会误伤支持项。

### 2.8 顺带修好一枚陈旧门

`tests/scalar/test_lbm2d_scalar_bc_audit.py::TestAATemperatureUpperClamp` 仍在断言**已退役**的 2D
钳位（HEAD 上 2 failed，`56edc3ba` 去钳时漏改）。不是代码回归，是门陈旧。已**反转极性**：AB 与
AA 两条腿现在都断言「越带不被钉住」——同一个跨模式分歧，换成正确的极性继续守。

---

## 3. 证据

### 3.1 canary（`configs/park_open_3d_fex`，历史 NaN@第 4 步）

短腿 50 步、长腿 1000 步，去钳位 + 判据修复后：

| 腿 | 读数 |
|---|---|
| 50 步 | 全有限；`wood`/`N2` 与改前差 ~2e-6 相对量（f32 累加噪声量级） |
| 1000 步 | 全有限；`u_max=0.01886`，`T_center=879 K`；**固相守恒 100.00 %（+0.0000）** |

> 如实登记两点：① 改前 50 步读数是 `solid drift −0.7462`，改后 `+0.0000`；这个差是
> 2e-6 相对量，**不能**当成「钳位在丢质量」的证据——f32 逐格累加就是这个量级，本轮未做逐位
> A/B，登记未归因。② 本腿 `wood` 基本未裂解（1 s @ 879 K 应几乎完全转化），这是该配置的既有
> 行为（改前 50 步同样如此），与本轮改动正交，登记为独立疑点。

### 3.2 新门 `tests/core/test_trange_linear_map_3d.py`（8 腿，默认道）

L1 状态场 == 分布零阶矩；L2 带下可表示（S<0）；L3 带上可表示（S>1）；L4 带内 no-op；
L5 AA + SLBM 两个流式同样性质；外加两枚零 JIT 的 AST 腿（**任一格式都不得再出现该钳位**）。

**有齿验证（重要，且抓到本轮自己的 bug）**：把 4 处钳位种回工作树后——

- L2/L3 如期失败（`S.max() = 1.0` 精确钉住）；
- **AST 门最初报绿**。原因是扫描器把两个 rail 都从 `min` 的实参上取，而那里只有一个是字面量
  （另一个是内层 `max` 调用）。**「门对自己比对」＝ 假绿**——仓规里反复出现的那一类。修法写在
  门自己的 docstring 里，并加了扫描器自检腿（两个 rail 朝向都要认）。

### 3.3 门按预期翻转的一枚

`tests/flow/test_lbm3d_conservation_gates.py::test_thermal_blob_total_enthalpy_conserved[AB]`
是 `strict-xfail`，理由原文写着「3D 待 radiation_surface 一致性 + rhos 除数修复落地后随
重解钳再转正」。机制消失后它 XPASS，`strict=True` 把 XPASS 报成 FAILED —— 这是**门在按设计
工作**，不是回归。已删掉 xfail 标记，单独复跑 = **1 passed**。

> 如实登记：该 docstring 里引用的对照组读数（TF AB **+6.325 %** 注入）是 ** 在带钳位
> 树上测的**，本轮未重测（要跑对照得回退工作树）。复现命令写在该 docstring 里。

### 3.4 静态道与回归

`compileall(src, tests)` EXIT=0；全仓 `ruff --isolated --select F821` All checks passed；
被改文件 `_gbk_print_scan.py` 逐个显式传参全 OK。

定向回归（默认道 + slow 道都标了道次）：

| 模块 | 读数 |
|---|---|
| `tests/scalar/test_trange_unclamp_2d3d.py` + `tests/core/test_trange_linear_map_2d.py` + `test_trange_band_guard.py` | **55 passed** |
| `tests/core/test_h8_fluid_radiation.py` + `test_radiation_surface_sv.py` | **27 passed** |
| `tests/core/test_trange_linear_map_3d.py`（新门） | **8 passed**（种回验证见 §3.2） |
| `test_radiation` + 2D/3D 守恒门 + `test_f08_exchange_stability`（slow 道） | **17 passed / 1 XPASS→转正** |
| ax 慢道物性/热压门（`test_ax_physical_units_scalar` / `test_ax_fluid_diffusivity_parity` / `test_ax_thermal_pressure_coupling`） | **18 passed / 1 xfailed** |
| ax smoke（`ax688_diag_surf_ofgasderived` 截到 50 步） | 全有限，核编译通过 |
| 全辐射族（`test_radiation` + `test_h8_fluid_radiation` + `test_radiation_surface_sv` + 新 parity 门，slow 道） | **37 passed** |

新门 `tests/core/test_fluid_radiation_surface_parity.py`（5 腿）的**有齿验证**：把 2D 消费点
种回读累积场后——L2 如期报「气相不动（800.0 → 800.0 K，解析降温 0.911 K）」，L3 的
`solid_share=4.0` 腿如期报「气相轨迹随固体累积场移动（796.48 vs 参照 800.0）」。复原后 5 passed。

（该门第一版把门限写成「降温 > 1 K」，被自己的物理打脸：解析降温只有 0.911 K。**门限写错和
门没牙是同一类错**——已改成「按解析降温的相对量判」，并加了一条「夹具太弱就不算数」的自检。）

全仓快道串行（`scripts/run_tests_serialized.py -m "not slow"`，逐模块子进程）**在终态树上跑完**：

> **PASS 125 / SKIP 113 / FAIL 21（total 259）**

对比上一轮同口径（中途树）的 **PASS 120 / SKIP 113 / FAIL 21（total 254）**：
**PASS 恰好 +5**（= 本轮新增的 5 个测试模块），**FAIL 模块清单逐字相同** ⇒ 在跨三个格式改动
~17 个文件之后**没有引入任何新的失败**。21 个失败仍是此前已逐个归因的那一组：

| 类别 | 模块数 | 归因 |
|---|---|---|
| `%TEMP%` 的 `tmp_path` PermissionError | 19 | **setup 阶段**就挂，求解器根本没被构造（AGENTS 已登记的本机现象），逐个复跑确认 |
| `test_dead_solver_calls` | 1 | **HEAD 隔离树对照**：同一扫描器读数相同（2 处 `TS_darcy_udf_np` 死调用）⇒ 先于本轮 |
| `test_merge_orphan_call_scan` | 1 | AGENTS 已登记的既有接缝；且它只在**已提交 ref** 上做合并模拟，本轮改动全未提交 ⇒ 结构上不可能由本轮引起 |
| `test_cad` | 1 | **在串行套件里挂死**（子进程 24 分钟 0 s CPU，需手动 kill；单跑 **3 passed**）。本轮第一次误判它是「慢」——修正判据：串行套件逐模块起短命子进程，**单个长驻进程 CPU 不涨才是挂死** |

「先在隔离树上复现同一次失败再判归因」这条规矩本轮又用了一次，而且是唯一分出真伪的手段——
21 个失败里只有 `test_dead_solver_calls` 是断言失败（不是环境错误），不跑隔离树就会误记成回归。

---

## 3.5 终态合并回归

**全仓快道终跑（真·终态树，含 2D 指纹与 R4 重锚）**：

> **PASS 125 / SKIP 114 / FAIL 21（total 260）**

与上一次全仓跑（PASS 125 / SKIP 113 / FAIL 21，total 259）对比：**PASS 不变、FAIL 不变、
失败模块清单逐字相同**，模块总数 +1（新指纹门是 `slow` 标记 ⇒ 在默认道计 SKIP 而非 PASS）。
⇒ 最后两轮改动（2D checkpoint 指纹、R4 基线重锚）**没有引入任何新失败**。

七扇新门 + 重锚后的 R4 门一次跑完：**51 passed**（21m35s）。
触到 checkpoint 的其余模块（本机可跑的那些）：`test_sparse_silent_errors` /
`test_solver_protocol` / 新指纹门 **26 passed**。

⚠ **`test_checkpoint_restart.py` 在本机根本跑不到**：15 errors / 0 failed——全部 ERROR 在
**setup 阶段**（`tmp_path` 的 `%TEMP%` PermissionError），测试体一行都没执行。而它恰恰是 2D
restart 往返腿的天然归属地——这正是新指纹门另起模块写 `_tmp/` 的原因（否则新门在本机
**永远跑不到**）。它的 2D 腿在本轮的验证覆盖 = 新指纹门 7 腿（含干净的 round-trip 腿）。

静态道：`compileall(src, tests, scripts)` EXIT=0、全仓 `ruff --select F821` 全绿、被改文件
GBK 扫描全 OK。改动面 **20 files / +708 / −175**。

## 4. 判定不做 / 登记接手（本轮）

| 项 | 为什么不做 | 接手条件 |
|---|---|---|
| **3D 不重算 `solid`**（2D 每步 3 次、ax 在核内从 `rhos` 重算，3D 只有初值） | 审计判这是被回退的深层原因，但它同时改 Darcy 孔隙率、壁面流送、TS 输运三族，3D 全量算例都要重标定；本轮用 §2.2 的消费端判据拿到同一效果而风险小一个量级 | 单独立项，带 `park_open_3d_fex` + 3D 孔隙腿全量重跑 |
| **3D Guo 容量梯度源后的零阶矩闭合**（2D/ax 有，3D 缺） | **审计此项判断有误，见 §4.1** | 若仍要做，只按 f32 卫生做，且别改热核结构 |
| **3D AB NEE 改 5 入流口径**（3D AA 与 2D AB 都只写入流，3D AB 重写全部 19） | 物理上确实更准确（14 个内部方向携带着对流通量，被平衡态差替换掉是 O(Δx) 数值扩散），但 审计把它判为「正确」且**无任何测试钉住**。本轮扫了在役配置的面类型：**20 个 3D 配置里 11 个用 `outlet_pressure`**，而 NEE 出口路径会经过那张面 ⇒ 影响面覆盖整个 park / pine-bed 家族，需要 45 000 步生产腿重标定 | 配「出口对流通量守恒」门 + 通道矩阵与生产腿全量重跑 |
| **3D 流送 `wall_mask` 门**（2D `_flow.py:420` 有，3D `_ab_fluid_streaming:1550` 只测 `solid[ip] < 1`） | **本轮实测证伪：把 2D 那道门加进 3D 后，质量漂移反而上升**，逐条数据见 §4.2 | 需要能真正隔离切角格质量收支的夹具（§4.2 写明了口径缺口） |
| **2D 无标量开放出口闭合**（3D/ax 有，2D 的 zeroGradient 面是零通量壁） | 这是**新功能**不是对齐，且 2D 明确设计成对开放面反弹（理由：直接丢槽会造出逐步质量汇） | 需要 2D 开口炉算例需求驱动 |
| **3D AA 死代码**（`_aa_source_terms` 的显式 `h·ΔT·dt` 被同一步覆盖，且每个 AA 步把反应速率评估跑两遍） | ✅ **本轮已做，见 §2.11（位级中性，9 个场摘要逐位相同）** | — |
| **2D/3D Arrhenius <300 K 平台** vs ax 下溢到零（ax 更准，但 ax 自己的 A/B 实测该平台在 D0 干燥上是 ×6.91 的承重项） | 两边都有实测支撑，是**模型选择**不是实现缺陷 | 需要新的对标数据裁决 |
| **Guo `F/2` 宏量半步进入 2D/3D**（ax 有，2D/3D 无） | 中风险：所有上报速度与所有抄 `v` 的 BC 都动 O(F/2)；仓库目前**没有**钉住上报速度约定的门 | 先补门再改 |

另有 3 项「ax 比 2D/3D 差」的方向（ax 静默忽略的 Schmidt 扩散系数、物种 NASA7/多项式热容在 ax
上 AttributeError）已登记，未在本轮改——它们需要先决定是「实现」还是「拒绝」，属产品决策。
**其中两项本轮已就地解决**：Schmidt 扩散系数与物种 NASA7/多项式热容现已在 ax 上**响亮拒绝**
（§2.10），`AttributeError` 那条也一并收进同一份契约（拒绝面从 3 个补到 5 个）。
**第三项（2D 无密度地板）在核对时被证伪**——2D 三处宏量恢复都有 `ti.max(rho, EPS)`，与 3D/ax 一致。

---

## 3.6 交付清单

**已落地 14 项**（A–L），**修好 4 枚陈旧门**，**证伪 3 条审计结论**，
**新增 7 扇常驻门**（合计 51 腿，合并跑全绿），改动面 **20 files / +708 / −175**。

七扇门里六扇做过**种回验证**（把缺陷种回工作树，确认门如期变红）；`test_no_raw_fourth_power`
用「种下两种拼写 × 两种指数写法」的**自检腿**替代（本轮的教训：AST 门必须自带牙齿证明）。

**仍未做的 4 项**都需要能跑 45 000 步生产腿做归档重标定，单轮预算装不下；它们的影响面已在 §4
逐条量化，其中 3 项我已用实测证明「不按审计动」比「按审计动」更安全。

---

## 4.1 更正：3D「Guo 容量梯度源后缺零阶矩闭合」不是物理漏项

流动层审计把这条列为 mass_fraction 物种路径的物理缺陷，定价为「3D 每步虚增
`dt·(1−ω/2)·Y·cs²∇R` 的气相质量」。**这个判断是错的**，理由是它把一阶矩当成了零阶矩：

被加进每个方向的项是 `(1−ω/2)·w_q·Y·(e_q·∇)`，其**零阶矩**为

```
Σ_q w_q (e_q · ∇) = (Σ_q w_q e_q) · ∇ = 0
```

对任何满足 `Σ w_q e_q = 0` 的速度集精确成立——D2Q5 与 D3Q7 都满足。审计引用的
`Σ_q w_q e_q (e_q·∇) = cs²∇R ≠ 0` 是**一阶矩**，量纲是动量通量，不是质量。

float32 下残余有多大，实测（`_tmp/clamp3d/zeroth_moment_check.py`，2000 次随机梯度、
|f32 求和| ÷ Σ|逐项| 的最坏比）：

| 格架 | ω=0.5 | ω=1.0 | ω=1.8 | ω=1.95 |
|---|---|---|---|---|
| D2Q5 | 4.83e-08 | 4.60e-08 | 5.39e-08 | 4.86e-08 |
| D3Q7 | 2.04e-08 | 2.07e-08 | 2.24e-08 | 2.21e-08 |

即 1–2 个 f32 ulp。2D 自己的注释写的就是这件事：「Preserve the prescribed zeroth moment
**despite f32 force/eq sums**」——它修的是舍入，不是物理。

**对后续会话的处置建议**：不要为此重构 3D 的逐方向内联 BGK 核（那是全仓最脆的一段，
已有 Win64 LLVM 段布局崩溃史）。真要做，只按 f32 卫生做，且要承认它相对同一文件里
被钳位吞掉的 43 % 注入汇是 6 个数量级的小量。

---

## 4.2 实测证伪：3D 流送目的地门缺 `wall_mask` 项**不是**可测的质量汇

审计的说法（登记为 UNVERIFIED）：3D 的 `_ab_fluid_streaming` 只判 `solid[ip] < 1`，
而 2D 判 `wall_mask[ip] < 1 and solid[ip] < 1`；PLIC 切角格（`wall_mask≥1, solid<1`）
在 3D 上**收**流场分布却从不**发**（碰撞门把它路由到 `_ab_solid_point`，而后者只动
`TS.G_comp`，不碰 `f_comp/F_comp`）⇒ 纯质量汇。

**本轮按「先问它是否读到了东西」实测，结果不支持这条**。夹具：12³ 周期盒 + 体驱，
内部 3×3×3 切角格块（`wall_mask=1, solid=0`），200 步，读 `Σρ`：

| 腿 | step 10 | step 50 | step 100 | step 200 |
|---|---|---|---|---|
| 切角格，**当前树**（无 `wall_mask` 门） | +0.0001 % | +0.0025 % | +0.0087 % | **+0.0272 %** |
| 切角格，**加上 2D 那道门** | +0.0001 % | +0.0027 % | +0.0104 % | **+0.0387 %** |
| **对照组：完全没有切角格** | +0.0002 % | +0.0030 % | +0.0116 % | **+0.0464 %** |

三条读数说明两件事：

1. **漂移与切角格无关**——对照组（一个切角格都没有）漂移**最大**（+0.0464 %）。夹具
   自身的背景漂移就压过任何切角格效应，我的探针一开始测到的「信号」全是仪器底噪。
   （这本身值得单独立项：**周期 + 体驱 + BGK 的 3D 底噪就是 +0.05 %/200 步**，而 3D 现有
   守恒门读到的正是这一量级。）
2. **加上那道门，漂移上升 0.012 个百分点**——方向与「补上一个质量汇」相反。

⇒ **不改**。在没有能隔离切角格质量收支的夹具之前，把 2D 的门抄进 3D 是拿一个未验证的
机制去改 `park_open_3d_fex` 这类用 `volumeFraction: true`（有切角格）的配置。

**口径缺口（接手项）**：要真正测这件事，夹具必须能把「切角格收进的量」与「它该发而没发的量」
分开记账——例如在切角格上直接读 `f_comp`/`F_comp` 的 19 个分量求和，与流体邻居流向它的量
对账；本轮的 `Σρ` 探针做不到，因为底噪比效应大一个量级。

工作树已复原（`_ab_fluid_streaming:1550` 仍是 `if self.solid[ip] < 1:`），
探针留在 `_tmp/clamp3d/wall_mask_stream_probe.py`（含对照组腿）。

---

## 5. 一句话教训

本轮唯一一次**假绿**出现在自己新写的门上（AST 扫描器对 4 处种回的钳位报绿），而不是出现在被测
物理上。补的写法是：门自带自检腿 + 种回验证，且把这段经过写进门的 docstring。