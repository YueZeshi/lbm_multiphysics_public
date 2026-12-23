# 物理推导（从源码注释外移的理论部分）

> 本目录是 `src/` 注释里**物理推导/测量否决/OPEN ITEM** 的归处。代码注释只保留最小契约
> （签名含义、`Do NOT` 禁令、防回归的关键测量数字），详细推导统一放这里，避免注释膨胀。
> 锚定方式：`见 docs/theory/README.md#<anchor>`。

---

## 1. 固相热扩散率 α_s（OF 守恒形式）

**结论**：`alpha_s = k / (cp * rhos_ref)`，其中 `rhos_ref` 是 IC 加载时冻结的 t=0 表观密度
（wood 630 kg/m³）。这是**本征常数**，与 OF 的 `(1-φ)` 抵消一致。

**OF 出处**：`volPyrolysis.C:163-228` 令 `composedK = K_*(1-φ)`、`rhoCp = rho*Cp*(1-φ)`，
两式相除抵消 `(1-φ)` ⇒ `alpha_s = K/(rho_int*Cp)` 与孔隙率无关。

**三种口径等价性**（选一种即可，不要混用）：
- 体相有效 k（Zuk Table 6: k=0.25 与 rho_app=630 配对；OF 的 K 已含 `(1-ε)`）：
  `k_int/(rho_m*cp) ≡ k_int*(1-ε)/(rho_app*cp)`
- 本仓采用「冻结表观密度」口径：`alpha_s = k/(cp*rhos_ref)`。

**已退役 / 否决的口径（勿回退）**：
1. **瞬时分母**（`alpha = k/(cp*rhos)`，`rhos` 随 FIX 存量下降）：
   炭化过程中 `rhos` 大幅下降，`alpha` 随之上漂一个量级，`sqrt(alpha*t)` 的增长使颗粒中心
   在算例末段提前「热薄」、跟随外壳温度——实测读数属于产生它的算例，见
   `docs/audit/`。这不是 OF 行为。
2. **矩阵密度** `rhos/solid`（对体相有效 k 双重计 `(1-ε)`）：同点 `alpha` 偏小 `1/solid` 倍
   （静默加倍固相阻力）。
3. **`TS_derived_k_solid_fraction` 缩放 k**：分母已是冻结 `rhos_ref`，alpha 已平；
   再按固相分数缩放 k 是双重计数（`alpha` 掉 `1/solid` 倍）。该键保留只为兼容
   老 config，退役条件 = 无 config 携带即删键。

**OPEN ITEM（未修，源验证、非 config 问题）**：OF 固相是守恒形式，除以局地储存后留下额外项
`+ alpha0 * grad[ln(1-φ)] · grad(T)`，本仓 `∂T/∂t = ∇·(alpha0·∇T)` 形式令 `(1-φ)` 恒等抵消，
**表达不了该项**。在炭化壳层（`1-φ` 很小）的工况下实测 OF 的径向传导阻力显著高于本仓
（读数属于该工况，见 `docs/audit/`）。
修复需固相扩散算子支持逐面容量（kernel 改动，非 config 旋钮）。方向与本仓「偏快」相反，不能当解释。

**`fluidCapacityVolumetric` 分母语义**：气相体积热容 `ε` 因子（`cp·ρ` vs `ε·ρ·cp`）；
`porosityEvolution: true` 是让 `φ` 活起来的唯一开关——它同时喂气相 α 的 `÷(1-solid)` 与气相容量的 `×(1-solid)`。

---

## 2. 流体热容的 LATTICE 口径（`_fluid_capacity_lattice`）

返回值是 `cp_f(T) [J/(kg·K)] × rho_lattice`，**无量纲归一化**（静止格 `rho=1`），
**不是** SI 体积热容 `J/(m³·K)`（后者需 `rho_phys = rho_lattice·P0/(R·T)`，气相侧刻意不读它）。
切勿「修正」调用方而除以单元格体积：那个因子随网格加密放大（`1/dx³`）。

`tol` 地板是**承重**的：弱可压格式允许 `rho` 略负，而此值是除数，近零值会变成伪物理爆裂。

双活调用方：LTNE 交换气相侧 + 气相反应热。另两个（birth-enthalpy 伴侣、派生流体 diffusivity
分母）读的是 `rho_phys`，不调此函数。

---

## 3. f32 舍入补偿（D2Q5 标量输运）

**测量**：D2Q5 权重在精确 f32 下**不求和到 1**：`w0=f32(2/6)=0.3333333433`，
`w1..4=f32(1/6)=0.1666666716`，精确和 = `1+2.98e-8`。碰撞从不对权重求和，而是对
`Heq_q = fl(A*w_q)` 求和 ⇒ 第 0 矩固定点 `sum(H_out) = A*(1+omega*2.98e-8)` 而非 `A`
（每步偏差正比于 `omega*2.98e-8`，系统性、随步数线性）。TS 快照每步把该余量导入体积账 ⇒
闭系库存按此速率线性漂移，其量级与径向算子 oracle 的原始残差同阶（去漂后才落到 f32 地板）。
将残量记入 `q0`（`H_collided[0] += (in_sum + r*dS) - col_sum`）
使 `sum(H_out)=in_sum+r*dS` 精确成立，余量永不进库存。

---

## 4. F_des 径向闭包 + 正性守卫（轴向标量）

**F_des 精确闭包**：`F_des = -d_lu·r_face·(S_local - S_nb) + u_face·r_face·phi_face`。
推导要点：
- 在 `{1, r, r²}` 剖面上精确；绝热 Bessel 特征模衰减到解析衰减率（旧的「0.88..0.99 算子」
  读数是 pre-units-fix 的，已撤回）。
- 轴链 (0,1) 同步交付是纯碰撞输出 `H1c_nb`，轴格越界 `q3` 反射回自身 `q1`（留家，下步经碰撞再入）。
  把反射 `q3` patch 进 replica 会双重计数，曾试过并**回退**（均匀场被显著高估、轴流通符号翻转）。
- 无 `r^alpha` 权重能替代：H=w·g 纯移实现 `d=2*alpha+1` 径向 Laplacian + 势项
  `(d-1)(d-3)/4r²`，仅在 `d∈{1,3}` 归零；纯柱算子任何 reweighting 都不可达。Flux-space booking 是唯一闭包。

**正性守卫**（funds bound）：`q3 -= delta, q0 += delta` 后两池均不得负 ⇒ `delta ∈ [-H0, H3]`。
该区间在任一池已负时为空，未守卫的 min/max 对会折到 `-H0` 且**符号翻转**，振幅 `r*w0*|S|`
而非物理 `gamma ~ dx*w*|S|`（外行 ~53×）。探针实测（均匀 sub-Trange 态、四面临绝热）：
未守卫在几十步内把温度推向负值，守卫后保持正；环体积加权库存两者皆守恒 ⇒ 伪径向泵，非能量泄漏。
负 S 因 线性映射裁决为**合法态**，故非 can't-happen。守卫去除符号翻转折迭，
不去除饱和语义（每端对自身池钳制，一端饱和则实现交换 ≠ F_des，库存被静默重写）。

---

## 5. 热解体积投影（`ab_inject_pyro_mass` 的配套投影）

**问题形态**：`ab_inject_pyro_mass` 把反应产气作为纯密度增量加进 post-streamed buffer
（`G_buffer[q] += r*drho*w_q`，因 `Σ e_k w_k = 0` 零动量）。动量场不知情 ⇒ 新生气体无速度，
弱可压压力载体须吸收全部不平衡 ⇒ 热腿过载（`rho_max` 冲高，热腿进入 NaN）。

**投影形态**（`demand="source"`）：每步解 `div(rho·∇phi)=d`，把 `du=∇phi` 写回 `G_buffer`
（Guo 二阶形）。一阶项 `Σ_q dG = 0` 精确成立 ⇒ 位移加速度**不加不减质量**。
- `d` = 本步注入体积（+ `rho*(1/T)DT/Dt` 当 `expansion=True`）。只本步气体（及升温气体）得速度，
  其余留给压力载体（它本就该干这个）。开放 z 面成 Dirichlet `phi=0`（注入体积须有出处离开）。
- `expansion` 进密度是**错账**：它会撤回局部气体却不给流场补位（实测读数属于产生它的算例，
  见 `docs/audit/`）。
- `mobility`（`basic.pyroVolumeProjectionMobility`）按局部 Darcy 容量 `1/(1+beta/2)` 缩放需求
  （drag 同款一步速度映射）；`poro` 关或 `coefDarcy=0` 时容量恒 1 ⇒ 非多孔腿构造上惰性。

**为何取代 T 校准**（`set_pyro_mass_tcalib`）：后者把密度增量乘 `T/T_ref` 让体积匹配 OF 的
`rho_g(T)`，但速度侧依旧错 ⇒ 热腿仍过载。投影直接取实际注入量，校准免费带进来。两者叠加重复计体积，
loader 拒绝该组合。

**幅度警告**：在构建它的算例里，修正量被容量构造性稀释——带 Darcy 阻力的格子只占很小一部分，
最快的那些格子 `coefDarcy=0` ⇒ 容量构造上为 1，因此改动只落在很小的量上。具体读数属于该算例
（见 `docs/audit/`）。复用该诊断前先看 `scripts/experiments/ax_expansion_drive_census.py`。
