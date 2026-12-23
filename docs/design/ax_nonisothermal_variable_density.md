# ax 非等温流：温度→流动该耦合什么，以及为什么不是 Boussinesq

Author: Sylvain (ZeshiYUE)

判决仪器（本文的量级与判决都来自这些仪器，不是推出来的）：

- `scripts/experiments/ax_thermal_flow_coupling_census.py` —— role×format 结构普查 + 实测腿
- `scripts/experiments/ax_nonisothermal_scales.py` —— 量级表（理想气体阶梯 / 散度账 / Gr-Re / 压强容量）
- `scripts/experiments/ax_mu_of_temperature_wiring.py` —— μ(T) 单点接线 + 常驻门
- 门：`tests/misc/test_ax_thermal_flow_coupling_census.py`（默认道）+ `tests/axisym/test_ax_mu_of_temperature.py`（slow 道）

---

## 1. 结构普查：ax strict 的流场对温度**没有通道**（接线前）

判定方法：同一夹具（均匀多孔、轴向体力、z 面周期、AB+BGK），200 步；温度场**预先给定并冻结**
（`TF_delay` / `TS_delay` 推到够不着），于是各腿之间唯一的差别就是「流体能不能读到 T」。六个彼此
无关的**状态**——T 均匀低 / T 均匀高 / T 径向斜坡 / `eos: compressible` / `eos: incompressible` /
声明 `type: sutherland`——给出**同一组 v/rho 哈希** ⇒ 不是「差异小于阈值」，是**没有通道**。

对照腿（仪器的牙）：同一夹具、`drho≠0` 且 `pyroMassSourceTCalib` armed vs OFF，`rho` 哈希与
`umax` 都随之改变 ⇒ **这套腿能看得见一条活通道**，所以上文的「全等」是判决而不是失明。

结构普查（AST，只算 Taichi 装饰的核/函数体，且区分「温度**值**」与 `self.temperature` 这类开关）：

| 角色 | ax | 2D | 3D | 证据 |
|---|---|---|---|---|
| 粘度/τ 读 T | **DEAD**（修复前） | LIVE | LIVE | `LBM2D/_flow.py` `viscosity` 读 `get_TF`；`LBM3D/_evolution.py` 同 |
| Darcy 阻力读 T | DEAD | DEAD | DEAD | 三格式的 β 都不带 T |
| 密度/EOS 旗标进流体 | **DEAD** | LIVE | LIVE | `LBM2D/_flow.py` `kinematic_viscosity` 读 `eos` |
| 产气源读 T | LIVE | LIVE | DEAD | `LBM_ax/_flow.py` `ab_inject_pyro_mass` 读 `TF_v_ref/TF_S` |
| 浮力 ρ(T)·g | DEAD | DEAD | DEAD | 全仓无 `gravity/buoyancy` 进流体核（DPM 颗粒力除外） |

普查自己的解析力被双向篡改探针验过（`tests/misc/test_ax_thermal_flow_coupling_census.py`）：删掉 `_mu_lu` 的温度读数 ⇒ ax 归
DEAD；往 `_acceleration` 里塞一条 `self.LBM.gravity` 读数 ⇒ 浮力格翻 LIVE。**DEAD 只有在能被
翻面时才是结论。**

## 2. 三个「单独算都对，一起算就不对」的成因

用户观察到的现象（流场、热场各自严格守恒，耦合起来不对）在代码里对应三件不同的事：

### 2.1 密度与压强确实是「解耦」的——而且解耦得不对

`rho = ΣG/r`（`_macro_local`）里没有任何 T；`p = c_s²ρ` 是**格子机械压强**，它只对
质量注入有反应。物理上低马赫非等温流的口径是**热力学压强近似均匀**（Zuk 2022 §5.6
实测 Δp/p₀ = 1.6e-4）而 ρ 随温度走：`ρ_g(T) = p₀/(R T)`。理想气体 N2 阶梯的量级表
（`ax_nonisothermal_scales.py`）：

```text
T[K]  rho_g[kg/m3]  mu[Pa.s]   nu[m2/s]   nu/declared  mu/mu305
 305      1.1188    1.794e-05  1.604e-05      1.07       1.000
 688      0.4960    3.365e-05  6.785e-05      4.52       1.876
 879      0.3882    3.975e-05  1.024e-04      6.83       2.215
```

⇒ 声明的 `viscosity: 1.5e-5` 是**冷 gas 的运动粘度**（比值 1.07 佐证），炉温下孔隙气的
ν 应是它的 4.5 倍、μ 是 1.88 倍。

### 2.2 温度 demanded 的密度变化，弱可压格子在原理上就承载不了

同一工具给的压强容量：

```text
lattice c = cs_lu*dx/dt = 0.115 m/s ;  isothermal physical c = sqrt(RT) = 452.0 m/s
capacity ratio (c_phys/c_lat)^2 = 1.532e+07
reference dp/p = 1.6e-4  =>  格子上需要 drho/rho = 2.45e+03（弱可压只容 ~1e-2）
温度本身要求 drho/rho = 0.557（305->688 K）
```

这解释了「高 Darcy 压强载体饱和」那类 NaN 结案：**不是参数没调好，是载体选错了**。
要让 ρ 直接跟 1/T 走，就等于要求 Ma ~ 1 的格子去承载热力学密度变化。
⇒ 正解不是「把 T 塞进 `rho`」，而是把密度**分成两份**：

- `ρ₀(T) = p₀/(R T)` —— 热力学部分，随 T 走，**不进**分布场；
- `ρ'` —— 机械涨落，就是现在的格子 ρ，幅度始终 ≪ 1。

这正是低马赫变密度格式的标准构造（Chin 1997；Töbias et al. 1997；Yoon et al. 2005），
不是本仓的权宜。

### 2.3 Boussinesq 是这份分裂的一阶截断，而这里的展开参数不小

Boussinesq = 「ρ 只在体力项里随 T 变，其余一切（连续性 ∇·u=0、ν、容量）取常数」。
量级表给的判据（两个炉温档）：

| 项 | 688 K 档 | 879 K 档 | 判据 |
|---|---|---|---|
| Δρ/ρ（305→炉温） | **0.557** | 0.653 | Boussinesq 要求 ≪ 1（经验上 <0.05） |
| 环隙 Re（U=0.01 m/s，L=40.3 mm） | 5.94 | 3.94 | — |
| Gr（ΔT=100 K） | 2.03e4 | 6.97e3 | — |
| **Gr/Re²** | **575** | **450** | ≫ 1 ⇒ 若开浮力，浮力主导 |

⇒ 两个结论必须分开说：**「需不需要 Boussinesq」= 不需要**（它的两个假设在这里都破：
密度变化 0.56 不是小量，而 ∇·u=0 恰好抹掉的正是我们要补的膨胀/产气散度）；
**「需不需要浮力」= 需要判**，但要用**全变密度形式** `ρ₀(T) g`，不是 `−ρ₀β(T−T₀)g`。

**基准侧的证据（决定这件事的优先级）**：Zuk 2022 的动量方程 (2d) 含 `−ρ_f⟨g⟩`，
`constant/` 里有重力矢量字典；但 §5.5 macro-TGA 的流场叙述是「**忽略重力时**流场来自两因：
反应器 imposed flow + 介质挥发 induced flow」（zuk2022.txt:1693-1700，Fig.11 的图注只描述
球内径向外排与绕球层流，无环流）。⇒ **OF 的 macro 腿大概率没开浮力**；我们若开浮力会
**偏离 OF、靠近实验**。这是一次模型类变更（改的是「我们和基准共同缺什么」），
必须由用户裁定，不在本轮范围。另：OF 明确说「用 688 K 算例标定 h_conv 后固定」，
即基准侧的气侧表面换热是**拟合系数**（Zuk h_conv=2 vs Park 实测 20 W/m²K）——这条与变密度
耦合是两件事，别混在一个旋钮里追。

## 3. 五个接入点：该耦合什么，各自量级，现状

| # | 接入点 | 物理式 | 量级 | 现状 |
|---|---|---|---|---|
| C1 | 阻力率 / 碰撞弛豫 | ν(T)=μ(T)/ρ₀(T)，β=ε ν D_c | μ ×1.88 ⇒ 孔隙吹出（transpiration）快 1.88 倍；ν ×4.5 ⇒ ω 偏 | **已修复**（μ(T) 单点接线） |
| C2 | 气相体积容量与 α | α=κ/(ρ₀ c_p)，源项换算 `Q/(ρ₀c_p)` | κ_eff 已把 T/305 折进多项式，残差 = 常数 ρ_ref ≈ 1.1 ⇒ **约 12%** | 已知口径，未改（见 §7） |
| C3 | 热膨胀散度 | `∇·u = ṁ/ρ₀ − (1/ρ₀)Dρ₀/Dt` 的后半项 | 按本节末的公式估算，只到 imposed 流量的几个百分点；产气项是它的数倍 | **未实现**；**不是**温度偏差的一阶来源 |
| C4 | 浮力 | `ρ₀(T) g`（不是 Boussinesq 线性化） | Gr/Re² ~ 450–1150，Ra ~ 1.2–1.4e4 | **未实现**；基准侧大概率也没有 ⇒ 用户裁定项。实现约束：`ext_f` 是 `shape=` 全局向量，装不下逐格 `ρ₀(T)g`，做 C4 要先给体力开一场 |
| C5 | 标量平流的速度口径 | 孔隙气作热载体的速度 = 表观（Darcy）速度 ÷ ε | ε 0.4→0.84 时倍数从 2.5 走到 1.2 | **未实现**（此前台账登记的下一刀）；与 C1 是**不同旋钮**，见 §6 |

C3 的估法（写成公式，免得下次当定律抄）：`Q_exp = V_void · ln(T₁/T₀) / τ_heat`，`V_void` =
管容积 − 球体积；`τ_heat` 从归档采样的中心温度序列量出。产气项用 `wood.S` 的 global integral
峰值 10 s 割线（× 折气系数）÷ `ρ_g(炉温)`。按此估算，热膨胀只到 imposed 流量的几个百分点，
而产气项是它的数倍 ⇒ **这是「热膨胀不是主嫌疑」的判决依据**，也推翻了动手前先验的猜测。
逐项读数见 `docs/devlog/2026-10/2026-10-02.md`。

## 4. 落地：C1 的 μ(T) 单点接线

缺陷本体不是「少了个物理」而是**「声明了却不生效」**：`flowProperties.viscosity: {type:
sutherland}` 在 ax 上只写 `viscosity_model`，而 loader 的 sutherland 分支**从不调**
`set_viscosity` ⇒ 流体位点继续直读标量 `LBM.visco`，整场按构造默认 **1/6 LU** 跑，
无任何警告。同一角色在 2D/3D 是活的。⇒ 台账 A9 族（键写了不生效）× 「一个 visco 符号
四套 ω」族的交集。

修法 = 单点访问器 `AxialFlowSolver._mu_lu(i, j)`（与 2D / 3D 同式），流体位点全部改读它；
MRT（率集在宿主侧按标量 visco 烤死）与 SLBM（τ 读标量）**显式拒绝**，不静默回退；无温度模块
也拒绝（μ(T) 没有 T 可读）。
宿主侧两道咨询改吃**带内最坏值**而不是参考值：`_porous_velocity_scale` /
`_warn_porous_advective_window` 取 ν_min（Re_adv 最大 = 保守侧），`_reference_runtime_dlu` 的
PRANDTL 分支取 ν_max（d_lu 最大 = 保守侧）。

判据（`tests/axisym/test_ax_mu_of_temperature.py`，slow 道；另有默认道的仪器门
`tests/misc/test_ax_thermal_flow_coupling_census.py`）：

0. **核内直读**：`scripts/experiments/ax_mu_lu_kernel_probe.py` 把 `_mu_lu` 的值直接取出来，
   同时打印 `visco` 仍是构造默认 **1/6** —— 这是单位链的**直接**一半。
1. **单位链的行为那一半 + 它的标定**：同夹具 CONSTANT vs SUTHERLAND-at-T₀ 用**环加权通量**
   `Σ2πr·u/Σ2πr` 比（相对 **1e-3**），并由 `test_flux_metric_gain_and_ulp_floor` 在腿内
   **自己量出**两个数：
   * 增益 —— ν 故意加一个小量 δ ⇒ 通量必须按 `1/(1+δ)` 动（容差 5e-3）；
   * **地板** —— ν 只差**一个 f32 ulp** 就已让 `u_max` 与环加权通量动到 1e-4 量级
     （放大上千倍），且方向**非单调**（+1 ulp 使 u_max 升，+1e-3 反而使它降）⇒ 在 ulp
     尺度上这条轨迹不再是 ν 的光滑函数。所以 1e-4 级阈值会把**正确**的接线判红——红的是
     口径不是代码。容差必须落在地板之上（1e-3 量级），且腿内自标定必须证明地板仍 ≥10×，
     否则同一次改动里要求收紧阈值。
2. **温度响应**（闭式预言）：同夹具两档 T 的 Darcy 端速比 = `μ(T_hi)/μ(T_lo)`（Sutherland
   闭式），容 2%；普查台面独立复现同一闭式。
1b. **换算因子跨网格**（`test_mu_conversion_is_model_invariant_across_grids`）：
   两网格的 `dt/dx²` 不同、都把 ν_lu 锚在同一个值。原写「同 ν_lu 必同流」⇒ 红，追下去发现
   **CONSTANT 模型给出同样的偏差**（A42，既有，见 §7）⇒ 判据改成**模型间差分**
   （Sutherland 与 constant 的跨网格比值必须相等，容 1e-3）：它仍然隔离 `_mu_lu` 的换算因子
   （漏乘/多乘 dt/dx² 会把两模型的比值拉开），但不把 A42 用一个放宽的阈值抹掉。
3. **归档惰性**：CONSTANT 下两档 T 的 rho/v/G_buffer **逐位**相等（= §1 的 null 结果，
   现在升为回归门）。
4. **结构惰性**：SUTHERLAND 下把 `visco` 投毒成 1/6 或 0.5 ⇒ v 场**逐位**不动
   （死分支根本不 trace 它）；这条在修复前必红（那时它真的在驱动整场）。
5. **拒绝矩阵**：MRT / SLBM / 无温度模块 / As·Ts 非法值全部 `ValueError`；
   config 入口（`load_flow_properties`）与脚本入口给同一速度（1e-6）。

位级证据：`ax_bitwise_ab.py` 双树（`git archive HEAD src scripts` 隔离树 vs 工作树，两腿各自
核验 `LBM.__file__`）——腿集必须覆盖**被改写到的每个分支**：`thermal only` / `chem, zero rate` /
`chem, burning` / `poro darcy` / `poro+chem burning` / `AA thermal`。后三条尤其不能省：它们对应
此前**根本没有被编译**的分支（`isPoro` 从未 True、streaming 恒 AB），即 β 行与 AA 那一段此前
无位级覆盖。每条腿带 liveness（umax 非零且有限）后，双树 SHA 全等才算判据。
附带的仪器修复：该脚本末行原写 `⇒`，在**全部计算跑完之后**抛 UnicodeEncodeError 把
liveness 段吞掉（GBK 门只扫显式传入的文件）——仪器必须显式传参。

## 5. 单旋钮 A/B：μ(T) 对温度梯子的贡献

从同一基准配置派生两腿，**只差 `viscosity` 一个块**（生成器 `--check` 逐行验过差异面限于
name / endTime / 输出目录 / viscosity），且两腿在冷参考点**锚在同一个 ν_lu**：两腿起步同一
粘度，只在气体变热之后分道——这是「μ(T) 到底值多少」的干净测法。

**判决：μ(T) 不是这面旗级腿的热学杠杆。** 温度梯子上的偏差在数 K 量级，远小于该腿要解释的
壳面亏空；一阶归因仍不在粘度。且**这条 A/B 在原理上无法否证 C5（标量输运速度口径）**：
孔隙流是**质量源驱动**的，速度由连续性 `ṁ/ρ/A` 定，μ 只改所需的压降 ⇒ 改 μ 几乎不改平流
速度。这也是为什么 `vmax` 的残余偏差不该被读成「μ(T) 让流更强」——它是压力/密度场的再分配，
不是阻力口径的变化，需单独归因腿才能引用。读数（探针阶梯与物料侧差值）见
`docs/devlog/2026-10/2026-10-02.md`。

## 6. 与另一支台账的接合点（同一问题的两半）

- **浮力量级两方独立同向**：两支独立估算给出同一 Ra 量级；两方都判「基准侧无重力」（它引
  OF 自己的话，本文从 §5.5 的「忽略重力时流场来自两因」+ Fig.11 无环流反推）。
  ⇒ **C4 是模型类变更，归用户裁定**。实现约束（两方一致）：`ext_f` 是 `shape=` 全局向量，
  装不下逐格 `ρ₀(T)·g` ⇒ 做 C4 必须先给体力开一场。
- **C5 = 多孔区标量输运所携带的速度口径**（`v_raw` 是 Darcy 过滤后的表观速度，孔隙气作为
  热载体的真实速度还要 ÷ε）。本文把它列为 C5，并给出与 C1 的分工：**C1 改阻力，C5 改平流
  载体的速度口径**；§5 的实测说明「用 μ(T) 去顶 C5」是无效的（源驱动流动度对 μ 不敏感），
  所以 C5 必须直接动 `step_ab_scalar_sources` 里传给 D2Q5 平流的速度，而那是要走位级 A/B +
  重归档的内核改动。
- 本文 C2/C3 与该台账无关亦不冲突：C2 是容量基准偏差，C3 不是一阶来源。

## 7. 未做（登记，含归属）

- **C2 的容量基准偏差**：κ_eff 多项式把 `ρ=1` 当成 1 kg/m³，而冷端 `ρ_g` 约为 1.1 kg/m³。
  正解 = 让 κ_eff 或 ρ 口径显式声明密度基准，别再用「折进多项式」的隐式约定
  （与 #13 气侧 κ 口径同案）。
- **C3 膨胀散度**：按 §3 的排序在 C1 之后；实现方式是给 `ab_inject_pyro_mass` 加一条同源项
  `ΔG = r·w9·[−ρ₀ (1/T)DT/Dt]`，或（更正确）改走不可压/投影格式 —— 后者就是 AGENTS 挂账的
  incompressible 开发（用户判「不着急」）。
- **C4 浮力**：模型类变更，需用户裁定（§2.3 的基准侧证据）。
- **h_conv 口径**：Zuk 2 vs Park 20 W/m²K；与耦合无关，属忠实参数队列（P4/P1b）。
- **EOS 旗标的诚实化**：修复后 ax 的 `eos` 仍**不被任何流体核读**（本轮只接了 μ(T)，
  没接状态方程）。部分配置显式声明 `compressible`，注释里已写明惰性；加载期告警与
  「声明即生效」的门仍未建 ⇒ 与 A8/A40 同族的记载风险仍在。
- **C5 标量平流速度口径（可执行判据）**：`step_ab_scalar_sources` 把 `v_raw`（Darcy 表观
  速度）交给 D2Q5 平流；孔隙气作为热载体的真实速度还应 ÷ε。若要实现，必须**默认 OFF**
  （归档数字不动），且验收阶梯先验可达成性：
  ① 纯平流夹具（静止固体、给定常表观速度、标量 blob）⇒ 质心漂移速度必须 = `u_apparent/ε`
  （解析 oracle 型 (a)，倍数 1/ε 已知）；② OFF 腿位级不变（`ax_bitwise_ab.py` 的全腿，
  含 poro/AA 分支）；③ 均匀场不动点与 `Σ r·φ` 守恒不被破坏
  （`test_ax_scalar_closure_operator` / `test_ax_species_transport_conservation`，slow 道）；
  ④ 旗级配对 A/B：只开这一个旋钮，读 §5 那套梯子 —— **预期它才是动温度梯子的那一刀**
  （§5 已证 μ(T) 不动它）。
  注意这条与 C1 的分工：C1 改阻力，速度由连续性定；C5 直接改平流进 D2Q5 的那个速度。
- **A42：ax 流体不是格尺度不变的（既有，机理未定位）**。两网格同 ν_lu、同 LU 体力 / 同 LU
  Darcy、`r_lu` 一致，只改 `dt/dx²` ⇒ 环加权通量、`u_max`、平均密度漂移都不一致。
  **CONSTANT 与 SUTHERLAND 的比值到 1e-4 相同** ⇒ 不是 μ(T) 接线带来的，是接线把它照出来。
  台面 `scripts/experiments/ax_lattice_scale_invariance_probe.py`；判据改为模型间差分
  （`test_mu_conversion_is_model_invariant_across_grids`），既有缺陷不做掩盖。
  下一轮入口：先确认哪个物理 dx/dt 进了流体（`_geq` 的 r 因子 / `_source` 的 1/r_lu /
  NEES 的 `rw = r+dx` 都已核对为 lattice-invariant ⇒ 嫌疑在未列出的地方），
  并按 AGENTS 既有先例补一枚「dx/dt 任意缩放 ⇒ 剖面逐位/相对 1e-6」的常驻门。
- **μ(T) 在负温区的暴露（三格式共有，非本轮引入）**：Sutherland 分支直接吃
  `TF_v_ref + S·TF_v_scale`，而 Trange 是线性映射、允许外推出 T<0 的冷瓣
  ⇒ `T**1.5` 在该区给 NaN。2D/3D 同形同暴露，本轮**照抄不加 ax 私有钳位**以免第四套口径；
  登记为共享暴露：正解是三格式统一的加载期守卫（`_check_chemistry_T_domain` 的同族，
  管到粘度入口），不是内核里的 min/max。
- **旗级 A/B 里 `vmax` 的残余偏差未归因**。引用它之前需要一条单独的压力/密度再分配归因腿；
  本轮只登记不解释。

---

## 8. 续：`_rho_phys` 口径疑点与开发立项（新文档，指向）

用户提出「格子密度不是物理密度、压强不能直接由密度换算」的质疑，
由此单独出一份台账与开发立项书：**`docs/design/ax_idealgas_density_pressure_ledger.md`**。
它只记本轮**新查出来**的内容，不重复本文的 C1–C5，但与之直接接合：

- **新增一条待判定疑点**：`pyro_lattice_increment = drho_phys / _rho_phys`，而
  `_rho_phys = rho_L*P0/(R*T_local)`；由 `rho_g = rho_0(T)*rho_L` 的守恒推导，
  质量源应是 `mdot/rho_0(T)`（只除温度那一份）⇒ 当前实现**多除了一次 `rho_L`**
  （该因子在 canonical 腿上并不等于 1 ⇒ 产气源有同量级偏差）。
  **该文档自陈这是推导级发现、未判定**，判决台 = 其 §7 的 E1 实验（同一产气速率下
  让场里出现两个不同 `rho_L` 水平，看注入质量是否随 `rho_L` 变）。
- **同一函数的两个消费者担当不同物理角色**：注入核把它当**格子密度增量（质量）**，
  投影需求核把它当**体积散度需求**；只有 `rho_L ≡ 1` 时两者才该共用同一个换算。
  与本文 §7 的 C3 接合：`pyroVolumeExpansion` 就是投影核内那个热膨胀分支。
- **记录了三个开发前判据**（等温产气质量闭合 / 无反应加热的开放膨胀 / 多孔产气稳态），
  顺序是「先建测量能力，再改物理」——与
  `ax_flow_thermal_correctness_derivation_2026-10.md` §6 的排序教训同源。
- **本文 C5 的排序被它下调**：C5 直接吃产气流场的产物，故排在 E1–E3 之后。
- 附带勘误：`_rho_phys` 的 docstring 自称「today that is exactly one site」，但
  `LBM_ax/_step_sources.py` 还有一个 opt-in 站点
  （`_fluid_diff_density_basis_physical`，即本文 C2 的旋钮）⇒ docstring 待修。
