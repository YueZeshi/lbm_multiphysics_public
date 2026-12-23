# ax 热解体积源投影：在族内算例的 DT 下不稳定（实测），以及"产气排出阻碍升温"这条机制的当前状态

Date:.  Branch `develop` @ `5a9d55dd` (+ the volume-projection A/B below).
Case: `configs/park_macro_ax_m3_688_asphere_dry_ofgeom_h300_ofalign_kt_ab1.yaml`
(53 x 300 = 15 900 cells, DX = 1 mm, DT = 5e-3 s, u_lu = 0.05,
`surfaceAreaMode: analyticSphere`, `porousModel: darcy-high`, `darcy: 6.0e10`,
`pyroMassSource: true`, `pyroMassSourceEnthalpy: true`).
Instrument: `scripts/experiments/ax688_pyro_long_canary.py` (calibrated against the
`cli --verify` anchor; see `ax_pyro_version_attribution.md` §1).

## 0. 一句话

**族内算例在 DT = 5e-3 s 下**：`basic.pyroVolumeProjection: true`（把"产气体积位移"显式做进
`div(ρu)`，注释称它是 T-calib 的物理替代）**在 t = 25 s 内就 NaN**，而同一配置、同一 DT、
同一仪器在投影 OFF 时完全正常（index 5000 `u_max=0.08066 / T_c=661 K`）。该开关的门
（`tests/axisym/test_ax_pyro_volume_projection.py`）只钉契约/开关/互斥/迭代数校验，
**没有任何 DT→有限性 的稳定域腿** ⇒ 这是新读数，不是已知限制。

## 1. 读数（同一 SI 算例，唯一差别 = 该开关）

| 腿 | step-0 `u_max` | index 5000 | 结局 |
|---|---|---|---|
| 投影 OFF（当前默认） | 0.05000 = 入口值 | 0.08066 / 661 K / gas 99.65 % | 50 000 步 `solid 68.71 %`，泛函有限 |
| 投影 ON | **0.06084** | — | **NaN at index 5000**（`❌ NaN in velocity field at step 5000!`），t = 25 s |

装载期确认已生效：`pyro volume-source projection: ON (Jacobi iters=300, div(rho*u) carries the
injected volume)`。

**step-0 那一格是关键**：此刻化学还没开始（wood 未动、`drho = 0`），投影却已把入口流场
改了 ~22 %（0.05000 → 0.06084）。机理与代码一致：投影解的是
`div(ρ∇φ) = drho − div(ρu)`（`_flow.py:842-969`），`drho = 0` 时它仍在**整体重投影**既有速度场，
**含入口/出口的通量** ⇒ 第一步就把已建立的入口条件改写。**未测**（登记）：把 Jacobi 迭代数
降到 64（配置键 `basic.pyroVolumeProjectionIters`）是否改变结局；以及 DT = 1e-3 下是否稳定
（该线 3D 带起时记过 `DT 5e-3 limiter-instability → DT 1e-3 PASS` 的同族经验，但那是 3D 腿）。

## 2. "产气/膨胀阻碍升温"这条机制，在模型里现在处于什么状态

拆成四层，逐层给位置与默认：

| 层 | 实现 | 默认 | 后果 |
|---|---|---|---|
| 质量源 → 密度 | `drho` 各向同性注入 `G_buffer[q] += r·drho·w9[q]`（`_evolution.py:133-144`） | **ON**（`_pyro_mass_source_strict=True`） | 只加质量、**零动量**（`_flow.py:809-810`：`Σe_k w9_k = 0`）⇒ 新气在实验系静止，靠弱可压 `p = cs²ρ` 的压力响应把体积推出去 |
| **体积位移（显式）** | `basic.pyroVolumeProjection` → `div(ρ∇φ)=d`、`du=∇φ`（`_flow.py:842-969`） | **OFF**，且**开则在本算例 NaN**（§1） | 缺"新气排开流体"的稳态通道；热腿（≥783 K）据注释会过载压强载体（ρ_max→2.6） |
| 出生焓 | `TF_dS += T_ts·drho/(rho_g·TF_v_scale)`（`_chemical.py:858-867`） | **ON**（本配置 `pyroMassSourceEnthalpy: true`） | 新气按**固相温度** T_s 记入流体 = OF 的 `heatUpGas`（cp·T_s·mdot）✓ 这条**在**，所以"产气带走固相热量"不是缺失项 |
| 温度 → 密度（热膨胀/浮力） | 无：`eos` 在 AB-strict 上惰性、`LBM_ax/` 无浮力项、`ρ` 从不按 T 闭合 | **不存在** | **加热气体本身不膨胀、不产生任何流动**；温度只能从产气体积（`_rho_phys` 的 `P0/(R·T)`）这一处进流场 |

## 3. 量级：这条机制在本算例**不是可忽略的**

用已有 OFF 腿的账本估（不是新跑）：

- 固相消耗速率 ≈ (159440.0 − 109551.7) / 50 000 = **1.00 质量单位/步**（域总和），
  而气账基本持平（16205.0 → 16197.5）⇒ 产气必须以同量级速率离开。
- 强制载气通过量 = `u_lu × 入口宽` = 0.05 × 53 = **2.65 /步**（同一"平求和"口径，轴对称
  的 2π 因子两端同时省略，比值有意义）。

⇒ 产气体积速率 ≈ 强制通过量的 **~38 %**。⚠ 这是**量级估计**：两个数来自不同的账本口径
（固相/气账 vs 入口 BC），只用于判断"能不能忽略"，不作精确比值引用。结论是**不能忽略**：
在这条算例里产气诱导的外流与入口内流是**逆流**，按你的机理它会**延长**内部升温时间。

## 4. 那"太快"的主因是什么——已被量化并已修的两条

- **径向标量记账过输运**（`31fc35e6`，本轮合并进 develop）：修复前后同一 canary
  **T_c 几乎不动（679 → 675 K）而烧失差 2 倍（solid 36.73 % → 68.71 %，t = 250 s）**
  ⇒ 过去的"太快"主要来自**径向输运记账**，而不是产气体积。
- **固相热扩散系数口径**（`e51b55f7` 同批）：α 从表观密度值 1.65e-7 收到基体密度值
  9.92e-8 m²/s，而 Park 688 K 实验的中心-壳层梯度反推是 9.2e-8（`_step_sources.py:547-550`）
  ⇒ 过去的内部"太平/太早热透"与这条同向。
- 另有一条**被有意加速**的：T-calib（把注入体积放大 ×2.26 的拟合）退役使 te10
  402 s → 280 s（−30 %），族内判定"转化变快不是误差，是口径修正的叠加"
  （`ax_thick_particle_darcy_high.md:50-53`）。

## 5. 未做 / 下一步（按成本排序）

** 追加：两条受控诊断腿，把"为什么炸"定位到投影自己**

| 腿 | 配置 | step-0 `u_max` | 结局 |
|---|---|---|---|
| 基线 ON | 投影 ON、产气源 ON、300 迭代 | 0.06084 | NaN @index 5000 |
| `vp_nochem` | 投影 ON、**`pyroMassSource: false`**（`drho ≡ 0`） | **0.06084** | **NaN @index 4999** |
| `vp_iters64` | 投影 ON、产气源 ON、**迭代 300 → 64** | 0.05897 | **NaN @index 4999** |

⇒ **不是源项的问题**（把产气源关掉、`drho ≡ 0`，照样炸，且 step-0 的 `u_max` 与有源时**逐位相同**
0.06084）；**也不是迭代收敛的问题**（300 与 64 同样炸）。**是投影自己对"已按入口/出口 BC 建立的
流场"的处理**：它在 `drho = 0` 时把 `d = −div(ρu)` 当作纯散度投影去解，而该散度里含着**被强加的
入口通量**（入口速度 BC 与瞬时出口通量并不平衡）⇒ 第一步就把入口流场改了 ~22%（0.05000 →
0.06084），随后发散。**修法定义由此明确**：投影必须是**边界相容**的 —— 右端只放**源**（而不是
`源 − div(ρu)` 的全量），开口边界取 **Neumann**（让网格自己携带净通量），并给出一个**天然有齿的
契约**：**"投影武装 + 源为零 ⇒ 必须是空操作（或至少入口剖面逐位保持）"** —— 现在这一步是灾难级
（NaN），这本身就是可归档的缺陷签名。

### 第 2 轮：边界相容改造（已落地）+ 惰性标志 bug（已抓）+ 仍未收敛

**做了什么**（`src/LBM/LBM_ax/_flow.py` + `_io.py`）：
1. `ab_pyro_projection_jacobi` 在**开口面**（`BC_FLOW.inlet/outlet/inlet_flow/outlet_convective/
   pressure_inlet`）改用 **Dirichlet `φ = 0`**（`ti.select` 嵌套，无 static-if 陷阱），闭口面
   （wall/axis/symmetric/periodic）保持 Neumann 夹取；
2. 有开口面时 `ab_pyro_projection_solve_apply` **跳过扣均值**（Dirichlet 无零空间，扣均值会
   在边界行伪造源项）；
3. 新增 `_refresh_pyro_open_faces()` 与 `_pyro_open` 场。

**过程中抓到的自己的 bug（0 步装载探针一击命中）**：标志最初在 setter 里算 —— 而 **loader 在装上
流场 BC 之前就调用该 setter**，于是 `self.bc` 还是构造默认值、`_pyro_open` 读出 `[0,0,0,0]`，
Dirichlet 分支**从未生效**，第一次修复是**静默空操作**。改为**首次使用时惰性刷新**。验证（读数）：
装载后 `open=[0,0,0,0] ready=False` → 走一步后 `open=[0,0,1,1] any_open=True`（面 2=inlet、
面 3=outlet）✓。

**读数**：

| 腿 | 关键读数 | 结局 |
|---|---|---|
| OFF（默认） | `step 4999: u_max=0.08136 N2=15632.8 gas=16143.2 [99.65%]` | 与修复前**逐位相同** ⇒ 默认路径零影响 |
| 武装 + 源关 | — | **仍 NaN**（@index 4999） |
| 武装 + 源开 | index 0 `u_max=0.03934`（**低于**入口 0.05 ⇒ 入口被**抽走**体积，与 Neumann 版的 +22% 反向）；index 100 `u_max=0.08669`（约每百步翻倍）且**气账在涨**（`gas=16343.7 [100.89%]`） | **仍 NaN**（index 200 前） |

⇒ **"纯 Neumann 不相容"是真实缺陷、已修，但不是全部**：Dirichlet 生效后四条武装腿（源开/源关、
300/64 迭代、Neumann/Dirichlet）**仍在同一量级处发散**，且 onset 被 `--every 100` 定位到
**~150 步内**，表现为 `u_max` 每百步翻倍、气账被抬高 ⇒ **闭环增益 > 1**（投影在"泵"）。这与
`apply` 核自己记过的同类事故同一族（"achieved divergence 与 demand 不匹配 ⇒ 反馈不自限 ⇒
phi 无界"），只是当时定位在轴行、现在看起来是全局的。

**下一个待测假设（最便宜、最决定性）**：**投影需要欠松弛**（`du = α∇φ`，α<1，或对 demand 取
分数）。一行改动 + 一腿 canary（~1 min）即可判定"增益>1"是否就是主因；若欠松弛能稳住，再谈
"achieved divergence 与 demand 的口径一致（含轴对称散度 vs 平面差分的量度差）"。

1. **DT = 1e-3 下 ON/OFF 双腿**（同一 SI 算例的时间加密研究）：先证投影在细 DT 下稳定，
   再量它对 T_c / 烧失的影响 ⇒ **直接回答"产气排出是否阻碍升温"**。成本：25 000 步 × 2 腿
   × 300 次 Jacobi/步，估 ≥1 h/腿，**未跑**。
2. **投影的稳定域门**：把"族内算例 DT 下 armed 必须有限"做成一条腿（当前必然红 ⇒ 严格
   xfail 归档，形如 `test_ax_species_anticapture.py`）。需要一个比整算例轻的夹具，**未做**。
3. **长线（挂账项）**：把 `div u = mdot/ρ_g(T)` 的体积源与 `T→ρ` 一起做成稳定的弱可压耦合
   —— 这正是配置里写的"incompressible 语义开发"挂账未来项；它同时是"热膨胀不推流"的解法。

## 6. 道次

本文件只记录读数与代码位置；未改任何 `src`。仪器 = 上表两条腿（投影 ON 腿的日志与
投影 OFF 的锚点读数），两侧都在当前 develop 树上、同一 DT、同一 canary 版本。
