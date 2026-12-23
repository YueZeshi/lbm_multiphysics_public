# ax 物性通道对齐（）

> 源：用户 m00242「我们的模型用 2.5e6 运行和 openfoam 用 6e10 运行出来的排气产气速率差不多。那好
> 我们就保持 2.5e6 然后把其他物性对上执行试试。包括各物种的扩散率 sutherland黏度 eucken导热
> 固相热传导由物种导出 气相热传导由物种导出。然后再扫描不同温度 和 of exp 对比」
> 树：`develop` @ `d390e2b1` + 未提交工作树（）。多温度扫描由 Lead 跑，本报告只负责
> 物性通道的代码、契约、单位与门，**不含** 6 温度端到端读数。

## 1 五条通道的键名 / setter / 内核点 / 单位

| # | 通道 | 配置键（ax, `units: si`） | setter | 内核消费点 | 单位 / 口径 |
|---|---|---|---|---|---|
| ① | 各物种扩散率 | `chemicalProperties.species.<n>.diffusitivity: {type: constant, value}` 或 `{type: Schmidt, Sc, Tref}` | `set_specie_diff` / `set_specie_diff_Schmidt`（`src/LBM/LBM_ax/_io.py`） | `sp__D` → `_scalar_tau_omega` → `sp_s_mrt_q5` | `D` [m²/s]；`Sc` [-]；`Tref` [K]。ax 的 Schmidt 分支是**本仓换算手柄**：`D = nu(Tref)/Sc`，`nu` 取自该物种自己的 `viscosity` 记录（动力 kind2 ⇒ `ν = μ/(P0/(R_s·T))`，`R_s` = 载气 `gasState` 比气体常数）。OpenFOAM 快照 `docs/of/of_reference_case_parameters.yaml` 里**没有**逐物种 `D`/`Sc` 真值（`multiComponentMixture` 自带输运表），因此不得把某个 `Sc` 冒充 OF 真值；单位 Lewis 建议 `Sc = Pr = μ·cp/κ`（736 K 为 0.694 ⇒ `D = α`） |
| ② | Sutherland 黏度 | `flowProperties.viscosity: {type: sutherland, As, Ts}`（standalone）或 `{type: mixture}` + `chemicalProperties.species.<n>.viscosity: {type: constant, value}` / `{type: sutherland, As, Ts, Tref, dynamic}` | `set_viscosity_sutherland` / `set_viscosity_mixture` + `set_specie_viscosity` / `set_specie_viscosity_sutherland` | `AxialFlowSolver._mu_lu` 的 SUTHERLAND / MIXTURE 分支 | standalone：`As` 是**运动**黏度契约 [m²/s·K^0.5]，`ν_lu = As·T^1.5/(T+Ts)·dt/dx²`；逐物种：`dynamic: true` 时 `As` 是**动力**契约 [Pa·s·K^0.5]、kind2，`dynamic` 缺省（false）时仍是运动 kind1。**OF 的 `As = 1.67212e-06, Ts = 170.672` 是动力**（sutherlandTransport 给 `mu`），只能走 `type: mixture` + 逐物种 `dynamic: true`；把它塞 standalone 会静默差一个 `ρ`（见 §6 L4 腿）。`Tref` [K] 只被 Schmidt 换算与 Eucken 宿主上界使用 |
| ③ | Eucken 气相导热 | `thermalPropertiesFluid.conductivity: {type: eucken}`（并须 `thermalDiff: {type: derived}`、`capacity: {type: NASA7}`、`flowProperties.gasState.referencePressure`） | `set_fluid_conductivity_eucken` + `_eucken.eucken_conductivity` | `_step_sources._fluid_diffusivity` 的 EUCKEN 分支（`μ` 由 `_flow._eucken_dynamic_mu` 逐格算） | `k = μ·Cv·(1.32 + 1.77·R_s/Cv)` [W/(m·K)]，`Cv = cp − R_s`，`R_s` = 载气得 `Ru/M` [J/(kg·K)]，`cp` 由 NASA7；`μ` = 逐物种黏度按质量分数加权（运动 kind0/1 乘混合物密度 `rho_mix = P0/(R_mix·T)` 转动力，kind2 直接是动力） |
| ④ | 固相 k/cp 由物种导出 | `chemicalProperties.species.<solid>.thermal: {capacity, conductivity}` + `thermalPropertiesSolid.conductivity: {type: mixture}` / `capacity: {type: mixture}` | `_load_solid_mixture_species_properties` → `set_solid_cp_species` / `set_solid_cond_species` | `_solid_diffusivity`（`TS_cond_model == MIXTURE` 时 `fix_mass_weighted`） | `cp` [J/(kg·K)]、`k` [W/(m·K)]；OF 真值：wood 1800 / 0.341，char1 与 char 1054 / 0.156，`rho` 1050（`docs/of/of_reference_case_parameters.yaml`）。**本轮只核验，不重写**（实现已在 `ca6e6881`，既有门 `tests/axisym/test_ax_solid_k_species.py`、`tests/axisym/test_ax_solid_mixture.py`） |
| ⑤ | 气相 k 由物种导出 | 同 ③（`conductivity.type: eucken`）；species 侧只需 `viscosity`，`conductivity`/`capacity` 逐物种键在 ax 仍**响亮拒绝**（`_AxSpecieProxy` 一次性代理写不进去，见 `_io.py` 物种物性块注释） | — | 同 ③ | 同 ③ |

**lattice 换算**（R20/R28）：`D_lu = D·dt/dx²`；`ν_lu = (μ/ρ_phys)·dt/dx²`（Eucken/mixture 动力分支先转 `ν` 再乘 `dt/dx²`）。
`alpha = k/(ρ_phys·cp)`，`ρ_phys = ρ_lu·P0/(R_s·T)`（`_rho_phys`）。`_scalar_tau_omega` 的 BGK 地板
`D_lu ≥ 3.3333e-5`（R28），撞地板会响亮 raise——Schmidt 换算的 `Tref`/`Sc` 必须让 `D` 越过它。

## 2 温度对照表（LBM 与 OF 同一公式，逐位一致到 `R` 的基准差）

OF 复算公式（全部来自 `docs/of/of_reference_case_parameters.yaml`；`Ru = 8.314462618e3 J/(kmol·K)`，
`M = 28.0134 kg/kmol` ⇒ `R_s = Ru/M = 296.803052 J/(kg·K)`，`p0 = 101325 Pa`）：

```
cp(T) = (a1 + a2·T + a3·T² + a4·T³ + a5·T⁴)·Ru/M        # janaf 行选择 T < Tcommon=1000 K 取 low 行
mu(T) = As·T^1.5/(T + Ts),  As = 1.67212e-06, Ts = 170.672      # sutherlandTransport（动力）
Cv(T) = cp(T) − R_s
kappa(T) = mu(T)·Cv·(1.32 + 1.77·R_s/Cv)                # sutherlandTransport 内修正 Eucken
rho_phys(T) = p0/(R_s·T)
alpha(T) = kappa/(rho_phys·cp);  nu(T) = mu/rho_phys;  d_lu = alpha·dt/dx²
```

| T [K] | μ [Pa·s] | cp [J/(kg·K)] | Cv | k [W/(m·K)] | ρ_phys [kg/m³] | α [m²/s] | ν [m²/s] | d_lu @ DX=1e-3, DT=5e-3 |
|---|---|---|---|---|---|---|---|---|
| 250 | 1.571209e-5 | 1033.358 | 736.555 | 0.023530 | 1.36555 | 1.667512e-5 | 1.150603e-5 | 0.0834 |
| 305 | 1.872447e-5 | 1038.340 | 741.537 | 0.028165 | 1.11931 | 2.423357e-5 | 1.672866e-5 | 0.1212 |
| 633 | 3.313555e-5 | 1080.492 | 783.689 | 0.051685 | 0.53932 | 8.869492e-5 | 6.143978e-5 | 0.4435 |
| 688 | 3.514170e-5 | 1092.536 | 795.733 | 0.055373 | 0.49620 | 1.021417e-4 | 7.082115e-5 | 0.5107 |
| 736 | 3.682425e-5 | 1104.130 | 807.327 | 0.058588 | 0.46384 | 1.143973e-4 | 7.938958e-5 | 0.5720 |
| 783 | 3.841590e-5 | 1116.202 | 819.399 | 0.061732 | 0.43600 | 1.268480e-4 | 8.810987e-5 | 0.6342 |
| 831 | 3.998927e-5 | 1128.921 | 832.118 | 0.064932 | 0.41082 | 1.400066e-4 | 9.734109e-5 | 0.7000 |
| 879 | 4.151424e-5 | 1141.592 | 844.789 | 0.068103 | 0.38838 | 1.536003e-4 | 1.068902e-4 | 0.7680 |

- 表内即 **OF 复算值**；`LBM` 侧经 `_eucken.nasa7_cp_mass` + `eucken_conductivity` 与内核
  `fluid_capacity_model`/`_fluid_diffusivity` 读出，门里逐温度对到 `rel 1e-4…5e-3`（§6）。
- 实现用仓库常量 `R = 8.314441`（`src/LBM/util/constant.py:20`），OF 用 `8.314462618` ⇒ `R_s`
  相对差 `2.6e-6`（表中 736 K：仓库 `296.802280` vs OF `296.803052`）。对账时以哪一套为准要标明。
- 交接文档锚点交叉核对：700 K `μ = 3.5568039e-5 Pa·s`、`ν = 7.2965222e-5 m²/s`（门 L1 用 `rel 1e-3` 复现）。

## 3 密度基准（C2）与 d_lu 武装

`_step_sources._fluid_diffusivity` 的 DERIVED 分支对 `ρ` 有两条基准：

- **lattice**（历史 parity，`alpha = k/(cp·ρ_lu)`，`ρ_lu ≈ 1`）——既有 of-faith 腿走这条；
- **physical**（OF 口径，`alpha = k/(cp·ρ_phys)`，`ρ_phys = ρ_lu·P0/(R_s·T)`）。

Eucken 通道**强制 physical**（`_step_sources.py` 的 `if ti.static(lbm.TF_cond_model == CONDUCTIVITY_MODEL.EUCKEN): D = k/(cp_f·max(lbm._rho_phys(i,j), EPS))`），
宿主 `_reference_runtime_dlu` 用同一基准（`k/(cp·_rho_phys_reference(T))`）给出 `d_lu` 供
`_scalar_substep_counts()` 武装 `m = ceil(4·d_lu)`；门 L3 断言 `D·ρ_phys == k/cp`，防退回 lattice 基准。

实测（真实 `SimulationRunner._load_all` 加载 park3 夹具，`DX = 1e-3`、`DT = 5e-3` ⇒ `ft = 5000`；
只把配置在内存里改成 arm B，benchmark 文件未改）：

| `thermalPropertiesFluid.normalize.Trange` | `_reference_runtime_dlu()["TF"]` | `m` |
|---|---|---|
| `[305, 879]` | 0.768 | 4 |
| `[305, 1100]` | 1.108 | 5 |
| `[305, 1200]` | 1.275 | 6 |
| `[250, 2300]`（arm A 继承带） | 3.578 | 15 |

`_reference_runtime_dlu` 取带两端的最坏值，所以**带越宽 m 越大**。arm B 建议 `[305, 1200]`：
305 K 初值与 879 K 热端都在带内，另留 OF 那种中心过冲（688 K 工况 OF 中心 +306 K）的余量，`m = 6`。

对照 arm A（既有 `ofprops` 腿：lattice 密度 + `κ_eff(T) = κ_N2(T)·T/305` 多项式 + `cp = 1000`）：
宿主 `d_lu = 3.1501`（带 `[250, 2300]`）⇒ `m = 13`；`α_A = κ_eff/cp` 比 OF 口径高
**+9.3 %（305 K）/ +10.9 %（633 K）/ +11.2 %（736 K）/ +11.3 %（879 K）**。这是 arm A 的已登记
密度基准偏差，不是本轮通道引入。

## 3.5 arm A vs arm B 差异（不是「只换 k」的对照）

| | arm A：既有 of-faith 块（`benchmarks/park3_ax/tscan_oflatt/`） | arm B：本轮 Eucken/NASA7 精确臂 |
|---|---|---|
| 动量黏度 | standalone `viscosity: {type: sutherland, As: 1.672120e-06, Ts: 170.672}`，`_mu_lu` 的 SUTHERLAND 分支把 `As` 当**运动**黏度 ⇒ `ν(736) = As·T^1.5/(T+Ts) = 3.6824e-5 m²/s`（OF 的 `As` 本是**动力** `μ`，所以这条腿的 ν 只有 OF 的 0.464 倍） | `viscosity: {type: mixture}` + 逐物种 `dynamic: true` ⇒ `ν(736) = μ/ρ_phys = 7.938958e-5 m²/s`（OF 口径） |
| 气相导热 | `κ_eff(T) = κ_N2(T)·T/305` 的 5 项等效多项式，`cp = 1000` 常数，DERIVED 除 **lattice** 密度（`ρ_lu ≈ 1`） | Eucken `κ = μ·Cv·(1.32+1.77·R_s/Cv)`（`μ` 逐物种、`cp` 由 NASA7），DERIVED 除 **physical** 密度 |
| α(736) | `1.2721e-4 m²/s`（比 OF 高 +11.2 %） | `1.143973e-4 m²/s`（与 OF 差 `2.4e-5` 相对） |
| 宿主 `d_lu` / `m`（park3 `DX=1e-3, DT=5e-3`） | band `[250,2300]` ⇒ 3.150 / 13 | band `[305,1200]` ⇒ 1.275 / 6 |

⇒ **动量黏度差 2.16 倍**（3.6824e-5 vs 7.938958e-5 @736 K，即 exactly `1/ρ_phys` 因子）：
arm B 的 `Re`、边界层、`u` 场与峰时都会跟着变，扫描里 A/B 的差异**不能**全部归到导热/`cp` 上；
归因时先把黏度腿拆开（同一 arm B 配置里把 `dynamic` 改成 `false` 可单独得到「运动契约」对照腿）。
`ν_lu = ν·dt/dx² = 0.397`（arm B）vs `0.184`（arm A），`τ = 3ν_lu + 0.5` 分别为 `1.69` / `1.05`。

## 4 已知偏差

1. **Eucken vs 真实 N₂ 数据**：305 K `k = 0.028165` 而真实 N₂ 约 `0.0262`（+7.5 %）。OF 用的是同一
   条修正 Eucken，所以这是「OF 口径」而非实现偏差；要对真实数据得上别的 κ 模型（超出本轮）。
2. **`R` 基准**：仓库 `8.314441` vs OF `8.314462618`（相对 `2.6e-6`），见 §2 注。
3. **NASA7 行界**：`Tcommon = 1000 K` 切 low/high 行；Eucken 在 `Trange = [200, 1000, 5000]` 外
   响亮 raise（不外推）。band（`normalize.Trange`）外是仿射外推（L08），此时 `μ ∝ T^1.5` 的
   外推偏离 OF 会放大，读数要标「外推」。**band 与 NASA7 Trange 是两层嵌套、互不冲突**：
   `[305, 1200]` ⊂ `[200, 5000]`，`T < 1000` 取 low 行、`879 < T ≤ 1200` 取 high 行（实际带内
   物理温度 305–879 K 只在 305 K 附近用 low 行，`>1000` 只会出现在 overshoot）。
4. **密度基准**：Eucken 走 physical；lattice 基准的既有 DERIVED 腿（arm A）比 OF 高约 +11 %（§3）。
5. **mixture 动量黏度是质量分数加权的运动平均**（不是 Wilke）。N2 类集总气体（OF 的
   gas/targas/N2 系数完全相同）下与 OF 单气体 Sutherland 一致；多真实气体混合时不是严格对标。
6. **物种扩散率**：OF 快照没有 species `D`，本仓给 `constant` 与 `Schmidt` 两个手柄；`Sc` 值需
   用户给（单位 Lewis ⇒ `Sc = Pr`）。不得把 `Sc` 当作 OF 真值写进对照表。**`Schmidt` resolves 一个
   常数 `D = ν(Tref)/Sc`**（`sp__D` 是标量场），不是 `D(T) = ν(T)/Sc`：`ν` 只在 `Tref` 求一次值，
   因此 D 不随 T 变；要 T 相依 D 必须给 band 内多个 `Tref` 配置（未实现，属已知限制）。
   `viscosity.Tref` 只在有 `Schmidt` 时必需；Eucken/mixture 腿不需要它（缺省 `None`），
   缺 `Tref` 且声明 `Schmidt` 时 `_specie_nu_ref` 响亮 raise（"Schmidt diffusivity needs
   viscosity.Tref [K] …"），不会静默取 305 K 或任何默认温度。

## 5 未定位项（不宣称修好）

旧交接文档 `ax_sutherland_handoff.md`：`viscosity.type: mixture` + 逐物种 dynamic
Sutherland，在 500 步夹具上 NaN（末态中心 `T` NaN、`u` NaN、`u_max = 0.12010`），而 standalone
`type: sutherland` 同夹具正常（`u_max = 0.02726`）。本轮给出的判定信息：

- 一步/单格探针门（§6 L5b、L7）实测：`Σ_k Y_k = 0` 退化 ⇒ `μ_mix = 0`、`ν_lu = 0`、`τ = 0.5`
  （BGK 的 `ω = 2` 极限），**有限，不是 NaN**；`kind1/kind2` 换算与 700 K 锚一致。
- 所以 NaN 不在「单步物性算术」这一层；那次运行还同时开了 `pyroMassSource` /
  `porosityEvolution` / volume projection，替代因素**未排除**。
- 复测所需（Lead 写域，benchmarks 夹具）：同尺寸 darcy 2.5e6 夹具跑 500 步，逐步采样
  `TF_center`、`u_max`、`ΣY`、`ν_lu`；对三个 flag 做 bisect。**结论：未定位。**

## 6 门与读数（快道单模块串跑，，`develop` d390e2b1 + 工作树）

| 门 | 覆盖 | 读数 |
|---|---|---|
| `tests/axisym/test_ax_eucken_nasa7.py` | L1 NASA7 质量基 `cp` vs 手算（305/633/688/736/783/831/879 K）、L2 真 solver 内核 `fluid_capacity_model`、L3 摩尔基陷阱（比 == `M`）、L4 `set_fluid_capacity_NASA7` accept（3 元 / 2 元补 `[b0,b1,b1]`）与 raise（1/4 点、非递增、非正 Trange；1/3 行、短行 data）、L5 `N2_NASA7` 逐系数 == OF 摩尔系数 ÷ `M` 且 `R == 8.314441` 基线锁 | 13 passed |
| `tests/axisym/test_ax_eucken_conductivity.py` | L1 宿主 `k`/`d_lu` vs 手算（7 温度）、L2 内核 `_fluid_diffusivity` 逐格 T 活性（633 vs 879）、L3 物理密度基准（`D·ρ_phys == k/cp`）、L4 accept/raise 成对（缺 NASA7 / 2 元 Trange / 缺 derived / 缺 gasState / 物种缺黏度）、L5 参数活性（`As×1.05` ⇒ 内核 `D` 比 1.05） | 11 passed |
| `tests/axisym/test_ax_specie_viscosity_mixture.py` | L1 三种 kind 与 700 K 锚、L2 重复/未注册 raise、L3 Schmidt `D = ν(Tref)/Sc`、L4 standalone 把 OF 动力 `As` 当运动用的比值 == `ρ_phys`（契约陷阱数值化）、L5/L5b mixture `_mu_lu` 与 `_eucken_dynamic_mu` vs 手算、L6 raise 成对、L7 `ΣY = 0` 有限 | 18 passed |
| `tests/axisym/test_ax_species_property_rejection.py` | R86 翻极性：Schmidt 从拒绝改为「接受且 `D = μ·(R_s·T/P0)/Sc`」正腿；其余 capacity/NASA7/polynomial/conductivity 仍响亮拒绝 | 9 passed |

**活性腿**不是装饰：L2/L5 改一个系数（`As×1.05`）后内核读数必须按比例变；L2 换 633/879 K 后
`D` 比 > 1.5；L3 的 `(k/cp)/D == ρ_phys` 直接否证「退回 lattice 密度也不会红」的空门。

## 7 退役条件

- **Eucken 通道**（`CONDUCTIVITY_MODEL.EUCKEN`、`src/LBM/LBM_ax/_eucken.py`、
  `_flow._eucken_dynamic_mu`、`_step_sources` EUCKEN 分支、`_io.set_fluid_conductivity_eucken`）：
  当出现含多真实气体的 mixture 输运模型、或 OF 侧改用非 Eucken κ 时退役；退役须同时删四个门、
  删 `docs/of` 引用的公式注释并更新 `CONTRIBUTING.md`。
- **`Schmidt` 换算手柄**：当 OF 案例 yaml 给出 species `D` 真值（或 mixture 输运直接给 `D`）时，
  用真值替代 `Sc` 换算并删除 `test_L3`/`test_L1c` 腿。
- **standalone Sutherland 的「As = 运动黏度」契约**：若 2D/3D/ax 统一改为动力契约，删掉
  「禁止把 OF 动力 As 塞 standalone」的门（`test_ax_specie_viscosity_mixture.py` L4）与注释。
- **NASA7 质量基 data 契约**：若未来改为核内除 `M`（而不是配置 `data` 先除 `M`），退役
  `test_L5`（系数 == 摩尔系数 ÷ M）并迁移所有 arm B 配置。

## 8 arm B 配置片段（Eucken / NASA7 精确臂）

```yaml
flowProperties:
  gasState:
    referencePressure: 101325.0      # R_s 缺省 = inertSpecie N2 的 Ru/M = 296.8023 J/(kg·K)
  viscosity:
    type: mixture                    # 必须：standalone sutherland 的 As 仍是「运动」契约
  fluidDiffusivityDensityBasis: physical
thermalPropertiesFluid:
  normalize:
    Trange: [305.0, 1200.0]          # ⇒ TF d_lu = 1.275, m = 6（见 §3 表）
  thermalDiff:
    type: derived
  conductivity:
    type: eucken
  capacity:
    type: NASA7
    Trange: [200.0, 1000.0, 5000.0]  # OF Tlow / Tcommon / Thigh
    data:                            # 质量基 Cp/Ru/M = OF janaf 7 列 ÷ 0.0280134（= _eucken.N2_NASA7）
    - [117.75365, 5.0270228e-2, -1.4147587e-4, 2.0138648e-7, -8.7274661e-11, -36443.274, 141.01716]
    - [104.47286, 5.3116723e-2, -2.0293003e-5, 3.6043465e-9, -2.4107570e-13, -32941.307, 213.48819]
chemicalProperties:
  inertSpecie: N2
  species:
    N2:     {type: fluid, molemass: 28.0134, diffusitivity: {type: constant, value: 1.0e-5},
             viscosity: {type: sutherland, As: 1.672120e-06, Ts: 170.672, Tref: 736.0, dynamic: true}}
    tar:    {... 同 N2 的 viscosity 块 ...}
    syngas: {... 同 N2 的 viscosity 块 ...}
```

要点：

- `validate_eucken()` 要求**每个流体物种**都有 `viscosity`（缺则点名 raise），因为 Eucken 的 `μ`
  逐格按质量分数加权；只写 standalone `viscosity` 会响亮失败（R16），不会静默退回 `m = 1`。
- Eucken 的动量黏度也换成了 `mixture + dynamic`（736 K `ν = 7.939e-5 m²/s`；arm A 的 standalone
  把 OF 动力 `As` 当运动用 ⇒ `3.68e-5`）。所以 arm B 不是「只换 k」的对照，`u` 场会跟着变，
  这是「物性对上」的一部分，报格里要写明。
- 若要把 `D` 也对上 OF：气体物种 `diffusitivity: {type: Schmidt, Sc: 0.694, Tref: 736.0}`
  （`Sc = Pr(736)` ⇒ 单位 Lewis ⇒ `D = α(736) = 1.143973e-4 m²/s`）。

## 9 本轮改动文件（工作树，未提交）

`src/LBM/LBM_ax/_eucken.py`（新）、`src/LBM/LBM_ax/_flow.py`、`src/LBM/LBM_ax/_io.py`、
`src/LBM/LBM_ax/_core.py`、`src/LBM/LBM_ax/_step_sources.py`、`src/LBM/util/flag.py`、
`src/LBM/util/constant.py`、`src/LBM/config/_config_loader.py`、`src/LBM/config/_config_validator.py`、
`tests/axisym/test_ax_eucken_nasa7.py`（新）、`tests/axisym/test_ax_eucken_conductivity.py`（新）、
`tests/axisym/test_ax_specie_viscosity_mixture.py`（新）、
`tests/axisym/test_ax_species_property_rejection.py`（R86 翻极性）。


## 臂 B 现状（ 实跑记录；未定位，无有效扫描读数）

臂 B = 本报告 §8 的 `viscosity: mixture` + 逐物种 `dynamic: true` + `conductivity: eucken`
+ 质量基 NASA7 + `fluidDiffusivityDensityBasis: physical`，夹具
`benchmarks/park3_ax/tscan_ofeucken/ax_T736_park3_ofeucken.yaml`（darcy 2.5e6、
pyroMassSource ON、**pyroProjection OFF、porosityEvolution OFF**），树
`D:\yzs\lbm_armB_snapshot\src`（本报告工作树的 `src` 快照）：

- **首发 NaN**：`[NANCHECK step=700] V: NaN/Inf at (0, 0) comp=0`（t = 3.5 s，轴行 0 号格），
  随后 `TF: NaN/Inf at (0, 1)`、`TS: NaN/Inf at (0, 137)`。日志在
  `runs/benchmarks/park3_ax/tscan_ofeucken/logs/T736.run.log`。
- **独立探针**（`_tmp/bisect/probe_first_nan.py`：直接 `load_config → _load_all →
  _load_initial → init_simulation →` 手工 `lb.step()`，绕过 production 的 samplers/ramp 循环；
  配置同一 YAML）观测到的**前兆**：step 600–625 仍有界（`TFmax=736.94 K`、`rhomax=1.33`、
  `|v|max=0.086`、`TS=311–352 K`），step ~625 起指数增长
  `TFmax 736.94 → 738.4 → 742.1 → 748.0 → 759.7 → 785.8 → 864.2 → 941.0 K`（每 ~5 步一档），
  `rhomax 1.34 → 1.64 → 15.6`，`|v|max 0.099 → 0.300`；**step 656 首次非有限**：
  `G_buffer(0,6) comp=4`、`rho(1,6)`、`v[0](0,6)` 同时翻 NaN，之后 `TFmax = 1.75e11`。
  爆点固定在**轴附近轴向第 6 格**（z ≈ 0.006 m，近入口段），**不在颗粒区**（全程
  `TS = 311–352 K`，未到热解温度）。探针步号（656）与 production 步号（700）不同的原因：
  探针没有跑 `_apply_ramps()`/samplers 循环，两者不是逐步同轨迹；这里只把「指数增长 →
  轴近入口格 → G/ρ/v 同时翻 NaN」作为现场记录，不当逐步归因。
- **bisect 变体**（`_tmp/bisect/*.yaml`，由同一 YAML 文本外科生成、只改一处 + endTime 100 s）：
  `v_nodynamic`（逐物种 `dynamic: false`，即运动契约）**跑满 20000 步 / 100 s 无 NaN**
  （末态 `vmax = 0.1448`、`tmax = 736.09 K`；该 vmax 明显偏高，只能说明「不 NaN」）；
  `v_noeucken`、`v_nomixture` 在 `Simulation initializing...` 之后 **hang（CPU 不再增长）**，
  并发跑多条 Taichi 进程时的编译/离线缓存争用（R07）已足以解释，**不作为因果证据**。
  ⇒ 唯一拿到有效读数的对照腿只有 `v_nodynamic`（稳定）；`dynamic: true` 是唯一被证实的
  差异开关，但 κ/cp 通道（`v_noeucken`）与 standalone 黏度通道（`v_nomixture`）**没有**
  有效读数，**不能排除**。
- **结论：未定位根因；臂 B 6 温度扫描无有效物性读数**（`u` 场异常、末态 NaN）。
  下一步要用「串行、单进程、不开 samplers」的最小夹具做 2×2 开关矩阵
  （dynamic × eucken），并在 step 600–660 逐格导出 `TF/rho/v/G`；在此之前不得引用臂 B
  的任何物理结论。

## 交付摘要（给报告 / CHANGELOG 用）

**改动文件（工作树，未提交；`git diff --stat` = 9 files changed, 846 insertions(+), 67 deletions(-)）+ 4 新文件**

- 改：`src/LBM/LBM_ax/_core.py`、`src/LBM/LBM_ax/_flow.py`、`src/LBM/LBM_ax/_io.py`、
  `src/LBM/LBM_ax/_step_sources.py`、`src/LBM/config/_config_loader.py`、
  `src/LBM/config/_config_validator.py`、`src/LBM/util/constant.py`、`src/LBM/util/flag.py`、
  `tests/axisym/test_ax_species_property_rejection.py`（R86 翻极性：Schmidt 由拒绝改为正腿）。
- 新：`src/LBM/LBM_ax/_eucken.py`、`tests/axisym/test_ax_eucken_nasa7.py`、
  `tests/axisym/test_ax_eucken_conductivity.py`、`tests/axisym/test_ax_specie_viscosity_mixture.py`。

**门（快道，`develop` d390e2b1 + 工作树，）**

```
.venv/Scripts/python.exe -m pytest tests/axisym/test_ax_eucken_nasa7.py \
    tests/axisym/test_ax_eucken_conductivity.py \
    tests/axisym/test_ax_specie_viscosity_mixture.py \
    tests/axisym/test_ax_species_property_rejection.py -q
=> 51 passed, 2 warnings in 48.36s   (13 + 11 + 18 + 9)
```

**lint（本机无 `make`，按 Makefile 同一组命令原样执行）**

| 命令 | 读数 |
|---|---|
| `.venv/Scripts/python.exe scripts/check_syntax.py` | `Syntax OK — 0 error(s)` |
| `.venv/Scripts/python.exe scripts/check_doc_links.py` | `scanned 180 files, 1346 path tokens, 513 unique; OK: all tokens resolve or are known; 71 known missing` |
| `.venv/Scripts/python.exe -m ruff check src/ tests/ --quiet` | exit 0 |
| `.venv/Scripts/python.exe scripts/no_future_annotations.py` | `OK: 1158 files scanned (116 with taichi), 15 baseline-exempt` |
| `scripts/experiments/module_role_header_audit.py` / `module_role_inventory.py --check` | 全绿（41 modules） |

**臂 B 现场复现命令**

```powershell
# 1) production 腿（约在 step 700 翻 NaN；snapshot 树 = 本报告 src 快照）
$env:PYTHONPATH = 'D:\yzs\lbm_armB_snapshot\src'
.venv\Scripts\python.exe -m cli `
    --config benchmarks\park3_ax\tscan_ofeucken\ax_T736_park3_ofeucken.yaml `
    --skip-preflight
#    日志: runs\benchmarks\park3_ax\tscan_ofeucken\logs\T736.run.log
#    NaN 行: [NANCHECK step=700] V: NaN/Inf at (0, 0) comp=0

# 2) 首个非有限探针（不走 production 循环；口径见上一节）
$env:PYTHONPATH = 'D:\yzs\lbm_armB_snapshot\src'
.venv\Scripts\python.exe _tmp\bisect\probe_first_nan.py `
    benchmarks\park3_ax\tscan_ofeucken\ax_T736_park3_ofeucken.yaml 560 720
#    => !!! FIRST non-finite at step 656: G_buffer at (0,6)(4,) | rho at (1,6) | v[0] at (0,6)
```
