# ax 压力演化（p / rho_g 台账）落地与读数 —

> 设计：`docs/design/ax_pressure_evolution.md`。代码树：`develop`（工作区**未提交**，
> HEAD `9495792e`）。平台：Windows 11 本机，`.venv`，CPU，Taichi 默认线程。
> 复现脚本：`scripts/experiments/ax_pressure_evolution_probe.py`
> （`run <config> <steps> --pressure-evolution on|off [--source-momentum ...] [--hot-ic K]` /
> `compare <a.json> <b.json>`）。
>
> ** 晚勘误 / 增补**：本报告 §1–§8 记录的是当天**第一版**口径
> `p_abs = P0·rho`（外加 seed/泄漏台账）。同日用户裁定（m01431）：格子密度是压强的
> **仿射映射**而不是压强本身 ⇒ 当天晚些改成 `p_abs = P0 + k(rho−1)`（`k = rho_ref u_ref²/3`），
> 并把化学浓度/速率/dS 改成按**真实密度**记账。正文不回写（R72），差异与新增读数见 §9；
> 树：`develop` HEAD `e54886ec` + 本轮工作区改动。

## 1 本轮改了什么

| 文件 | 改动 |
|---|---|
| `src/LBM/LBM_ax/_pressure.py` | 新增：`AxialPressure` —— `set_pressure_evolution` + `ab_pressure_evolution_step` + `_pressure_seed` + `pressure_summary` |
| `src/LBM/LBM_ax/_core.py` | `_init_fields` 增加 `_pres_on/_pres_source_momentum/_p_seeded` 默认；`_rho_phys` 增加 armed 分支（读解出的 `rho_g`，未 seed 前回退历史映射） |
| `src/LBM/LBM_ax/_evolution.py` | `_step_ab`：首步 lazy seed；`apply_scalar_BC` 之后调 `ab_pressure_evolution_step()`；injector 在 armed 且动量开时用 `w(1+3e·u/θ)` |
| `src/LBM/LBM_ax/_flow.py` | `ab_inject_pyro_mass` 同步动量簿（`_evolution.py` 孪生核） |
| `src/LBM/LBM_ax/__init_.py` | 混入 `AxialPressure` |
| `src/LBM/config/_config_loader.py` | `_BASIC_KEYS` 注册 `pressureEvolution`/`pressureSourceMomentum`；读取块（孤儿子键 raise、非 ax raise、与投影互斥、armed INFO） |
| `tests/axisym/test_ax_pressure_evolution.py` | 新增 11 条门 |

一句话口径：**不新增压力 PDE**。密度基 LBM 里 `rho` 就是压力变量、连续性就是压力方程，
已由 streaming 显式积分；本模式只把它按物理单位**公开**成 `p_abs = P0·rho`，
再用 EOS 给出**真实气体密度** `rho_g = p_abs/(R_mix T)`（1/T 的 2.4× 落在 `rho_g` 上，
不压在只能容 1e-2 的格点载体上），并给质量源补上**动量半边**（新生气体带当地速度）。
每步 1 个 kernel、无 Poisson、无迭代次数；与 `basic.pyroVolumeProjection` 互斥。

## 2 被实测否证的第一版（保留台账，勿重走）

第一版按 Hosseini 2022（arXiv:2207.11567）低马赫形态给 `p` 单独写显式方程
`p' = p + dt(-p div u + (p/T) D_t T) + R_mix T mdot`。在
`configs/park_macro_ax_m3_688_asphere_dry_ofgeom_h300_openz.yaml` 上**无化学**（`drho ≡ 0`）
跑 400 步：

| 量 | 初值 | 400 步后 |
|---|---|---|
| `p_abs` max | 1.01325e5 Pa | **7.94e10 Pa** |
| `p_abs` min | 1.01325e5 Pa | **26 Pa** |
| `max |div u|` | — | 6.46（格点 1/s） |

结构原因：该 LBM 的速度没有 `p_abs` 反馈（`rho` 才是载体），被加热的开放格按密封胞关系
`p/T = const` 积分并越走越远离流动；`rho_g = p/(RT)` 再把两个载体的分歧反馈进质量源换算。
要让 `p_abs` 反向驱动速度，需要「分布零阶矩=压力」的压力基低马赫 LBM（换求解器，
即挂账的 incompressible EOS 工作），不是加一个 kernel 能解决的。该实现已删除。

## 3 门读数（，本机，最终树）

| 命令 | 读数 |
|---|---|
| `pytest tests/axisym/test_ax_pressure_evolution.py -q` | **11 passed**，26.27 s |
| `pytest tests/core/test_basic_key_registration.py tests/axisym/test_ax_setter_contract.py tests/axisym/test_ax_config_path.py tests/axisym/test_ax_pyro_mass_source.py tests/axisym/test_ax_rest_state_is_a_fixed_point.py tests/axisym/test_ax_lazy_seed_parity.py tests/axisym/test_ax_pyro_volume_projection.py -q` | **46 passed, 1 skipped, 28 deselected**，236.72 s |
| AST 解析（改动文件） | OK |
| `ruff check`（`--no-cache`，改动文件） | All checks passed |

### 3.1 新门的判据（11 条）

1. `test_seed_stamps_eos_and_no_source_leaves_p_bit_identical` — 首步 seed `p=P0`、
   `rho_g=P0/(R T)`；零源一步后两场**逐位**不变。
2. `test_uniform_source_raises_pressure_at_ideal_gas_rate` — 注入 `mdot` 后
   `p` 相对 `P0(1+Σdrho)` 误差 < 2e-5，`rho_g` 累积 `N·mdot`（绝对地板 1e-6，f32 `rho` 决定）。
3. `test_sealed_heating_moves_rho_g_but_not_the_pressure_carrier` — 密封升温 300→1150 K：
   `p` 不动、`rho_g` 按 `T_old/T_new` 掉 ⇒ C3 错方程（把 `-rho dT/T` 当质量源）的正解形态。
4. `test_cylindrical_divergence_matches_host_reference` — 与宿主 numpy 面半径散度一致
   （误差 < 1e-6·scale，活性腿 scale > 1e-3）。
5. `test_injection_carries_mass_and_the_local_velocity` — 动量源：质量守恒且
   `ΣdG e_z/ΣdG = u`（误差 < 1e-4）。
6. `test_injection_without_momentum_book_is_pure_mass` — 关动量时 `|ΣdG e_z| < 1e-6·mass`。
7–10. 契约 4 条：缺 `gasState` / 缺温度 / 与投影双向互斥，均 raise。
11. `test_armed_step_is_alive_and_finite` — armed `step()` 5 步存活、finite、`p>0`。

### 3.2 相邻门（OFF 路径与契约）

同一棵树、同一次运行：契约/配置 4 个文件（	est_basic_key_registration、	est_ax_setter_contract、	est_ax_config_path、	est_ax_pyro_mass_source）+ OFF 路径 3 个文件（	est_ax_rest_state_is_a_fixed_point、	est_ax_lazy_seed_parity、	est_ax_pyro_volume_projection）合计 **46 passed, 1 skipped, 28 deselected**（236.72 s）。说明 armed 模式的接线没有改动 OFF 路径的编译结果（injector 的动量分支在 	i.static(_pres_source_momentum) 里，关闭时同一算术、同一顺序）。

## 4 实腿 A/B（`park_macro_ax_m3_688_asphere_dry_ofgeom_h300_openz.yaml`，15900 格）

探针在两臂都注入同一个 `flowProperties.gasState.referencePressure = 101325 Pa`（该腿原本没有
`gasState`，见 §6），其余配置相同。

### 4.1 1200 步（t = 6.0 s）：**逐位相同**

| 字段 max | ON | OFF |
|---|---|---|
| `rho` | 1.06218 | 1.06218 |
| `v` | 0.135982 | 0.135982 |
| `TF_S` | 0.214423 | 0.214423 |
| `TS_S` | 0.0498707 | 0.0498707 |
| `drho` | 3.62206e-12 | 3.62206e-12 |
| 全场 SHA256 | `e3f2f17e43c46ad0` | `e3f2f17e43c46ad0` |

`VERDICT: BIT-IDENTICAL`。原因：该腿 6 s 内还没有产气（`drho ≤ 3.6e-12`），注入量为 0，
`w(1+3e·u/θ)` 乘子为 1 ⇒ armed 模式对「源尚未启动」的腿是**逐位 no-op**（这正是
`source_momentum=False` 与 `gasState` 映射同值的自洽性；门 §3.1-2 断言了同一件事）。

ON 臂压力台账：`p_abs` 92758.9–107625.4 Pa、`rho_g` 0.4930–1.1281 kg/m³、
`max|div u| = 6.366`；`p_abs/(P0·rho)` min=max=mean=**1.0**（16092 个未知全部）。

### 4.2 6000 步（t = 30.0 s）：源刚起步（`drho` max 1.56e-7 kg/m³/步）

| 字段 max | ON | OFF | 相对差 |
|---|---|---|---|
| `rho` | 1.06412 | 1.06412 | −0.000 % |
| `v` | 0.0948463 | 0.0948464 | 0.000 % |
| `TF_S` | 0.21527 | 0.21527 | 0.000 % |
| `TS_S` | 0.0977563 | 0.0977564 | 0.000 % |
| `drho` | 1.56455e-07 | 1.56448e-07 | −0.005 % |
| 全场 SHA256 | `1cd08ef554b2a811` | `820c3a561468e37a` | DIFFERENT |

ON 臂台账：`p_abs` 90460.6–107821.5 Pa、`rho_g` 0.4911–1.0540 kg/m³、`max|div u| = 6.444`；
两臂都 `finite`、无 NaN。差异只在 `drho` 的 0.005 %（动量注入开始起作用）——**30 s 内源
太小，这组读数只能证明「armed 链路在实腿上存活、且与 OFF 几乎同轨」，不能证明体积闭合**。
真正的源-活性 A/B 需要 20000 步（~100 s）或更强的热腿（见 §7）。

## 5 环境与工具备注

- 本机 `make` 不在 PATH ⇒ 直接用 `.venv\Scripts\python.exe`；`PYTHONPATH='.'`。
- PowerShell `Set-Content -Encoding utf8` 会带 BOM ⇒ 改完用 python 去 BOM（Taichi/ruff 均可容忍，
  但仓库要求 LF/无 BOM）。
- `run_case(mode="verify")` 会把**编译期** `TaichiCompilationError` 吞成
  「NaN or exception」；排查时先用 `--mode run` 拿真实 traceback（本轮就是靠它定位
  `sp_S[sp_idx]` 越界）。

## 6 配置语料现状（重要，影响验收路径）

- `configs/*.yaml` 中含 legacy `thermalPropertiesSolid.solidCond/solidCp` 的 **131** 份在
  当前树上**加载即 raise**（loader `src/LBM/config/_config_loader.py:1405` 已删该键）；
- 含 `flowProperties.gasState.referencePressure` 的 **118** 份全部属于这 131 份 legacy 集合
  （两者交集 = 0）⇒ **当前树上没有任何「可加载 + 声明 gasState」的配置**，
  gasState 通道在配置语料上暂不可达（迁移在途）。
- 因此 §4 的探针在 `_patch` 里**显式注入** `referencePressure`，两臂一致；这是探针口径，
  不是对配置语料的修改。

## 7 未做的（验收集，不是门）

- **源-活性生产腿 A/B**：需要 20000 步（te10/char/出口通量）或一个「热启不炸」的热腿；
  本轮试过的热启（`--hot-ic 688`）两臂**都** NaN ⇒ 该腿本身不能热启，只能长跑。
- ledger §7 的 E1/E2/E3 可达成性实验在 armed 模式下复跑（E2 解析量级 `dm = 1.73e-3 kg` 已算好）。
- 一维管 `rho_g u = mdot z` 稳态门。
- 压力基低马赫 LBM（`g_i` 零阶矩=压力）仍是「真解 p」的唯一严格形态，属挂账工作。

### 4.3 20000 步（t = 50.0 s，`drho` max 9.80e-6）：稳定、近同轨

| 字段 max | ON | OFF | 相对差 |
|---|---|---|---|
| `rho` | 1.0864 | 1.0864 | 0.000 % |
| `v` | 0.0901308 | 0.0901307 | −0.000 % |
| `TF_S` | 0.215323 | 0.215323 | 0.000 % |
| `TS_S` | 0.123543 | 0.123544 | 0.000 % |
| `drho` | 9.80399e-06 | 9.80402e-06 | 0.000 % |
| 全场 SHA256 | `a20b1ea9c3fc0582` | `cafcf4be08bc2b5c` | DIFFERENT |

ON 臂台账：`p_abs` 92192.6–110079.7 Pa、`rho_g` 0.4960–1.0233 kg/m³、`max|div u| = 6.449`；
两臂都 finite、无 NaN。`drho` 50 s 内仍只有 9.8e-6 kg/m³/步 ⇒ **这条腿（688 K 炉、h300 换热、
305 K 初温）的产气在 50 s 内始终很小**，所以差距停在 1e-7 量级。投影时代的源-活性读数来自
legacy `configs/ax688_proj_on_probe.yaml`（`rho → 2.6`、te10 +0.28 %），该配置当前**加载即 raise**
（§6），要复现源-活性 A/B 必须先把一条 legacy 腿迁移成现代固相物性格式——这是本报告的
明确下一步，不是本模式的缺陷。

## 8 平面 2D 迁移（，本机，工作树 develop 未提交）

用户要求在 2D 落地同一套 p / rho_g 台账（m00949），并把算术做成两格式共享（R13），
而不是两份手抄核。

### 8.1 落盘

| 文件 | 变化 |
|---|---|
| `src/LBM/common/_pressure_ledger.py` | **新**（78 行）：`ledger_p_abs` / `ledger_rho_g` / `ledger_source_weight` 三个 `@ti.func`，ax 与 2D 的**唯一**算术 |
| `src/LBM/LBM2D/_pressure.py` | **新**（191 行）：字段、`set_pressure_evolution`、`ab_pressure_ledger_step`、`_pressure_seed`、`pressure_summary`；散度 = `du_x/dx + du_y/dy` |
| `src/LBM/LBM2D/_core.py` | `_pres_on` / `_pres_source_momentum` 默认值 + 惰性字段 `_p_abs`(f64) / `_p_rho_g`(f64) / `_p_div`(f32) / `_p_seeded` |
| `src/LBM/LBM2D/_evolution.py` | tLattice==0 时 seed；`apply_scalar_BC` + sync 之后 `ab_pressure_ledger_step()` |
| `src/LBM/LBM2D/_flow.py` | 四个 `drho` 注入站点（AB / MRT / ET / AA 分派）改读 `ledger_source_weight(w, e·u, 1.0)` |
| `src/LBM/LBM_ax/_pressure.py` | 改为调用共享 `ledger_*`（删除内联算术），导入 `EPS`；行为不变 |
| `src/LBM/LBM_ax/_flow.py` | 注入站点改读 `ledger_source_weight` |
| `src/LBM/config/_config_loader.py` | `basic.pressureEvolution` / `pressureSourceMomentum` 两格式共用；3D 带键 raise |
| `tests/scalar/test_pressure_evolution_2d.py` | **新**（5 门） |

### 8.2 门读数

| 批次 | 读数 |
|---|---|
| `pytest tests/scalar/test_pressure_evolution_2d.py -q` | **5 passed, 9 warnings in 9.32 s** |
| `pytest tests/axisym/test_ax_pressure_evolution.py -q`（改共享算术后重跑） | **11 passed in 27.28 s** |
| `pytest tests/flow/test_lbm2d_evolution.py tests/scalar/test_lbm2d_thermal.py tests/scalar/test_lbm2d_chemistry.py tests/core/test_basic_key_registration.py tests/axisym/test_ax_setter_contract.py tests/misc/test_no_shadowed_definitions.py -q` | **62 passed, 2 deselected in 245.74 s** |
| `ruff check src tests` | All checks passed |
| `scripts/check_syntax.py` | Syntax OK — 0 error(s) |
| `scripts/check_doc_links.py` | 181 files / 1354 tokens / 517 unique / known 71 — OK |

2D 五门判据：

1. `test_seed_stamps_the_ideal_gas_map_and_is_a_fixed_point`：seed 后 `p = P0·rho`、`rho_g = P0/(R·T)`；
   零源一步 `p/rho_g` 逐位不动。
2. `test_uniform_source_raises_pressure_at_ideal_gas_rate`：均匀 `mdot` ⇒ `p` 按 `P0·Σdrho` 涨、
   `rho_g` 按 `N·mdot` 累积（绝对容差，f32 rho 的舍入会放大相对误差）。
3. `test_sealed_heating_moves_rho_g_but_not_the_pressure_carrier`：密封升温 300→1150 K，
   `p` 逐位不动、`rho_g` 比值 = `T_new/T_REF`（rtol 1e-6）。注意门直接调 publish kernel：
   裸 `S.fill()` 会被下一步标量输运按 `g` 恢复掉，这是「发布」门不是「输运」门。
4. `test_source_weight_carries_exactly_the_local_velocity`：`Σw=1`、`Σw e=0`（R35）、
   `Σw(1+3e·u)e = u`（θ=1）。
5. `test_off_path_is_bit_identical_to_the_historical_step`：同一 seed 上 armed=False 的 `step()`
   与未 armed 的历史 `step()` 逐位相同 ⇒ 默认 OFF 是不变量。

### 8.3 边界

- 2D 的化学不产气（不写 `drho` 的产气项），所以 2D armed 模式的实测价值是「公开 p/rho_g +
  源动量」；质量源口径的 A/B 仍只能在 ax 的 hot leg 上做（§4）。
- 2D 只接 AB 流送（hook 在 `_step_ab`）；AA/ET 带该键即 raise 并点名。

## 9 同日增补：仿射压力映射 + 化学真实 ρ（用户裁定 m01431）

### 9.1 改了什么

| 文件 | 改动 |
|---|---|
| `src/LBM/common/_pressure_ledger.py` | `ledger_p_abs(p0, rho, k_pa)` 改为**仿射**：`max(p0 + k_pa·(rho−1), _P_ABS_FLOOR)`；新增 `ledger_pressure_scale(p0, r_mix, T_ref, u_ref) = P0/(R_mix T_ref) · u_ref²/3`（f64，斜率只在这里算一次） |
| `src/LBM/LBM_ax/_pressure.py` / `src/LBM/LBM2D/_pressure.py` | 发布 `p_abs = P0 + k(rho−1)`；`u_ref = dx/dt`（代码里读 `self.dx/self.dt`）；armed 需 `_gas_T_ref > 0`，否则点名 raise |
| `src/LBM/LBM_ax/_io.py` / `src/LBM/LBM2D/_pressure.py` | `set_gas_state(p0, r, t_ref=None)` 增第三参；`_config_loader._load_gas_state` 读 `gasState.referenceTemperature`（**无默认**，armed 时缺即 raise；拼错子键点名） |
| `src/LBM/LBM_ax/_chemical.py` | 新增 `_ax_conc_lam`（唯一 λ 入口，无 gasState 时恰为 1.0）；`_ax_conc_nonfix(..., lam)` 乘 λ；`_scarcity_scale` 与生成焓伴随项（`dT = T_s·drho/rho`）分母改读 `_rho_phys`；`sp_dS = total_dS_non/λ`（静态分支，无 gasState 时保留历史写法） |
| `src/LBM/LBM_ax/_core.py` | `_rho_phys` 的 scope note 从「两个站点」更新为**五个站点**（质量源、派生扩散率、化学浓度 λ、物种稀缺钳制、生成焓伴随项），容量类站点仍明确排除 |
| `tests/axisym/test_ax_chemistry_real_density.py`（新） | 3 门：浓度/速率级次、dS 单位闭合、无 gasState 逐位回退 |
| `tests/core/test_gas_state_reference_temperature.py`（新） | 4 门：`T_ref` 到达求解器、缺省仍可选、拼错子键点名、语料子键普查（R51 口径） |
| `tests/axisym/test_ax_pressure_evolution.py` | 11 → 13 门（+斜率是 `k` 不是 `P0`；+缺 `referenceTemperature` 的契约） |
| `tests/scalar/test_pressure_evolution_2d.py` / `tests/axisym/test_ax_fluid_capacity_volumetric.py` | 期望值改仿射/真实密度；钉位判据（cp 不出现、逐位 OFF）不变 |

### 9.2 为什么

- 旧口径 `p_abs = P0·rho` 把斜率当 `P0`：对 `rho_g = p/(RT)` 的数值影响 <1e-6（`|rho−1| ≲ 1e-6`），
  但作为「真实压强」错 6 个量级；仿射斜率才是 LBM 的 `p = c_s² δρ` 物理换算（`k = rho_ref u_ref²/3`）。
- 化学浓度此前跑在**格子**密度上：物种簿是 `phi = rho_lattice·Y`，速率律要 kg/m³。
  `λ = rho_real/rho_lattice = P0/(R T)`：688 K 处 `λ = 0.496`（1/λ = 2.02×），736 K 处
  `λ = 0.464`（2.16×），即**一级速率被高估 2.0–2.2×、二级 4.1–4.7×**；修后 `dS` 是 kg/m³，
  物种簿仍写 φ（除以 λ），FIX 物种（本来就是 kg/m³）不动。

### 9.3 读数（本树 `develop`，工作区未提交；Windows 本机 `.venv`，CPU）

- 批次 1（`test_ax_chemistry_real_density.py`、`test_ax_pressure_evolution.py`、
  `test_ax_fluid_capacity_volumetric.py`、`test_ax_strict_multiphysics_conservation.py`、
  `test_ax_unwired_knob_seals.py`、`test_ax_eucken_conductivity.py`）：
  **61 passed / 13 deselected / 86.09 s**。
- 批次 2（`test_pressure_evolution_2d.py`、`test_gas_state_reference_temperature.py`、
  `test_no_shadowed_definitions.py`、`test_config_corpus_helper.py`）：
  **17 passed / 13.88 s**。
- 单文件收集数：ax 压力 13、化学真实 ρ 3、`referenceTemperature` 4、2D 5、流体温容 9。
- `scripts/check_syntax.py` 0 error；`ruff check src tests`（含两个新探针）All checks passed；
  `scripts/check_doc_links.py` scanned 181 files / 1372 tokens / 526 unique / known 69，OK。
- 不变量：`test_off_path_is_bit_identical_to_the_historical_step` 通过；`_ax_conc_lam` 在无
  `gasState` 时静态返回 1.0，`sp_dS` 写回保留历史表达式 ⇒ 所有归档腿（无 gasState）数值不变。

### 9.4 仍未做（与 §8 相同，未因本轮改变）

E1/E2/E3 可达成性实验、一维管稳态门、688 K 源-活性长跑 A/B（源在 30 s 内仍 `drho ≈ 1e-7`）、
3D `pressureEvolution` 接线、标量容量（相间换热/反应热/PRANDTL）重锚 EOS。
本轮**没有**跑位级 A/B：OFF 路径的「逐位不变」由门（静态分支）钉住，实腿 A/B 属于 §8.1 的长跑。

## 10 同日晚二次修正：斜率里的温度必须是**局地** T（用户 m02714 追问单位）

### 10.1 发现

§9 的斜率 `k = rho_ref u_ref²/3`、`rho_ref = P0/(R_mix T_ref)` 把 `T_ref` **冻结**进斜率。
用户问「产气注入的 drho 单位是否合理、是否需要换算」时做量级核对，发现两套密度尺度不一致：

| 换算 | 620 K、`u_ref=0.2 m/s`、1 kg/m³ 产气 | 数值 |
|---|---|---|
| 注入簿（正确）：`Δrho_L = Δrho_g / rho_g(T)` | `1 kg/m³ ÷ 0.55 kg/m³` | `Δrho_L = 1.817` |
| 台账斜率（冻结 `T_ref`）：`k_ref Δrho_L` | `0.0149 × 1.817` | **`2.71e-2 Pa`** |
| 同一 `Δrho_L` 的动力学读数：`k_local Δrho_L`（`k_local = rho_g u_ref²/3`） | `8.06e-3 × 1.817` | `1.33e-2 Pa` |
| 热力学应有：`R T Δrho_g` | `1.84e5 × 1` | `1.84e5 Pa` |

即冻结 `T_ref` 的斜率比局地正确值大 `T/T_ref = 2.03`（620 K）到 2.86×（873 K）：
**同一份 `rho_L` 增量在冷区和热区被记成不同的物理压强**。这不是单位换算问题，是斜率
场地偷偷随温度变（TDW 刚被删掉的正是这种东西，只是换了个位置）。

### 10.2 修正

- `ledger_pressure_scale(p0, r_mix, T, u_ref)`：第三参从 `T_ref` 改为**局地 T**，
  `k(i,j) = p_abs/(R_mix T) · u_ref²/3 = rho_g c_s,phys²`（`c_s,phys = u_ref/√3` 仍冻结）。
- 两个外壳（`LBM_ax/_pressure.py`、`LBM2D/_pressure.py`）在 kernel 里把本格 `T` 传进去；
  `T_ref` 不再影响任何结果（`pressure_summary` 里仍打印它作 audit 刻度）。
- 契约变松：`gasState.referenceTemperature` 从「armed 必填」变回**可选声明**；
  `_gas_T_ref` 字段保留（0.0 = 未声明），`set_gas_state` 三参形态不变。
- 探针 `ax_projection_off_gas_mass_balance.py` 改为逐格算局地斜率，`affine_residual_pa`
  按 `p_abs − (P0 + k(i,j)(rho_L−1))` 报；载荷诊断里不再传 `--t-ref` 作为斜率锚点。

### 10.3 门（本树 `develop`，工作区未提交；Windows 本机 `.venv`，CUDA/Taichi）

- `pytest tests/axisym/test_ax_pressure_evolution.py tests/scalar/test_pressure_evolution_2d.py tests/core/test_gas_state_reference_temperature.py -q`
  ⇒ **24 passed / 45.70 s**（ax 14、2D 6、gasState 4）。
- 新腿 `test_pressure_slope_follows_the_local_temperature_not_a_frozen_reference`：
  给求解器一个 `T` 场，逐格断言 `(p_abs − P0)/(rho_L − 1) == rho_g(i,j) u_ref²/3`
  （相对 2e-6），并同时断言「不等于冻结 `T_ref` 的斜率」（差 >20%）。
- 契约腿改为：不声明 `referenceTemperature` 也能 arm；声明后 `pressure_summary`
  里 `reference_temperature` 只作读数。

### 10.4 同轮新读数：热厚颗粒诊断腿（`thick_particle_ax_dt5e4_pyro_on.yaml`）

- 热启、投影 OFF、台账 ON、`openZScalarBC` ON，两个窗口化 GIF（驱动
  `scripts/experiments/ax_thick_particle_pyro_gif.py`，`--window 0.12 0.18 0.0 0.016`）：
  - `runs/ax_thick_particle_gif_673_v2/ax_pyro_fields.gif`：壁/入口 673 K、热启 600 K、26 s
    （52k 步、53 帧）。球心 600→645→668 K，`src max` 0→3e-3，wood 由外向内退、tar 云扩散。
  - `runs/ax_thick_particle_gif_873_v2/ax_pyro_fields.gif`：壁/入口 873 K、热启 700 K、1.5 s
    （4k 步、41 帧）。t=1 s 球心 780 K、wood 掉一半、tar 云半径 ~4 mm、球顶射流 ~15 mm/s。
- 999 步读数：`T ∈ [780, 873] K`、`p_abs ∈ [101324.9966, 101325.0015]`（动态压 2.2e-3 Pa）、
  `rho_L ∈ [1.00074, 1.00173]`、`drho ≤ 3e-6`、`u_max` 0.049 → 0.010。
- 机制（写进设计 §10.3）：affine 刻度的声速是 `u_ref/√3`（本腿 0.577 m/s，~305 K 等温声速），
  与 873 K 的热力学声速无关 ⇒ 产气质量在压强通道里天生不可见（比热力学小 1.3e-6 倍），
  只能走 `rho_L` 与注入动量。质量账 `balance_lat = −1.25e-4`（produced 的 −2.4%，箱体总量 2e-5）。
- 绘图坑（已修）：ax 场数组是 `(nr, nz)`，`imshow` 不能转置；第一版 GIF 把 3 mm 的球
  抹成横贯全场的亮带（看着像剪切层），修后球在 `(z≈0.150, r<0.003)` 处、`rho_g` 在
  tar 云里偏大（重分子 ⇒ `R_mix` 小）。
- 这份 GIF 与读数就是回答 m02730 的交付物；探针与驱动都不进内核（R34）。
