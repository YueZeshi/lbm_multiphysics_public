# 传热路径与组分扩散逐物理量审计（2026-11-15）

> 只读审计 + 两处修复（见 §5）。行号绑 `develop` @ 2026-11-15（本次提交前树）。
> 覆盖 `LBM2D` / `LBM3D` / `LBM_ax` 三套格式；每条给出公式、实现位置、三格式一致性、判定与依据。
> 判定口径：**正确** = 量纲与算术都核过并代入数值验过；**潜在** = 当前语料不可达但代码可达；
> **活** = 当前算例会走到。凡未读到代码的标「未核实」。

## 1 传热路径

| # | 物理量 | 公式 | 实现位置 | 三格式一致 | 判定 |
|---|---|---|---|---|---|
| H1 | 气相导热率 k_g | CONSTANT `cond`；POLY `c0+T(c1+T(c2+T(c3+T c4)))`；EUCKEN `μ·cv·(1.32+1.77R/cv)`；MIXTURE `Σk_s·Y_s` | `common/_thermal_base.py:93-115`；ax 内联 `LBM_ax/_step_sources.py:471-541` | 同算术（MIXTURE 仅 2D/3D 有） | 正确 |
| H2 | 气相 cp | CONSTANT/POLY/NASA7 五项 Horner，NASA7 末乘 `R` | `_thermal_base.py:130-161`；ax `LBM_ax/_collision.py:197-228` | 一致 | 正确 |
| H3 | 气相体积热容 c_f | `cp·ρ·(1−solid)`；`capacityDensity: physical` 时 ρ=`_rho_phys` | `_thermal_base.py:189-210`；ax `_step_sources.py:60-84` | **口径开关不同**：`_fluid_capacity_volumetric` ax 默认 True、2D/3D 默认 False | 正确（各自自洽），默认值不对称见 F9 |
| H4 | 气相热扩散率 α_g | `k/(ρcp)·dt/dx²`；EUCKEN 强制物理密度且**不除**孔隙 | `_thermal_base.py:37-90`；ax `_step_sources.py:471-541` | 同算术（含 EUCKEN 豁免） | 正确 |
| H5 | 固相导热率 k_s / α_s | MIXTURE `Σk_s·S_s/ρ_s`（S 是 kg/m³）；DERIVED `k/(ρ_s,ref·cp_s)` | `LBM3D/_thermal.py:74-95`、`_thermal_base.py:165-186`；ax `_step_sources.py:411-469` | 一致（都用冻结 `rhos_ref`） | 正确（`rhos_ref` 播种缺陷见 F2） |
| H6 | 气固换热 q | `q=ΔT·h·dt·(1−e^{−a})/a`，`a=dt·h·(1/c_f+1/c_s)` | `_thermal_base.py:118-127`；调用点 2D-AB `LBM2D/_step_sources.py:696-704`、2D-AA `LBM2D/_evolution.py:751-770`、3D-SLBM `LBM3D/_evolution.py:780-789`、3D-AB `:1711-1736`、ax `_step_sources.py:1439-1451` | 5 个调用点同一 `q_ex`、反号入两侧 | 正确（f32 相消见 F1） |
| H7 | 辐射带功率 | `P=εσG A(T_amb⁴−T⁴)`，`G=1−e^{−a_sλ}`，`sv=G A w/V` | `src/LBM/app.py:1695-1733`（continuous）、`:1771-1827`（physical）、`:1575-1590`（zukEq22）；`GEO/sdf.py:80-145` | continuous/physical 一致；zukEq22 缺 gain/area | 正确（zukEq22 潜在，F8） |
| H8 | 辐射体积源 | `q=εσ·(S/V)·(T_amb⁴−T⁴)`，四阶量用 `−ΔT(T+Ta)(T²+Ta²)` 分解 | `_thermal_base.py:262-298`；`_shared_io.py:1198-1222` | 一致 | 正确 |
| H9 | 反应热 | `Q=−ΔH·R`（ΔH 负=放热），落 S 时 `/c·v_scale` | `common/_reaction_base.py:186-230`（fixDH/NASA7 两条）、`:413-456`（路由） | 一致 | 正确 |
| H10 | 出生焓 | `TF.dS += (T_s−T_f)·ṁ/(ρ_phys(1−ε)·v_scale)` | `_reaction_base.py:647-680` | 同一函数 | 正确 |
| H11 | 温度归一化 | `T=v_ref+S·v_scale`，写侧逆映射 | `common/_scalar_base.py:26-42`；`_shared_io.py:50-79` | 一致，**无任何钳位** | 正确（R24 合规） |
| H12 | 温度边界 | fixedValue 存归一化值；zeroGradient 镜像；NEE 抗反弹 | `LBM2D/_bchandler_scalar.py:65-126`；ax `_step_sources.py:1610-1687`；3D 未核实 | 2D/ax 已核 | 部分（3D 未核实） |

数值抽查（把 park6 879 K 的数代进去）：

- k_g：Sutherland μ(879)=4.151e-5 Pa·s，cp=1141.8 ⇒ cv=845.0 ⇒ `k=μ·cv·(1.32+1.77·296.8/845)=0.0681 W/(m·K)`，与 OpenFOAM 同量级 ✓
- cp：N2 NASA7 低段 Horner(300)=124.83 × R(8.3144)=1037.9 J/(kg·K)，真值 1040 ✓；两段在 1000 K 接续（都 1169.5）✓
- α_g：ax/3D 同用 eucken ⇒ `0.0681/(0.3833·1141.8)=1.556e-4 m²/s`；唯一差别来自导热律（见 F0 更正）
- α_s：wood `0.2046/(630·1800)=1.80e-7 m²/s`，`dt/dx²=2.5e3` ⇒ `D_lu=4.5e-4`，`τ=0.5014` ✓
- 换热：`h_sav=2.0×1e5=2e5 W/(m³K)`，`c_f=175.1`、`c_s=630·1800=1.134e6` ⇒ `a=2.86`，`q/ΔT=165 W/(m³K)`，上限 `c_f ΔT(1−e^{−a})=16500` 与 `q(ΔT=100)` 一致 ✓
- 辐射：150 s 时 ax 带功率 10.645 W、3D 3.677 W（`3D 壳更热但吸热更少` ⇒ 负反馈）✓
- 反应热：`dH=ΔH[kJ/kg]·consumed[kg/m³]` 直接得 J/m³（历史 `*ref_mmass` 曾放大 ~36× 已修）✓

## 2 组分扩散与质量账

| # | 物理量/机制 | 公式 | 实现位置 | 三格式一致 | 判定 |
|---|---|---|---|---|---|
| D1 | `Σg=ρY` 约定 | 2D：`Σg=ρ·S`（S=Y）；3D concentration：`raw_S=φ`、`S=φ/Σφ`；ax：φ 由 `ΣH/r` 反算 | `LBM2D/_chemical.py:37-44`；`LBM3D/_evolution.py:1657-1678`；`LBM_ax/_chemical.py:51-77` | 存储约定不同（见 F6） | 各自正确 |
| D2 | 逐组分 D | `set_specie_diff` → `_D_phys` → `_init_mrt_rates` | `common/_shared_io.py:1036-1048`；`common/_specie_base.py::specie_diff_coefficient` | 一致；不复用 `fluid_diff_coefficient` | 正确 |
| D3 | `D_lu` 地板 | `D_lu < 3.3333e-5` ⇒ `ω=1.99960` | 2D warn `LBM2D/_scalarField.py:110`；ax raise `LBM_ax/_io.py:2027-2049`；3D 静默 `LBM3D/_scalarField.py:74-78` | **不一致**（响亮度） | 见 F5 |
| D4 | 扩散通量和为零 | 需要 correction velocity 或等价约束 | 全仓无实现（grep 只命中 pyro projection 的 mobility） | 三格式全缺 | 见 F4 |
| D5 | `diffusionForm` | concentration / mass_fraction / mass_fraction_porous | `config/_species_diffusion.py:38-52` | 3D 也接受 mass_fraction | 与 R31/L11 文档冲突，见 F7 |
| D6 | R89 相位对齐 | 气相碰撞相消费 dS、固相 `update_dS` 前应用旧 dS | 2D `_step_sources.py:635`→`:659`；3D `:1682-1688`→`:1689`；ax `:1589-1595`→`:1597` | AB 三格式一致；AA/SLBM 未核实 | 正确（AB）；其余未核实 |
| D7 | 反应速率量纲 | 一阶 Park：`k=A·T^b·e^{−Ea/RT}`，单位 1/s | `_reaction_base.py`（活性律只乘 kg/m³ φ） | 一致 | 正确（一阶）；`kinetics_unit` 是死参数，见 F10 |
| D8 | 入口/出口组分 | 入口 fixedValue 物理质量分数；出口 zeroGradient；ax 开面补 `w_miss·φ·(1∓3u_z)` | `_shared_io.py:709-710`；ax `_step_sources.py:1148-1162`、`:1526-1541` | ax 补项缺 ρ（潜在） | 见 F3 |
| D9 | 干燥 | moisture→H2O，质量从固相水分进气相 | `_reaction_base.py`（D0） | 一致 | 正确（未见重复计入） |
| D10 | 全局气相质量 | `total_gas_source` / `pyro_lattice_increment` / 出口 | `LBM3D/_pressure.py:120-132` | 3D 无「体积源出口」= 没有把多孔源项产生的体积流引出域的机制（`pyroVolumeProjection` 只有投影，无出口） | 正确（与日志一致） |

数值抽查：

- 一阶速率：R1（A=1.08e10、Ea=1.48e5）⇒ k(300 K)=1.7e-16 1/s、k(879 K)=17.4 1/s ⇒ 低温完全冻结 ✓
- ΣY 漂移（D 不等时）：`ΔY=0.2`、`|ω_A−ω_B|≈0.01` ⇒ 每步局域 `max|ΣY−1|` ~1e-3，实测峰值 3.17 %，全局组分总量相对漂移 −3.6e-12（numpy D2Q5 探针，30000 步）⇒ **全局质量守住、点态 ΣY 不守**（F4）
- 3D 浓度式 `ΣS≡1` 由构造保证（每次恢复都除以 `Yall`），代价是 `Σφ` 可以漂（只有上界守卫）

## 3 发现（按严重度）

**F0（更正，非缺陷）**「ax 的 eucken 支漏 1/(1−ε)、与 3D 差 2.44×」——不成立。3D 的 `fluid_diff_coefficient` 在
`conductivity_model == EUCKEN` 时同样跳过孔隙除数（`_thermal_base.py:82-89` 的守卫），ax 在
`LBM_ax/_step_sources.py:509-513` 也跳过，两侧注释都说明这是 OpenFOAM 的 `alpha_g=k/(φρcp)` 之外的另一条
basis（OF 该表无孔隙曲折项）。那个 2.44× 是拿 ax-eucken 与 3D-poly 比出来的，导热律不同而非记账不同。
真正的潜在不对称只剩 ax 的 `flowProperties.fluidDiffusivityDensityBasis: physical` 支（`:514-515`）也不除 ε，
而 3D 的物理密度支会除；该键全库 0 个 config 使用，且加载器对 2D/3D 直接拒绝（`_config_loader.py:778-786`）。

**F1（已修，活风险）** `analytic_exchange_heat` 的小 `a` 相消。f32 实测 `(1−e^{−a})/a`：a=1e-5 偏高 0.14 %、
1e-6 偏低 4.6 %、1e-7 偏低 40 %、1e-8 **恒 0**（换热被静默关掉）。park6 的 a≈2.86 远离危险区，但任何
`h·S·dt ≲ 1e-6·c_f` 的算例都会静默失去气固换热。已改为 `a<1e-3` 走 `1−a/2+a²/6`（截断 4e-11），
`a≥1e-3` 仍走原式 ⇒ 归档算例逐位不变。门 `tests/core/test_heat_audit_fixes.py`（a=1e-8/1e-7/1e-6/1e-5 四条
+ a=2.856 闭式对照）。

**F2（已修，活风险·静默）** `set_solid_density` 不播种 `rhos_ref`。`solid_diff_coefficient` 的 DERIVED 支除以
`max(rhos_ref, tol)`，tol=1e-8 ⇒ α_s≈1e7 m²/s ⇒ τ 爆、ω→0，**固相导热被冻结而所有有限性检查全绿**。
只有 `set_porous_solid` 会播种（`_shared_io.py:1150-1157`）。已在该 setter 里补播种；门同上（第 6 条腿）。
当前两个 concrete 算例 `temperature: false` 故不可达。

**F3（已修）** ax 开面入流组分补偿少乘 ρ：`:1526-1541`/`:1559-1574` 写 `phi += w5[4]·sp_S·factor`
（`sp_S` 是质量分数），而同文件 `_open_z_scalar_missing`（`:1148-1162`）写 `r·w5[q]·phi·factor`。ax 常驻
`set_rho_unity`（ρ_lattice=1）时两者数值相同，一旦 ax 跑非单位密度就错。修法（已落地）：四处统一
`phi += rho·w5[q]·sp_S·factor`，`rho` 与紧邻的 `S = phi/rho` 同源；门
`tests/core/test_ax_open_face_species_rho.py`（2 腿，撤一处即红）；rho≈1 时逐位不变，旧树可直接配对。

**F4（未修，设计缺口）** 缺 correction velocity。各组分 D 不同时点态 `ΣY` 不守恒（实测峰值 3.17 %），
全局各组分质量守恒（−3.6e-12）。三格式三个不同的兜底：2D 把残差塞给惰性组分、3D 归一化 `ΣS≡1` 让 `Σφ` 漂、
ax 无兜底。park6 的挥发分共用同一 D，故该算例不发作；多 D 算例（如 CO2/H2O 分离）会。

**F5（已修）** `D_lu` 地板：2D 警告、ax raise、3D 静默地板（`LBM3D/_scalarField.py:74-78`）⇒
3D 里把 D 写低 300 倍会被静默抬到地板并过度扩散，无任何日志。修法（已落地）：3D `_init_mrt_rates` 补两条
`RuntimeWarning`（温度场 D 未设；`D_lu < (TAU_MIN−0.5)/4 = 2.5e-5` 点名 D_lu 与 TAU_MIN），与 2D
`LBM2D/_scalarField.py:132-156` 同款；门 `tests/core/test_scalar_floor_3d_is_loud.py`（3 腿，含"健康 D 不告警"
负腿）。纯日志，读数逐位不变。

**F6（未修，能力差异）** 点态守恒口径三格式不同（D1 行）：2D `Σg=ρS` 直接是 φ；3D 浓度式存归一化 S + 绝对
`raw_S`；ax 由 `ΣH/r` 反算。跨格式比对必须走 `raw_S`/φ，不能比 `S`。

**F7（未修，文档冲突）** 3D **接受** `diffusionForm: mass_fraction`（`config/_species_diffusion.py:38-52`
的 `dimension in (2,3)` 且 AB+BGK），而 AGENTS R31/L11 写「3D 必须 concentration（仅 2D AB 支持）」。
按 §0「冲突时以本文件 + 当前代码实测为准，并在同一次改动里把冲突修回文档」，二者必有一处要改。
另外 `_check_species_transport_error` 只在 mass_fraction 形态下跑 ⇒ 默认的 concentration 形态没有任何
运行期守卫（`Σφ` 超容量也不报）。

**F8（已结案：不是缺陷，是登记在案的遗留簿）** 复核 `_border_layer_sv`（`app.py:1575-1590`）后确认：
`sv=a_s·λ/dx` 是 Zuk(2022) Eq.22 的原式（函数 docstring 明写「the shell's TOTAL absorption still grows
under refinement — a property of the paper's own formula」），`bandEnergyBook: zukEq22` 的 `--check-config`
文案与运行期日志都点名「LEGACY book: integrated power grows as 1/dx; quote dx when comparing legs」；
`bandPasses` 在该簿下被显式忽略并打 WARNING（`app.py:2023-2029`），不是静默回退（R16 满足）。
与 continuous/physical 不可比是设计意图（用于复现归档腿），不是切档不连续的错误。park6 用 continuous，
该簿不可达。⇒ 保留登记，不修。

**F9（未修，默认值不对称）** `_fluid_capacity_volumetric`：ax 默认 **True**、2D/3D 默认 **False**。2D 语料
无多孔传热算例故不可达；但若有人在 ε=0.4 的多孔件上跑 2D 传热，c_f 会高 2.5×（q 高约 1.8×）而无任何提示。
建议加载期在「有 solid 且多孔」时若无该键则 warning 点名。

**F10（未修，休眠）** `kinetics_unit` 只被 `_lmh_ads` 读，活性律恒按 kg/m³ 乘 φ。一阶 Park 无碍；二阶反应若
按 `(m³/mol)^{n−1}/s` 配置会差 ~1/M（tar 量级 10×）。应在加载期按反应级数拒绝非 kg 基单位。

**F11（未修，休眠）** `Trange` 双占用：`set_fluid_capacity_NASA7`/`set_solid_capacity_NASA7` 覆盖 `Trange`
（`_shared_io.py:764`/`:895`），而 emissivity UDF 的 device kernel 把 `Trange[0]`/`Trange[1]−Trange[0]`
当归一化带用（`common/_evolution_udf.py:108-111`、`:240`）。当前无 config 同时开 `emissivityUdf` 与
`refreshBackend`，不可达。修法：UDF 改读 `v_ref/v_scale`。

**F12（已修，活缺陷·几何）** ax 的球体填充沿 **z 轴整体偏移半格**。`axisymmetric_sphere_occupancy`
（`src/LBM/GEO/_volume_fraction.py:312`）把格 j 建成 `[(j−0.5)dx, (j+0.5)dx]`（节点居中），而径向格
`[i·dx,(i+1)dx]`、`cell_weights` 的 `r=(i+0.5)dx`、以及采样器的 `z=(k+0.5)dx` 都是格心居中。
纯平移不改体积 ⇒ 任何守恒门都看不见（Σ=5.1481e-06 m³ 两侧逐位相同、等于解析值），但把表面挪了半格：

| 量（park6 标定，R=12.7 mm，球心 0.150 m，DX=1 mm） | 修复前 ax | 修复后 ax | 3D |
|---|---|---|---|
| 球心质心 z（体积加权积分） | **150.5000 mm** | 150.0000 mm | 150.0000 mm |
| 极线最后被覆盖的格 | 163 | 162 | 162 |
| 格 162 的覆盖（`solid/0.6`） | 1.000（全满） | 0.680（切格） | 0.693（切格） |
| 格 163 | 0.180 | 0.000 | 0.000 |

读数含义：采样器把 `TS_surface` 放在 z=0.162 ⇒ 格 162。修复前 ax 的格 162 是**全满多孔格**、
3D 的是 **69 % 切格**，两边的"表面温度"根本不是同一个物理量（差一个热容 + 一个表面通量口径），
这与 §3 里"表面读数随离散化漂 ±22 K"是同一件事的几何根因。修复后 ax/3D 在格 162 上一致到
0.013（剩余差是环面 vs 立方体两种格形，属正当差别）。

门：`tests/core/test_ax_sphere_axial_alignment.py`（4 腿：质心落在配置值 ±1e-9、体积对解析值、
ax 与 3D 的极线最后覆盖格相同、覆盖沿极线单调）；**种回验证**：把该行改回 `(j−0.5)dx` ⇒ 质心腿
报 `150.5000 mm, expected 150.0000 mm`，恢复后 4 passed。
探针：`scripts/experiments/probe_ladder_occupancy.py`（阶梯格的 solid/rhos 归类）、
`scripts/experiments/probe_sphere_placement.py`（质心/上下极点/体积三联）。


## 4 未能核实

1. 3D 的 `fixedValue` 温度盖章 kernel 与零梯度实现（`LBM3D/_boundary.py` 只读到 `:983` 的注释）。
2. ax 出口标量补偿 `w_miss·φ·(1∓3u_z)` 的落点行（只确认注释在 `_step_sources.py:1519`）。
3. `D0_drying` 的 `deltaH` 是否已含汽化潜热（全仓 grep `latentHeat|evapEnthalpy` 无命中 ⇒ 无独立通道）。
4. 3D 孪生的实际 `dx/dt`（config 里 `geometry.dx|dt` 为 null，取值来源未定位）⇒ 未能把 3D 的 `D_lu` 与 ax 对齐。
5. `_evolution_udf` 的 f32 faster-math 是否额外降低 `ti.exp` 精度（按约束未起 GPU）。

## 5 本轮修复

| 缺陷 | 改动 | 门 | 归档影响 |
|---|---|---|---|
| F1 小 `a` 相消 | `common/_thermal_base.py::analytic_exchange_heat` 加 Taylor 支 | `tests/core/test_heat_audit_fixes.py`（6 腿） | 无（a≥1e-3 走原式，park6 a≈2.86） |
| F2 `rhos_ref` 未播种 | `common/_shared_io.py::set_solid_density` 末尾播种 | 同上第 6 腿 | 无（无 temperature+derived 的 concrete 算例） |
| F12 ax 球体轴向半格偏移 | `GEO/_volume_fraction.py:312` `z_lo = j*dx − zc` | `tests/core/test_ax_sphere_axial_alignment.py`（4 腿） | **有**：ax 的所有球体算例球心归位 0.5 mm，表面格从全满变切格；`runs/park6_judge150/axisym` 等旧树产自偏移格，需重跑后与新树配对读数 |

**F13（已修，活缺陷·纯流 3D 初始化）** `src/LBM/LBM3D/_initialize.py` 的 `init_simulation` 无条件读
`self.TF.conductivity_model`（两处 Eucken 前置契约），而纯流 3D（`chemistry: false, temperature: false`）
根本没有热场 ⇒ 第一次 `init_simulation()` 就
`AttributeError: 'LBM3DSolver' object has no attribute 'TF'`（经 `src/LBM/run/runner.py:638 _run_verify` 触发）。
发现路径：`tests/scalar/test_mass_fraction_3d.py` 自 2026-11-05 起整模红（校验器规则 `afd90129` 新增
"needs T"），把夹具改成 `temperature=True` 后剩最后一条仍是纯流用例，才把它暴露出来。
处置：`_tf = getattr(self, "TF", None)`，两条契约改为 `if _tf is not None and _tf.conductivity_model == …`
（无热场时契约空过，符合语义）。门 `tests/core/test_pure_flow_3d_init.py`（2 腿：源码普查 + 真建纯流 3D
调 `init_simulation()`，修复前必红）。
