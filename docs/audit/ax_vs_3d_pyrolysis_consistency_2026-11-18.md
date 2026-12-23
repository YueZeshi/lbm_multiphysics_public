# ax 与 3D 热解实现一致性审计（2026-11-18）

> 问题：`LBM_ax` 与 `LBM3D` 的热解（反应 + 相间换热）实现**逻辑一致**吗？读数差 1.6–2.4×
> 是动力学差异还是温度差异？
>
> 数值判决（150 s、六温度、四项判据）见
> [lbm3d_vs_lbm_ax_verdict_zh_2026-11-16.md](lbm3d_vs_lbm_ax_verdict_zh_2026-11-16.md)；
> 本文是**代码角色级**对比 + 一条把它们钉死的常驻门，绑定代码树 `808a435f`（2026-11-18）。
> 行号均绑该 commit。

## 1 一句话结论

1. **速率律是一致的**：同一温度、同一库存下，ax 与 3D 的每步消耗分数相对差 **2.2e-6**
   （新门 `tests/core/test_ax_3d_reaction_rate_parity.py`，见 §5）。3D 的 Arrhenius LUT 不是
   量化近似：它把 `-Ea/(R·T)` 按 `1/T` 线性插值，数学上恒等于直算（仅 f32 舍入）。
2. **差值 2.2e-6 之外的全部偏差都是热的**：把每个转化率换算成「等效等温驱动温度」`T_eq`
   （`k_eq = -ln(1-X)/t`，用 Park R1–R3 反解），3D 的 `T_eq` 比 ax 高 **+11.2 … +15.0 K**，
   而实测固相温度带（球心 .. 表面）正好是 **+6.6 … +24.2 K** —— 落在带内。
   ⇒ 「3D 多烧 1.6–2.4×」等价于「3D 固相更热 11–15 K」，不需要任何速率常数修正。
3. **7 处真实分歧已全部收口**（§4，2026-11-18）：B1 / B2 / B4 / B5 / B6 / B7 六处**缺陷级**已修并各带常驻门；
   B3（竞争支路）**不移植**，按 `k·dt` 定量定界（本算例效应 **≤ 0.3 K**：`k·dt ≤ 1.7e-2` 只在最热表层格，
   反应主体 `T_eq≈560–600 K` 处 `k·dt ≤ 6e-6`；换算式见 §4 B3 行）—— 与实测 11.2–15.0 K 的差不同量级。
   六处修复**都不改变本算例的判决**：park6 颗粒是 `solid=0.6`（`0<solid<1`），体积换热门两格式都放行；
   管道薄壳 `solid=1` 的气侧通路先由定温壁（`808a435f`）显式补，再由 B1 的通用面通量（`_apply_solid_interface_flux`）
   覆盖未标 `fixedWall` 的固壁；B4/B6 只对 `coef != 1` 的多反应物式生效（park6 全是单反应物、系数 1）。

## 2 角色 × 格式表

| # | 角色 | 3D | ax | 同口径？ |
|---|---|---|---|---|
| ① | Arrhenius 求值 | 共享 `common/_reaction_base.py:279` `batch_arrhenius`，89 bin × 44 K LUT | `LBM_ax/_chemical.py:377` 直算 | **是（数值）**：LUT 在 `1/T` 上线性插值，恒等于直算；差 2.2e-6 来自 f32。**T>4216 K 时 LUT 钳位成平台**，ax 无上界（本算例无关） |
| ② | 消耗量积分 | `:459` `update_dS` → `:520` `consumed = phi*(1-exp(-K dt))`，竞争组联合积分 | `:489` `update_dS` → `:238-245` `kr_first=kr/S_first`，`consumed=S*(1-exp(-k dt))` | **是**：单反应物 `coef=1` 时两式代数恒等（`kr_eff` 已含 `S^coef`，除以 `S` 正好还原） |
| ③ | 竞争支路 | `:327` `_rebuild_competition_groups` + `:512-545` 联合解析积分 | **无竞争组**，逐支积分后 `:398` `_scarcity_scale` 裁剪 | **否（B3，已量化）**：差 `O(k·dt)`，门 `test_competition_branches_agree_while_k_dt_is_small` 在 `k·dt≈1e-4` 判 1e-3 内（实测 2.66e-5） |
| ④ | 多反应物（非基元） | `:556-578` 只折首反应物幂 | `:595-608` 每个反应物 `conc^coef` 都折 | **否**（B4） |
| ⑤ | 反应区门 | `:361` `_is_wall_boundary` 只看域面；`react_zone` 在 3D **不存在**；`solid>=1` 由 `skip_pure_solid` 排除（B2） | `:507-509` `is_bnd` 含 `solid>=1`、`react_zone==0`、域面 | **近似**（B2 已修；3D 无 `react_zone`） |
| ⑥ | dS 装配与符号 | `:425-456` `dT = -dH/(C·v_scale)`，`has_solid`→TS，否则 `solid<1`→TF、`==1`→TS | `:450-486` `dT = -dH_solid/(cp_s·rhos·v_scale)`、`-dH_gas/(cap_f·v_scale)` | **是**（同号同归一；`has_solid` 且 `solid==0` 时 3D 丢热、ax 记 TS —— 本算例不出现） |
| ⑦ | 固相热容 | `_thermal_base.py:244` `solid_capacity_m*max(rhos, tol)`；MIXTURE 分母 `rhos` | `_collision.py:160` `solid_capacity_model`；MIXTURE 分母 `ΣS_k` | **近似**（B6）：`ΣS_k == rhos` 时相同；3D 另有 `capacityReference`（rhos_ref），ax 无 |
| ⑧ | 气固换热 | 体积项 `_evolution.py:598`/`:1799`：仅 `0<solid<1`；**面通量** `_apply_solid_interface_flux`（`_evolution.py`）：`solid>=1` 且未标 `fixedWall` 的固壁 ⇄ 邻接气格，`h=2k_g/dx`，两角色同一 `analytic_exchange_heat` ⇒ 逐位抵消 | 体积项 + 面通量 `_step_sources.py:1450`（含 `solid>=1`，`h=2k_g/dx`，环几何 `a2=r·dx`） | **是**（B1 已修，2026-11-18）：同 `h`、同 `analytic_exchange_heat`；差 3D 用笛卡尔 `dx`、ax 用环面 `r·dx`。2D 口径不同：单格 LTNE（`LBM2D/_step_sources.py:684-704` 的 `solid>0` 门把 `TF.dS`/`TS.dS` 都写同一格） |
| ⑨ | 质量源换算 | `_pressure.py:135` `pyro_lattice_increment` | `_flow.py:48` 同一函数 | **是**（逐字镜像） |
| ⑩ | 生焓伴随项 | `_reaction_base.py:656-680`（`_pyro_mass_enthalpy` 门控） | `_chemical.py:684-700`（同门控） | **是**：`(T_s-T_f)·drho/rho`，cp 对消 |

## 3 数值归因：差值是温度，不是速率

`python scripts/experiments/ax_vs_3d_pyrolysis_parity.py --t 150`（读 `runs/park6_six/T{633..831}_{ax,3d}150`）：

```
Twall  X_ax      X_3d      X3d/Xax  Teq_ax   Teq_3d    dTeq  dT_center dT_surf
T633  5.169e-07 3.015e-06    5.833   387.57   407.98  +20.41     +6.65  +12.90
T688  6.351e-04 1.518e-03    2.391   482.68   496.82  +14.15     +7.83  +15.58
T736  6.752e-03 1.535e-02    2.274   522.47   537.44  +14.97     +8.81  +17.34
T783  4.572e-02 8.691e-02    1.901   558.47   571.67  +13.20     +9.48  +17.12
T831  1.775e-01 2.814e-01    1.585   587.46   598.68  +11.23     +9.16  +24.21
```

判据：`dTeq` 落在 `[dT_center, dT_surface] ± 2 K` 内。T688–T831 **全部在带内**（脚本 exit 0 于这四条）；
T633 出带是因为 `X ≈ 1e-6`（未点燃，差值由一两个格子的数值噪声主导，不是物理）。

读法：`dTeq` 与 `dT_center` 只差 5–6 K、与 `dT_surface` 只差 2–9 K —— 说明反应有效温度介于球心与表面
之间（反应带在壳层几格深处），没有任何剩余裕度留给「速率常数不一致」。若速率律真差 2×，
`dTeq` 会需要 25–30 K 的温差，超出实测带。

## 4 真实分歧清单

分级：**D** = 缺陷（会产生错读数）；**C** = 口径差（条件不满足时等价）；**R** = 已登记/有意。

| ID | 级别 | 分歧 | 出处 | 对本算例的影响 |
|---|---|---|---|---|
| B1 | **D** | ~~3D `solid==1` 面对气体绝热~~ **已修（2026-11-18）**：新增 `_apply_solid_interface_flux`（气侧/固侧配对，`h=2*k_g/dx`，`analytic_exchange_heat`）+ 主机普查 `_ensure_solid_face_exchange`（无 `solid>=1` 面则整支不 launch） | `LBM3D/_evolution.py`（新内核）、`LBM3D/_core.py:232`（`_solid_face_exchange`）；参考 `LBM_ax/_step_sources.py:1450-1484` | 修前探针 40 步气侧 `TF=300.000 K` 恒不动，修后 `884.659 K`（ax `737.822`，差来自环几何与默认物性）；无 `solid>=1` 未 flag 面的算例（park6 颗粒 `solid=0.6`、30 s 圆管全 `fixedWall`）census 为 False ⇒ **逐位不变** |
| B2 | **D** | ~~3D 在 `solid==1` 格照反应、ax 不反应~~ **已修（2026-11-18）**：共享 `Reactions` 的 `skip_pure_solid` 开关（`_reaction_base.py:236`），3D 置 True（`LBM3D/_core.py:566`），`update_dS` 把 `solid>=1` 并入 skip 支路写零源；2D 保持 False | `_reaction_base.py:485-492`；`LBM3D/_core.py:566` | 修前探针 3D 0.8656 / ax 0（`k·dt≈1`），修后 0/0；park6 无「solid==1 且带反应物」的格子 ⇒ 位级无影响。**2D 已量（2026-11-18）**：2D 是单格 LTNE（`solid` 只是体积分数，同格有气相碰撞相去消费源项），`solid==1` 格照常反应，分数 2.740645409e-02 与 3D 纯气格**逐位相同** ⇒ 2D 保持 `skip_pure_solid=False` 是设计选择、不是遗漏；特征化腿 `test_2d_pure_solid_cell_still_reacts_by_design` |
| B3 | **C（已量化，未移植）** | 竞争支路：3D 联合积分（`K=Σk`，`consumed_total=phi(1-e^{-K dt})`、按 `k_r/K` 分配），ax 逐支积分 + 稀缺裁剪 | `_reaction_base.py:327/512-545` vs `_chemical.py:398` | **按 `k·dt` 定界**（2026-11-18）：差 = `O(k·dt)`（等 `k` 的 n 支：`n(1-e^{-k dt})` vs `1-e^{-n k dt}`，相对差 `≈(n-1)k·dt/2`）。park6 150 s 腿 `DT=0.0025 s`，Park R1–R3 的 `k_sum(T)`（`1.08e10 e^{-148000/RT}+4.38e9 e^{-152700/RT}+3.75e6 e^{-111700/RT}`）：T=558 K→3.0e-4/s（`k·dt=7.6e-7`）、600 K→2.3e-3（5.9e-6）、831 K→6.8/s（**1.7e-2**）。反应主体在 `T_eq≈560–600 K` ⇒ 相对差 ≤6e-6；最热表层格 ≤1.7e-2 ⇒ 折算 `T_eq` 偏置 `= (k·dt)/(Ea/(R T²)) = 1.7e-2/5.7e-2 ≈ 0.3 K`，对比实测 11.2–15.0 K ⇒ **B3 不是跨格式差的来源**，故不移植（改参考格式数值、风险高、收益为 0）。stiff 腿（`k·dt≈1`：900 K + `dt=1e-2 s`）仍会显形：3D 0.8656 vs ax 1.0000。门见 §5 两条腿；退役条件：出现 `k·dt ≳ 0.1` 的算例时把竞争组移植到 ax |
| B4 | **D（已修 2026-11-18）** | 非基元多反应物：共享 2D/3D 只折首反应物（且 `ds` 少除 `ν_first`），ax 折叠全部反应物 | 修法：`_reaction_base.py::Reactions.update_dS` 在 elementary 折叠之后加 `else:` 支路，按 `Π[S_j]^ν_j`（绝对浓度：3D `raw_S`、2D `S·rho`、FIX 用 `S`）折 `kr_folded`，再把首反应物多出的幂 `ν_first−1` 折回；`reaction_with_kr_analytical` 里 `ds /= ν_first`（`consumed` 是首反应物质量）。参考 ax 的 `_chemical.py:596-608` + `:262` 的 `-consumed·r_c/first_coef` | 修前 3D 侧「2 wood + 1.0 O2」按 wood 一次方给速率（O2 翻倍完全无影响）；修后门实测每步分数 3D `2.806589603e-01` = ax `2.806589603e-01`（rel **0.000e+00**），活性腿 `f(2c)/f(c)` 两侧同为 `1.719341`。仓内真在用的 4 条多反应物式（`configs/studies/biomass_gasifier_{2d,ax}.yaml`：2 char+1.0 H2O、char+1.0 CO2、2 char+1.25 O2、2 wood+1.25 O2）在 **2D/3D** 侧数值会变（ax 侧不变，它就是参考口径） |
| B5 | **D（已修 2026-11-18）** | 固相 `MIXTURE` cp 分母：3D 分子含**所有** FIX 物种、分母却用 `rhos`（= porosityEvolution 维护的 Σ **is_solid** FIX `S`），两者不同源 | 修法：`_thermal_base.py::solid_capacity_m` 的 MIXTURE 支路分子/分母都用同一批 `is_solid` FIX 的 `Σcp_k·S_k / ΣS_k`；`denom <= tol`（夹具未标 `is_solid`）时退回历史「所有 FIX / `rhos`」口径，避免 cp 归零。参考 ax 的 `_collision.py:143-156 fix_mass_weighted` | 门 `tests/core/test_solid_mixture_capacity_parity.py`（2 腿）：同一配比 3D = ax = **1520.000**（旧 3D 公式给 6519.500，因它把非固体 `imposed` 的 9999 也算进来再除零）；活性腿配比 0.6/0.4→0.2/0.8 两侧同步 **1520→1040**。未开演化（`rhos=0`）的 3D 算例旧公式把 cp 放大到 `tol` 地板量级（反应热分母随之失真） |
| B6 | **D（已修 2026-11-18）** | `first_coef != 1` 时 ax 反应热多乘 `first_coef`：`dH = deltaH·consumed·first_coef` | 修法：`_chemical.py::reaction_rate_analytical` 的 `isFixDH` 支路改为 `dH = deltaH·consumed`（`deltaH` 是**每 kg 首反应物**，`consumed` 正是那份质量 ⇒ 系数不得再出现），与共享 2D/3D `_reaction_base.py:193` 同代数；`first_coef == 1` 的式子逐位不变 | 门：parity 文件的多反应物**热腿**（`deltaH` 开/关两次探针之差隔离反应热）3D `6.236866e-03` = ax `6.236866e-03`（rel **0.000e+00**）；A/B 旧树同腿 ax `1.247373e-02`（恰 **2×**，`ν_wood=2`）⇒ 腿有牙。`biomass_gasifier_{2d,ax}.yaml` 的 4 条多反应物式在 ax 侧热源减半 |
| B7 | **D（已修 2026-11-18）** | 3D SLBM 腿每步算**两次**化学（源项 kernel + macro），且固相库存消费「输运前」dS、气相消费「输运后」dS ⇒ R89 同相位被破坏 | 修法：`_slbm.py::_slbm_source_step_kernel` 删掉重复的 `update_dS`（反应源只在 `slbm_macro_recovery` 算一次，`chem_delay` 门控在 `update_dS` 内部）；`_evolution.py::_slbm_macro_chemistry` 把 FIX 库存应用移到 `update_dS` **之前**（对齐 AA `:681-689` / AB `:1894-1904`） | 门 `tests/core/test_slbm_gas_solid_ledger.py`（3 腿）：首步 `char=0.000000e+00` 而 `dS_step=28.1%` 库存；3 步中段 `lost=gained=5.211525e-08`（rel **1.270e-16**）；25 步 rel `3.099e-07`。A/B 旧树同门 3 步 `gained=6.779980e-08` vs `lost=5.211525e-08`（**+30.1 %**，固相早一步）⇒ 腿有牙 |
| B8 | R | `mass_fraction` 扩散只有 2D/ax 支持（L11）；3D 必须 `concentration` | R31/L11 | 本算例两侧同 form |
| B9 | R | 3D 多孔阻力双计仅 SPHERICAL/DF 臂（L05）；ax 单通道 | R27/L05 | 本算例 `porousModel` 为 darcy 系 |
| B10 | R | 3D 独有 `pyroVolumeProjection`（压力载体容量补偿），ax 无 | `LBM3D/_pyro_projection.py` | 本算例 OFF |

**排序与收口（2026-11-18）**：按「会导致跨格式读数错」的风险排 ~~B2~~ → ~~B1~~ → ~~B4~~ → ~~B5~~ → ~~B7~~ → ~~B6~~，**全部已修**；B3 定为「按 `k·dt` 定界、不移植」（改参考格式风险 > 收益）。

**B2 的证据链**：探针 `scripts/experiments/ax_vs_3d_pyrolysis_divergence_probe.py --case solid`（修前 3D 0.865606 / ax 0；修后 0 / 0）+ 门 `test_pure_solid_cell_does_not_react` + devlog `e-2026-11-18-04`。

**B1 的证据链**：探针 `scripts/experiments/ax_vs_3d_interface_flux_probe.py --case 3d|ax|--all`（修前 3D 气侧 300.000 K 恒温、ax 737.822 K；修后 3D 884.659 K）+ 门 `tests/scalar/test_3d_solid_face_heat.py`（对账/对消/升温/不双计四腿）+ 改极性门 `tests/scalar/test_3d_fixed_wall_stamp.py`（固相床从「必须停在 305 K」改为「必须被气侧加热」）+ devlog `e-2026-11-18-05`。
**B4 的证据链**：门 `tests/core/test_ax_3d_reaction_rate_parity.py::test_multi_reactant_stoichiometry_and_heat_match_ax`（3D/ax 分数 rel 0、四条化学计量比 1/2、1.75/2、0.5/2 两侧都成立）+ 活性腿 `test_multi_reactant_rate_sees_the_other_reactant`（第二反应物翻倍 ⇒ 分数比 1.719341，两格式相同）+ devlog `e-2026-11-18-08`。

**B5 的证据链**：门 `tests/core/test_solid_mixture_capacity_parity.py`（同配比 3D=ax=1520.000，旧公式 6519.500；配比活性腿 1520→1040）+ devlog `e-2026-11-18-08`。

**B6 的证据链**：门 `tests/core/test_ax_3d_reaction_rate_parity.py::test_multi_reactant_heat_raises_solid_temperature_like_ax`（`deltaH` 开/关之差 3D = ax = 6.236866e-03）+ A/B 旧 ax 公式 1.247373e-02（2×）+ devlog `e-2026-11-18-08`。

**B7 的证据链**：门 `tests/core/test_slbm_gas_solid_ledger.py`（首步 `char=0` 且 `dS_step=28.1%`、3 步 `lost=gained` rel 1.270e-16、25 步 rel 3.099e-07）+ A/B 旧树（3 步 `gained` 比 `lost` 多 30.1 %）+ devlog `e-2026-11-18-08`。

## 5 常驻门：`tests/core/test_ax_3d_reaction_rate_parity.py`

九条腿，快道（`pytest -q tests/core/test_ax_3d_reaction_rate_parity.py` 实测 **9 passed，99.6 s**，Taichi CPU）：

* `test_ax_and_3d_consume_the_same_fraction`：同一 Park R1、同一 900 K、同一木料库存 `S=0.5`、
  同一 `dt=1e-3`，两侧各跑一次 `update_dS` 后比**每步消耗分数**（与浓度单位无关，不用对齐
  real/lattice）、`tar/wood = 1`（化学计量）、`dH/consumed = deltaH = 80000 J/kg`。
  实测 `fraction 3D=2.740645409e-02 ax=2.740639448e-02 rel=2.175e-06`。
* `test_pure_solid_cell_does_not_react`（B2）：`solid=1` 的纯固格，两格式每步消耗分数都必须为 0
  （实测 `-0.000e+00 / -0.000e+00`）。
* `test_2d_pure_solid_cell_still_reacts_by_design`（B2 的 2D 对照腿，特征化）：2D 的 `solid==1` 格
  **照常**反应（单格 LTNE，同格有气相碰撞相），实测分数 `2.740645409e-02` 与 3D 纯气格**逐位相同**；
  2D 若哪天改成跳过，这条会红，提醒按 R86 翻极性并补质量守恒论证。
* `test_competition_branches_agree_while_k_dt_is_small`（**B3 的定界腿**）：两条共享 `wood`、同 `Ea`
  的支路，`T=700 K`（`k≈0.10/s`）、`dt=1e-3 s` ⇒ `k·dt≈1e-4`（与 park6 腿同量级以上一档），
  3D 走竞争组联合积分、ax 走逐支+稀缺裁剪；判据相对差 ≤1e-3。实测
  `3D=1.953244355e-04 ax=1.953192404e-04 rel=2.660e-05`。
  ⇒ 「小 `k·dt` 时两格式一致」是可判定的契约，而不是靠容差蒙。
* `test_competition_gap_grows_with_k_dt`（**B3 的活性腿 R70**）：同夹具抬到 `T=900 K`（`k·dt≈2.8e-2`），
  相对差必须比 `k·dt≈1e-4` 时**大一个数量级以上**，否则「一致」可能只是两个常量相等。实测
  `rel(k·dt~1e-4)=2.660e-05 → rel(k·dt~2.8e-2)=1.389e-02`（涨 522×，3D `0.054062` vs ax `0.054813`，
  ax 偏高，与「逐支积分在 `k·dt` 大时过量消耗」同号）。
* `test_probe_is_sensitive_to_the_arrhenius_temperature`（活性腿 R70）：把反应温度抬 5 K，
  消耗分数必须变 `exp(-Ea/R*(1/905-1/900)) = 1.115` 倍（实测 **1.1137**）——否则门只是在比两个常量。
* `test_multi_reactant_stoichiometry_and_heat_match_ax`（**B4/B6**）：非基元多反应物式「2 wood + 1.0 O2 => 0.5 ash + 1.75 CO」，
  两侧每步消耗分数、三条化学计量比（O2/wood = 1/2、CO/wood = 1.75/2、ash/wood = 0.5/2）与 `dH/(-ds_wood) = deltaH` 全要比。
  实测 `fraction 3D=2.806589603e-01 ax=2.806589603e-01 rel=0.000e+00 dH/kg 3D=80000.000`。
* `test_multi_reactant_rate_sees_the_other_reactant`（**B4 活性腿 R70**）：第二反应物浓度翻倍，消耗分数必须变；
  修前共享实现只折首反应物 ⇒ 两臂完全相同。实测 `f(2c)/f(c) 3D=1.719341 ax=1.719341`（判据 > 1.3）。
* `test_multi_reactant_heat_raises_solid_temperature_like_ax`（**B6 活性腿**）：同一 `deltaH`、同一消耗量下，「`deltaH` 开/关」
  两次探针之差（隔离反应热）两格式必须相同。实测 `dTS.dS 3D=6.236866e-03 ax=6.236866e-03 rel=0.000e+00`；
  **夹具必须显式 `rhos.fill(0.5)`**——没开 `porosityEvolution` 时 `rhos=0`，热分母会落 `tol` 地板（放大 ~1e8 倍），
  那测到的是地板不是反应热。

这条门把「速率律一致」从一次性审计变成**可回归的契约**：谁再改动任一侧的 Arrhenius、
指数积分或化学计量，都会在这里红。

另有两文件门（B5 / B7，均为快道）：

* `tests/core/test_solid_mixture_capacity_parity.py`（B5，**2 passed，74.3 s**）：同配比下 3D 与 ax 的固相 `MIXTURE` cp 必须相等且等于质量加权解析值（3D=ax=1520.000，旧 3D 公式 6519.500），配比活性腿 1520→1040。
* `tests/core/test_slbm_gas_solid_ledger.py`（B7，**3 passed，48.8 s**）：SLBM 首步不得动固相库存（`char=0` 而 `dS_step=28.1%` 为活性腿）、3 步中段气固账 `rel 1.270e-16`、25 步 `rel 3.099e-07`。

B1 的面通量另有两条门（均 slow 道，须显式 `-m slow`，否则 `1 deselected` 被误读为通过）：

* `tests/scalar/test_3d_solid_face_heat.py`（1 passed，115 s）：① 主机普查为 True；② 手工 launch 后
  `d_gas = -q`、`d_sol = +q`（相对误差 < 1e-5）；③ `|d_gas + d_sol| <= 1e-6*|q|`（两角色同一表达式 ⇒ 能量对消）；
  ④ 40 步气侧从 `300.000 K` 升到 `917.219 K`（修前恒 `300.000`），把整块 `is_fixed_wall` 置 1 后普查变 False
  （与定温壁不双计）。
* `tests/scalar/test_3d_fixed_wall_stamp.py`（1 passed，8 s）：原「未 flag 的固相床必须停在 305.000000 K」
  编码的正是「没有 `solid>=1` 面通道」，与新契约相反，按 R86 **翻极性**：现断言床被加热
  （`bed_10.max() > GAS_K + 1e-3`，实测 305.018 K）且随时间升温（`bed_100 > bed_10`，实测 307.607 K）。

## 6 复现

```
python -m pytest -q tests/core/test_ax_3d_reaction_rate_parity.py -s
python scripts/experiments/ax_vs_3d_pyrolysis_parity.py --t 150
python scripts/experiments/parity_verdict_table.py --root runs/park6_six --time 150
```

## 7 本轮没做（下一轮候选）

1. ~~**B2 的修法**~~ 已修（对齐 ax：`skip_pure_solid`）。~~2D 的同一行为未量~~ 已量（2D 单格 LTNE 照常
   反应，与 3D 纯气格逐位相同，特征化腿见 §5）。**遗留已补（2026-11-18）**：纯固格带反应物会**静默**不反应 ——
   现由 `src/LBM/app.py::_warn_pure_solid_reactant`（`load_initial_conditions` 末尾，仅 `isChemical`）在加载期
   WARNING 点名「格数 + 物种」，门 `tests/core/test_pure_solid_reactant_warning.py`（4 腿）。
2. ~~**B1 的通用化**~~ 已修（`_apply_solid_interface_flux`，2026-11-18）。遗留：面通量按**格面**记账
   （笛卡尔 `dx²·h`），未按 R88 做解析接触面积积分；3D 与 ax 的 `h` 同代数、几何测度不同（笛卡尔 vs 环 `r·dx`），
   与 L19 的面积口径一起收敛仍是欠账。2D 的「单格 LTNE」不是同一缺陷，未改；是否统一成面通道另议。
3. ~~**B3 的 ax 侧竞争组**：把 `_rebuild_competition_groups` 移植到 ax~~ **决定不移植**（2026-11-18）：
   B3 的量级已按 `k·dt` 定界（§4 B3 行），在 park6 全部 150 s 腿上 `T_eq` 效应 ≤0.3 K，而移植会改
   **参考格式**（ax）的数值、需重跑六温度基线。已改为两条门（§5 第 4、5 条）把边界钉住：
   `k·dt≤1e-3` 判一致、`k·dt` 变大时差必须变大。**退役条件**：出现 `k·dt ≳ 0.1` 的算例
   （高温 + 大步长，例如 900 K 以上着火的 coarse-dt 研究）时再移植。
4. ~~**B4**~~ → 已修（`update_dS` 的 `Π[S_j]^ν_j` 折叠 + `ds /= ν_first`，2026-11-18）。**遗留**：这是**幂律**折法
   （共反应物在 `dt_eff` 内冻结），不是基元律；真基元律仍要走 `kinetics: elementary`（共享的进度变量折叠）。
   `biomass_gasifier_{2d,ax}.yaml` 的 4 条多反应物式在 2D/3D 侧数值已变，未重跑那两个算例的基线。
5. ~~**B5**~~ → 已修（`solid_capacity_m` 分子/分母同为 `Σ is_solid S`，2026-11-18）。**遗留**：`denom<=tol` 的
   历史回退口径保护的是「夹具没标 `is_solid`」；配置路径由 `_config_loader.py:2483` 标，但代码驱动的
   纯 Python 夹具仍可能落回退分支（门里已用 `is_solid=True` 显式标注）。3D 另有 `capacityReference` 未与 ax 对齐。
6. ~~**B6**~~ → 已修（ax `dH = deltaH·consumed`，2026-11-18）。**遗留**：`first_coef != 1` 的多反应物式在 ax 侧
   热源减半，`biomass_gasifier_ax.yaml` 基线未重跑。
7. ~~**B7**~~ → 已修（SLBM 只算一次化学 + FIX 库存在 `update_dS` 前，2026-11-18）。**遗留**：SLBM 的 `rhos`
   只在 `poro` 分支更新（`_evolution.py:886`），未开 `isPoro` 的 SLBM 热算例 `rhos` 恒 0 ⇒ 反应热/换热分母落 `tol` 地板；
   本条是 B5/B6 热腿撞到的同一个坑，未修（超出「格式一致性」范围，属 SLBM 自身初始化契约）。
8. 以上都已进 `tests/docs/experiments/open_items_inventory_2026-10-22.md` 的增量口径（见该文件）。

