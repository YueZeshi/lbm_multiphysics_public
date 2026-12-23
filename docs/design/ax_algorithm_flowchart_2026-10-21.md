# ax 算法流程图与公式表（现行开发树）

日期： · 树：`develop` @ `f1400adb`（含 `1b413d9e` 的仿射压力台账 + 化学真实 ρ，
TDW 已删档） · 图：`docs/figures/ax_algorithm_flowchart.png`
生成脚本：`scripts/experiments/draw_ax_algorithm_flowchart.py`（改文字/公式后重跑即可）

本文是**代码口径**的摘录：每条公式都对应 `src/LBM/LBM_ax/` 里的一个 `@ti.func`/`@ti.kernel`，
不是理想化推导。行号绑 `f1400adb`；改动代码后请同步本表与图。

## 1 一步的时间顺序（`_evolution._step_ab`）

| # | 调用 | 做什么 |
|---|---|---|
| ① | `init_simulation` | 几何 `r_i=(i+½)dx`、`G=0`、BC、温度/物种初值、`gasState(P0,R_mix,T_ref)` → 压力台账种子 |
| ② | `step` | 组装加速度场（外场/IBM/热压/Darcy） |
| ③ | `flow.ab_step_fluid` | 由 `G` 恢复 `ρ,u` → 平衡态 → 力源项 → BGK/MRT 碰撞 → 流送（融合 kernel） |
| ④ | `flow.apply_flow_BC` | 轴向定向面（进口/出口）宏观量 + Zou–He 缺槽重建 |
| ⑤ | `pyro_inject_and_reset_scalar_G` | 产气质量 `drho` 注入 `G_buffer` 并清零；标量 `G_comp` 清零 |
| ⑥ | `flow.ab_pyro_projection_solve_apply(300)` | 可选：产气体积投影（300 次 Jacobi + Guo 位移）；与 `pressureEvolution` 互斥 |
| ⑦ | `scalar.reset_and_step_ab_scalar_sources` + `step_radial_substeps` | D2Q5 体积标量 `H=r·g` 碰撞 + 纯移位流送 + 径向 CFL 子步 |
| ⑧ | `flow.ab_macro_from_G` | 宏观恢复 + `limit_velocity_axial(v, 0.3)`；`swap_G` |
| ⑨ | `scalar.step_ab_macro_scalar` | `φ=ΣH/r` → `T=v_ref+S·v_scale`、`Y=φ/ρ_L`；Arrhenius 反应 → `dS/drho/dH`；换热/辐射源 |
| ⑩ | `scalar.apply_scalar_BC` | 标量进/出口与壁面重铺、出口缺失槽补偿 |
| ⑪ | `ab_pressure_evolution_step` | 可选：`p_abs`、`ρ_g`、`div u` 发布（一次 kernel） |
| ⑫ | `swap_flow_and_scalar_G` + `sync_scalar_g_at_boundary` | 缓冲交换、边界再同步；IBM 粒子积分；`t+=dt` |

## 2 流动公式

**平衡态**（`_flow._geq`，无 TDW：`cs²=1/3` 固定）

```
f_k^eq = r · w_k · ρ · [ 1 + 3(e_k·u) + (4.5(e_k·u)² − 1.5|u|²)·s ]
s = min(1/max(ε, ε_floor), 1e6)        # porous_eq_superficial 时 s = 1
Σ_k f_k^eq = r ρ        Σ_k e_k f_k^eq = r ρ u        p_L = cs² ρ = ρ/3
```

**力源项**（`_flow._source`，Rong 2010 Eq.9；`τ_f = τ + ½`）

```
a_r^eff = a_r + (1/3)/r_lu · (1 − 2 τ_f u_r / r_lu),    a_z^eff = a_z
K_k     = 3 [ (e_kr − u_r) a_r^eff + (e_kz − u_z) a_z^eff ]
S_k     = K_k f_k^eq
```

`_source_mass_projection` 开启时再减去质量矩：`S_k ← S_k − (Σ_j S_j) w_k`（使 `ΣS=0`）。

**碰撞**（`_flow.ab_step_fluid`，`omega = min(1/(τ+½), OMEGA_BGK_MAX)`，`τ = 3ν_lu`）

```
BGK:  f_k* = (1−ω) f_k + ω f_k^eq + (1−ω/2) S_k
MRT:  逐矩按 s_q 松弛（轴行另有源矩闭合，_mrt_axis_source_moments）
```

**宏观恢复**（`_flow._macro_local`；`r_lu = r/dx`）

```
ρ  = Σ_k G_k / r
u0 = Σ_k e_k G_k / (r ρ)
u_r = [ u0r + ½ a_r + 1/(6 r_lu) ] · r_lu / (r_lu + τ/3)
u_z = u0z + ½ a_z
v   ← limit_velocity_axial(u, VELOCITY_LIMIT = 0.3)
```

## 3 标量公式（温度 / 物种 / 固相，D2Q5 体积分数 `H = r·g`）

**平衡态与碰撞**（`_collision.bgk_collide_D2Q5_axial`）

```
invar_k = w5_k [ 1 + 3(e_k·u) + 4.5(e_k·u)² − 1.5|u|² ]
H_k^eq  = r · S_φ · invar_k          # 物种：再乘 ρ
H_k*    = H_k − ω(H_k − H_k^eq) + r · invar_k · ΔS
```

**宏观**：`φ = Σ_k H_k / r`；温度 `T = v_ref + S·v_scale`（仿射，不外推钳位）；
物种：`φ = ρ_L Y`（绝对浓度 `φ` 进碰撞，`sp_S = φ/ρ_L` 只是分数簿）。

**径向 CFL 子步**：`step_radial_substeps` 按 `m = ceil(CFL_radial/CFL_face)` 拆步，
子步用 FV 面通量闭合，`ΣH` 严格守恒（`_radial_substep_flux_pass` / `_book_pass`）。

**热源**（`_step_sources._fused_scalar_body`）：反应热按「有固相反应物→`TS`，气相→`TF`」分路；
相间换热用保能解析交换 `analytic_exchange_heat`；辐射 `εσ(T_s⁴−T_amb⁴)·A/dx`；
容量分母 `fluid_capacity = cp_f(T)·ρ·V`（体积分数开启时再乘 `ε_pore`）。

## 4 化学公式（`_chemical.py`，真实浓度）

```
k(T)      = A · T^b · exp( −Ea/(R T))                      # 逐反应，相态温度 T_ts/T_tf
k_eff     = k(T) · Π_r [conc_r]^{ν_r}                       # elementary 分支只折非首反应物
consumed  = S₁ · (1 − exp(−k_eff dt_eff))                   # 解析积分；k dt<1e-3 用 Taylor
ΔS_j      = ( −ν_Rj + ν_Pj) · (M_j/M₁) · consumed / coef₁  # kg/m³
ṁ         = Σ_j ΔS_j (non-FIX，含惰性)                      # 气相质量源
σ         = 稀缺缩放 ≤ 1（`_scarcity_scale`）
drho      = ṁ · σ                                           # 交给流动的质量源
ΔH        = Σ deltaH · consumed                             # 生成焓，按相分路
```

浓度入口：`_ax_conc_lam(lbm,i,j) = ρ_phys/ρ_L`（无 gasState 时恰为 1），
`_ax_conc_nonfix = (Σ_q g_comp[q]/r) · λ`；FIX 物种直接是 kg/m³（不乘 λ）。
写回物种簿时 `sp_dS = ΔS/λ`，保持 `φ = ρ_L Y` 的历史归一化。

## 5 产气注入

```
drho_L = drho_phys / ρ_phys(i,j)      # gasState 开；否则 drho_L = drho
ΔG_k   = r · drho_L · w_k             # 各向同性，Σe_k w_k = 0 ⇒ 不造动量
压力台账开：w_k ← w_k (1 + 3 e_k·u)   # 补源项的动量半边（Guo 权重 (1−ω/2) 已含在碰撞）
```

## 6 压力台账（`_pressure.py`；设计选择：不新增 p 方程）

```
p_abs = P0 + k (ρ_L − 1)              k = ρ_ref u_ref²/3
ρ_ref = P0/(R_mix T_ref)              u_ref = dx/dt
ρ_g   = p_abs / (R_mix T)             λ = ρ_g / ρ_L
div u = [ r_f u_r,f − r_b u_r,b ] / (r_c dx) + ( u_z,f − u_z,b) / dz
```

为什么不是独立压力 PDE：第一版显式广义压力方程（GPE）在本格式上**结构性发散**
（688 K 无化学腿 400 步 `p: 1e5 → 7.9e10 Pa`，`max|div u|≈6.5`），因为格点速度对 `p_abs`
无反馈、`ρ_L` 才是压力载体。详见 `docs/design/ax_pressure_evolution.md` §2。

## 7 边界

```
轴 r=0    : 镜面反射 G₀[1]=G[3], G₀[5]=G[6], G₀[8]=G[7]（u_r ≡ 0）
外壁 r=R  : 半程反弹 + NEES Eq.(48)–(50) 缺槽外推（_wall_bc_mode）
开放 z 面 : Zou–He 缺槽重建（进口 u 给定 / 出口 ρ 给定；_z_flow_bc_point）
固壁      : 半程反弹 f_opp = f_in（无重标；solid ≥ 1 的格点整个跳过碰撞）
```

## 8 与历史机制的取舍（登记）

- **TDW（`variableSoundSpeed`）已删**（，用户裁定）：`cs²=1/3` 固定，
  上表全部按固定声速写；`flowProperties.variableSoundSpeed` 任何取值点名 raise。
- **`pyroVolumeProjection` 仍保留但为可选模块**（默认 OFF）：与 `pressureEvolution` 互斥
  （loader 直接 raise：两者是同一个体积问题的两个答案）。
- **`_rho_phys` 五个合法站点**：产气质量源、派生扩散率、化学浓度 λ、稀缺钳制、生成焓伴生项；
  容量类站点（相间换热、气相反应热、PRANDTL 扩散）**刻意**仍用格点密度（台账见 §2 的 78 K 过热读数）。
