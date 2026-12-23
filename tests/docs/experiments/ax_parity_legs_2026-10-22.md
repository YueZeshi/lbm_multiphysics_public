# ax 736 K Park 腿：四组单旋钮 parity 腿（darcy 6e10 / 气相 NASA-7 / 固相 derived / 组分 Schmidt）

- 日期：
- 树：`develop` @ `eba4bd00`（`git diff 9a0e7538..HEAD -- src` 只动 `src/LBM/LBM_ax/_step_sources.py` 的 docstring ⇒ 与在跑的 suth 基腿同代码）
- 源：用户 m00665 原话「需要改的是 darcy 应该是 6e10 而不是 2.5e6 气相热容改成 NASA7 参数从 of 数据中找 然后试试固相热扩散改成 derived，然后试试组分扩散系数改成固定 schmidt 和 sutherland」
- 对照腿：同树 Sutherland 基腿 `runs/sampling_axT736_ngs_dh_nb_suth/`（160 000 步 / t=800 s / 441 MLUPS / 0 非有限）
- 腿生成器：`scripts/experiments/ax_parity_leg_maker.py`（纯文本手术，R50；每处替换要求「恰好 1 次命中」）
- 载入期探针：`scripts/experiments/ax_parity_leg_probe.py`（走生产路径 `SimulationRunner._load_all()` + `_load_initial()`，打印核内消费者真正读的 host 量）
- 原始读数：`tests/docs/experiments/data/ax_parity_legs.txt`

> ** 16:00 更新（OF 参考数据换代 + 目标口径改变）**
>
> - `data/reference/park_macro_tga/**` 于 14:52 被整体替换（并行会话 `af311ef3`/`98234b62`/`36ae4a16`）：
>   **ofax 行 = 上游原版 pjzuk/porousGasificationFoam @ a9da3e5 / OpenFOAM-v2606 六温度重跑**（0→800 s 统一），
>   替代 移植构建（那个构建有 R1 产气源项冻结、R2 gas/targas 源项互换两个回归）。
> - **of3d 行仍是 旧构建 ⇒ 陈旧**；README 明令两者不得同表比较（本报告 §5.3 已标注）。
> - **目标 = Park 实验（exp），OpenFOAM 只是参考。** §5.3 的 OF 列已换成新 ofax；
>   §5.5 新增多温度记分板（633–879 K）。
> - ⚠ **更正**：15:44 一次口头答复里的「误差在 688↔736 K 变号（低温太慢、高温太快）」是拿**陈旧 of3d**
>   比出来的；对着 exp 重新判是**六档全慢**（1.10–1.37×，633 K >1.40×），没有变号（见 §5.5）。

## 1. 一句话结论

**四组改动全部跑满 800 s、零发散**（0/4830 采样非有限，vmax 与 tmax 全程有界）；
但四组对 exp 的影响方向不同：**固相热扩散改 `derived` 是唯一把终值打到实验上的改动**
（Y_solid 终值 0.2106 vs exp 0.2110 = 0.998×，转化率 78.935 % vs 78.900 % = 1.0004×，
基腿是 0.2192 / 78.082 %）；**darcy 改 6e10 也不发散、且更快（te_Ys_050 317.8 s vs 基腿 335.7 s），
但它的弱可压载体 ρ_lat 峰值跑到 2.3016（+130 %，基腿只有 +16.9 %）⇒ 数字在模型有效域之外，
「更接近 exp」这件事本身就是载体饱和的产物，不可当物理结论**；
**气相热容改 NASA-7 反而更慢更远**（cp 736 K 1000→1104.130 ⇒ α_f 缩小 9.4 %，
因为 κ_eff 多项式是在 cp=1000 下拟合的）；**组分扩散改固定 Schmidt+Sutherland 在本腿几乎测不到**
（D 从 1e-5 变 1.14449e-4（11.4×），时间线与温度到打印精度与基腿全同）。

## 2. 四条腿的定义（每腿只改一处物理旋钮）

基腿 = `configs/park_macro_ax_m3_T736_asphere_dry_ofgeom_h300_kt_ngs_dh_nb.yaml`（Sutherland 黏度版）。
四腿 = 基腿 + 一处物理改动 + 身份改动（`basic.name` 与四个输出目录加 `_ <tag>` 后缀，非物理）。

| 腿 | 唯一物理旋钮 | 基线 | 改成 | 出处 |
|---|---|---|---|---|
| `darcy6e10` | `initialCondition.solid.particle.darcy` | 2.5e6 m⁻² | 6.0e10 m⁻² | OF 快照 `docs/of/of_reference_case_parameters.yaml:164` 的 `Df.internal = (6e10 …)`；Zuk Table 9 的 D_c |
| `capNASA7` | `thermalPropertiesFluid.capacity` | `{type: constant, value: 1000}` | `{type: NASA7, Trange: [200,1000,5000], data: 2×7}` | OF `thermo.compressibleGas` 的 janaf 系数（`docs/of/of_reference_case_parameters.yaml:285-286`），按 ax 质量基口径除过 M=28.0134 |
| `solidderived` | `thermalPropertiesSolid.thermalDiff` | `{type: constant, value: 1.6534391534391534e-07}` | `{type: derived}` | α_s = k_s/(ρ_s·cp_s) 运行时求值（`src/LBM/LBM_ax/_step_sources.py:621-708`） |
| `scmschmidt` | 四个流体组分的 `diffusitivity` | `{type: constant, value: 1e-5 / 1.15e-4}` | `{type: Schmidt, Sc: 0.694, Tref: 736.0}` + 逐物种 `viscosity: {type: sutherland, …, dynamic: true}` | Sc = OF N2 块的 Pr@736 K（`scripts/experiments/create_park_macro_m3_tscan_ofphysical.py:76`）⇒ 单位 Lewis |

四腿的 `porousModel: darcy-high` / `dragSeedCompensation: true` / `pyroMassSourceEnthalpy: false` /
`pyroVolumeProjection: false` / `pressureEvolution: true` 一律**保持基腿原样**（理由见 §5.2）。

## 3. 口径与出处（必须先读，否则会把口径当物理）

1. **ax 的 sutherland 分支是运动学口径**（`src/LBM/LBM_ax/_flow.py:234-243`）：As 当 m²/s 用，不除 ρ_phys。
   OF 的 `sutherlandTransport` 给的是动力 μ [Pa·s] ⇒ 两者的 ν 差 T·R/P（736 K 时 2.16 倍）。
2. **ax 的 NASA-7 通道是质量基**（`src/LBM/LBM_ax/_io.py:3609-3625`）：cp = Horner(a0..a4)·R，**不除摩尔质量**
   ⇒ 配置里的系数必须已经是「除过 M」的质量基（本腿用的是 `src/LBM/LBM_ax/_eucken.py:39-42` 的 `N2_NASA7` 同一组数）。
   2D/3D 的 NASA-7 是摩尔基 ⇒ 两格式的系数不可互换。
3. **Sc=0.694 不是 OF 真值**：OF 快照没有逐物种 D/Pr/Sc（`multiComponentMixture` 自带输运表），
   0.694 是仓库自定的「单位 Lewis」（Sc=Pr_N2@736），换成别的 Sc 只改 D 的标度。
4. **ax 的 Schmidt 通道在载入期只解一个常数 D = ν(Tref)/Sc**（`src/LBM/LBM_ax/_io.py:4149`），
   不是 D(T)；逐物种的 sutherland 黏度记录只服务于这个换算（不改体相动量黏度）。
5. **改气相热容会按 cp 比值缩小 α = κ_eff/(ρ·cp)**：本族 `κ_eff(T)` 多项式是在 **cp=1000 恒定**的假设下拟合的
   ⇒ cp 变大 ⇒ α 变小。要 α 与 OF 一致得重拟合 κ 或走 eucken 通道（那条通道在 树上 step 700 NaN，根因未定位）。
6. **仓库的 `darcy:` 键不是 Zuk 约定**：2.5e6 是被载体容量逼出来的标定值（比 Zuk 6e10 高 2.4e4 倍），
   改 6e10 让数字对上表，不等于物理更忠实（Park 自身 Bw 折算 Zuk 约定 = 8e14 m⁻²）。
7. **出口 tar/syngas 的「累计」列不是质量账**（见上一份报告 §结果 3 的自证：出口累计/域内存量 ≈ 1e7…1e10）。

## 4. 载入期探针读数（核内消费者真正读到的量）

探针走生产路径（`SimulationRunner._load_all()` + `_load_initial()`，arch 强制 CPU 以免抢 GPU），
打印的就是核里读的 host 量（`lb.TF_NASA_coef` / `lb.TS_diff_model` / `lb.sp__D` / `lb.coefDarcy` …）。

| 量 | 基腿（suth） | `darcy6e10` | `capNASA7` | `solidderived` | `scmschmidt` |
|---|---|---|---|---|---|
| `TF_capacity_model` | CONSTANT | CONSTANT | **NASA7** | CONSTANT | CONSTANT |
| cp(305 K) [J/(kg·K)] | 1000 | 1000 | **1038.34** | 1000 | 1000 |
| cp(736 K) [J/(kg·K)] | 1000 | 1000 | **1104.130**（= OF janaf 复算值） | 1000 | 1000 |
| cp(2300 K) [J/(kg·K)] | 1000 | 1000 | **1300.371** | 1000 | 1000 |
| κ_eff(736 K) [W/(m·K)] | 0.127210 | 0.127210 | 0.127210（不变） | 0.127210 | 0.127210 |
| ⇒ α_f = κ/(ρ·cp) 相对基腿 | 1.000 | 1.000 | **0.906**（cp↑10.4 %） | 1.000 | 1.000 |
| `TS_diff_model` | CONSTANT | CONSTANT | CONSTANT | **DERIVED** | CONSTANT |
| α_s(wood) [m²/s] | 1.6534392e-07 | 同左 | 同左 | **9.920635e-08**（0.600×） | 同左 |
| α_s(intermediate/char) [m²/s] | （常数通道不分相） | 同左 | 同左 | **1.269841e-07** | 同左 |
| `sp__D` N2/tar/syngas [m²/s] | 1e-05 | 1e-05 | 1e-05 | 1e-05 | **1.14448661e-04**（11.44×） |
| `sp__D` H2O [m²/s] | 1.15e-04 | 1.15e-04 | 1.15e-04 | 1.15e-04 | **1.14448661e-04**（0.995×） |
| ⇒ d_lu = D·dt/dx² | 0.05 | 0.05 | 0.05 | 0.05 | **0.57224**（= 对齐文档的 0.5720） |
| `_sp_visco`（流体组分） | 无 | 无 | 无 | 无 | **(kind 2 动力, As 1.67212e-06, Ts 170.672, Tref 736)** |
| `coefDarcy` max | 2.5 | **60000**（=6e10·dx²，281 格） | 2.5 | 2.5 | 2.5 |
| β = ε·ν_lu·coefDarcy | 0.1…0.4 | **1885.5…8958.3** | 0.1…0.4 | 0.1…0.4 | 0.1…0.4 |

派生量的算式（探针打印的原始量可复核）：

- cp(T) = Horner(a0..a4)·R，R = 8.314441（`src/LBM/util/constant.py:20`），
  行界 T<1000 用第一行、否则第二行（`src/LBM/LBM_ax/_collision.py:309-322`）。
- α_s = k/(ρ_m·cp)，ρ_m = rhos/solid = 630/0.6 = **1050 kg/m³**（= OF wood 的 ρ），
  口径见 `src/LBM/LBM_ax/_step_sources.py:679-708`（表观密度会多带一个 (1−ε)）。
- β 用的是核内公式 `beta = eps * mu_lu * coefDarcy`（`src/LBM/LBM_ax/_flow.py:587`），
  ν_lu 取 Sutherland 在 Trange 两端（0.078560 / 0.373262）。
- D = ν(Tref)/Sc = 7.9444e-05/0.694 = **1.14449e-04 m²/s**（载入期解算，探针读到的是解算结果）。

## 5. 结果

### 5.1 发散检查

| 腿 | 步数 / t_end | 进度记录条数 | vmax 末值 | vmax 峰值 | 采样非有限 | 进度行非有限 | tmax 末值 = 峰值 | 结论 |
|---|---|---|---|---|---|---|---|---|
| 基腿 suth | 160 000 / 800.005 s | 1882 | 0.0469365 | 0.0744652 | 0 / 4830 | 0 | 736.743 K | 不发散 |
| `darcy6e10` | 160 000 / 800.005 s | 1088 | 0.0466725 | 0.0678139 | 0 / 4830 | 0 | 737.485 K | **不发散** |
| `capNASA7` | 160 000 / 800.005 s | 967 | 0.0471505 | 0.0735254 | 0 / 4830 | 0 | 736.219 K | 不发散 |
| `solidderived` | 160 000 / 800.005 s | 1238 | 0.0468616 | 0.0744252 | 0 / 4830 | 0 | 737.313 K | 不发散 |
| `scmschmidt` | 160 000 / 800.005 s | 1089 | 0.0469365 | 0.0744653 | 0 / 4830 | 0 | 736.743 K | 不发散 |

判据：① 进度行与采样值里没有 NaN/Inf；② tmax 全程有界（736.2…737.5 K，**没有放热过冲**——
这与「旧树会出现 743.9 K 的过冲」是树漂移的另一个指纹，见
`tests/docs/experiments/ax_sutherland_T736_ab.md` §2.2）；
③ vmax 相对峰值回退 31…37 % ⇒ 速度场在衰减而不是爆涨；
④ 四腿的 stderr 只有 PyVista 弃用告警，无 traceback。

**旧结论的绑定关系**（必须一起读，否则会误以为「6e10 不可跑」被推翻）：

| 旧读数 | 出处 | 树 | 为什么会失效 |
|---|---|---|---|
| 「darcy 6e10 不可用，已回退 2.5e6」 | 本族 config 头部说明块（） | pre-`31a02eaf` | 密度簿不一致；`31a02eaf`（03:33）把 `_rho_phys` 收成唯一一本 `rho_lat` 之后，6e10 不再 NaN |
| 「1e8 → step 30300 NaN，1e7 跑满 ⇒ 发散边界在 1e7…1e8」 | `benchmarks/park3_ax/darcy_high_sweep/`（run.log 时间戳 ** 20:42–21:04**） | 旧树 | 那批扫描腿带 `pyroMassSourceEnthalpy: true`，而该开关在 6e10 下 t≈180–190 s 必 NaN（devlog e--6）⇒ 那个 NaN 不能当「Darcy 墙」的证据 |
| 「臂 E2（6e10 + 生焓关）跑满 600 s，rho_lat 峰 2.2932 = +129 %」 | devlog e--6 | 当前树 | 与本腿的读数同量级，互相印证 |

⇒ 结论：**6e10 在当前树 + 生焓关 + darcy-high 的组合下不发散**（800 s 跑满，0 非有限）；
但发散不复现 ≠ 数值可信 ⇒ 看 §5.2。

### 5.2 darcy 6e10 腿的载体健康度

弱可压格子只有 ρ 是压强载体（`basic.pressureEvolution` 发布的 p_abs / rho_g 看不到这段偏移，
台账斜率约 6e-3 Pa/单位 ρ_lat）⇒ 载体健康度只能读 checkpoint 里的 ρ_lat
（工具 `scripts/experiments/ax_carrier_health.py`，逐 checkpoint 打印原始量）。

| 腿 | ρ_lat 峰值 | 出现在 | 相对参考 1.0 | max\|v\| | ρ_lat 末值 | 末态 max T_s |
|---|---|---|---|---|---|---|
| 基腿 suth | 1.168716 | t=350.2 s | **+16.9 %** | 0.073830 | 1.036334 | 736.0 K |
| `darcy6e10` | **2.301647** | t=300.1 s | **+130.2 %** | 0.067774 | 1.036790 | 736.2 K |
| `capNASA7` | 1.160473 | t=350.2 s | +16.0 % | 0.072802 | 1.036378 | 735.4 K |
| `solidderived` | 1.219169 | t=400.2 s | +21.9 % | 0.073872 | 1.036321 | 736.3 K |
| `scmschmidt` | 1.168716 | t=350.2 s | +16.9 % | 0.073830 | 1.036334 | 736.0 K |

弱可压格式的容差是 Δρ ~1e-2 量级 ⇒ **连基腿的 +16.9 % 都已超出容差**，
6e10 的 +130 % 更是超了 130 倍。所以：

- 6e10 腿「跑得更快、更接近 exp」**不是物理结论**：它是在载体饱和（ρ 峰值处气相被压缩，
  表面换热被放大）下取得的；等载体回到 1.0368（t≥700 s）时它已经跑完了转化。
- 宿主告警只给 `beta ~= 10000.0`（用陈旧宿主 ν=0.1667 算的上界，核内真实 β = ε·ν_lu·coefDarcy
  = 1885.5…8958.3）⇒ 这条告警**不能**当判据，要读 §5.2 的 ρ。
- 6e10 腿用 `porousModel: darcy-high`（exp(-b) 不反射）而不是经典 darcy
  （Padé (1-b/2)/(1+b/2) 在 b>2 变负 ⇒ 动量被反射）；本族其它键
  （`dragSeedCompensation: true` / `pyroMassSourceEnthalpy: false` / `pyroVolumeProjection: false` /
  `pressureEvolution: true`）保持基腿原样即可。

### 5.3 与 exp / OF 对比

判据取自 `scripts/experiments/bench_lbm_vs_of_macro_tga.py`（exp/OF 锚点：
`data/reference/park_macro_tga/anchors.csv`；exp 736 K 的 te_Ys_050 = 265.5 s、y_solid_end = 0.211 @600 s、
转化率 78.900 %）。

> **OF 参考列已在 16:00 换代**：`ofax` = 上游 pjzuk/porousGasificationFoam @ a9da3e5 /
> OpenFOAM-v2606 六温度重跑（0→800 s 统一，替代 构建的两个回归）；**`of3d` 仍是
> 旧构建 ⇒ 陈旧**，数据集 README 明令两者不得同表比较。**目标 = exp，OF 只是参考。**
> 新 ofax 736 K：te_Ys_050 = 246.3 s、te_Ys_025 = 390.2 s、y_solid_end = 0.2211、X_end = 77.889 %、
> 中心峰 847.0 K @420 s（探针重采样 846.98 K）。ofax 的 m0 = 4.451175e-05 kg ⇒ 只有归一量可比。

| 腿 | te_Ys_090 [s] | te_Ys_050 [s] | **te_Ys_050 / exp** | te_Ys_025 [s] | te_Ys_025 / exp | Y_solid 终值 | **/ exp** | X_end [%] | **/ exp** |
|---|---|---|---|---|---|---|---|---|---|
| 基腿 suth | 175.9 | 335.7 | 1.264 | 603.4 | 1.465 | 0.2192 | 1.039 | 78.082 | 0.990 |
| `darcy6e10` | 175.0 | 317.8 | **1.197** | 526.6 | **1.278** | 0.2158 | **1.023** | 78.422 | 0.994 |
| `capNASA7` | 177.6 | 344.5 | 1.298 | 631.6 | 1.531 | 0.2210 | 1.047 | 77.898 | 0.988 |
| `solidderived` | 172.8 | 321.3 | **1.210** | 506.5 | **1.229** | **0.2106** | **0.998** | **78.935** | **1.0004** |
| `scmschmidt` | 175.9 | 335.7 | 1.264 | 603.4 | 1.465 | 0.2192 | 1.039 | 78.082 | 0.990 |
| OF ofax（新 v2606，参考）| 108.9 | 246.3 | **0.928** | 390.2 | **0.947** | 0.2211 | 1.048 | 77.889 | 0.988 |
| OF of3d（旧，**陈旧不引用**）| 132.4 | 221.3 | 0.834 | 309.0 | 0.750 | 0.2124 | 1.007 | 78.762 | 0.998 |

读法：

1. **终值（固体产率/转化率）**：只有 `solidderived` 与实验对齐到 0.2 %/0.04 %
   （Y_solid 0.2106 vs 0.2110；X_end 78.935 vs 78.900），与新 ofax（1.048×/0.988×）同量级；
   机理是 α_s(wood) 从常数 1.6534392e-07 变成 derived 的 9.920635e-08（0.600×），
   固相传热变慢 ⇒ 表面先到反应温度 ⇒ 终值对上了。
2. **时间线仍然慢**：即使 `solidderived`，te_Ys_050 仍比 exp 慢 21 %，te_Ys_025 慢 23 %；
   而**新 ofax 只慢 −7 %/−5 %** ⇒ 目标（exp）是可达的，缺口在我们这边。
   ⇒ **产率对上了不等于速率对上了**；速率的缺口要找入口速度（0.005 vs OF 0.010 m/s）、
   反应 Ea（148000/117000/161000 vs OF 147996.9/116402.5/157975.3）与固相 cp/k（2400/0.25 vs 1800/0.341）。
3. `capNASA7` 明确变差：cp 变大 ⇒ α_f = κ_eff/(ρ·cp) 变小（736 K 处 ×0.906）⇒ 加热更慢。
   **要 NASA-7 就得同时重拟合 κ_eff 或改走 eucken 通道**，单独改 cp 是负收益。
4. `darcy6e10` 的「更快」必须与 §5.2 的载体超标一起读（+130 %），否则会把载体饱和当成物理。
5. `scmschmidt` 与基腿**逐项相同**（到打印精度）⇒ 见 §5.4。

### 5.5 多温度：目标是 exp，OF 只是参考（ 16:00 补）

工具：`scripts/experiments/ax_multitemp_exp_target.py`（原始输出
`tests/docs/experiments/data/ax_multitemp_exp_target.txt`；图
`tests/docs/experiments/figs/ax_multitemp_scoreboard.png`、
`tests/docs/experiments/figs/ax_T736_curves_vs_exp_ofref.png`）。

| 炉温 [K] | LBM 腿（u=0.005 族）| te_Ys_050 [s] | **exp** | **LBM/exp** | ofax（参考）| ofax/exp | LBM Y_solid 终值 | exp Y_solid | LBM/exp |
|---|---|---|---|---|---|---|---|---|---|
| 633 | `sampling_axT633_ngs_dh_nb` | 未达（>800 s）| 570.4 | **>1.40** | 697.3 | 1.222 | 0.5756 | 0.3210 | 1.793 |
| 688 | `sampling_axT688_ngs_dh_nb` | 500.6 | 366.3 | **1.367** | 349.3 | 0.954 | 0.3134 | 0.2420 | 1.295 |
| 736 | `sampling_axT736_ngs_dh_nb`（旧树恒黏度）| 266.9 | 265.5 | 1.005 | 246.3 | 0.928 | 0.2041 | 0.2110 | 0.967 |
| 736 | 基腿 suth（当前树）| 335.7 | 265.5 | **1.264** | 246.3 | 0.928 | 0.2192 | 0.2110 | 1.039 |
| 736 | `solidderived` | 321.3 | 265.5 | 1.210 | 246.3 | 0.928 | 0.2106 | 0.2110 | 0.998 |
| 783 | `sampling_axT783_ngs_dh_nb` | 248.9 | 202.1 | **1.232** | 190.7 | 0.944 | 0.2061 | 0.2260 | 0.912 |
| 831 | `sampling_axT831_ngs_dh_nb` | 192.2 | 171.8 | **1.118** | 154.2 | 0.898 | 0.1947 | 0.1910 | 1.019 |
| 879 | `sampling_axT879_ngs_dh_nb` | 154.0 | 139.9 | **1.100** | 128.5 | 0.919 | 0.1850 | 0.1710 | 1.082 |

**结论（同时更正 15:44 的一次口头答复）**：

- **没有「误差变号」。** 早先说的「688↔736 K 之间低温太慢、高温太快」是**拿陈旧 of3d 读数**比出来的；
   对着 exp 重新判：**六档全部偏慢**（1.10–1.37×，633 K 更是 >1.40×），低温端最差。
- **OF（v2606）自己就把 exp 复现到 0.90–0.95×**（633 K 除外，它也慢 1.22×）⇒ **实验是可达标的**，
   我们的 1.10–1.37× 是**自己的缺口**。
- 低温端 633/688 K 需要更长的窗口（800 s 内 633 K 只烧掉 42 % 的固体，exp 的 te_Ys_050 是 570 s）
   ⇒ 低 T 端要 `endTime ≥ 1500–2000 s` 才能评终值。
- ⚠ u=0.005 的 633/688/783/831/879 五条腿跑于 03:14–03:54，**跨 `31a02eaf` 密度簿提交
   （03:33）⇒ 树绑定不确定**；736 K 那一行另有旧树腿（266.9 s，1.005×）与当前树腿（335.7 s，1.264×）
   之别 ⇒ **腿间比较有效，与 exp 的绝对值带树漂移**（见 §5.3 第 2 条与未结项 6）。


### 5.4 同刻轨迹与峰值温度

同刻轨迹（`Ys` = 固相质量分数，`Tsc`/`Tss` = 固相中心/表面温度 [K]，`dT` = 表面−中心）：

| t [s] | Ys base | Ys darcy6e10 | Ys capNASA7 | Ys solidderived | Tsc base | Tsc darcy6e10 | Tsc capNASA7 | Tsc solidderived | Tss base | Tss solidderived |
|---|---|---|---|---|---|---|---|---|---|---|
| 30 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 305.26 | 305.26 | 305.26 | 305.04 | 407.84 | 416.02 |
| 60 | 1.0000 | 1.0000 | 1.0000 | 0.9999 | 315.36 | 315.34 | 315.25 | 306.98 | 481.26 | 493.18 |
| 120 | 0.9891 | 0.9892 | 0.9894 | 0.9840 | 399.02 | 398.83 | 398.46 | **348.31** | 579.18 | 588.94 |
| 180 | 0.8897 | 0.8869 | 0.8941 | 0.8825 | 500.93 | 501.25 | 500.06 | **434.51** | 621.28 | 624.41 |
| 240 | 0.7186 | 0.7054 | 0.7292 | 0.7119 | 561.72 | 565.12 | 560.49 | **514.82** | 642.99 | 645.75 |
| 300 | 0.5693 | 0.5405 | 0.5834 | 0.5497 | 581.65 | 589.22 | 580.10 | 565.35 | 680.02 | 678.90 |
| 360 | 0.4597 | 0.4188 | 0.4752 | 0.4214 | 588.77 | 598.95 | 586.86 | 586.46 | 703.77 | 699.73 |
| 420 | 0.3799 | 0.3346 | 0.3954 | 0.3292 | 595.27 | 608.97 | 592.75 | 599.57 | 712.31 | 711.28 |
| 480 | 0.3220 | 0.2788 | 0.3365 | 0.2684 | 603.82 | 625.39 | 600.21 | 618.24 | 718.44 | 719.95 |
| 540 | 0.2803 | 0.2436 | 0.2933 | 0.2330 | 616.85 | 665.82 | 610.88 | 661.67 | 723.47 | 727.19 |
| 600 | 0.2513 | 0.2228 | 0.2623 | 0.2156 | 642.11 | 716.02 | 628.99 | 717.44 | 727.78 | 732.73 |

读法：

- `solidderived` 的形状是典型的「**表热核冷**」：t=120 s 固相中心 348.31 K（基腿 399.02 K，
  冷 51 K），表面 588.94 K（基腿 579.18 K，高 9.8 K）⇒ 固相传热变慢 0.600× 把热挡在表层，
  表面先到反应温度 ⇒ 终值对上实验（§5.3）。到 t=600 s 时中心 717.44 K、表面 732.73 K，
  ΔT 从基腿的 85.66 K 收到 15.29 K（表面已到终温，中心还在追）。
- `darcy6e10` 的 Tsc 后期高于基腿（t=600 s：716.02 K vs 642.11 K）⇒ 与 §5.2 的载体压缩同源，
  **不是**「Darcy 阻力变大 ⇒ 换热变快」的物理。
- `capNASA7` 的 Tsc 全程略低于基腿（α_f 缩小）⇒ 变慢与 §5.3 一致。
- `scmschmidt` 与基腿**逐项相同**（载体逐位相同、vmax 差第 7 位）⇒ 见下。

峰值温度（**四腿的峰值全部落在 t=800 s 窗口末端 = 被截断**，不能当峰值用）：

| 腿 | TS_center | TS_surface | TF_center | TF_surface |
|---|---|---|---|---|
| 基腿 suth | 732.13 @ 800 | 735.71 @ 800 | 731.95 @ 800 | 735.62 @ 800 |
| `darcy6e10` | 735.73 @ 800 | 735.93 @ 800 | 735.73 @ 800 | 735.86 @ 800 |
| `capNASA7` | 725.36 @ 800 | 735.03 @ 800 | 724.47 @ 800 | 734.73 @ 800 |
| `solidderived` | 735.92 @ 800 | 736.13 @ 800 | 735.91 @ 800 | 736.18 @ 800 |
| `scmschmidt` | 732.13 @ 800 | 735.71 @ 800 | 731.95 @ 800 | 735.62 @ 800（与基腿全同） |
| OF ofax（新 v2606，参考）| 846.98 @ 420 | 750.49 @ 420 | 821.70 @ 420 | 750.47 @ 420 |
| OF of3d（旧，**陈旧不引用**）| 948.93 @ 331 | 737.50 @ 331 | 900.48 @ 331 | 740.83 @ 329 |

（OF 1 s 探针六列一一对应：TS_*↔`Ts_solid_*`、TF_*↔`T_gas_*`；OF 的表面探针在 r=12.2 mm，
本腿的表面探针在**顶极点** r=0 ⇒ 表面值只能定性比。**本族四腿都没有放热过冲**
（`pyroMassSourceEnthalpy: false`），而 OF/实验都有 ⇒ 峰值绝对值不可跨源硬比。）

`scmschmidt` 的读法（关键）：
- 载体健康度与基腿**逐位相同**（ρ 峰 1.168716 @350.2 s、max|v| 0.073830、末态 1.036334），
  速度场只差第 7 位（vmax 峰 0.0744652 vs 0.0744653）⇒ **D 变了 11.4 倍，流动与温度几乎不动**。
- 变了的只有物种场：域内 syngas 末值 4e-06 → 8e-06 kg（2×），出口累计 tar −1.6 %、syngas −1.4 %
  （而这两列本来就**不是质量账**，见 §3 第 7 条）。
- ⇒ 本腿里气相扩散不是瓶颈（挥发物在反应面生成、被流场带出），所以这条通道在**这个构型**上
  几乎不可证伪；它没有发散，但它也证明不了自己对不对。

## 6. 结论与建议

1. **四组改动都不发散**（800 s 跑满、0 非有限、tmax 有界、vmax 衰减）。
   「darcy 6e10 不可用」是绑定旧树 + `pyroMassSourceEnthalpy: true` 的过期结论，已作废；
   但「6e10 ⇒ 载体 +130 %」是**当前树的实况**，两者不要混。
2. **建议把基腿的 `thermalPropertiesSolid.thermalDiff` 改成 `{type: derived}`**：
   它是四组里唯一把终值打到实验上的改动（Y_solid 0.998× exp、X_end 1.0004× exp），
   而且它改的是**仓库自己的推导口径**（α_s = k/(ρ_s·cp)，ρ_s = rhos/solid = 1050 kg/m³），
   不引入任何外部标定值。改的时候要一并把 `thermalPropertiesSolid.derivedK` 写成
   `solidFraction` 之外的形式（ax 的 `derivedK: solidFraction` 是已知失效 no-op，双算分母）。
3. **不要单独把气相热容改成 NASA-7**：它会按 cp 比值缩小 α_f（×0.906）并让腿更慢、更远离 exp。
   要忠实就得同时重拟合 κ_eff(T) 或改走 eucken 通道（该通道在 树上 step 700 NaN、根因未定位）。
4. **darcy 6e10 暂不进生产基线**：数字超出弱可压有效域（+130 %），
   且仓库的 `darcy:` 键本来就不是 Zuk 约定（2.5e6 是被载体容量逼出来的标定值）。
   真要用 6e10，先做体积源/不可压投影（挂账的 incompressible EOS）。
5. **组分扩散（Schmidt+Sutherland）在本腿上测不到**：需要换一个扩散受限构型才能给它一个判据。
6. **时间线还差 21 %**：下一步按「一项一腿」搬运 OF 参数：入口 0.005→0.010 m/s、
   固相 cp/k → 1800/0.341 与 1054/0.156、Ea → OF 值、径向探针（补 TS_ofm/TF_ofm/TS_ofs/TF_ofs），
   每项单独跑腿并绑提交。
7. **口径提醒**（写报告/引用数字时必须带）：ax 的 sutherland 分支是运动学口径；
   ax 的 NASA-7 是质量基；Sc=0.694 是仓库自定的单位 Lewis、不是 OF 真值；
   仓库 `darcy:` 不是 Zuk 约定；出口 tar/syngas 的「累计」列不是质量账（工具已自证）。
8. **树漂移仍然成立**：同配置同黏度在旧树 te_Ys_050 = 266.9 s（1.005× exp）、当前树 335.7 s（1.264× exp），
   逐提交二分**未做**（嫌疑 `d25f4a9e` / `31a02eaf`）。本报告的四腿都在同一棵树上互比，
   所以**腿间比较有效**，但**与 exp 的绝对差距**仍带树漂移。
9. **（ 16:00）目标是 exp、OF 只是参考**：新 ofax（v2606）在 688–879 K 自己就是
   exp 的 **0.90–0.95×** ⇒ 实验可达，我们 1.10–1.37× 的缺口是自己的；六档同时评分（§5.5），
   不要用「追 OF 的温度绝对值」当目标。

## 7. 文件

- 腿生成器：`scripts/experiments/ax_parity_leg_maker.py`
- 载入期探针：`scripts/experiments/ax_parity_leg_probe.py`
- 载体健康度工具：`scripts/experiments/ax_carrier_health.py`
- 四条腿：`benchmarks/park3_ax/parity_legs/ax_T736_{darcy6e10,capNASA7,solidderived,scmschmidt}.yaml`
- 原始读数：`tests/docs/experiments/data/ax_parity_legs.txt`
- 多温度记分板 + 重绘曲线：`scripts/experiments/ax_multitemp_exp_target.py`
  （原始输出 `tests/docs/experiments/data/ax_multitemp_exp_target.txt`；
  图 `tests/docs/experiments/figs/ax_multitemp_scoreboard.{png,pdf}`、
  `tests/docs/experiments/figs/ax_T736_curves_vs_exp_ofref.{png,pdf}`）
- 流场图：`scripts/experiments/plot_ax_flow_field.py`
  （图 `tests/docs/experiments/figs/ax_T736_flow_field_darcy_2p5e6_vs_6e10.{png,pdf}`）
- 载体饱和图：`scripts/experiments/ax_carrier_health.py --plot`
  （图 `tests/docs/experiments/figs/ax_T736_carrier_saturation.{png,pdf}`）
- 对照报告（黏度）：`tests/docs/experiments/ax_sutherland_T736_ab.md`
- A/B 工具：`scripts/experiments/ax_sutherland_t736_ab.py`、参数对照工具 `scripts/experiments/ax_config_param_diff.py`

## 8. 未结项

1. 6e10 腿的载体 +130 %：要把 D_c 提到 1e7 以上需要体积源/不可压投影；
   `docs/design/numerical_guard_triage_plan.md:546-582` 的「内核有效阻力比 eps·nu·D_c 小 2 倍」仍未归因。
2. 基腿是否把 `thermalPropertiesSolid.thermalDiff` 改成 `derived`（建议改；会改动基线腿身份与已有读数绑定）。
3. NASA-7 与 κ_eff 的联立（重拟合或 eucken），以及 eucken 通道 NaN 的根因。
4. `scmschmidt` 腿的不可证伪性：需要扩散受限构型（长管道/高 Sc/无对流）。
5. 时间线仍慢 21 %：入口速度、反应 Ea、固相 cp/k 的搬运（每项单独腿）。
6. 树漂移逐提交二分（`d25f4a9e` / `31a02eaf`）未做；本族所有与 exp 的绝对比较都带这个不确定性。
7. 出口 tar/syngas 的「累计」列不是质量账（工具已自证）：需要独立的出口质量仪表才能谈气相产率。
8. `te_char_090` 是自指判据（0.90× 自身终值），跨腿不可直接比。
9. `basic.pressureEvolution` 的 p_abs / rho_g 发布值看不到载体偏移（台账斜率 6e-3 Pa/单位 ρ_lat），
   载体健康度只能读 checkpoint 的 ρ_lat。
10. **（ 16:00）OF 参考数据换代后的待办**：仓库里还有脚本并列 of3d/ofax
    （`ax_tscan_u01_analyze.py`、`compare_park_macro_tga_scan.py`、`compare_ax_T736_lbm_of_experiment.py`、
    `plot_ofaligned_736_peak_temperature.py`）⇒ 要么标「of3d 旧」，要么把 of3d 行撤出表；
    `scripts/cases/import_park_macro_tga_benchmark.py --check` 本机跑不了（需仓根
    `park_macroTGA_benchmark/` 源目录）⇒ 数据集自检目前无本地读数。
