# ax 736K macro-TGA：darcy-high 系数敏感性扫描（6e10 → 2.5e6）

> 分支: develop | | 求解器: LBM_ax（轴对称，AB 流送，BGK，arch=cpu）
> 基座配置: `benchmarks/park3_ax/ax_T736_park3_test1.yaml`
> 生成配置 / 运行 / 出图: `scripts/experiments/create_ax_T736_darcy_sweep.py`、
> `scripts/experiments/run_ax_T736_darcy_case.py`、`scripts/experiments/plot_ax_T736_darcy_sweep.py`

## 1 目标

把 test1 基座上的 `porousModel: darcy-high` 的 `darcy` 系数从 **6e10** 逐级降到
**2.5e6**，中间取 3 个点（1e9 / 1e8 / 1e7），看 Darcy 系数对热解历程与产物的影响；
同时把每个参数点的输出目录隔离开。

## 2 设置

| 项 | 值 |
|---|---|
| 网格 | DX = 1e-3 m，DT = 5e-3 s，nr × nz = 54 × 300（含 cell-centred 径向 0 号行） |
| 域 | r ∈ [0, 0.053] m，z ∈ [0, 0.300] m；球心 z = 0.150 m |
| 颗粒 | Park 25.4 mm 干木球，R = 0.0127 m，`volumeFraction: true`，阿基米德多孔球 |
| 入口 | 底部 `velocity` u = [0, 0.01] m/s，TF = 736 K，N2 = 1.0 |
| 壁面 | 右侧 `fixedValue` 736 K；左侧对称；顶部 `outlet_pressure` ρ = 1.0 |
| 热解 | Park model-3 三竞争反应（wood→tar / wood→intermediate / intermediate→0.65 char + 0.35 syngas） |
| 物性 | `thermalDiff: derived`，固相 cp/k 由 species `thermal` 读取（wood 1800 J/kg·K / 0.341 W/m·K；intermediate、char 1054 / 0.156），流体 k = 1e-5 |
| 阻力 | `porousModel: darcy-high`，扫描量即 `darcy` 系数 |
| 端时 | 800 s = 160000 步（porousGasificationFoam 同端时，便于与 OF/实验同窗比较） |

5 档参数点：`6e10`（基座原值）、`1e9`、`1e8`、`1e7`、`2.5e6`。
每档配置与基座相比**只有 5 行差异**（`darcy` 值 + 4 个输出路径），未改任何物理/数值设置。

输出目录（互相隔离）：
`runs/benchmarks/park3_ax/darcy_high_sweep/<tag>/{vtk,checkpoint,sampling,snapshot.yaml}`。

## 3 结果

### 3.1 总表

| darcy (m⁻²) | 结局 | 末个有效样本 | 转化率 @120 s | TS 中心 @120 s | 转化率 @800 s | char @800 s | syngas 逸出 | tar 逸出 | 全程 TS 峰值 |
|---|---|---|---|---|---|---|---|---|---|
| 6.0e10 | NaN（t≈150 s） | 145 s | 27.80 % | 430.11 K | — | — | — | — | 498.2 K |
| 1.0e9 | NaN（t≈150 s） | 145 s | 27.75 % | 430.07 K | — | — | — | — | 498.0 K |
| 1.0e8 | NaN（t≈151 s，提前中止） | 150 s | 27.31 % | 429.78 K | — | — | — | — | 513.5 K |
| 1.0e7 | **完成 800 s** | 800 s | 26.14 % | 427.55 K | **81.33 %** | **18.67 %** | **0.511 g** | **3.746 g** | 1035.1 K |
| 2.5e6 | **完成 800 s** | 800 s | 26.04 % | 427.11 K | **80.39 %** | **19.61 %** | **0.558 g** | **3.675 g** | 943.1 K |

### 3.2 失稳细节（≥ 1e8）

三档高系数均在同一物理时刻失稳，日志读数（`benchmarks/park3_ax/darcy_high_sweep/*.run.log`）：

1e8：`tmax` 736.0 → 743.2 K(144.3 s) → 758.9(145.7) → 786.1(147.1) → 839.5(148.5)
→ 1057.1(149.9) → **3444.4 K(151.1 s)**，同刻 `vmax` 从 0.129 跳到 0.300（速度上限），
随后 `[NANCHECK step=30300] V: NaN/Inf at (0,143) comp=0 v=nan`。

6e10 / 1e9 的采样在 t = 145 s 后即出现 NaN 行（t = 150 s）。即：失稳由 **t ≈ 145 s 的放热 /
产气突增**触发，Darcy 系数决定这次冲击下动量更新是否存活——扫描的稳定上限落在
**1e7 与 1e8 之间**（与 `configs/ax688_cpuverify.yaml` 里"darcy 6e10 在 DX=1e-3 不可用、
需 D_c ≤ 1e7"的历史备注一致）。

### 3.3 失稳前的公共窗（t ≤ 120 s）

在冲击之前，五条曲线几乎重合：转化率 26.04–27.80 %（极差 1.76 pp），中心温度
427.11–430.11 K（极差 3.0 K）。趋势是"阻力越强 → 中心升温与转化略快"，但相对偏差 < 7 %。

### 3.4 两档稳定解的比较（1e7 vs 2.5e6）

- 转化率 81.33 % vs 80.39 %（−0.94 pp）；char 18.67 % vs 19.61 %（+0.94 pp，守恒自洽）。
- 逸出 syngas 0.511 g vs 0.558 g（+8.3 %）；tar 3.746 g vs 3.675 g（−1.9 %）。
- 峰值温度 1035 K vs 943 K，且峰值时刻后移（1e7 约 190 s，2.5e6 约 250 s）：
  阻力越弱，放热/产气冲击越平缓、越晚。
- 质量闭合（固相失重 = 逸出 + 域内残余气体，两档相对残差 < 1e-5）：
  - 1e7：m0 = 5.405555e-3 kg，固相失重 4.396317e-3 kg，逸出 4.256488e-3 kg
    （syngas 5.1096e-4 + tar 3.7455e-3），域内残余气体 1.398e-4 kg。
  - 2.5e6：固相失重 4.345298e-3 kg，逸出 4.232337e-3 kg，域内残余气体 1.130e-4 kg。

### 3.5 勘误：主腿 vs 本次扫描不是受控对比

本节初版把「主腿 `darcy` 2.5e6 = 786.9 K」与「本次 `darcy-high` 2.5e6 = 943.1 K」的差归因于阻力模型形式。
该比较**混淆**：主腿 `benchmarks/park3_ax/ax_T736_park3.yaml` 与 test1 基座除 `porousModel` 外还差两项物性——

| 键 | 主腿 | test1 基座 |
|---|---|---|
| `flowProperties.viscosity.As` / `.Ts` | 1.3376e-06 / 170.0 | 1.67212e-06 / 170.672 |
| `thermalPropertiesFluid.thermalDiff.constant` | 1e-4 | 1e-5 |

因此 786.9 K vs 943.1 K **不能**归因于阻力模型。受控结论见 §3.6。

### 3.6 受控 A/B：同一 test1 基座，只改 `porousModel` 与 `darcy`

五档全部跑完 800 s（`--skip-preflight`，无 NaN），配置由 `scripts/experiments/create_ax_T736_darcy_model_ab.py`
文本外科生成，输出隔离在 `runs/benchmarks/park3_ax/darcy_model_ab/<tag>/`：

| 腿 | 转化率（800 s） | char 分数 | 中心 TS 峰 | 峰时 | 终点 TS | 逸出挥发分 |
|---|---|---|---|---|---|---|
| `darcy` 2.5e4 | 80.2193 % | 19.7807 % | 781.75 K | 290 s | 733.67 K | 4.2207e-3 kg |
| `darcy` 2.5e5 | 80.2254 % | 19.7746 % | 798.93 K | 285 s | 734.79 K | 4.2218e-3 kg |
| `darcy` 2.5e6 | 80.3632 % | 19.6368 % | 847.92 K | 265 s | 736.81 K | 4.2327e-3 kg |
| `darcy-high` 2.5e6 | 80.3858 % | 19.6142 % | 943.13 K | 255 s | 735.66 K | 4.2323e-3 kg |
| `darcy-high` 1.0e7 | 81.3296 % | 18.6704 % | 1035.13 K | 195 s | 735.80 K | 4.2565e-3 kg |

**同一时间点的转化率**（同一批 5 s 间隔采样取最近点）：

| 腿 | 150 s | 180 s | 200 s | 240 s | 300 s | 800 s |
|---|---|---|---|---|---|---|
| `darcy` 2.5e4 | 45.32 % | 58.47 % | 65.28 % | 74.69 % | 80.18 % | 80.22 % |
| `darcy` 2.5e5 | 44.79 % | 58.10 % | 65.03 % | 74.66 % | 80.20 % | 80.23 % |
| `darcy` 2.5e6 | 44.62 % | 58.70 % | 66.21 % | 76.35 % | 80.36 % | 80.36 % |
| `darcy-high` 2.5e6 | 44.59 % | 58.80 % | 66.44 % | 76.77 % | 80.38 % | 80.39 % |
| `darcy-high` 1.0e7 | 46.31 % | 63.80 % | 81.02 % | 81.33 % | 81.33 % | 81.33 % |

判读：

1. **同系数、不同模型形式**：转化率几乎逐点相同（800 s 差 0.02 pp；t = 240 s 差 0.4 pp），
   而中心温度峰差 95 K（848 → 943 K）。车道改变的是**近轴温度瞬态**，不是**转化进度**。
2. **同车道、变系数**：`darcy` 车道 2.5e4 → 2.5e6（两个十倍）转化率只动 0.14 pp、峰温动 66 K。
3. **强阻力端点**（`darcy-high` 1.0e7）才出现可观的**速率**效应：t = 200 s 时它已到 81.0 %，
   其余四档只有 65–66 %（差 ~15 pp）；但终点转化率只比最低档高 1.11 pp——800 s 内动力学都
   跑到了同一收率，差别在「多快」与「多热」。
4. 机制（代码证据）：`darcy-high` 让阻力作用在**宏观路径本来就在用**的径向重构速度上
   （`src/LBM/LBM_ax/_flow.py:461` 调 `_radial_recon`（同文件 687-701），与 `_macro_local`
   第 683 行 `ur = (u0[0] + 0.5*a[0] + 1/(6 r_lu)) * r_lu/(r_lu + tau/3)` 是同一个式子）；
   `darcy` 车道让阻力作用在**未重构的原始矩**上——正是 loader 警告点名的缺陷
   （"leaves a 10 % density hole inside the porous sphere and on-axis v_z spikes (±0.055 LU)"）。
   重构项随半径衰减：轴行 `f_rec` = 0.60、第 1 行 0.75、第 3 行 0.91、壳层 0.97；`s` 从 0.333 LU
   衰到 0.013 LU。`TS_center` 探针正好落在轴上，所以它对车道敏感、体相转化率不敏感。
5. 车道自带的门（slow 道）已把第 1 条钉死：`tests/axisym/test_ax_darcy_high.py` **11 passed
   （173.80 s）**，其中 λR = 0.2（≈ 本算例 β = 0.084–0.397）要求车道相对默认车道只是
   **小扰动**（幅值 < 2 %、L2 < 1 %）；λR = 10 时默认车道密度塌到 0.781 而本车道 profile L2
   2.3 %（默认 12.7 %）；λR = 30 默认车道 NaN、本车道有限。「同 Dc 转化率一致」是设计中的
   已测量性质，不是实现错误的症状。

## 4 图表

| 文件 | 内容 |
|---|---|
| `runs/benchmarks/park3_ax/darcy_high_sweep/visualizations/darcy_high_sweep_centre_temperature.{png,pdf}` | **单张中心温度图**：五档固相中心温度（粗线）+ 气相中心温度（同色细虚线）+ OpenFOAM 气相中心参考；失稳腿截断于末个有限样本并以 ✕ 与 `NaN after t=...` 标注，稳定腿标出峰温与峰时（脚本 `plot_ax_T736_darcy_centre_temperature.py`） |
| `runs/benchmarks/park3_ax/darcy_high_sweep/visualizations/darcy_high_sweep_transients.{png,pdf}` | 4 面板时序：TS 中心 / 转化率 / char 分数 / 累积逸出 syngas；失稳腿截断在末个有效样本并以 ✕ 标记 |
| `.../darcy_high_sweep_summary.{png,pdf}` | 公共失稳前窗（t ≤ 120 s）内 转化率 / 中心温度 / 逸出 syngas 随 Darcy 系数的变化 |
| `.../darcy_high_sweep_stable_final.{png,pdf}` | 完成 800 s 的两档终态：转化率 + char、逸出 syngas + tar |
| `.../darcy_high_sweep_metrics.csv` | 上表全部读数的机器可读版（含 t_last / t_first_nan / 分窗指标） |
| `runs/benchmarks/park3_ax/darcy_model_ab/visualizations/darcy_lane_ab.{png,pdf}` | **受控 A/B 三面板**（§3.6）：转化率 / 中心固相温度 / 累积逸出挥发分，五条腿同基座；同目录 `darcy_lane_ab_metrics.csv` 为读表（脚本 `plot_ax_T736_darcy_lane_ab.py`） |

## 5 判读与限制

1. **6e10 不能作为"高阻力"对照**：在 DX = 1e-3、DT = 5e-3 下它在 t ≈ 150 s 就 NaN，
   到不了 char 平台。test1 基座（6e10）本身即不可完成 800 s——历史上记录过的
   test1 "82.30 % / 800 s"读数不可能出自当前这份 yaml 的数值路径。
2. **本次真正可辨识的区间只有 [2.5e6, 1e7]**：两档都能跑完，终态差 0.94 pp。
   上界 1e8 已失稳，因此"Darcy 系数从 6e10 降到 2.5e6 对结果影响"这个问题，
   在当前网格上只能回答"降到 1e7 量级后结果对系数不敏感（< 1 pp），再往上则数值发散"。
3. 若要覆盖 6e10：需更粗 DX（D_c 尺度）或对阻力做隐式处理/亚步，属于求解器改动，
   不是配置层面能解决的。
4. **（勘误，取代初版第 4 条）** 初版写的「`darcy`（主腿）79.08 % vs `darcy-high` 80.39 %，差 1.31 pp
   属模型形式差异」作废：那次对比混了黏度与流体热扩散率（§3.5）。受控 A/B（§3.6）给出的模型形式
   差异是 **0.02 pp 转化率 / 95 K 中心峰温**；跨 2.6 个十倍的系数差异是 **1.11 pp 转化率 /
   253 K 中心峰温**。本算例的**最终转化率不由孔隙阻力主导**（动力学在 800 s 内跑到同一收率），
   孔隙阻力主要改变**瞬态**（多快、多热）。

## 6 复现

```powershell
# 1) 生成 5 档配置（只改 darcy + 输出路径）
.\.venv\Scripts\python.exe scripts/experiments/create_ax_T736_darcy_sweep.py

# 2) 逐档运行（NaN 早停；每档独立输出目录）
.\.venv\Scripts\python.exe scripts/experiments/run_ax_T736_darcy_case.py 6e10 1e9 1e8 1e7 2.5e6

# 3) 出图 + 指标表
.\.venv\Scripts\python.exe scripts/experiments/plot_ax_T736_darcy_sweep.py

# 4) 受控 A/B（§3.6）：生成配置 -> 逐档运行 -> 出图
.\.venv\Scripts\python.exe scripts/experiments/create_ax_T736_darcy_model_ab.py
.\.venv\Scripts\python.exe scripts/experiments/run_ax_T736_darcy_case.py benchmarks/park3_ax/ax_T736_darcy_darcy_2_5e04.yaml
.\.venv\Scripts\python.exe scripts/experiments/run_ax_T736_darcy_case.py benchmarks/park3_ax/ax_T736_darcy_darcy_2_5e05.yaml
.\.venv\Scripts\python.exe scripts/experiments/run_ax_T736_darcy_case.py benchmarks/park3_ax/ax_T736_darcy_darcy_2_5e06.yaml
.\.venv\Scripts\python.exe scripts/experiments/plot_ax_T736_darcy_lane_ab.py

# 5) 车道自身的门（slow 道；快道会把 11 条腿全部反选 = 未跑）
.\.venv\Scripts\python.exe -m pytest tests/axisym/test_ax_darcy_high.py -q -m slow
```

单档墙钟：~520 s（1e7 711.7 s 总时长含 JIT；2.5e6 622.6 s），MLUPS ≈ 1300。

## 7 与基准的对照（存档读数，非本次扫描）

- 主腿 `ax_T736_park3.yaml`（`porousModel: darcy`, darcy = 2.5e6）：转化率 79.08 %、char 20.92 %、
  TS 峰值 786.9 K（`runs/benchmarks/park3_ax/ax_T736_park3_v1/`）。
- 存档参考（`data/reference/park_macro_tga/`，736 K park3）：char = 21.4619 %；本次最低系数档
  80.39 % 转化率 / 19.61 % char 与之差 ~1.85 pp，仍属同一量级，差异归因需另做网格/物性收敛研究。

## 8 为什么高 D_c 会发散：注入的体积没有出口（机理诊断）

### 8.1 失稳过程（按步读 1e8 腿日志）

`benchmarks/park3_ax/darcy_high_sweep/ax_T736_darcy_high_1.0e08.run.log`：

| t (s) | 144.300 | 145.698 | 147.105 | 148.505 | 149.885 | 151.070 |
|---|---|---|---|---|---|---|
| T_max (K) | 743.24 | 758.86 | 786.11 | 839.49 | 1057.12 | 3444.39 |
| v_max (m/s) | — | — | — | — | 0.1487 | 0.30000004 |

下一步即 `[NANCHECK step=30300] RHO: range [0.000, 8603.964]` 与
`V: NaN/Inf at (0,143) comp=0 v=nan`。即**温度先越过 786 K（正是加载器点名过的「hot legs ≥ 783 K」），
随后密度在数 K 内被抬到 8604 倍，最后速度 NaN**——这不是拖曳积分器失稳，而是质量/体积账在压力载体上过载。

### 8.2 先排除两个嫌疑人

**(a) 车道没武装 / 配置静默失效**——排除。读 checkpoint 的运行期标志（不是日志）：

| checkpoint | `poro_model` | `drag_lane` (seed, expint, …) |
|---|---|---|
| `runs/benchmarks/park3_ax/darcy_high_sweep/2.5e06/checkpoint/step_0010000.npz` | 3 (DARCY_HIGH) | `[1, 1, 0]` |
| `runs/benchmarks/park3_ax/darcy_model_ab/2.5e06/checkpoint/step_0010000.npz` | 1 (DARCY) | `[0, 0, 0]` |

加载器日志里 `drag seed compensation: False` / `exact-exponential ... False` 是解析 `basic` 段时打的，
早于 `_load_poro_solid` 武装车道，**会误导读日志的人**；运行期标志是对的。

**(b) 指数积分器在 6e10 失稳**——排除。实测拖曳包络（`scripts/experiments/ax_drag_envelope_report.py`，
DX = 1e-3、DT = 5e-3、ε = 0.6、β = ε·ν_lu·D_c·DX²）：

| D_c (m⁻²) | β @305 K | β @736 K | Padé (1+β/2)⁻¹ | expint (1−e⁻ᵝ)/β |
|---|---|---|---|---|
| 6e10 | 3370 | 6624 | 0.0006 | 0.0003 |
| 1.0e9 | 56.2 | 110.4 | 0.0349 | 0.0181 |
| 1.0e8 | 5.62 | 11.04 | 0.263 | 0.178 |
| 1.0e7 | 0.562 | 1.104 | 0.641 | 0.581 |
| 2.5e6 | 0.140 | 0.276 | 0.877 | 0.860 |

6e10 上两因子都≈0（孔隙对流冻结），只差 2 倍；1e8 上差 1.5 倍，而 **`darcy` 与 `darcy-high` 在 1e8
同一个时刻都发散** ⇒ 失稳与积分器/车道无关。

### 8.3 定量：体积源的需求 vs 阻力允许的排出速度

- 失重峰（1e7 腿读数）：800 s 逸出 5.1e-4 kg，峰值速率 ~5e-6 kg/s。736 K、1 atm 下 ρ ≈ 0.464 kg/m³
  ⇒ 体积速率 ~1.1e-5 m³/s；球面 4πR² = 2.03e-3 m² ⇒ 需要径向速度 ~5.4e-3 m/s ≈ **0.027 LU**。
- 6e10 时 β = 3400–6600：要维持这 0.027 LU，阻力必须由压力梯度平衡，需 β·u ≈ 92 LU 的加速度，
  折成相邻格密度差 Δρ/ρ ≈ 276——载体给不出，只能停在它能给的极限（kt 家族实测停在 ρ ≈ 3.6），
  此时可排出的体积通量比需求小约两个量级；只靠分子扩散（D≈1e-5 m²/s）也只有 ~1e-6 kg/s，仍差 5 倍
  ⇒ δρ 单调累积 ⇒ 8604 倍 → NaN。
- 判别式：β ∝ DT·D_c 且**与 DX 无关**（ν_lu = ν·DT/DX²、D_c_lu = D_c·DX²，DX² 相消）。所以加密网格
  救不了 6e10；要把 736 K 的 β 压到 ~1，需 DT ≈ 1e-6 s（不可行）。β = 2 对应 D_c ≈ 3.6e7。

### 8.4 气体热扩散率不是主因（实测对照）

test1 基座 `thermalPropertiesFluid.thermalDiff: constant 1e-5`（d_lu = 0.05，径向-FV 子步 m = 1）；
物理 α = k/(ρ·c_p) 在 736 K 为 5.56e-5 m²/s（d_lu = 0.278，需 m = 2），**大 5.6 倍**。派生 α 腿
（`benchmarks/park3_ax/darcy_high_transport/ax_T736_test1_alpha_derived.yaml`，`thermalDiff: derived`）
实测：t = 120 s 时 TS = 475.0 K / 转化率 29.56 %（对照 1e-5 腿 430.1 K / 27.80 %），**仍在 t ≈ 148 s
以 NaN 早停（exit 3）**。⇒ 失稳时刻不随 α 移动，只是失稳前轨迹更热一点。

### 8.5 可用上界与推荐

| D_c (m⁻²) | β @736 K | 800 s 结果 |
|---|---|---|
| 6e10 / 1e9 / 1e8 | 6624 / 110 / 11 | 发散（t ≈ 148–151 s） |
| 1e7 | 1.10 | 完成（81.33 %，峰 1035 K @195 s） |
| 2.5e6 | 0.276 | 完成（80.39 %，峰 943 K @255 s） |

- 要「阻力物理上站得住又能跑完」：**`darcy-high` + D_c ≤ 1e7**（β ≤ 1.1），或 `darcy` + 2.5e6
  （β ≤ 0.28，但 K = 4e-7 m² 对木材偏高）。
- 6e10 只能作为「孔隙对流冻结」的思想实验，且必须在 T688 粗网格（kt 家族）上做；本 yaml 的
  DX = 1e-3 / DT = 5e-3 组合承载不了它。

### 8.6 机理级修复面（本轮未实施）

- 代码里已登记该失效机制的现成解药是 `basic.pyroVolumeProjection`
  （`src/LBM/LBM_ax/_evolution.py:616-621` 原文：「Without it the newborn gas is momentum-less and the
  weak-compressible pressure carrier absorbs the whole imbalance — the rho_max -> 2.6 / NaN-at-t>=783K
  failure this removes.」）。
- 代价实测：iters = 50/100/200 相对基线 2.35 / 3.41 / 5.82 倍（`scripts/experiments/bench_projection_cost.py`，
  30 cells / 26 zones）。20 000 步的投影探针实测只有 ~8 steps/s（正常腿 ~50 steps/s，慢 6 倍），
  与估算一致 ⇒ 800 s 单腿 45–90 min：可做单腿验证，不可做扫描。
- 文档等级：`docs/design/ax_pyro_volume_projection_plan.md` 把**定向注入**列为首选
  （方向取 −∇p_s 的质量加权），但**未实现**；全量 Poisson 投影登记为 blocked、默认 OFF 是对的。
- 因此「用 6e10 复现 kt 真值」在本树 yaml 语义下不可达，除非实现定向注入，或改用压力基可压求解器。

## 9 结论

`darcy-high` 的实现本身没有查出缺陷（车道武装、两种积分器、网格/轴行约定都自洽）；真实问题是
**配方要 6e10，而弱可压载体只能承载 β ≈ 1 量级**。修复路径二选一：把目标 D_c 收进 1e7 以内，
或实现体积源的定向注入。扫描与 A/B 都在 1e7 与 2.5e6 上给出的结论是一致的。

### 9.1 本轮落地的代码修复（`src/LBM/app.py`）

查证过程中发现两个**会误导人**的地方，已一并修掉（不动求解器语句序列，只改日志与顾问）：

1. **有效车道打印**：`basic` 段打印的 `dragSeedCompensation` 是**请求值**，早于
   `initialCondition.solid.porousModel` 武装车道；于是 `darcy-high` 腿先打印
   `drag seed compensation: False`，随后静默打开两个标志。现在新增
   `_log_drag_lane()`，在 `set_poro_Darcy` / `set_poro_Darcy_high` 之后打印**生效值**：
   `drag lane (effective after arming): porousModel=darcy-high poro_model=3
   seedCompensation=True exactExponential=True darcy=1e7`——与 checkpoint 的
   `drag_lane=[1,1,0]` 一致（`--verify` 实测）。A/B 时人工核对的正是这条线。
2. **拖曳包络顾问**：同一处按 `β_upper = ν_lu·D_c·DX²` 给出上界，`β_upper > 2` 时
   `logger.warning` 点名该系数超出本树实测包络（β ≲ 1.1 才能跑满 800 s）、预计在 T≈783 K 发散、
   并指路 `basic.pyroVolumeProjection` 与本节。6e10 腿实测打印
   `beta ~= 10000.0`；1e7 腿不告警（β=1.67 上界）。这是**顾问不是门**：不改变任何数值路径。

验证：`--verify`（10 000 步）两条腿均 `Status: ✅ PASS`；`ruff check src/LBM/app.py` 全绿；
`pytest tests/core/test_porous_model_key_contract.py tests/misc/test_config_corpus_helper.py -q`
→ 11 passed。
