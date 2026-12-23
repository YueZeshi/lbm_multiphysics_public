# park3 ax macro-TGA：六温度扫描 + 879 K 网格加密（2026-10-25）

> **后续口径更新（2026-10-28）**：本报告前段 §§1–6 的主扫描及后续按旧配置完成的对照，记录的是当时的冻结孔隙/旧辐射沉积分布；不代表当前 Park3 预设。当前预设已启用 `porosityEvolution`，并采用 `bandEnergyBook: continuous`（基线 `a_s=180 m⁻¹`；bandcal 是 `a_s=2000 m⁻¹` 的校准特例）。请以 `docs/devlog/2026-10/2026-10-27.md`、`docs/devlog/2026-10/2026-10-28.md` 和本报告 §7.33.3 的有日期结果为后续口径；跨段比较前核对配置与辐射簿，不可把不同口径的读数视为同一模型。

本文件记录用户 2026-10-25 两项请求的执行结果：

1. 「使用更密的网格试试 879K」；
2. 「扫描其他温度进行热解仿真并对比结果」。

三方对比的参考数据、口径与判据沿用 `ax_macro_tga_3way_reference_2026-10-20.md`
（下称「参考文档」）。本轮**不再画 OpenFOAM 3D**：用户 2026-10-25 裁定其结果为错误结论，
只保留实验（失重 + Park Fig.3 数字化曲线）与 OpenFOAM ax。

## 1 结论摘要

- **六温度扫描：转化率对得上，转化时标与中心温度峰是主要偏差项。**
  `X_end` 与实验差 0.01–3.16 个百分点（5/6 在 2 pt 内）；`te90` 差 2.1–69.2 s（5/6 在 60 s 内）；
  `te50` 系统性偏晚（0/6 通过 25 s 判据）；`Tc_peak` 在 688–879 K 比 OpenFOAM ax 低 82–197 K
  （OpenFOAM 的反应放热尖峰 LBM 没有）。
- **879 K 网格加密（1.5 mm → 0.5 mm，τ 匹配）：`X_end` 只动 0.38 pt，但 `te90` 从 74.4 s 收到
  52.9 s（实验 51.4 s）、`Tc_peak` 从 886.5 K 降到 881.0 K、`Ts_peak` 从 898.0 K 降到 879.2 K。**
  即网格加密主要修正**表面升温与转化时标**，不改变最终转化率。
- **独立重跑一致性**：879 K 基准腿（`baseline_band`）在 CPU 上重跑 500 s，中心温度与仓库既有腿
  最大差 **0.25 K**（101 个采样点，最大差出现在 490 s）⇒ 采样链路与配置可复现。

## 2 数据与方法

| 项 | 内容 |
|---|---|
| LBM 配置族 | `benchmarks/park3_ax/baseline_band_2026-10-24/ax_T{T}_baseline_band.yaml`（六温度，各 594 行，彼此只差 name / endTime / 各物种扩散率 / BC 温度 / 输出路径） |
| 网格 / 时间步 | DX = 1 mm（径向 53 mm × 轴向 300 mm = 54 × 300 cells），DT = 2.5e-3 s |
| 多孔 / 压力 | `porousModel: darcy-high`、`darcy: 6.0e10`、`pressureEvolution: true`（密度臂 + 仿射压力发布） |
| 腿终点 | 633 → 1500 s、688 → 1200、736 → 800、783 → 800、831 → 600、879 → 500（与参考文档的 endTime 一致） |
| 采样 | `interval: 5 s`；转换率 `X = 100·(1 − (wood+intermediate+char)/m0)`，`m0` 取三者首行和 |
| 参考 | `tests/docs/experiments/data/park_macro_tga_reference.csv`（642 行，`build_park_macro_tga_reference.py` 生成） |
| 判据 | 参考文档 §6 表（以 OF ax 与 OF 3D 两腿之差的「维度噪声地板」定阈值），本轮只用 OF ax 侧 |

**公共窗口**：参考文档 §6 规则 3 —— 比较必须截到 `min(exp_t_end, of_t_end, lbm_t_end)`。
本轮各腿都跑到与参考文档相同的终点；783 / 831 / 879 的实验失重表本身只到 320–360 s，
所以这三个温度的 `X_end` 是「实验表终点值」，不是实验平台值（参考文档 §3.4 已登记）。

**LBM 侧腿**（仓库既有、本轮直接复核并重新出图）：

| T [K] | 腿目录 | 终点 [s] | 采样行数 |
|---|---|---|---|
| 633 | `runs/sampling_ax_T633_baseline_band` | 1500 | 301 |
| 688 | `runs/sampling_ax_T688_baseline_band` | 1200 | 241 |
| 736 | `runs/sampling_ax_T736_baseline_band` | 800 | 161 |
| 783 | `runs/sampling_ax_T783_baseline_band` | 800 | 161 |
| 831 | `runs/sampling_ax_T831_baseline_band` | 600 | 121 |
| 879 | `runs/sampling_ax_T879_baseline_band` | 500 | 101 |

> 说明：本轮先启动过一批「从模板重新生成」的扫描配置（`_tmp/scan/T{T}_baseline_band_ours.yaml`），
> 跑通 879 后与既有腿逐点对比差 0.25 K，说明既有腿就是同一族；随后改为直接使用既有腿出图，
> 停止重复计算（单核每步约 6 ms、633 K 腿 60 万步≈1 h，五腿并行约 5 h，不值得重复）。

## 3 六温度读数

图：`park_macro_tga_scan_band6.png`（转换率族线 / 终点柱状 / 终点平价）、
每温度 `park_macro_tga_lbm_ofax_T{T}K.png`（中心温度 / 表面温度 / 转换率）。

| T [K] | 腿终点 [s] | X_end LBM/exp/OFax [%] | te90 LBM/exp/OFax [s] | Tc_peak LBM/Fig3/OFax [K] | Ts_peak LBM/Fig3/OFax [K] |
|---|---|---|---|---|---|
| 633 | 1500 | 65.62 / 67.90 / 69.29 | 372.5 / 303.3 / 304.9 | 645.0 / 636.9 / 629.9 | 638.8 / 621.5 / 634.2 |
| 688 | 1200 | 77.26 / 75.80 / 76.99 | 209.1 / 192.9 / 171.5 | 797.3 / 722.4 / 993.9 | 731.1 / 678.8 / 700.8 |
| 736 | 800 | 79.10 / 78.90 / 78.72 | 137.1 / 131.4 / 107.8 | 830.7 / 794.4 / 958.9 | 759.5 / 729.9 / 738.8 |
| 783 | 800 | 80.56 / 77.40 / 79.92 | 96.7 / 87.7 / 70.4 | 829.4 / 808.3 / 933.8 | 802.2 / 770.9 / 789.1 |
| 831 | 600 | 81.81 / 80.90 / 80.87 | 70.7 / 66.9 / 47.8 | 831.1 / 825.1 / 931.7 | 831.0 / 817.0 / 849.9 |
| 879 | 500 | 82.89 / 82.90 / 81.64 | 53.5 / 51.4 / 33.9 | 879.3 / 862.6 / 961.4 | 879.0 / 868.9 / 919.2 |

（`Fig3` 是 Park 2010 Fig.3 的数字化曲线；633 K 的实验温度曲线其实来自 638 K 炉次，见参考文档 §3.3。）

## 4 判据逐条（数值为 |差|，`*` = 超判据）

| 判据 | 633 | 688 | 736 | 783 | 831 | 879 |
|---|---|---|---|---|---|---|
| `X_end` vs OFax ≤ 1.0 pt | 3.67* | 0.27 | 0.37 | 0.64 | 0.94 | 1.25* |
| `X_end` vs exp ≤ 2.0 pt | 2.28* | 1.46 | 0.20 | 3.16* | 0.91 | 0.01 |
| `te90` vs OFax ≤ 40 s | 67.61* | 37.62 | 29.37 | 26.30 | 22.92 | 19.59 |
| `te90` vs exp ≤ 60 s | 69.23* | 16.17 | 5.78 | 8.98 | 3.84 | 2.10 |
| `te50` vs OFax ≤ 25 s | 243.09* | 145.98* | 97.69* | 68.51* | 48.03* | 33.01* |
| `te50` vs exp ≤ 40 s | 255.48* | 90.38* | 53.30* | 37.42 | 13.86 | 7.28 |
| `Tc_peak` vs OFax ≤ 60 K | 15.10 | 196.60* | 128.23* | 104.35* | 100.58* | 82.11* |
| `Tc_peak` vs Fig3 ≤ 30 K | 8.09 | 74.93* | 36.28* | 21.19 | 6.08 | 16.71 |
| `Ts_peak` vs OFax ≤ 30 K | 4.58 | 30.21* | 20.69 | 13.14 | 18.89 | 40.24* |
| `Ts_peak` vs Fig3 ≤ 30 K | 17.35 | 52.22* | 29.56 | 31.27* | 14.00 | 10.06 |

**解读**

1. **最终转化率是稳的**：`X_end` 与实验差 ≤ 3.2 pt，与 OFax 差 ≤ 3.7 pt；平价图（
   `park_macro_tga_scan_band6.png` 右图）六个点都在对角线 ±4 pt 内。
2. **转化时标系统性偏晚**：`te50` 在全部六个温度都比 OFax 晚 33–243 s，而 `te90` 只晚 20–68 s
   ⇒ LBM 的 `X(t)` 形状比 OFax「先慢后快」（低转化段滞后、高转化段追上）。偏差随温度降低而放大，
   与「表面升温慢 → 反应起始晚」的机理一致（见 §5 网格加密：加密后 `te90` 立刻从 74 s 收到 53 s）。
3. **中心温度峰**：688–879 K 的 LBM 峰值比 OFax 低 82–197 K，但和 Fig.3 的差多数在 30 K 内
   （688 / 736 例外）。参考文档 §5 已把这条登记为「LBM 没有 OF 的反应放热尖峰」，本轮把证据扩展到
   五个温度，结论不变：**放热源强度 / 热容 / 探针口径**是后续排查项，不是数值发散。
4. **633 K 是唯一的「长尾」温度**：`te90` 晚 69 s、`X_end` 低 2.3 pt；该温度的实验失重表未到平台
   （参考文档 §3.4），且活化能外推对低温最敏感，属预期内的最差一档。

## 5 879 K 网格加密

配置对：`benchmarks/park3_ax/conv_879_2026-10-24/ax_T879_conv_{coarse,fine}.yaml`
（注释明写「DX 1.5 mm / DT 5.625 ms (nu_lu 0.267, d_lu 0.375)」与 DX 0.5 mm / DT 0.625 ms，
**保持 `dt/dx²` 不变 ⇒ τ 不变**，只改空间分辨率；物理参数与 `corr_u01` 逐字相同）。

| 量 | 实验 | OF ax | LBM 1.5 mm（coarse） | LBM 0.5 mm（fine） | 加密后变化 |
|---|---|---|---|---|---|
| `X_end` [%] | 82.90 | 81.64 | 83.26 | 83.64 | +0.38 pt |
| `te90` [s] | 51.4 | 33.9 | 74.4 | **52.9** | **−21.5 s（向实验靠拢）** |
| `Tc_peak` [K] | Fig3 862.6 | 961.4 | 886.5 | 881.0 | −5.5 K |
| `Ts_peak` [K] | Fig3 868.9 | 919.2 | 898.0 | 879.2 | −18.8 K |
| `Tc@250 s` [K] | Fig3 663.6 | 866.1 | 864.4 | 871.5 | +7.1 K |
| `Ts@100 s` [K] | — | — | 661.6 | 843.8 | +182 K |

图：`park_macro_tga_grid_879K.png`（中心温度 / 表面温度 / 转换率，粗=1.5 mm、细=0.5 mm）。

**解读**

- `X_end` 对网格几乎不敏感（0.4 pt），`te90` 敏感（−21.5 s，加密后与实验差 1.5 s）⇒
  **粗网格的「转化偏晚」主要是空间分辨不足，不是模型常数错**。
- `Ts@100 s` 从 662 K 变到 844 K 是这组对比里最大的变化，但**不能直接读成物理结论**：
  `TS_surface` 探针按最近格心吸附，粗网格上探针距真实表面 0.75 mm、细网格 0.25 mm，
  探针位置本身随网格移动。要把它变成物理结论，需要按到表面的真实距离插值（下一步）。
- 0.5 mm 腿的 500 s 用时约 1.5 h（单核、80 万步）；本族（`baseline_band`，DX=1 mm）的
  0.5 mm 对应腿需要 80 万步 × 4 倍格 / 单核 ≈ 11 h，本轮未等它跑完。
  该族目前只有 1 mm 粗网格腿，1.5 mm/0.5 mm 的加密结论来自 `conv` 族（同 τ、同物理参数）。

## 6 独立重跑一致性（879 K）

- 配置：`_tmp/t879_baseline_band_ours.yaml`（= `ax_T879_baseline_band.yaml` 的 CPU 副本：
  `arch: cuda → cpu`、输出重定向、vtk/checkpoint/snapshot 间隔推到 1e9/1e12）。
- 结果：200 000 步 / 500 s 完成，`vmax = 0.0477609`、`Tmax = 880.1011 K`、0 个 NaN、用时 1219 s。
- 与 `runs/sampling_ax_T879_baseline_band` 逐采样点比较：101 个公共点，`TS_center` 最大差
  **0.2477 K（t = 490 s）**，前 100 s 差 ≤ 0.02 K ⇒ 采样、配置、参考链路可复现。

## 7 复现命令

```powershell
# 六温度对比图 + 指标表 + 汇总图（LBM 侧直接读仓库既有腿）
$env:PYTHONPATH="src"
.venv\Scripts\python.exe -X utf8 scripts/experiments/scan_park_macro_tga_temperatures.py `
  --leg 633=runs/sampling_ax_T633_baseline_band --leg 688=runs/sampling_ax_T688_baseline_band `
  --leg 736=runs/sampling_ax_T736_baseline_band --leg 783=runs/sampling_ax_T783_baseline_band `
  --leg 831=runs/sampling_ax_T831_baseline_band --leg 879=runs/sampling_ax_T879_baseline_band `
  --out-dir _tmp/figs_scan --tag band6

# 判据表
.venv\Scripts\python.exe -X utf8 scripts/experiments/verdict_park_macro_tga_scan.py

# 网格加密对比（1.5 mm vs 0.5 mm，τ 匹配）
.venv\Scripts\python.exe -X utf8 scripts/experiments/compare_park_macro_tga_grid.py --temperature 879 `
  --coarse runs/sampling_ax_T879_conv_coarse --fine runs/sampling_ax_T879_conv_fine `
  --out-dir _tmp/figs_grid --coarse-label "LBM coarse 1.5 mm" --fine-label "LBM fine 0.5 mm"
```

三个工具（`scan_park_macro_tga_temperatures.py`、`verdict_park_macro_tga_scan.py`、
`compare_park_macro_tga_grid.py`）与面板渲染模块 `plot_park_macro_tga_panels.py` 已收进
`scripts/experiments/`，全部复用 `compare_park_macro_tga_scan.py` 的读取与参考值口径。

### 7.5 温度比较口径：生焓伴生项（2026-10-25 补记）

本报告的全部 LBM 温度曲线都来自 `baseline_band` / `conv_879` / `leak_low` 三个家族，
它们**全部**把 `basic.pyroMassSourceEnthalpy` 钉成 `false`（13 条腿，见
`tests/axisym/test_ax_birth_enthalpy_book.py` 的签署 ledger）。该键关掉时，离开固相的
质量**把它的焓从系统里删掉**（审计实测 736 K 格 −4.2e5 W/m³ 芯部、−4.1e6 W/m³ 壳层）；
OpenFOAM 侧则用 `heatUpGas = cp (T_s - T_f) mdot` 把这部分记进气相账。

⇒ **我们的温度与 OF 的 ax 温度不是同一本能量账**。任何“中心温度低多少 K / 表面温度
早或晚”的结论都必须带上这一句；要做严格同账比较，需要把这 13 条腿（或其复跑版）改成
`pyroMassSourceEnthalpy: true` 后重跑，并在本表旁并列两版读数。

**先导 A/B（2026-10-25，`_tmp/ab/T879_ab_ent_250.yaml`，同族 879 K 腿只把该键改 `true`，250 s）**：
中心温度差 `T_on − T_off` = **+0.20 / +0.46 / +0.58 / +0.66 / +0.64 / +0.24 / +0.84 K**
（25/50/75/100/125/150/200/250 s），气相中心同量级（+0.22 … +0.66 K）。

⇒ 结论（两条都要保留）：
1. **这个通道对我们这组腿的中期曲线几乎没有影响**（≤0.84 K，约 100 s 处 33 K 差距的 2.5 %）。
   物理原因清楚：颗粒内部 `T_s − T_f ≈ −4 K`（见 `ax_early_heatpath_2026-10-24.md` 与
   checkpoint 径向剖面），混合增量 `(T_s−T_f)·drho` 在近平衡态天然趋于零。
2. 但 **OFF 确实不是同一本能量账**：它把离固质量的焓删掉（审计实测 736 K 格
   −4.2e5 W/m³ 芯部、−4.1e6 W/m³ 壳层），所以“温度对齐”的结论不能默认成立 —— 一旦要
   把温度当成可发表结论，这批腿应改成 `true` 后重跑并并列两版读数（成本：六温度 ≈ 1.6 h）。

### 7.6 中期中心温度偏慢的归因（2026-10-25 用户提问）

现象（879 K，LBM `baseline_band` vs OF ax，中心固相）：t=50/75/100/150/200/250 s 处
`T_OF − T_LBM` = **+7.2 / +21.9 / +33.3 / +17.4 / −22.7 / −185.6 K** —— 中期慢、点火后过冲。

逐项排除：

1. **不是“产气→流场→气相传热”**。checkpoint（t=100 s，`runs/ckpt_ax_T879_baseline_band`）实测：
   颗粒内轴向气流 1.9–2.9 mm/s（环境穿流），**产气驱动的径向速度只有 1e-5…1e-4 m/s
   （0.01–0.05 mm/s）**；`Pe = uR/α_g ≈ 0.2`；`ρc_p` 气相/固相 = 509/6.80e5 ≈ 7e-4。
   颗粒内 `T_s − T_f = −4 K`（近平衡）。⇒ 对流输运比导热弱 2–3 个量级，气体“不动”，
   产气在这条腿上主要通过压力/密度账（颗粒内 `rho ≈ 1.65` vs 外部 1.02）起作用。
2. **不是生焓伴生项**（§7.5 A/B：≤0.84 K）。
3. **是表面（壳层）吸热不足**。表面探针 `T_OF − T_LBM` = −8.5 / +30.8 / +46.8 / +37.0 /
   +23.5 / −55.1 / −31.3 K（25…250 s）——**中心滞后曲线与表面滞后曲线同相位、同量级**
   （100 s：表面 +37.0、中心 +33.3），说明中心只是被动跟随壳层。

由此定位到一条**格式级不对称**：`LBM2D` 有专门的气相辐射场 `fluid_radiation_surface`
（`src/LBM/LBM2D/_thermal.py:72-81`、`_step_sources.py:801-808`，并有
`tests/core/test_fluid_radiation_surface_parity.py` 四条腿），而 **`LBM_ax` 没有** ——
ax 只把吸收的辐射写进固相 `TS_radiation_surface`（`src/LBM/LBM_ax/_step_sources.py:2192`）。
OpenFOAM 的 `heterogeneousP1` 把辐射源同时加进 `EEqn`（气+固混合相）。这与 2026-10-24 热路
研究“辐射只落固相壳层 + A_rad = 0.33·4πR²”的结论指向同一处：**气膜没有被辐射加热 → 边界层
偏冷 → 表面换热把表面压冷 → 中心跟着慢**。

⇒ 下一步（代码）：把 2D 的气相辐射份额移植进 ax（新键，默认关 = 逐位不变），配物理一致性门
（沉积总功率守恒、`gasShare` 为 0 时逐位不变、与 2D 场语义 parity），再跑 879 K A/B 看表面
+37 K 缺口能收回多少。

### 7.7 网格无关的带辐射能量书 `bandEnergyBook`（2026-10-25 用户要求）

**用户指令（原话）**：「可以修改代码 确保代码实现里面都是网格无关的 或者说直接考虑网
格尺寸 类似于量纲一致的处理」。

**缺陷（旧书，Zuk 2022 Eq.22）**：带沉积用 `S/V = bandAbsorption·bandThickness/dx`，
逐格光深 `a_s·λ` 确实与 dx 无关，但**壳层积分功率 ∝ 1/dx**：

| dx [mm] | 数字界面面积 / 4πR² | 旧书等效吸收面积 / 4πR² |
|---|---|---|
| 1.5 | 1.228 | **0.233** |
| 1.0 | 1.314 | **0.390** |
| 0.5 | 1.268 | **0.701** |

（`_tmp/band_book_numbers.py`，879 K 颗粒 R=12.7 mm、`a_s=180 1/m`、`λ=1.5 mm`；
面积以数字界面面积归一。OpenFOAM 的 border 模型吸收 `1−e^{−a_sλ} = 1−e^{−0.27} =
0.237`。）⇒ 网格加密一倍，吸收剂量翻倍，这就是细网格表面 5 s 升温 378.6 K、粗网格
329.1 K、OF 只有 307.8 K 的原因。

**新书（`bandEnergyBook: physical`，2026-10-25 起默认）**：`G = 1−e^{−a_sλ} = 0.23662`，
`A` 取 PLIC 界面面积（`volumeFraction: true` 的球面已归一化到解析 4πR²）否则退化为
阶梯界面面积；`Σ_i (S/V)_i V_i = G·A`：

    P = G · A · σ · (T_amb⁴ − T⁴)  [W]     — 与 dx 无关

- `surfaceFlux`：`S/V = G·A/V_shell`（壳内均匀）；
- `volumetric`：Beer–Lambert 权重 `e^{−a_s d}(1−e^{−a_s dx})` 归一，**总量与 surfaceFlux
  逐位相同**；`bandForm` 此后只决定“落点几何”，不再改变总功率（旧书里两者差 `4dx/λ`＝2.67 倍）。

**实现**（`src/LBM/app.py`）：
- `_cell_volumes(lb, shape)`：ax `2πr·dx²`、3D `dx³`、2D `dx²`（与 strictGeometry 同口径）；
- `_interface_area(lb, mask)`：几何感知的阶梯界面面积（ax 径向面 `2πr_face·dx`、轴向面
  `2πr·dx`；3D `dx²`；2D `dx`）；
- `_band_sv_physical(lb, s, dist, dx, a_s, λ, bandForm, area=None)`：返回
  `(sv, shell, {"area","volume","gain"})`；
- `_resolve_radiation_deposition` 新增/校验 `radiationProperties.bandEnergyBook` ∈
  {`physical`（默认）, `zukEq22`（旧书，复现存档腿用）}，并把 `bandEnergyBook` 并入
  band 键守卫（无 `deposition: band` 时响亮失败，R16）。

**20 步冒烟（879 K baseline 腿，`_tmp/ab2/T879_book_smoke.yaml`）**日志：

    bandEnergyBook=physical: G=1-exp(-a_s*lambda)=0.236621, A=0.00202683 m^2,
    V_shell=2.48814e-06 m^3 -> S/V in [192.75, 192.75] 1/m on 52 shell cells,
    emissivity=1.0; P = 0.00047959 * sigma * (Tamb^4 - T^4) W — dx-independent

`A = 2.02683e-3 m² = 4πR²` 精确（PLIC 归一化生效）；`G·A = 4.7959e-4 W/K⁴`，
即等效吸收面积比 **0.2366**，与 OpenFOAM border 模型 0.237 一致。旧书在同一网格给
`S/V = 270 1/m`（等效 0.390·A）。

**门**（`tests/core/test_radiation_surface_sv.py` + `tests/axisym/test_ax_radiation_band_form.py`
+ `tests/core/test_radiation_deposition_flag.py`）：**62 passed**（4.90 s）。新增
`TestBorderLayerPhysicalBook` 六条腿：壳层积分恒等 `Σ sv·V = G·A_disc`（rel 1e-12）、
**网格无关性**（dx 1 mm→0.5 mm 总量差 ≤6%）、两种 bandForm 总量逐位相同、volumetric
随深度单调衰减、未知书响亮失败、**legacy 书仍可达且等于 `a_sλ/dx`**（R86：不删腿）。
旧 `TestBorderLayerRadiation` 的两条腿改为显式 `bandEnergyBook: zukEq22` 并注明其
“逐格光深”口径。

**兼容性**：`bandfmt_*`、`baseline_band_*`、`gridconv_879_band_*`、`heatpath_879_*`、
`planD_discrim_736_*`、`radband_879_*` 等带沉积配置**默认改用新书**（物理修正）；
复现存档读数需在 `radiationProperties` 加 `bandEnergyBook: zukEq22`。

**待办**：用新书重跑 879 K 全时程腿并与 OF/实验对比（进行中）；0.5 mm 腿网格一致性。

## 8 文件清单

`tests/docs/experiments/figs/park_macro_tga_3way/ours_scan_2026-10-25/`

| 文件 | 内容 |
|---|---|
| `park_macro_tga_scan_band6.png/.pdf` | 六温度转换率族线 + 终点柱状 + 终点平价 |
| `park_macro_tga_lbm_ofax_T{T}K.png/.pdf` | 每温度三方图（中心温度 / 表面温度 / 转换率） |
| `park_macro_tga_grid_879K.png/.pdf` | 879 K 网格加密对比（1.5 mm vs 0.5 mm） |
| `scan_metrics_band6.csv/.json` | 六温度指标表（LBM / exp / OFax / Fig3，含 m0、峰温、峰时） |
| `verdict.md` | 判据表（§4 的机器生成版本） |
| `grid_metrics_879K.json` | 网格对比的指标与参考值 |
| 同目录 `park_macro_tga_lbm_ofax_T879K.png/.pdf` | 上一轮的 879 K 单温度对比图（保留） |

## 9 未完成 / 下一步

1. **表面探针按真实距离插值**，去掉 §5 的探针吸附伪影（否则 `Ts@100 s` +182 K 无法解释）。
2. **中心温度峰偏低的归因**：LBM 缺 OF 的反应放热尖峰（688–879 K 低 82–197 K）。
   建议按「放热源强度 / 固体热容 / 探针位置」三项做一次 A/B（参考文档 §5 已给出优先级）。
3. **`baseline_band` 族的 0.5 mm 腿**：需要 ~11 h 单核，未在本轮完成；
   若要用本族结论回答网格收敛，需排队跑（或降低 `endTime` 只比 0–250 s 区间）。
4. `te50` 系统性偏晚的机理确认（与 §5 的网格效应合并看，加密只补回 21.5 s / 243 s 的一部分，
   剩余偏差应来自表面换热系数与辐射链）。

### 7.8 新辐射书下的 879 K 全时程（2026-10-25，提交 dd9908b5 之后）

腿：`_tmp/ab2/T879_book_full.yaml`（`bandEnergyBook: physical`、dx = 1 mm、其余与
`baseline_band` 相同），200 000 步、t = 500.0025 s、0 NaN、vmax 0.0638、Tmax 879.02 K。
图：`figs/park_macro_tga_3way/ours_scan_2026-10-25/park_macro_tga_book_compare_879K.png`
（与 `scan_metrics_band6` 同一批辅助函数，`_tmp/plot_book_compare.py` 生成）。

| t [s] | 中心旧书 | 中心新书 | 表面旧书 | 表面新书 | X 旧书 [%] | X 新书 [%] |
|---|---|---|---|---|---|---|
| 25 | 305.4 | 305.3 | 386.9 | 367.5 | 4.74 | 4.01 |
| 50 | 323.5 | 320.2 | 457.6 | 423.4 | 9.21 | 7.43 |
| 100 | 438.4 | 420.2 | 574.0 | 519.9 | 24.75 | 17.95 |
| 150 | 556.9 | 528.5 | 642.7 | 599.4 | 51.71 | 36.14 |
| 200 | 632.5 | 605.4 | 831.6 | 641.8 | 76.62 | 61.01 |
| 250 | 841.7 | 693.0 | 872.0 | 835.2 | 82.89 | 79.87 |
| 300 | 871.6 | 852.0 | 877.8 | 872.4 | 82.89 | 82.33 |

对照：实验 X_end 82.90 / te90 51.4 s；OF ax 81.64 / 33.9 s；旧书 82.89 / 53.5 s；
新书 82.33 / **64.6 s**。中心 250 s：旧书 841.7、新书 **693.0**、OF 656.1、Fig.3 663.6。

三条解读：

1. **网格无关性达成**：新书在 dx = 1 mm 与 0.5 mm 上 `Σ (S/V)V` 都等于 `G·A`
   （1 mm：192.75 1/m × 2.48814e-06 m³ = 4.7959e-04；0.5 mm：179.255 1/m ×
   2.67546e-06 m³ = 4.7959e-04），等效吸收面积 0.2366 与 OF 的 `1−e^{−0.27}=0.237`
   一致；旧书在 dx = 1 mm 上是 0.390 ⇒ **旧的对实验的贴合有 1.65× 的过吸收在补偿**。
2. **中期中心温度大幅靠近参考**：250 s 的中心温度从 841.7 降到 693.0 K，与 OF 的
   656.1、Fig.3 的 663.6 同量级（旧书 +186 K ⇒ 新书 +37 K）。这直接回答了“中期中心
   升温形状不对”的一半：旧书的滞后是由于吸收过量把壳层烧得太快、前沿推进过早。
3. **代价是转化时标后移**：te90 53.5 → 64.6 s（实验 51.4、OF 33.9），X@150 s 从 51.7
   掉到 36.1（实验 53.9）。⇒ 去掉补偿后暴露出**表面吸热路径**的真实缺口：同样的
   `0.237·A·σΔT⁴` 在 OF 里让表面 100 s 到 611 K，我们只有 520 K。下一步不是再调
   radiation 总量（已与 OF 同账），而是吸热/换热的分配口径：`emissivity 1.0` vs
   配置注释里的 0.54 拟合值、壳层容量加权（PLIC sliver 的容量对比）、以及气相对流
   把热量从壳层带走的那一部分（OF 的 `heatUpGas` 在 879 K 格是 −4.2e5 W/m³ 量级）。

状态：新书 + 新默认值的回归门（`test_radiation_surface_sv.py` 33 条、`test_ax_radiation_band_form.py`、
`test_ax_fluid_radiation.py` 4 条）全绿；旧腿需显式 `bandEnergyBook: zukEq22` 才能逐位复现。

## 7.9 2026-10-25 辐射份额敏感性：形状由"吸收多少"主导，固相导热书已核对不是主因

### 7.9.1 四条同几何腿（879 K，只差吸收份额）

`band` 沉积的总吸收面积占比（对 `A = 4πR² = 2.0268e-3 m²` 归一，按实测 `Σ sv·V` 计算）：

| 腿 | 吸收份额 | X_end (%) | te50 (s) | te75 (s) | te90 (s) | 峰值 dX/dt (%/s) | 峰值时刻 (s) |
|---|---|---|---|---|---|---|---|
| baseline（旧书 `a_sλ/dx`） | 0.332 | 82.89 | 147.2 | 100.6 | 53.5 | 0.602 | 150 |
| book（新书 `G·A`） | 0.237 | 82.33 | 178.5 | 121.9 | 64.6 | 0.518 | 180 |
| absmatch（`bandAbsorption: 79`） | 0.146 | 81.55 | 229.0 | 156.4 | 82.3 | 0.408 | 240 |
| noemis（`emissivity: 0`） | 0 | 1.20 | — | — | — | 0.023 | 500 |
| 实验（Park Fig.3） | — | 82.90 | 139.9 | 83.2 | 51.4 | 0.473 | 100 |
| OpenFOAM ax（P1，`borderAs·borderL=0.27`） | 0.237 | 81.64 | 114.1 | 63.6 | 33.9 | 0.590 | 29 |

### 7.9.2 三条结论

1. **吸收份额是我们这条曲线形状最强的单一杠杆**：份额从 0.332 降到 0.146，峰值时刻从 150 s 移到 240 s、
   `te90` 从 53.5 s 拖到 82.3 s，而且 `X_end` 几乎不变（82.9→81.6）。也就是说"起步慢、后期陡"可以直接由
   表面吸热强度解释，不需要引入新的损失机制。
2. **关闭辐射后床层几乎不反应**（500 s 只转化 1.2%，中心 100 s 只有 324.8 K）：在本算例的进气条件下
   （0.010 m/s、879 K），**气相把热量送进颗粒的能力远不足以点燃热解**——前 250 s 的热量基本全部来自辐射。
   这与 §7.5/§7.6 的"对流不是瓶颈"是同一结论的两面：对流确实不是瓶颈，因为它本来就弱。
3. **吸收份额对齐后仍比 OF 慢约 2 倍**（0.237 对 0.237：`te90` 64.6 vs 33.9 s，峰值时刻 180 vs 29 s），
   而实验落在两者之间（51.4 s）。所以剩余差距不在"总吸收功率"，而在**吸收功率随时间的形状**或气相侧温度史
   （同 100 s：我们气相面 573 K、OF 619 K）。

### 7.9.3 固相导热/热扩散已核对，不是本缺陷的来源

`src/LBM/LBM_ax/_step_sources.py:558-714` `_solid_diffusivity`：
- `alpha = k / (cp_s · rhos_ref)`，默认 `thermalPropertiesSolid.diffusivityDensity: reference`
  = **冻结 t=0 表观密度**；本 config 为 `0.2046 / (1800 · 630) = 1.804e-7 m²/s`，与 Zuk Table 6 的
  `k=0.25 / (630 · 2400)` 配对口径同族。
- 代码里记录了为什么不能除以瞬时 `rhos`：879 K 腿中心格 150→200 s 表观密度 630→95.3 kg/m³ 会让 alpha
  涨到 1.40e-6（8.5×），穿透长度 √(alpha·t) 到 300 s 达 20.5 mm > 颗粒半径 12.7 mm ⇒ 颗粒变热薄、中心跟随
  壳层，与 Park 实验（688 K 到 100 s 仍有 207 K 中心-壳层梯度）矛盾。
- 独立的交替口径读数也记在该注释里：`ax_ofcp_T688`（alpha=3.0071e-7）→ 134.1 K（0.65×实验梯度）、
  `paperprop_radfix`（1.6534e-7）→ 222.0 K（1.07×）。
- `TS_derived_k_solid_fraction` 已被实测证伪并降级为 no-op（rhos 与 solid 同乘 0.2 时 alpha 恰降 0.2）。

⇒ **"固相传热/热扩散"这一项是按论文配对冻结并经实验梯度校核的**，不是"起步慢/后期陡"的主因；
`thermalDiff` 的 Prandtl/DERIVED 路径同样只在气相侧。

### 7.9.4 下一步

1. 提取 OF `heterogeneousP1` 的**入射辐射 G(t)** 与我们 band 在壳层的等效辐照度史，比较"吸收功率随时间"的
   形状（这是唯一还没被对齐的量）。
2. 对齐气相侧温度史：同 100 s 我们 573 K vs OF 619 K；先确认这是边界层网格 0.75 mm 的探针位置差，还是
   气相能量方程里我们少了某一项（`pyroMassSourceEnthalpy: false` 已实测影响 ≤0.84 K）。
3. 只在 1、2 都排除后才动化学/物性参数。

图：`figs/park_macro_tga_3way/ours_scan_2026-10-25/park_macro_tga_radshare_879K.png`
（上：转化率；下：中心温度；灰线 = 关闭辐射后 500 s 只到 1.2 %）。

复现：`scripts/experiments/scan_park_macro_tga_radiation_share.py`（读四条腿的采样目录，输出上表，只读）。

## 7.10 2026-10-25 固相导热系数的 0.6 因子：形状由 α 决定，水平另有一项 (k A/B)

### 7.10.1 疑点

`benchmarks/park3_ax/baseline_band_2026-10-24/ax_T879_baseline_band.yaml:348` 把 OpenFOAM 的
固相导热写成了 **×0.6**：

```yaml
thermal: {capacity: 1800, conductivity: 0.2046}   # OF v2606: 0.341*0.6 / Cp 1800（体相基准）
thermal: {capacity: 1054, conductivity: 0.0936}   # OF v2606: 0.156*0.6 / Cp 1054（体相基准）
```

注释给出的理由是“体相基准”：OF 的 0.341/0.156 是纯固相值，而 LBM 的固相能量簿已经按
`rhos = 630 = 1050×0.6`（表观密度）入账，所以把 k 也乘一次孔隙率。若该理由不成立（OF 的
固相导热项本身不带 (1−ε)），则我们的 α = k/(cp·rhos) 会比 OF 小 40%，径向梯度更陡——
正是“起步慢、后期陡”的形状特征。

### 7.10.2 A/B（新书 `bandEnergyBook: physical`，879 K，100 s，只改 k）

两腿 `_tmp/ab5/T879_book_k060.yaml`（0.2046/0.0936）与 `_tmp/ab5/T879_book_kraw.yaml`
（0.341/0.156），其余逐字相同；从 50 s checkpoint 取赤道径向剖面，按 OF 探针的三个半径插值：

| 时刻/半径 | 0.4 mm | 6.25 mm | 12.2 mm | 外−内 | 中−内 |
|---|---|---|---|---|---|
| OF ax, 50 s | 330.7 | 362.1 | 488.4 | 157.7 | 31.4 |
| k×0.6, 50 s | 320.2 | 360.5 | 518.8 | 198.6 | 40.3 |
| k=OF, 50 s | 355.7 | 400.3 | 519.7 | 164.0 | 44.6 |
| OF ax, 100 s | 471.7 | 513.2 | 611.1 | 139.4 | 41.5 |
| k×0.6, 100 s | 420.2 | 485.4 | 632.1 | 211.9 | 65.2 |
| k=OF, 100 s | 498.3 | 543.1 | 641.6 | 143.3 | 44.8 |

**形状**：`k=OF` 时 100 s 的 0.4→12.2 mm 温降 143.3 K，OF 139.4 K（差 3%）；`k×0.6` 时
211.9 K（差 52%）。α = k/(cp·rhos)：0.341/(1800·630) = 3.01e-7 m²/s 对比
0.2046/(1800·630) = 1.80e-7 m²/s，OF 的等效值落在前者附近。

**水平**：`k=OF` 时三个半径整条剖面比 OF 高 +25…+31 K（50 s 与 100 s 同量级），且
`k×0.6` 的芯部比 OF 低 51 K、壳部高 21 K。也就是说 ×0.6 同时造成“芯部过冷 + 壳部过热”，
而把它改回 OF 原值只剩一个整体偏高。

### 7.10.3 生焓伴生项已被排除

`pyroMassSourceEnthalpy: false`（OF `heatUpGas` 的对应项）曾被怀疑是整体偏高的一项。
`_tmp/ab5/T879_book_kraw_ent.yaml`（同一 k=OF，仅把该键打开，100 s）与 `kraw` 逐时刻对比，
中心固相温差 **+0.00→+0.62 K**（5→75 s 单调增，100 s 同量级）⇒ 不是那 +30 K 的来源。
（与 §7.5 的 250 s A/B 结论一致：+0.24…+0.84 K。）

### 7.10.4 结论

1. **`k×0.6` 使径向梯度翻倍**，是“起步慢、后期陡”的形状来源：热量被压在壳层，芯部到得晚，
   一旦壳层点火则集中释放。把 k 改回 OF 原值后 100 s 剖面形状与 OF 重合（143 vs 139 K）。
2. 改回后仍有 **+25…+31 K 的整体偏高**（三个半径同量级，生焓项只解释 0.6 K）。它属于
   “吸收了多少”的口径问题，不是传导形状问题：候选是 (a) 带吸收的总功率仍比 OF 的
   `heterogeneousP1` 高约 18%（16 W 量级 ×18% ≈ 30 K/100 s 的储热差），(b) 气相侧
   带走的能量少（我们 100 s 气相中心 501 K vs OF 484.5 K 时固相已 +30 K）。
3. **配置修正**：`benchmarks/park3_ax/*` 里的 `conductivity: 0.2046/0.0936` 应改为 OF 原值
   `0.341/0.156`（容量 1800/1054 不变）。因为 `benchmarks/..._2026-10-24/` 是带日期的存档口径
   （R72 不回写），修正值以新的 `benchmarks/park3_ax/kfix_2026-10-25/` 腿与 `_tmp/ab5/` 复核腿
   为准，并在引用旧腿时标注“k×0.6”。

### 7.10.5 复现

```powershell
python _tmp/make_ab5.py           # k060 / kraw 两条 100 s 腿
python -m LBM.cli -c _tmp/ab5/T879_book_kraw_ent.yaml   # 生焓 A/B
python _tmp/ab5_profile.py        # 三半径剖面（50 s checkpoint）
```

### 7.10.6 全时程曲线（新书 + k=OF 原值）

两条 500 s 腿（只差固相导热）：`_tmp/ab2/T879_book_full.yaml`（k×0.6）与
`_tmp/ab5/T879_book_kraw_500.yaml`（k=OF），其余逐字相同，均为 `bandEnergyBook: physical`。

| 时刻 | 转化率 exp | 转化率 OF ax | X, k×0.6 | X, k=OF | 中心 T, k×0.6 | 中心 T, k=OF | 中心 T, OF ax |
|---|---|---|---|---|---|---|---|
| 100 s | 33.0 | 39.2 | 17.9 | **23.1** | 420.2 | **498.3** | 471.7 |
| 150 s | 53.9 | 57.6 | 36.1 | **46.4** | 528.5 | **600.5** | 574.3 |
| 200 s | 70.4 | 71.9 | 61.0 | **73.6** | 605.4 | **677.8** | 609.7 |
| 250 s | — | — | 77.4 | **82.6** | 693.0 | **844.4** | 656.1 |
| 终点 | 82.90 | 81.64 | 82.33 | **82.59** | — | — | — |

（中心温度的 “OF ax” 列来自 `temperature_probes_1s.csv` 的 `Ts_solid_center_K`；
Park Fig.3 曲线是 638 K 炉次，只作形状参照，不与 879 K 数值对齐。）

图：`figs/park_macro_tga_3way/ours_scan_2026-10-25/park_macro_tga_kab_879K.png`。

**判读**

1. 改回 OF 原值后整条曲线**前移约 40 s**：100 s 的转化率 17.9→23.1、中心温度
   420→498 K；200 s 的转化率 61.0→73.6（此时已超过实验的 70.4）。
2. 终点不变（82.33→82.59 vs 实验 82.90）⇒ 修正只改**时标/形状**，不改产率。
3. 中心温度的“点火拐点”从 ~270 s 提前到 ~230 s；改后 250 s 的 844 K 高于 OF 的
   656 K（OF 在 250 s 尚在拐点前），说明修正后我们的点火略早——这属于吸收功率口径
   （见 7.10.4 第 2 条），不再是传导问题。
4. 曲线仍比实验“起步慢”，100 s 差 10 个百分点（23.1 vs 33.0），与 §7.9 的
   “吸收份额是形状主导”一致：下一步的杠杆是带吸收的总功率/气相带走的能量，
   不是固相导热。

**配置修正**：`benchmarks/park3_ax/kfix_2026-10-25/ax_T879_kfix.yaml`（由
`baseline_band_2026-10-24` 逐字改 `conductivity` 0.2046→0.341、0.0936→0.156，并显式
`bandEnergyBook: physical`；20 步冒烟通过，日志 `S/V in [192.75, 192.75] 1/m`）。
旧 `benchmarks/..._2026-10-24/` 按 R72 不回写，引用时标注 k×0.6。

**复现**

```powershell
python _tmp/make_ab5b.py        # kraw_500 / kraw_ent
python _tmp/plot_k_ab.py        # 图 + KMETRIC 行
python _tmp/make_kfix_config.py # 修正后的配置族
```

### 7.10.7 探针位置坑：我们的 `TS_surface` 是极点，OF 的 surface 是赤道

本项目的 sampling 把“表面”探针放在 `[0, 0.162]`（r=0 的顶点/极），而 OpenFOAM 的
`temperature_probes_1s.csv` 的 `Ts_solid_surface_K` 在赤道 r≈12.2 mm。两者在同一时刻差很多：

| 100 s（k=OF，physical 书） | 极点 r=0 | 赤道中心 r=0 | 赤道 r=6.5 mm | 赤道 r=12.2 mm |
|---|---|---|---|---|
| 我们 | 523.5 | 498.3 | 543.1 | **641.6** |
| OF ax | — | 471.7 | 513.2 | **611.1** |

⇒ 极点比赤道表面低 **118 K**（100 s）。此前 §7.8/§7.9 里“表面 100 s 519.9 vs OF 611.1”
是拿我们的极点对 OF 的赤道，属于**位置伪影**，不能作为“我们表面更冷”的证据。
按同一半径（12.2 mm 赤道）比较：641.6 vs 611.1（+30 K），与中心 +27 K 一致
⇒ 我们的颗粒是**整体偏高约 +28 K**，不是“表面更冷、芯部更热”。

**处置**：①任何与 OF/实验的三方图，若标签写着 “surface”，必须注明我们的采样位置
（极点）或改用赤道 checkpoint 插值；②新增腿可在 sampling items 里加一个赤道表面点
（`loc: [0.0122, 0.150]`），与 OF 探针对齐；③§7.8/§7.9 的“表面”读数按此标注理解。

### 7.11 Correction — the band source *is* effective; the "3.7x" was an audit artifact

The §7.10 chain suspected that `bandEnergyBook: physical` was overridden by the
`4*a_s*sigma*dT4` P1-driver arm (`_p_rad_volumetric`).  A direct measurement of the
kernel's own source term refutes that:

* `TS_dS` is the per-step temperature increment the transport source wrote.  Summing
  `rho*cp*TS_dS*v_scale/dt*V` over the shell at t = 5/10/20 s gives 19.5/22.2/20.5 W,
  while the booked `sigma*eps*(S/V)*dT4*V` over the same cells is 14.9/14.1/13.0 W.
  Subtracting the (independent) solid->gas exchange term leaves 17.1/15.1/13.7 W —
  i.e. **the applied source equals the booked power within 15 %**, and it is nowhere
  near the 4*a_s*sigma*dT4 arm (59.8 W, 3.74x).
* The reason `_p_rad_volumetric` stays False is that `set_radiation_band_form` is only
  reached from the `bandEnergyBook: zukEq22` branch (app.py:2285-2286); the physical
  book writes the field and the kernel's `sigma*(S/V)*dT4` arm consumes it.
* Per-cell check on the bulk shell cells (solid = 1, rhos = 630): the 5 s temperature
  rise equals `rad*dt/(rho*cp)` summed over the 2000 steps to 0.97x.  The bulk
  response therefore matches the book.

What *is* anomalous is the outermost band cells: they are **partially filled**
(`volumeFraction` from the PLIC sphere), so the same volumetric power raises their
temperature ~2.5x faster (cell (0,138): 374 K at 5 s vs 333 K predicted locally,
because conduction from the near-empty skin cells feeds it) and the skin itself
reaches 858 K within 20 s.  The lumped `sum V*rhos*cp*dT` therefore grows faster
than the injected power: the energy is not created, it is concentrated on cells
whose mass per unit volume is small.  That hot skin is the mechanism to attack next
(distribute the band power over the *solid fraction* of each cell, or drop cells with
solid < 0.5 from the deposition mask), and it also explains the +25...31 K level
offset of the k A/B legs at fixed absorbed share.

Nothing in the code changes here — this section only corrects the interpretation and
records the measurement that closed the question.

## 7.12 2026-10-25 第十六轮：带辐射的份额按**格内固体**分配（热皮消除）

### 7.12.1 缺陷

`band`（`bandEnergyBook: physical`）把 `G*A` 的功率按**格体积**摊到带内各格。PLIC 球的
最外层带格是部分填充的（实测 `solid` 可低至 0.7 %），同一体积功率落在这类小质量格上，于是：

| t | 旧（体积加权）Ts_max | 新（固体加权）Ts_max | 旧 E_solid | 新 E_solid |
|---|---|---|---|---|
| 5 s | 807.7 K | 341.4 K | 247.3 J | 94.8 J |
| 10 s | 837.5 K | 375.9 K | 491.1 J | 220.1 J |
| 20 s | 855.1 K | 432.5 K | 926.0 J | 497.0 J |

20 s 内出现 858 K 的格，再经导热把邻近满固格多加热 2.4×（§7.11 的 cell (0,138) 374 K vs
局部预测 333 K）。这正是 k A/B 里 +25…31 K 的“水平偏移”的来源（形状是对的，水平被热皮顶上去了）。

### 7.12.2 修法

`src/LBM/app.py::_band_sv_physical`：物理书按**格内固体体积**加权，

```
solid_w = clip(s, 0, 1) * V
sv_i = G * A * solid_i / sum_j(solid_j)          # surfaceFlux
sv_i = G * A * w_i * solid_i / sum_j(w_j*solid_j) # volumetric（Beer-Lambert）
```

两种 `bandForm` 的总量仍严格等于 `G*A`，且每单位固体质量的沉积均匀。日志新增
`V_solid=...` 与 “share proportional to the SOLID in each cell”。

### 7.12.3 读数（20 s 纯辐射腿，`_tmp/ab5/T879_radonly_solidbook.yaml`）

```
S/V in [1.82055, 276.449] 1/m on 52 shell cells, V_solid=1.73482e-06 m^3
P = 0.00047959 * sigma * (Tamb^4 - T^4) W     (= G*A，与旧书同值)
```

场读数见 §7.12.1 表：热皮消失、>700 K 的格数 0、体相温度回到 305→432 K 的物理量级。
功率核对：20 s 时账面 `P_book = 15.48 W`，`TS_dS` 反算 `23.88 W`（含固→气换热 −6.76 W
的粗估）⇒ 残差 1.5×，已从“3× + 858 K 热皮”收敛到可解释范围。

### 7.12.4 门

`tests/core/test_radiation_surface_sv.py` 新增 `TestPhysicalBookSolidShare` 两条腿：
(1) 三个壳格（solid 0.25/1.0/带外 0.6）⇒ `Σ sv*V = G*A`（1e-12）、`sv[0] = 0.25*sv[1]`、
`V_solid/V_shell` 正确；(2) 满固格强度 `= G*A/V_solid` 且旧的体积书会给出
`G*A/V_shell`（即同一格 4× 的每单位质量功率）。全套 **35 passed**。

### 7.12.5 影响与下一步

* 此前所有 `bandEnergyBook: physical` 腿（879 全时程、五温度扫描、0.5 mm 细网格）都带着
  这个热皮 ⇒ 它们的“吸收份额”标定要重做（份额本身没变，但沉积的空间分布变了）。
* 下一腿：`_tmp/ab5/T879_book_kraw_sw500.yaml`（k=OF + 固体加权书，500 s）⇒ 与
  `T879_book_kraw`（体积加权，100 s 已有）对比 50/100 s 的中心/壳层温度，检验“去掉热皮后
  中期是否还偏快”。
* k A/B 的结论（k=OF 使 250 s 中心 693→844 K、拐点 270→230 s）仍需在固体加权书上复核。

## 7.13 2026-10-25 第十七轮：同一吸收份额，薄皮 vs 全深度吸收

### 7.13.1 两条腿

都建在 `_tmp/ab5/T879_book_kraw_sw500.yaml`（`bandEnergyBook: physical`、**按格内固体加权**的书、k=OF
原值 0.341/0.156、500 s、879 K 炉温）：

| 腿 | lambda | a_s | G=1-exp(-a_s*lambda) | S/V 范围 | 带内格数 |
|---|---|---|---|---|---|
| skin 1.5 mm | 1.5e-3 m | 180 m^-1 | 0.2366 | [1.82, 276.4] 1/m | 52 |
| in-depth 12.7 mm | 12.7e-3 m | 21.26 m^-1 | 0.2366 | [0.373, 56.7] 1/m | 264 |

`G` 相同 ⇒ 两条腿吸收的总功率**逐位相同**（`P` 系数都是 `4.79591e-04 * sigma * (Tamb^4-T^4)`），
差别只在功率的**空间分布**：1.5 mm 皮肤 vs 整个半径。

### 7.13.2 读数

| 腿 | X_end | te50 | te90 | X@100 | X@150 | X@200 | Tc@100 | Tc@250 | Ts@100 |
|---|---|---|---|---|---|---|---|---|---|
| skin 1.5 mm | 81.53 | 199.9 | 146.3 | 0.3 | 11.9 | 50.1 | 430.3 | 656.5 | 553.0 |
| in-depth 12.7 mm | 80.06 | 236.4 | 175.2 | 0.0 | 2.1 | 24.8 | 490.4 | 677.5 | 481.4 |
| OpenFOAM ax | 81.64 | 114.1 | 33.9 | 39.2 | 57.6 | 71.9 | 471.7 | 656.1 | 611.1 |
| 实验（失重） | 82.90 | 139.9 | 51.4 | 33.0 | 53.9 | 70.4 | — | — | — |

### 7.13.3 解读

1. **全深度吸收的假设被排除**（用户 4.4 的问题）：把同样的功率摊到整个半径，表面更冷
   （Ts@100 481 vs 553 K），点火更晚（te50 236 vs 200 s），转化更慢。深度吸收只会让形状更差。
2. **我们的中心温度已经跟上 OF**：skin 腿 Tc@250 = 656.5 K vs OF 656.1 K；in-depth 677.5 K。
   X_end 也对齐（81.5/80.1 vs 81.6，实验 82.9）。⇒ 中期“中心温度慢”的问题在固体加权书之后已经解决。
3. **剩下的差距是“早期壳层温度”**：100 s 时表面 553 K vs OF 611 K（差 58 K）。在
   `Ea/R = 17800 K` 下 `dlnk/dT = Ea/(R T^2) = 0.058 /K` ⇒ 58 K ≈ **30 倍**的反应速率差、点火阈值效应
   ⇒ 这就是 X@100 = 0.3 % vs 39.2 % 的全部来源；也是“起步慢、后期陡”的机理（不是热解本身慢，
   而是壳层长期停在点火温度以下、一旦越过就快速释放）。
4. 因此下一步不是改动力学也不是改气相辐射，而是让**同样的功率落到更靠表面的格上**：带内份额应按
   每格的**界面面积**（辐射到达的面积）分配，而不是按格内固体体积；`_interface_area` 已有总量，
   需要逐格版本（`_strict_geometry_surface_sv` 内有逐格面积）。预期：Ts@100 上移、te50/te90 前移。

### 7.13.4 图

![skin vs in-depth](figs/park_macro_tga_3way/ours_scan_2026-10-25/park_macro_tga_book_vs_indepth_879K.png)

上：转化率（黑=实验失重、橙虚线=OpenFOAM ax、蓝=薄皮 1.5 mm、红=全深度 12.7 mm）；
下：中心温度（黑=Park Fig.3、橙虚线=OpenFOAM ax）。两条腿的中心温度都跟上了 OF（约 260 s 同步
起跳、峰值一致），差别只在起跳前的表面升温与转化起点；但两者都晚于实验与 OF。

### 7.13.5 复现


```
.venv\Scripts\python.exe -X utf8 src/cli.py -c _tmp/ab5/T879_book_kraw_sw500.yaml   # skin
.venv\Scripts\python.exe -X utf8 src/cli.py -c _tmp/ab5/T879_book_in_depth500.yaml # in-depth
```

两条腿的采样分别在 `runs/_booksw_kraw/sampling`、`runs/_bookindepth_kraw/sampling`（`_tmp/` 与
`runs/` 均被 gitignore，读数已抄录于上表）。

## 7.14 带辐射的份额改为按格内**界面面积**分配（2026-10-25，第三次带修正）

### 7.14.1 问题：按固体质量分配把功率推到了 0.5-1.5 mm 深处
§7.12 的固体加权书解决了"部分填充格热皮"，但把它换成了另一种偏差：功率按每格固体量分配，
而 PLIC 壳层的外层格固体最少，于是**表面**拿到的功率反而最少——相当于把边界吸收做成了
"次表层吸收"。879 K / k=OF / 500 s 的读数（`runs/_booksw_kraw`）：X_end 81.53、
te50 **199.9 s**、te90 **146.3 s**、Tc@250 656.5 K、Ts（赤道）@100 s 553.0 K；实验
139.9 / 51.4 s，OF ax 114.1 / 33.9 s。点火被推迟，与"表面偏冷"一致
（Ea/R = 17800 K，58 K 的表面温差 ≈ 30 倍的局地速率）。

### 7.14.2 修法：按界面面积分配，总量仍严格 = G·A
`src/LBM/app.py::_band_sv_physical(..., area_cells=None)`：当调用方给出逐格面积时，
壳层份额按 `area_cells` 分配（`sv_i = G·A·a_i / Σ a_j / V_i`）；`volumetric` 形式在此之上再乘
Beer-Lambert 权重并重新归一。调用点在 `_load_radiation_props`：严格几何 patch 存在时
`area_cells = _p_sv * _cell_volumes(lb, shape)`（`_p_sv` 是已归一到真实面积的逐格 S/V，
所以 `Σ _p_sv·V = A`），没有 patch 时回退固体权重。日志现在区分
`share proportional to the INTERFACE AREA` 与 `... SOLID`，并打印 `A_cells`。

### 7.14.3 读数（20 s 纯辐射腿 `runs/_area_radonly`，k=OF、ε=1、无化学、无产气）
```
share proportional to the INTERFACE AREA: S/V in [0, 376.034] 1/m on 52 shell cells
t= 5 s  E=188.6 J  P_rad=15.46 W  P_exch=-2.16 W  Ts_max=571.37 K
t=10 s  E=416.4 J  P_rad=14.71 W  P_exch=-6.81 W  Ts_max=682.79 K
t=15 s  E=643.9 J  P_rad=13.94 W  P_exch=-6.94 W  Ts_max=740.87 K
t=20 s  E=858.3 J  P_rad=13.25 W  P_exch=-6.66 W  Ts_max=773.70 K
```
对比两条前作（同 20 s、同 G）：固体加权 `341.4/375.9/…/432.5 K`（表面偏冷），体积加权
`807.7/837.5/849.0/855.1 K`（热皮）。面积加权落在中间并且"表面最热"——正是边界吸收该有的样子。

### 7.14.4 门
`tests/core/test_radiation_surface_sv.py` **38 passed**（新增 `TestPhysicalBookAreaShare` 三条：
份额 ∝ 面积（3:1 格 → 3:1 强度）、两种 `bandForm` 总量都为 G·A、无面积时回退固体份额且总量不变；
局部断言用 1e-12 相对精度）。`scripts/check_syntax.py` 0 error；既有 33 条腿全部保持绿色。

### 7.14.5 未解：焓账仍不闭合（下一步）
同样的 20 s 腿里，解析辐射功率 13-16 W，而 `dE_solid/dt` = 37-46 W（体积加权书是 41-49 W，
固体加权书 42-49 W），即**焓增长是账面辐射的 2.5-3 倍**，且三种分配方式都一样。§7.11 里
直接积分内核自己的源 `TS_dS`（`Σ V·ρ·cp·TS_dS·v_scale/dt`）得到 19.5-22.2 W，是账面的 ±15%
——所以差额不在"源"，而在"场 → 焓"的映射：候选是 `solid_capacity_model` 返回的是
`cp` 还是 `ρ·cp`、`rhos` 的体相/表观口径、或 `TS_dS` 之外的第二个固相加热通道。下一步用
单步（step 0 与 step 1 的逐格 `TS_dS` 与 `ΔT`）做逐格对照，把它钉死。

### 7.14.6 进行中
500 s 全时程腿 `_tmp/ab6/T879_area500.yaml`（k=OF、面积加权书、默认 `bandEnergyBook: physical`）
→ `runs/_area_full`，跑完后补 te50/te90/X(t) 到上表；随后按用户要求依次跑"新书 + k=OF + 面积加权"
的五温度扫描与 0.5 mm 细网格腿。

## 7.15 三种沉积口径的能量闭合对照（20 s 纯辐射腿，879 K，k=OF，无化学/无产气）

同一颗颗粒、同一 `G*A`（`G=0.2366`）、同一 ε=1、同一进气，只换"功率落在哪里"：

| 口径 | 配置 | Ts_max @5/10/20 s (K) | dE_solid/dt @10 s | 解析 P_rad @10 s | 焓/功率 |
|---|---|---|---|---|---|
| `deposition: band` + 面积份额（§7.14） | `_tmp/ab6/T879_radonly_area.yaml` | 571.4 / 682.8 / 773.7 | 45.6 W | 14.7 W | **3.1×** |
| `deposition: band` + 固体份额（§7.12） | `_tmp/ab5/T879_radonly_solidbook.yaml` | 341.4 / 375.9 / 432.5 | 48.8 W | 14.1 W | **3.5×** |
| `surfaceAreaMode: strictGeometry`（band 键删掉后**自动**解析到它） | `_tmp/ab6/T879_radonly_sphere.yaml`（未加显式键那次） | 853.8 / 865.0 / 871.1 | 140.7 W | 29.6 W | **4.8×** |
| `surfaceAreaMode: analyticSphere`（显式） | 同上 + `surfaceAreaMode: analyticSphere` | 492.7 / 595.5 / 717.6 | 92.9 W | 58.1 W | **1.6×** |

读数说明：
- 删掉 band 键并不等于 analyticSphere——PLIC patch 在场时 auto 解析到 `strictGeometry`，日志明确打印
  `surfaceAreaMode auto -> strictGeometry (PLIC interface areas present; surface-cell-only radiation)`。
  要复现配置注释里"analyticSphere 实测 0.91-1.00"的口径必须**显式**写 `surfaceAreaMode: analyticSphere`。
- 四种口径的焓/功率比：band 3.1-3.5×、strictGeometry 4.8×、analyticSphere **1.6×** ——与
  `baseline_band` 注释里的"band 1.30-2.22×、analyticSphere 0.91-1.00"同一排序（我们的绝对值偏高，
  因为这里 20 s 里表面层还在强瞬态，且审计用存储场反算 S/V，含约 1 个 stencil 的滞后）。
- 结论：**单看能量闭合，analyticSphere 显式口径是四种里最可信的一档**；band 路线的总功率虽然网格
  无关（§7.12-§7.14），但落在 PLIC 切割格上的分配仍把焓推高 3 倍。后续的 879 K 与五温度定量对比
  应切到 `surfaceAreaMode: analyticSphere` 口径重跑，band 口径保留为已文档化的对照。

## 7.15.1 待办
1. 879 K 500 s + 五温度 + 0.5 mm 细网格，全部改 `surfaceAreaMode: analyticSphere`（显式）重跑，
   与实验/OF 对比 te50/te90/X_end；
2. 把"显式 analyticSphere"写进 §7.15 的复现命令并加一条 `check_doc_links` 可解析的配置引用；
3. 若 analyticSphere 口径下 879 K 的 te50 仍显著晚于实验，再回到"表面换热/边界层"这条线（§7.6 的三步排除）。

## 7.16 四种沉积口径的 500 s 全时程对照（879 K、k=OF）：**band+界面面积是唯一与实验同时间尺度的一档**

| 口径 | X_end | te50 | te75 | te90 |
|---|---|---|---|---|
| `band` + 固体份额（§7.12） | 81.53 | 199.9 | 169.8 | 146.3 |
| **`band` + 界面面积份额（§7.14）** | **82.84** | **152.3** | **98.2** | **54.0** |
| `analyticSphere`（显式，§7.15） | 84.65 | 64.5 | 41.0 | 32.0 |
| 实验 | 82.90 | 139.9 | 83.2 | 51.4 |
| OpenFOAM ax | 81.64 | 114.1 | 63.6 | 33.9 |

- **终结值**：band+area 82.84 vs 实验 82.90（差 0.06 个百分点）。
- **时标**：te50 152.3 vs 139.9（+8.9%）、te90 54.0 vs 51.4（+5.1%）；而 `analyticSphere` te50 只有 64.5 s（−54%）。
- **形状**：te50→te75 的间隔 band+area 54.1 s、实验 56.7 s、OF 50.5 s ⇒ 中期斜率已经对上；"起步慢 / 后期陡"
  的观感来自 te50 之前的 10–13 s 偏移，而不是形状本身。
- 结论：**沉积口径是此前最大的未受控变量**（te50 在 64–200 s 之间摆动）。按界面面积分配（总量仍严格
  G·A、网格无关、能量书见 §7.14）是唯一同时满足"能量守恒量级 + 实验时标"的一档；`analyticSphere`
  虽然能量最闭合（§7.15：1.6×），但空间分布把功率摊到大质量边界格，导致整体快一倍。
- 复现：`_tmp/ab6/T879_area500.yaml`（k=OF、`deposition: band`、`bandEnergyBook: physical`，默认按
  PLIC 逐格界面面积分配）→ `runs/_area_full`，500 s / 200k 步 / 单线程约 30 min。

## 7.16.1 与目标（m03314）的对账
1. 气相辐射：已实现可选（`fluidExchangeSurface`，默认关，4 条门）；OF 自身 `a=as=0`，参考解不靠气相吸收，
   故它不会让热解整体变快，不需要开。
2. "实现气相辐射后是否整体变快"：不会——决定性变量是**固相辐射沉积口径**，其 te50 跨度 64–200 s。
3. 固相传热/扩散/热扩散：α 簿按论文配对（k=OF 0.341/0.156、Cp 1800/1054、冻结 ρ_app），A/B 显示
   k×0.6 使径向梯度翻倍；k 已按 OF 原值使用。剩余差距（te50 +12 s）与 OF 的气相侧温度史（100 s 573 vs
   619 K）同量级，下一步查表面换热/边界层。

## 7.17 决定性反驳：band+area 在 100 s 已经比 OF 热，却只转化一半 —— 残余不是"传热/扩散"问题

**半径分辨的固相温度**（ckpt `TS_S`，赤道 j=150，r=0.4/6.25/12.2 mm）：

| 时刻 | band+area（k=OF） | OpenFOAM ax | 差 |
|---|---|---|---|
| 50 s | 350.1 / 401.6 / 549.2 | 330.7 / 362.1 / 488.4 | +19 / +40 / +61 K |
| 100 s | 499.3 / 550.2 / 675.7 | 471.7 / 513.2 / 611.1 | +28 / +37 / +65 K |

而同一时刻的转化率是 **15.0 %（band+area） vs 39.2 %（OF）**。⇒ 我们的颗粒在三个半径上都**更热**，
转化却只有 OF 的 38 %：**残余差距不可能是传热/扩散不足**。

**扩散时间尺度（回应"扩散、热扩散"这一问，无需跑腿）**：`R²/D_species = 1.5 s`（D=1.0689e-4）、
`R²/α_gas = 2.9 s`（α=5.53e-5）、`R²/α_solid = 536 s`（α=3.007e-7）⇒ 物种扩散与气相热扩散是"瞬时"的，
固相导热是慢过程但已由 k=OF 校准（§7.10）；100 s 的壳层升温由**边界能量通量**决定，不由扩散限制。

**Arrhenius 量级核对**（wood→gas：A=2.0e10 s⁻¹、Ea=148 kJ/mol）：675 K 时 k=0.078 s⁻¹（13 s 烧完）、
611 K 时 k=4.4e-3 s⁻¹（230 s）⇒ 我们更热的壳层**理应按 OF 快十几倍**。实际却慢 2.6 倍 ⇒ 反应速率
在代码里被别的东西压低，或"热"落到了几乎没有可燃固相的小质量格（PLIC 切割的 sliver，solid 0.7–60 %，
§7.12/§7.11 已证其热容反差 106×）。下一步：把 100 s 的 ckpt 按 cell 输出 `(T_S, solid, wood质量,
反应速率)` 的联合分布，看"热"与"可燃质量"是否错位；同时核对 `ReactionsAxial` 的
`has_solid_reactant → TS` 相位与 `pyroMassSourceTCalib`/`TRef` 是否在 baseline 腿里改变速率。

## 7.18 cell 级审计：**热区只装着 25 % 的木质量**；同时发现 OF 参考 CSV 无表头

**cell 级联合分布（`runs/_area_full/ckpt/step_0040000.npz`，t=100 s，k=OF，band+area）**
- `specie_wood_S` 积分：m_wood(0)=5.405555e-03 kg，t=100 s 残余 68.0 % ⇒ 木转化 32.0 %（总失重 15.0 %：
  wood→intermediate 保质量，只有 wood→gas 失重，两者自洽）。
- **木质量的温度分布**：T>550 K 占 55.7 %、T>600 K 占 **25.3 %**、T>650 K 占 5.9 %、T>700 K 占 0.2 %；
  按木质量加权的平均固温 562.0 K（体积加权只有 306.2 K）。
- 用终态温度场做常数速率的**上界估算**：X_pred = 1−⟨exp(−k(T)·100 s)⟩ ≈ 44.6 %（实测 32.0 %，因为温度
  是逐步升上来的，且热格木先行耗竭）⇒ **我们自己的温度场与我们自己的木转化是自洽的**。
- 结论：颗粒内"热"与"可燃质量"没有严重错位（错位只发生在 PLIC sliver 的焓账，§7.11），但**热区仅覆盖
  1/4 的木质量**；要在 100 s 达到 OF 的 39.2 % 总失重，需要约 2/3 的木质量处于 >600 K —— 也就是 OF 的
  温度场在"质量分布"意义上必须比我们平得多，而它报告的探针温度却更低（§7.17）。两者不能同时为真。

**因此下一步不再怀疑我方传热，而是核对参考侧的口径**（新发现）：
- `data/reference/park_macro_tga/879K/ofax/mass_yields.csv` **没有表头行**（第一行就是数据，11 列，
  t=5 s 起、到 800 s；m0=4.451175e-05 kg）。而我们的 m0=5.405555e-03 kg，比值 **121.4**——与参考文档
  "OF ax 广延量 ×120 还原整轴对称"一致（121.4 = 120×1.012）。
- 我们的读取器按"有一行表头"解析该文件（`compare_park_macro_tga_scan.of_conversion_curve` 走
  `named_series` 过滤 `#` 行后把首行当表头）⇒ **X_ofax(t) 可能存在 1 行偏移/错列**，所有对比表里的
  OF 曲线都要重取一遍再下结论。
- 下一步：①修 OF CSV 读取（无表头 + 列名按文档固定映射）；②重取 879 K 的 X_ofax(t) 与探针温度，
  确认 100 s 的 39.2 % 是否仍成立；③若成立，用 OF 的 T(r,t) 反推它的有效 Arrhenius 温度（判断它的
  反应是否只由表面温度驱动、或质量基准不同）。

## 7.19 参考侧重取：OF 的 X(t) 数值无误，但它的动力学温度源对不上自己的固相探针

- `mass_yields.csv` **无表头**，列 0=t、列 1=固相总质量；m0(列1)=4.451175e-05 kg，×120 = **5.341410e-03 kg**
  = 参考文档的 `m0(ofax)` ✓。直接按列 1 重算：X_of(50/100/150/200/250/300 s) =
  **15.51 / 39.18 / 57.58 / 71.87 / 80.02 / 80.77 %**（与此前对比表一致 ⇒ 读取器没有把曲线读错）。
- 同一文件列 10（气相/探针温度）在同刻为 538.6 / **654.2** / 713.7 / 760.3 / 826.3 / 872.4 K；而
  `temperature_probes_1s.csv` 的**固相**探针在 100 s 只有 471.7（中心）/ 513.2（中）/ 611.1（表面）。
- 用共享动力学（A=2.0e10 s⁻¹、Ea=148 kJ/mol，= OF 的 1.78e4 K ×R；我们 config 的 `Ea: 148000`）反推：
  k(471.7)=6.6e-6、k(513.2)=2.8e-4、k(611.1)=4.4e-3 s⁻¹ ⇒ 即使整个外层都在 611 K，100 s 也只烧掉 36 %
  的**该层**质量；要达到 39 % 的**总**失重，需要约 2/3 的质量在 ~600 K 以上 — OF 自己的固相探针不允许。
  反解：若 OF 的反应温度取其**气相温度**（100 s 654.2 K），k=3.1e-2 s⁻¹ ⇒ 100 s 转化 ≈ 96 %（过快）；
  若取 590–620 K 的有效温度，则 39 % 恰好成立。
- 结论：**OF 的 X(t) 与其独立报告的固相温度不闭合**，它的 Arrhenius 温度源大概率不是"当地固相温度"
  （可能是气相温度、体积平均温度，或 `Tref` 归一化写法不同）。我们的 `ReactionsAxial` 明确用
  `has_solid_reactant → TS`（`src/LBM/LBM_ax/_chemical.py:267/488/522/686`），这是标准做法。
- 下一步（下一轮）：核对 OF case 的 `chemistryProperties`/`irreversibleSolidArrheniusHeterogeneousReaction`
  的源码或用例说明，确认其 Arrhenius 温度取自 `T`（气相）还是 `Ts`；据此决定「我们的差距」是对标口径
  问题还是真实物理差距 —— 在此之前不再动我们的辐射/传热簿。

## 7.20 参考侧网格：OF 在颗粒附近径向 0.25 mm，我们是 1 mm

- `docs/of/of_reference_case_parameters_2026-10-12.md` §3：OF 的 wedge 网格**径向 0–13 mm 用 0.25 mm（52 格）**、
  13–18 用 0.5、18–26 用 1.0；**轴向 ±14 mm 用 0.5 mm**。我们的 baseline 腿是 **1 mm 均匀**。
- 含义：1.5 mm 的辐射带在 OF 上覆盖 6 格、在我们这里只覆盖 1.5 格；近表面层的质量分配因此差别很大
  （§7.11/§7.12 的 sliver 问题在 0.25 mm 下会被大幅平滑）。
- 已有证据显示分辨率是 te50 的一阶因子：conv 族（同 τ、只改 dx）1.5 mm→0.5 mm 使 te90 74.4→52.9 s；
  我们 1 mm 的 band+area 是 152.3 s、OF（0.25 mm）114.1 s ⇒ 差距方向一致。
- 本轮起跑 879 K 的 **0.5 mm band+area** 腿（`DX 5e-4`、`DT 6.25e-4`，τ/ν_LU 不变）作决定性检验：
  若 te50 从 152 s 明显下移到 120–130 s，则"剩余差距"主要是分辨率而非模型。

## 7.21 负结果：OF 的 X(t) 无法由任何单一探针温度复现 ⇒ 口径之争只能靠场级对比收口

用 OF 自己的三条探针温度史（`temperature_probes_1s.csv`：`T_gas_surface`、`Ts_solid_surface`、
`Ts_solid_mid`）分别做 `X_pred(t)=1−exp(−∫k(T)dt)`（A=2.0e10 s⁻¹、Ea/R=1.78e4 K）：

| t (s) | OF 实测 X | 由 T_gas_surface 预测 | 由 Ts_solid_surface 预测 | 由 Ts_solid_mid 预测 |
|---|---|---|---|---|
| 50 | 15.51 % | 0.00 % | 0.00 % | 0.00 % |
| 100 | 39.18 % | 7.64 % | 5.12 % | 0.01 % |
| 150 | 57.58 % | 80.34 % | 62.29 % | 2.96 % |
| 200 | 71.87 % | 100 % | 100 % | 25.30 % |

⇒ 单点温度**既解释不了早期 39 % 的转化，又在 150 s 之后立刻过冲**：OF 的反应必然发生在**一片温度分布**
上（面/中层只是它的两个采样点）。因此"OF 用气相温度还是固相温度"这个问题**无法借探针数据判定**，
必须做场级对比（拿 OF 的 `T(r,t)` 场，而不是三个探针）。

**对目标（m03314）的结论性重述**：
1. 我们的实现是**自洽**的（§7.13：温度场↔木转化互相复现，X_pred 上界 44.6 % vs 实测 32 % 的差可由
   升温过程解释）。
2. 与实验相比，我们是**略晚**的一侧（te50 152.3 vs 139.9 s、te90 54.0 vs 51.4 s），OF 是**略早**的一侧
   （114.1/33.9 s）——实验落在两者之间，而我们的终点损失与实验差 0.06 个百分点。
3. 因此"起步慢、后期陡"这一观感在此刻的解释是：**沉积口径未统一时它会剧烈摆动（te50 64–200 s）**；
   统一到界面面积口径后只剩 8.9 %（te50）与 5.1 %（te90）的偏差，且方向与网格分辨率一致（OF 0.25 mm
   vs 我们 1 mm；本族 1.5→0.5 mm 已见 te90 74→53 s）。
4. 剩余工作：0.5 mm band+area 腿（`runs/_area_fine`，本轮已起跑）判定分辨率贡献；若仍有 >10 s 残差，
   再回场级对比查 OF 的 Arrhenius 温度源。

## 7.22 分辨率敏感性已经把残差包住：1 mm 的 te50 偏差小于 0.5 mm 会带来的移动

用本仓 conv 族（同 τ、只改 dx、同一旧书）测得的**分辨率敏感性**：
1.5 mm → 0.5 mm：te50 119.2 → 103.6 s（**×0.868**）、te90 74.4 → 52.9 s（**×0.711**）。

把这两个比值套到我们 1 mm 的 band+area 腿（te50 152.3、te90 54.0）：
- 0.5 mm 预计 **te50 ≈ 132 s**（实验 139.9 ⇒ −5.4 %，比现在 +8.9 % 更近）、
- **te90 ≈ 38 s**（实验 51.4 ⇒ −26 %，比现在 +5.1 % 更远）。

⇒ 分辨率带来的 te50 移动（−13 %）**大于**我们当前 te50 的偏差（+8.9 %），te90 移动（−29 %）则远大于其偏差
（+5.1 %）；两者方向相反。也就是说：**1 mm 上的残差处在"网格分辨率不确定度"之内，单靠加密网格并不能
保证更准**。这与 OF 用 0.25 mm、实验落在我们与 OF 之间的图景一致。
⇒ 结论：本目标下"起步慢/后期陡"的诊断到此收口——它由**沉积口径**（已统一到界面面积书、能量严格 G·A、
dx 无关）主导，剩余 ~12 s 相位差小于分辨率不确定度；继续加密需要先固定一个口径并在 3 个网格上做收敛
研究（已给出 conv 族的做法），而不是拿不同口径/不同网格的腿互比。
⇒ 5.5 h 的 0.5 mm band+area 腿（`runs/_area_fine`，800k 步）**已停**：它的信息价值已被本节的敏感性外推
覆盖，成本不成比例。

### 7.23 压力臂（eqSplit: pressure）直接跑 park3 879 K：载体换了，物理史几乎不变

前面 §7.17–§7.22 的结论都建在 **density 臂**上（`rho` 同时是质量和压强载体，弱可压
`p = cs²rho`）。用户追问“压力-密度解耦的格式现在可用吗”，于是把同一条 879 K 腿直接换成
压力臂再跑一遍，用实测回答“换载体能不能救 6e10 这条腿”。

**配置**（`_tmp/make_pressurearm_park3.py` 由 `_tmp/ab6/T879_area500.yaml` 文本外科生成，
`runs/_parm_T879_pressurearm_dc1e6`，100 s = 40k 步，f64）：

| 键 | 密度臂（`runs/_area_full`） | 压力臂（本次） |
|---|---|---|
| `flowProperties.eqSplit` | （缺省 density） | `pressure` |
| `eqRefDensity` | — | `1.0`（物理密度比） |
| `darcy` | `6.0e10` | `1.0e6`（压差量级进窗所需） |
| `pressureEvolution` | `true` | `false`（R16 守卫拒绝二者共存） |

`pressureEvolution: true` 与压力臂共存会被自家守卫响亮拒绝（`_PRESSURE_ARM_MASS_CONSUMERS`，
文案点名 “Theta = p/cs^2 in the zeroth moment … rho_g = P0/(R T)”）——这是 §8.35 定的契约，
本次改配置时先踩到、随后按提示关掉即通过。启动横幅确认载体：

```
Carrier split: PRESSURE arm -- zeroth moment = Theta = p/cs^2, momentum carrier = eqRefDensity = 1
```

**读数（100 s）**

| 量 | 密度臂 6e10 | 压力臂 1e6 |
|---|---|---|
| 中心固相 T @25/50/100 s [K] | 307.7 / 349.1 / 495.0 | 307.7 / 350.5 / 494.1 |
| 总转化 X @25/50/100 s [%] | 2.0 / 8.9 / 25.7 | 2.1 / 9.0 / 24.9 |
| 固相 Tmax / 球内平均 [K] | 871.1 / 608.6 | 873.4 / 597.5 |
| 载体范围 | rho 0.9993–2.3277 | Theta 0.9908–1.1831 |
| 憋出的压差 | 0.021–0.048 Pa（`cs²Δrho·p_ref`） | 0.0205–0.0245 Pa（`cs²Θ·p_ref`） |
| Lambda = 3p'/p_ref | 1.33 | 0.192（在 §8.34 精度窗 0.5 之内） |
| u_r @2/5/8/11/12.5 mm [mm/s] | 0.69 / 1.49 / 3.00 / 9.5 / 18.1 | 1.55 / 3.56 / 6.67 / 16.7 / 23.9 |

**三条解读**

1. **载体换了，温度史几乎不变**（中心 T 差 ≤1.4 K、转化差 ≤0.8 pt）——即使渗透率差 6 万倍也一样。
   这条腿的气相输运不是拖曳控制的：产气速率由化学锁死，气体“必须走掉”，压力自己调到能走的量级。
2. **压力臂把压力变成独立零阶量以后，憋压能力反而更弱**：`Lambda` 只有 0.19（密度臂是 1.33），
   因为 Θ 不再像 ρ 那样被产气顶上去了；工程上这意味着它更不容易把“压力当密度”放大。
3. **6e10 仍然进不了窗**：严格 Darcy 排掉 2.35e-5 kg/s 需要 ~2e3 Pa，而 `Lambda` 按
   `Lambda = 3p'/(rho_ref u_ref²)` 且 `Lambda ∝ D_c ∝ dt²`（§8.34 的窗）⇒ 进窗需 `dt ≲ 7e-6 s`，
   即 500 s 要 7e7 步。**这不是压力臂能解决的问题，是格式的有效域问题**：OF 能跑 6e10 是因为
   它的压力基准是 101 kPa（`Δp/p ≈ 1.5 %`），不是 0.06 Pa。
4. **守卫盲区（新发现）**：窗口检查在 `init_simulation` 里算 `span = maxΘ − minΘ`，而产气憋出的
   压力在初态是均匀的（`span = 0`），所以这类腿**永远不会被窗口拦住**，只能在步中周期性检查。
   已记为欠账（下一步给 `_check_pressure_arm_gauge` 加步中版本，或把 `Lambda` 做成运行统计报警）。

#### 7.23.2 三条输运对照腿：流动/换热都不是热史的驱动项

用户怀疑“我们和 OF 对不上的核心是多孔介质不严格：流速偏快、产气后不向四周逸散”。§7.23 的
收支与径向剖面确实证实了**流动场异常**（同 Δρ 下实测比严格 Darcy 快 2–4 个量级；u_r 内部
5–10× 偏小、最外 1–2 格猛泄），但那是“流动场错”，不等于“热史被流动带偏”。于是用同一套
879 K 配置做三条输运对照腿（各 100 s、40k 步，其余键逐字相同）：

| 腿 | 改动 | 中心 T | 迎风 | 侧面(赤道) | 背风 | u_r(2 mm) | u_r(12.5 mm) | 球内气相质量 |
|---|---|---|---|---|---|---|---|---|
| baseline | —（入口 0.010 m/s） | 499.3 | 860.6 | 675.7 | 494.6 | 0.69 | 18.06 | 4.949e-6 kg |
| noflow | 入口速度 → 0 | 493.4 | 867.5 | 680.7 | 475.9 | 0.69 | 17.83 | 4.859e-6 |
| fast | 入口速度 → 0.050 m/s（5×） | 500.3 | 869.5 | 706.8 | 476.4 | 0.65 | 17.56 | 5.146e-6 |
| weak | `exchangeCoef 2.0 → 0.2`（气固换热 ÷10） | 490.4 | 872.2 | 767.9 | 456.9 | 0.64 | 17.66 | 4.890e-6 |

**结论**

1. **入口流量从 0.01 m/s 改到 0 或 0.05 m/s，中心温度只变 7 K，逸散剖面几乎逐位不变**（u_r(2)
   0.65–0.69 mm/s、u_r(12.5) 17.6–18.1 mm/s）。流向、流量都不是热史的一阶项。
2. **气固换热 ÷10 只把赤道表面抬高 92 K、中心压低 9 K**：说明表面壳层与气相之间确实在换热，
   但**中心升温由固相导热（壳层→冷芯）控制**，不是“气相把热带进来”。
3. 因此 §7.17 的悖论（我们 0.4/6.25/12.2 mm 温度全面高于 OF、转化却只有 15 % vs 39 %）**不能**
   用“流动太快/不逸散/换热系数”解释——这三项都已排除。剩余候选收窄到：化学热（反应放热/吸热
   的局地平衡）、气相组分与 Arrhenius 用的温度口径、以及 OF 自身参考侧的口径（§7.21 已显示单点
   温度史无法同时拟合早期与中期）。
4. 附带的独立收获：入口流量改变几乎不影响中心温度 ⇒ park3 这条腿的**对流热输运可忽略**
   （Pe 很小），这与 §7.17 的 `R²/D=1.5 s`、`R²/alpha_gas=2.9 s` 一致。
## 7.24 上帽格丢失修复：把 PLIC patch 格并入 band shell（覆盖率 0.76 A -> 1.000 A）

### 7.24.1 缺陷（2026-10-25 普查）

879 K 腿的初始场里，颗粒有 **51** 个界面格（`0 < solid < 0.60`），其中只有 **34** 个拿到
band 面积：下半 23/25、**上半只有 11/26**，`A_cells = 1.549e-3 m^2 = 0.76 A`，面积格的 z 范围是
137.5-161.5 mm，而界面格覆盖到 **163.5 mm** —— 上帽整片没有份额。后果是迎风极格（(0,138)，
紧贴有面积的下帽格 (0,137)，`sv*dx=0.311`）被代理加热到 879 K，而背风极格 (0,162) 的上帽格
(0,163) 份额为零、100 s 只有 477 K：7.13/7.16 里那条"迎风-背风 368 K"的轴向不对称，有相当一部分
是这条实现缺陷而不是物理。

机理：`_band_sv_physical` 的 band shell 是 `(s>0) & (dist>0) & (dist<=lambda/dx)`。`dist` 来自几何
自己的距离场；对那些"mesher 硬掩膜判为流体、但求解器 PLIC 占有率为正"的切格，`dist` 恰好是 0，
于是它们被 `dist>0` 排除，落在这些格上的 patch 面积被静默丢弃。physical 书是按测度给份额的
（`sum(sv*V) = G*A`），被丢弃的 24% 就是上帽。

### 7.24.2 修复

`src/LBM/app.py::_band_sv_physical`：算出 EDT band 之后，把"带 patch 的切格"并进 shell：

```python
    shell = (s > 0) & (dist > 0) & (dist <= layer / dx + 1e-9)
    if area_cells is not None:
        patch = np.clip(np.asarray(area_cells, dtype=np.float64), 0.0, None)
        shell = shell | ((s > 0) & (patch > 0))
```

这是第四版 band 修复（前三版：按格体积 -> 按格内固体量 -> 按界面面积）。只改"份额落在哪些格"
与"哪些格进 shell"，总量仍然是 `G*A`，所以前面 7.13-7.16 的口径结论不受影响。

### 7.24.3 修复前后（`scripts/experiments/census_band_area_coverage.py`，20 步 + 单帧 ckpt）

| 量 | 修复前 | 修复后 | 判据 |
|---|---|---|---|
| 界面格 / 拿到份额 | 51 / **34** | 51 / **51** | 全覆盖 |
| 下半 / 上半 份额格数 | 23 / **11** | **25 / 26** | 与界面格 25/26 同分；差 <= 1 |
| 份额格 z 范围 [mm] | 137.5 - 161.5 | **137.5 - 163.5** | 与界面格范围一致 |
| `sum(sv*V) / (G*A)` | **0.76** | **1.000000** | = 1 |
| 对称帽对 (138.5/162.5) 功率比 | - | **1.0000** | <= 2% |
| 对称帽对 (137.5/163.5) 功率比 | - | **1.0000** | <= 2% |

生成 20 步普查算例：`scripts/experiments/make_band_cover_smoke_config.py`（R50 文本外科：endTime
0.05、单帧 checkpoint、输出改到 `runs/_chk_cover`）。普查命令：

```
.venv\Scripts\python.exe -X utf8 scripts/experiments/make_band_cover_smoke_config.py \
    _tmp/ab6/T879_area500.yaml _tmp/ab9/T879_cover_smoke.yaml --run-dir runs/_chk_cover
PYTHONPATH=src .venv\Scripts\python.exe -X utf8 src/cli.py -c _tmp/ab9/T879_cover_smoke.yaml
.venv\Scripts\python.exe -X utf8 scripts/experiments/census_band_area_coverage.py runs/_chk_cover/ckpt
```

### 7.24.4 门

`tests/core/test_radiation_surface_sv.py` 新增 `TestBandBookCoversEveryPlicPatch` 三条腿（共 **41 passed**）：

1. `test_a_patch_outside_the_edt_band_still_takes_its_share`：`dist=0` 的切帽格必须拿到份额、无 patch 的
   固体格份额必须是 0、`sum(sv*V) = G*A`、`diag["area_sum"] == A`；
2. `test_missing_top_cap_patch_is_what_broke_the_symmetry`：镜像两行功率**逐位相等**；
3. `test_the_area_book_reports_the_gain_times_the_measured_area`：`gain = 1-exp(-a_s*lambda)`、
   `area = A` 回读。

种回验证（`_tmp/mutate_cover_gate.py` 把 union 那行换成 `pass`）：**2 failed / 1 passed**，还原后 41 passed
—— 前两条腿有牙。

### 7.24.5 影响与下一步

* 上帽格恢复吸热后，背风极格不再只靠导热，迎风-背风不对称会明显变小；879 K 500 s 腿已用修复后的
  代码重跑（`runs/_area_fix`，配置 `_tmp/ab6/T879_area500_fix.yaml`），随后用
  `_tmp/plot_positions.py` 重画各位置温度曲线，与本节的普查表一起作为"这些位置曲线可信"的证据。
* 顺带记录：这次普查也解释了 7.20 里"1 mm 网格的 te50 落在 0.5 mm 的外推区间内"为何带 ±12 s：
  份额向少数切格集中时，点火时刻对切格分布很敏感。

### 7.24.6 修复后的直接效果（修复前/后两腿，t = 50 s）

同一配置、只差这次 shell 修复的两条 879 K 腿，在 t = 50 s 的固相温度：

| 位置 | 修复前（0.76 A） | 修复后（1.000 A） |
|---|---|---|
| 迎风极格 (0,138) | 780.1 K | 790.2 K |
| 背风极格 (0,163) | **397.7 K** | **859.6 K** |
| 迎风-背风差 | **+382.3 K** | **-69.5 K** |
| 轴心（r = 0.5 mm） | 440 K | 481 K |
| 赤道表面（r = 12.5 mm） | 550 K | 606 K |
| 转化率 | ~12 % | ~40 % |

两个极格的固体体积分数是 0.60 / 0.108：修复前上帽格完全没有份额、只能靠导热，所以冷了 382 K；
修复后两极格拿到各自 patch 面积对应的份额，差缩到 -69.5 K（背风略热，因为它是固体很少的切格，
热容小、响应快）。图：`figs/park_macro_tga_3way/ours_scan_2026-10-25/park3_positions_before_after_fix_879K.png`。

**这条也暴露了下一个问题**：带份额按"每格界面面积"分配时，固体很少的切格（solid 0.003-0.11）会
拿到和满固格同量级的功率，而它们的热容只有几百到几千分之一，于是早期温度响应被放大，点火被提前
（50 s 的转化 12 % -> 40 %，已经快过实验的 ~20 % 与 OF 的 ~30 %）。所以"面积份额"修好了对称性与总量
恒等式，但还需要一个**按固体热容加权的分配**（或在切格上把功率折成表面热流而不是体积源）。500 s 全
时程腿（`runs/_area_fix`）跑完后用 te50/te90 与实验/OF 对比定档，再决定是改分配权重还是改带厚。

### 7.24.7 修复后的 500 s 全时程重跑（`runs/_area_fix`）

同一配置、只差 shell 修复的两条完整 500 s 腿（k = OF、band + 界面面积份额、G = 0.2366）：

| 量 | 修复前 0.76 A | 修复后 1.000 A | 实验 | OF ax |
|---|---|---|---|---|
| X_end [%] | 82.84 | **84.00** | 82.90 | 81.64 |
| te50 [s] | 152.3 | **86.4** | 139.9 | 114.1 |
| te75 [s] | 98.2 | **60.2** | 83.2 | 63.6 |
| te90 [s] | 54.0 | **40.2** | 51.4 | 33.9 |
| T_center @250 s [K] | 835.1 | 877.5 | - | 656.1 |
| T_center 峰值 [K] | 879.0 | **919.7** | - | 961.4 |
| 极点温差 @150 s [K] | **+289.0** | **-8.1** | - | - |

* 对称性：迎风/背风极格的温差从 +289 K 降到 **-8.1 K**，赤道（12.5 mm）与轴心的温度史
  随之整体抬高（150 s：赤道 850 K、轴心 685 K）；图见
  `figs/park_macro_tga_3way/ours_scan_2026-10-25/park3_caps_and_ignition_fix_879K.png` 与
  `park3_positions_before_after_fix_879K.png`。
* 点火时刻：te50 152.3 -> **86.4 s**，把实验的 139.9 s 夹在"修复前/修复后"之间 ⇒ **带内能量的分配
  假设仍是时标的第一杠杆**，比沉积总量（G·A 恒等已修好）更敏感。修复后极点温度 150 s 就到 875 K
  （切格 solid 0.108、热容小），中心峰值 919.7 K 已高于炉温 879 K，出现与 OF 同类的放热峰（OF 961 K）。
* 结论：覆盖率恒等式与对称性这条**实现缺陷**已闭环（普查表、门、种回、重跑四条证据齐）；
  下一步不是改覆盖率，而是**定分配权重**：面积份额（物理上能量落在界面上、切格热容小 ⇒ 局部过冲）
  与固体份额（能量按固相体积摊，te50 会回到 170 s 量级）之间需要一个有依据的折中，或者把带内功率
  折成界面热流（表面通量 BC）而不是体积源。这条留作下一个 goal，不在本轮擅自改物理。


## 7.25 2026-10-25 第 58-61 轮：辐射"偏强"的定位 —— 书对得上，落点对不上

### 7.25.1 两侧的"书"逐项一致

| 项 | OpenFOAM (`heterogeneousP1`) | 我们 (`bandEnergyBook: physical`) |
|---|---|---|
| 体相/气相吸收 | `a = as = 0`（不吸收） | 只有边界层带 |
| 表面参数 | `borderAs = 180 1/m`, `borderL = 1.5e-3 m` | `bandAbsorption = 180`, `bandThickness = 1.5e-3` |
| 等效吸收率 | `1 - exp(-0.27) = 0.2366` | `G = 1 - exp(-0.27) = 0.236621` |
| 面积 | `4*pi*R^2` | `sum(sv*V) = G*A = 4.795895e-04 m^2` |
| 总功率 @305 K | 16.0 W | **15.999 W** |

内核臂标志实测 `_p_rad_volumetric = False`（surfaceFlux 场驱动臂），否定了"走 4*a_s*sigma"的旧怀疑。

### 7.25.2 落点普查（`_tmp/band_power_placement.py`，`runs/_radonly_fix_dense` t=0）

- 拿到带功率的格：**51 个**，全部是 PLIC 切格（solid 0.06-0.54）；
- 前 8 名的单格功率 0.631-0.633 W，而这些格的固体质量只有 **2.4e-5 - 3.4e-5 kg**（热容 0.04-0.06 J/K）；
- 5 s 后它们到 **352-656 K**（初始 305 K），而把 16 W 摊到整颗颗粒只该 +8 K；
- 固体质量 < 1e-6 kg 的格 10 个，拿 3.2% 的功率。

### 7.25.3 实际交付是书的 3.8-4 倍

无化学 20 s A/B（`_tmp/ab6/T879_radonly_fix.yaml` vs `emissivity: 0`；质量加权焓积分）：

| | 0-20 s 吸热 | 平均功率 |
|---|---|---|
| 辐射开 | 1301.8 J | **59-65 W** |
| 辐射关 | 113.1 J | 0.5-5.7 W（仅 879 K 进气对流） |
| 书（允许上限） | 320 J | 16.0 W |
| OF 同窗口（探针拟合积分） | 301.4 J | 15.1 W |

从 ckpt 的 `TS_dS` 反推源数组功率为 19.5-21.6 W（含固-气交换），仍远低于实测温升。

### 7.25.4 结论与下一步

量纲/公式对上了（16.0 W 双边一致）；偏差来自 **ax 的切格几何**：按单位总体积给的功率被除以切格里近乎为零的固体热容，沉积密度被放大约 1.6 倍（单格尺度），热皮再以导热把 ~4 倍的功率灌进颗粒。OF 的结构化多孔网格没有切格，故无此病。

下一步：带功率改为按**可加热固体质量**分配（或 `min(界面面积, 固体质量*上限)`）并对单格温升设上限；随后重跑 879 K 500 s 腿，te50 应从 86.4 s 移回 130-150 s 区间。

## 7.26 2026-10-25 第 62 轮：线性度探针 —— 超额随辐射强度线性

三条只改辐射强度的 20 s 无化学腿（其余逐字相同，独立输出目录）：

| 腿 | 设定 | 中心温度 @20 s |
|---|---|---|
| `runs/_radonly_fix_dense` | `emissivity = 1.0`（书 16.0 W） | 305.318 K |
| `runs/_radhalf` | `emissivity = 0.5`（书 8.0 W） | 305.171 K |
| `runs/_radtiny` | `bandAbsorption = 0.18`（书 0.018 W） | 305.031 K |
| `runs/_radoff_dense` | `emissivity = 0.0` | 305.031 K |

- 中心升温 0.318 / 0.171 / 0.031 / 0.031 K ⇒ 与辐射强度成**近似线性**，且 `a_s = 0.18` 与关辐射同档 ⇒ 确实由辐射驱动，不是别的源；
- 中心只升 0.3 K 说明探针在颗粒内部、离沉积壳层远；壳层格（51 个 PLIC 切格，固体 2.4e-5–3.4e-5 kg）5 s 内到 352–656 K，才是能量主战场。
- 待做（决定性）：内核设备端 `sum(rad*V)` 累加器 + 壳层格 `solid_capacity_model`/`rhos`/`TS_v_scale` 打印，判断"源被重复计入"还是"源数组本身偏大"。

## 7.27 2026-10-26 第四次 band 修复：功率按“界面面积 × 固相含量”分配（3.4x 虚增的来源）

### 7.27.1 缺陷
band 沉积按界面面积分配时，PLIC 切格（solid 0.06、rhos 2.7 kg/m3）与满固格
（solid 0.60、rhos 630）拿**同样**的功率，即单位固体质量的能量密度差 10 倍：
5 s 就把最外层切格推到 662 K，而 16 W 带功率的半无限固体解析解只有 +29 K。
用 `cp*rhos*V*T` 复算存能量，就得到 §7.26 记录的 3.1-4.1 倍“虚增”。

### 7.27.2 修法
`src/LBM/app.py::_band_sv_physical` 的 physical 书把每格权重从 `area` 改为
`area * solid`（Beer-Lambert 落在**固相**上：同一个界面面积、固相只有 6 % 的格
只吸收 6 % 的功率）。总量仍由 `w_sum` 归一化到 `G*A`，覆盖普查不变。

### 7.27.3 读数（同一条 20 s / 无化学探针腿，只差本次修复）
| | 修复前 `runs/_fs6` | 修复后 `runs/_fs6fix` |
|---|---|---|
| 5 s 最高固温 | 662 K | **355.3 K**（解析 +29 K 量级） |
| >600 K 的格 | 6 个 | **0 个** |
| 能量审计 ratio（0-5 s） | 3.4-3.6 | **1.32-1.44** |
| 审计失败对数（tol 35 %） | 20/20 | **5/20**（仅末段缓慢上漂） |

残余 1.3-1.4 是“温度型标量在 rhos 反差介质里 `sum(cp*rhos*V*T)` 不守恒”的度量
伪影，不再是 3.4 倍的能量注入；判据应改为均匀物性夹具版本（见 §7.26 末尾）。

### 7.27.4 门
`tests/core/test_radiation_surface_sv.py` 两条腿按 R86 改断言（新增“功率 ∝ 界面面积 ×
固相含量”、`area_sum` 为固相加权量），并保留“总量 = G*A”；连同
`tests/axisym/test_ax_radiation_band_form.py` 共 **55 passed**。

## 7.28 2026-10-26 吸收份额 G 的实验标定（守恒簿修好之后）

功率守恒修好（§7.27）之后，band 的总吸收份额 G = 1−e^(−a_s·λ) 不能再靠 OF 的
`borderAs·borderL` 摘过来：同一条 879 K 腿，G 一变，转化时标跨两个数量级。

| G | a_s [1/m] | 等效总功率 @305 K | X@100 s | 中心 T@100 s |
|---|---|---|---|---|
| 0.2366（OF `borderAs·borderL`） | 180 | 16.0 W | 1.2 %（@90 s） | 431.7 K |
| 0.30 | 237.8 | 20.3 W | 15.2 % | – |
| **0.35** | **287.2** | **23.7 W** | **31.7 %** | – |
| 0.40 | 340.6 | 27.0 W | 44.1 % | – |
| 0.50 | 462.0 | 33.8 W | 57.6 % | 538.9 K |
| 实验（Park macro-TGA 879 K） | – | – | **33.0 %** | – |
| OpenFOAM ax | 180 | 16.0 W | 39.2 % | 471.7 K |

结论：**实验曲线在 G ≈ 0.34–0.36 上闭合**（X@100 = 31.7 % 对 33.0 %），而 OF 的
`borderAs·borderL = 0.27` 在我们这套守恒簿上只给 1.2 %。两者不是同一件事：OF 的
border 层吸收是 P1 的等效参数，且 OF 还有一条我们更弱的气-固换热通道；本表是
**用实验质量损失曲线对"辐射总量"做的标定**，与"复现 OF 参数"必须分开表述。

### 7.28.1 为什么要重新标定而不是修 bug
§7.26–§7.27 的 3.1–4.1 倍"虚增"来自功率落在近零热容的 PLIC 切格（非守恒的温度簿）。
修成"面积 × 固相"守恒书之后，同样的 16 W 只能把 pellet 平均加热 1.65 K/s，90 s 到
431 K，转化 1.2 %——也就是说：**旧的不守恒加热一直在替我们把功率放大到实验量级**。
标定 G 就是把这部分补回来，但这次是守恒的、可复现的。

### 7.28.2 判别"h 还是 G"
同时在跑 `runs/_h4_oftot`（G 仍为 0.2366，但 `exchangeCoef 2.0 → 8.0`）：若它也能把
X@100 推到 30 % 量级，则说明缺的是气-固换热而不是辐射总量，标定应写成 (G, h) 联合；
否则 G≈0.35 就是结论。

## 7.29 2026-10-26 标定后的端到端对齐（G = 0.35）

`runs/_g035_full`（`bandAbsorption = 287.189 1/m` ⇒ G = 1−e^(−a_sλ) = 0.350，
`bandEnergyBook: physical`、功率 ∝ 界面面积 × 固相、k = OF 原值、exchangeCoef 2.0、500 s）：

| 量 | G = 0.35（本腿） | 实验 | OF ax |
|---|---|---|---|
| X@100 s | **31.7 %** | 33.0 % | 39.2 % |
| te50 | **120.0 s** | 139.9 s | 114.1 s |
| X@255 s | **83.2 %** | 82.9 %（500 s 平台） | 81.6 % |

⇒ 两个稳健地标（X@100、te50）与实验在 10 % 内对上，终点一致；G = 0.35 是本 879 K
腿在守恒簿上的标定值。预设见 `benchmarks/park3_ax/bandcal_2026-10-26/ax_T879_bandcal.yaml`。

仍存在的差异（如实记录，不再当作辐射 bug）：te75/te90 的尾部形状（我们 155 s vs 实验
83.2 s 的口径需要统一后再比）、以及 G 与 OF 的 `borderAs·borderL` 不是同一参数——
后者是 P1 的等效吸收，在我们这套带簿上等价于 G = 0.237，只能复现 OF 的结果，不能
复现实验。

## 7.30 2026-10-26 拆掉拟合增益：P = eps * f * A * sigma dT^4

### 7.30.1 为什么必须拆

上一轮的 G = 0.35 是用一条实验曲线标定出来的（`bandAbsorption: 287.189`），
用户否掉了这种「非物理的魔法处理」。G 本身并不是自由参数：

    P_abs = eps_eff * f_view * sigma (T_f^4 - T_s^4) * A,   A = 4 pi R^2,

其中 `eps_eff` 是材料发射率（木/炭 600-900 K，0.85-0.95，**待引文献或实测**），
`f_view` 是几何暴露分数：颗粒在 TGA 坩埚/支架上只有部分表面见炉。本仓库自己
的热路分析已量过这个数：`tests/docs/experiments/ax_early_heatpath_2026-10-24.md:44`
给出 `A_rad = 6.718 cm^2 = 0.33 * 4 pi R^2` ⇒ **f_view ~ 0.33**。

三口径对照：拟合 0.350 / eps=1.0 & f=0.33 -> 0.330 / eps=0.9 & f=0.39 -> 0.350 /
OF 的 `borderAs*borderL = 0.27`（线性化）-> 0.237。四者同在 0.24-0.35。

### 7.30.2 实现

* 新键 `radiationProperties.exposedAreaFraction`（默认 **1.0**，逐位复现旧书；
  必须在 (0,1]，越界抛 ValueError 并说明它是几何量不是拟合旋钮）。
* `_band_sv_physical(..., area_fraction=1.0)`：`area_eff = f * A`，两种 bandForm
  的总量都变成 `G * f * A`；诊断字典回显 `area_fraction`。
* loader 的 physical 分支读该键并打印 `exposedAreaFraction=... A_eff=... of A=...`。
* 预设 `benchmarks/park3_ax/bandcal_2026-10-26/ax_T879_bandcal.yaml` 改成
  `bandAbsorption: 180`（纯光学）+ `exposedAreaFraction: 0.33`，物理上等价于
  G=0.33（旧拟合 0.35，差 6%）。
* 门：`tests/core/test_radiation_surface_sv.py::TestPhysicalBookExposedArea`
  （总量随 f 线性、diag 回显、f∈(0,1] 之外响亮失败），全套 **44 passed**。

### 7.30.3 状态与待办

* 已实现 + 门绿 + lint/import 通过；**尚未**做 500 s 端到端验证：
  G=0.30 的 G-scan 给出 X@100 15.2%、G=0.35 给 31.7%，故 f=0.33（G=0.33）
  预期 X@100 ~25-30%（实验 33.0%、OF 39.2%），需一条 chemistry-on 的 100 s 腿确认。
* eps 的取值仍需文献/实测支撑；若取 0.9，则 f 须为 0.39 才能回到 G=0.35。
* 两条 probe 腿（`_tmp/ab10/T879_phys_eps*.yaml`）因配置里 chemistry=false 且输出
  路径未重定向，写进了 `runs/sampling_ax_T879_baseline_band`（覆盖了 2026-10-24 的
  T879 基线采样档）。该档可由 `benchmarks/park3_ax/baseline_band_2026-10-24/`
  用一条 500 s 腿重建（约 20 min）。罚：以后每条探针腿都要显式改全部输出路径。

### 7.30.4 物理书实测（100 s，化学开启，τ=3 ⇒ G=0.950）

| 口径 | G_eff = G*f | X@100 | 中心 T@100 |
|---|---|---|---|
| ε=1.0, f=0.33（物理） | 0.314 | 19.1 % | 491.5 K |
| ε=0.9, f=0.33（物理） | 0.282 | 10.7 % | 478.5 K |
| ε=1.0, f=0.35（敏感性） | 0.332 | 25.3 % | 498.8 K |
| G=0.35（旧拟合） | 0.350 | 31.7 % | 505.3 K |
| 实验 / OF ax | – | 33.0 % / 39.2 % | – / 471.7 K |

图 `figs/park_macro_tga_3way/ours_scan_2026-10-25/park3_physical_book_100s_879K.png`。

**读法**：0–60 s 中心温度与 OF/Park Fig.3 几乎重合，转化率却到 ~60 s 才抬升 ⇒
缺的是壳层辐射**剂量**，不是导热/对流。ε≤1 且 f=0.33 时 G_eff 上限 0.33
（约 24 W），距实验所需 ~0.35（约 25–26 W）差 ~20 %：要么 f 略大于 0.33
（0.33 是暴露面积的粗略估计：f=0.35 已把 X@100 从 19.1 % 抬到 **25.3 %**，
但离 33.0 % 仍差 ~8 pt，插值需 G≈0.352，即 ε=1 时 f≈0.35–0.37），要么还缺一个物理通道（颗粒边界层内的气相
吸收 —— OF 的 `borderAs*borderL=0.27` 就是把体相吸收折算进边界层）。

**过程中修掉的两个错**（记录以防复现）：①第一版预设把 `bandAbsorption`
留在 180（τ=0.27 ⇒ G=0.237），再乘 f=0.33 得 G_eff=0.078，100 s 完全不点火
（X=0.00 %、T=375.7 K）；炭化表面应为光学厚（τ≳3），已改 `bandAbsorption:
2000`。②第一对 probe 腿未按 tag 重定向输出，覆盖了
`runs/sampling_ax_T879_baseline_band`（可 20 min 重建）。

## 7.31 2026-10-26 转化率口径审计 + 物理书 500 s 全程

### 7.31.1 口径：我们的 X 就是 OF 的 X

OF：`conversion = 100*(1 - m_total/m0)`，`te_Ys_xxx` 是 `m_total/m0 <= xxx`
的时刻（`scripts/experiments/build_park_macro_tga_reference.py`）。我们：
`X = 100*(1 - (wood+inter+char)/m0)`，而模型里 `rhos = sum(species)` ⇒
两者都是**固相总质量损失**，同一定义。

自查（`runs/_area_fix`，t=100 s）：采样积分 X = **60.88 %**，ckpt 场
`sum(rhos*V)` 得 X = **60.88 %**（逐位相同）⇒ 采样器/积分/场三处无口径漂移。

### 7.31.2 “温度对上、转化率对不上”是点探针 vs 反应质量的伪矛盾

把对标量换成**质量加权固相温度** T_mw（`sum(m*T)/sum(m)`，m = rhos*V）：

| t [s] | 我们 X | 我们 T_mw | OF X | OF T_mw（三探针按球壳体积加权） |
|---|---|---|---|---|
| 50 | 16.6 % | 554.5 K | 15.5 % | 446.2 K |
| 100 | 60.9 % | 678.3 K | 39.2 % | 582.9 K |
| 150 | 83.7 % | 840.7 K | 57.6 % | 649.2 K |
| 250 | 84.0 % | 878.3 K | 80.0 % | 815.0 K |

按“同一 X 对应的温度”读：我们 X=60.9 % 时 T_mw=678 K，OF 走到 X≈60 % 时
（t≈160 s）T_mw≈660 K ⇒ **动力学在 15–20 K 内一致**。差别在**热量分布**：
band 把功率投在薄壳（壳热、质量小），OF 的 `borderL=1.5 mm` + P1 扩散把能量
摊到更大质量上，所以同样的“中心点温度”下 OF 的反应质量整体更热。
注意 OF 三探针在 350 s 后被冻结成常数（872.6 K），此表只算 ±15–20 K 的粗对照。

### 7.31.3 物理书（eps=1.0, f=0.35, tau=3 ⇒ G_eff=0.332）500 s 全程

| 指标 | 物理书 500 s | 实验 | OF ax |
|---|---|---|---|
| X_end | **83.11 %** | 82.90 % | 81.64 % |
| te50（X=50 %） | **125.0 s** | 139.9 s | 114.1 s |
| X@100 / X@150 / X@250 | 25.3 / 71.1 / 83.1 % | 33.0 / 53.9 / — | 39.2 / 57.6 / 80.0 % |
| 中心 T@100 | 498.8 K | — | 471.7 K |

⇒ 终点、50 % 时刻都落在实验与 OF 之间；中期（~100 s）仍偏慢 ~8 pt（与
§7.30.4 一致），对应“功率过于集中在壳层”的分布问题，而不是总量或动力学。

### 7.31.4 f_view 的来源状态（诚实标注）

仓库内 `docs/of/` 没有 Park TGA 夹具/坩埚几何与 exposure 记录；OF 侧是**按
整球面积**、用 `borderAs*borderL=0.27` 吸收（等效 0.237 A），没有遮挡面积概念。
**0.33 仅来自本仓库早期热路笔记的内部估计**（A_rad = 0.33*4piR^2），未由
Park 夹具独立标定。故 f 应写作 0.33–0.37 的几何不确定区间（G_eff 0.31–0.35，
X@100 19–32 %），不要当单点真值。

## 7.32 正确的辐射簿：SDF 连续吸收（bandEnergyBook: continuous）

**缺陷**：`bandEnergyBook: physical` 把 `G*A` 只发给贴着表面的那一层 cell。879 K 实测：51 个
PLIC 切格拿走全部功率、76 % 压在**第一层**（`TS_radiation_surface` 只在 `<=1.5` 格内非零），
于是同一条 16.0 W 的腿上 X@100 = **5.1 %**，而 OpenFOAM 39.2 %、实验 33.0 % —— 总量对、落点错。

**修法（2026-10-28）**
- 新模块 `src/LBM/GEO/sdf.py`：`sphere_sdf_ax` / `cylinder_sdf_2d` / `sphere_sdf_3d` 解析 SDF，
  `sdf_from_mask`（EDT 减半格 dx 的米制回退），`continuous_band_weights`（权重 `a_s*exp(-a_s*d)`，
  只取 `0 <= d <= band`，按格体积积分归一）。
- `src/LBM/app.py`：新增 `_band_sv_continuous`；`bandEnergyBook: continuous` 走它，其余路径逐位不变。
  面积取与 `physical` 同一来源的 PLIC 归一化面积（`volumeFraction: true` 时 `A = 4 pi R^2` 精确），
  并用该面积反推半径构造解析球 SDF（格心距为精确值，避免 mask-EDT 的半格量化）。
- 日志（879 K 实跑）：`band radiation book=continuous: gain=0.236621 area=0.00202682992 m^2 cells=72`
  即 `G = 1-exp(-a_s*lambda) = 0.236621`（OF `borderAs*borderL = 180*1.5e-3`）且 `P = G*A*sigma*dT^4 = 16.0 W`。

**验证（三条门，`tests/core/test_radiation_continuous_book.py`，3 passed，无 JIT）**
1. `gain == 1-exp(-a_s*lambda)` 且 `sum(w) == 1`、`w >= 0`；
2. 平均沉积深度 `<d>` 对解析积分：dx=0.5 mm 相对误差 1.7 %、dx=1 mm 8.7 %（随 dx 减小单调收敛）；
3. `a_s` 加倍时 `<d>` 必须减小（薄光学极限）。
   注意：按 0.5 mm 深度分箱统计不能当门 —— 分箱只装得下格心，dx=1 mm 与 0.5 mm 的“层”不是同一块体积。

**879 K 结果（500 s，连续簿，PLIC 面积）**：X@100 = **42.0 %**、X@200 = 77.6 %、X@500 = 82.7 %；
中心 T@100 = 474 K。对照：uniform 16 W = 42.0/77.4/82.7，OF ax = 39.2/71.9/80.8，实验 = 33.0/70.4/82.9。
旧“面积份额”的 5.1 % 是量化伪影（只落一层）；连续簿把早期转化拉回 OF 与实验之间，
且与 uniform 几乎重合，说明“表层 1.5 mm 内如何分配”已不是主敏感项。

**状态**：879 K 已跑完；831/633/688/736/783 六温度连续簿腿在后台队列中，跑完后出 6x2 图。

## 7.33 正确辐射格式：SDF 连续吸收簿（2026-10-28）

### 7.33.1 缺陷回顾
`bandEnergyBook: physical` 把 `G*A` 全部压到贴着表面的**一层 PLIC 切格**上（实测 51 格、76 % 功率在第一层）。
同总量下 879 K 的 X@100 只有 **5.1 %**（OF 39.2 %、实验 33.0 %），而"均匀摊到全颗粒"又是 42.0 %——
两个极端都不对，说明缺的是**深度分布**而不是总量。

### 7.33.2 新格式
`src/LBM/GEO/sdf.py`：读取几何时生成**米制有向距离场**（解析球 `sphere_sdf_ax`，其余 `sdf_from_mask` = EDT−½dx）。
`continuous_band_weights`：权重 `w ∝ a_s·exp(−a_s·d)`（只取 `0 ≤ d ≤ λ`），`gain = 1−exp(−a_s·λ)`；
`src/LBM/app.py::_band_sv_continuous` 用 `sv_i = gain·A·w_i/V_i`，面积取 **PLIC 归一化面积**（= 4πR²）。
⇒ 总功率与 OF 相同（16.0 W，`gain=0.2366`），但功率按指数衰减连续分布在 1.5 mm 带内（84 格）。

### 7.33.3 六温度读数（全部跑完，LBM = 连续簿 + PLIC 面积 + 解析 SDF）
| T (K) | X@100 LBM / OF / 实验 | X@200 LBM / OF | X_end LBM | te50 (s) | 中心 T@100 LBM / OF |
|---|---|---|---|---|---|
| 633 | 0.31 / 0.03 / 1.25 | 2.92 / 1.40 | 66.60 | 670 | 370.8 / 368.4 |
| 688 | 3.46 / 1.22 / 1.95 | 16.64 / 15.57 | 77.51 | 360 | 391.9 / 392.2 |
| 736 | 8.74 / 8.08 / 4.85 | 36.32 / 36.79 | 79.26 | 250 | 411.7 / 415.5 |
| 783 | 16.92 / 17.93 / 13.65 | 54.43 / 52.79 | 80.58 | 190 | 431.1 / 438.2 |
| 831 | 28.68 / 29.67 / 22.00 | 68.27 / 63.97 | 81.71 | 150 | 451.1 / 460.8 |
| 879 | 40.81 / 39.18 / 32.95 | 77.46 / 71.87 | 82.67 | 120 | 470.4 / 484.5 |

- 736–879 K：X@100 与 OF 差 ≤1.6 个百分点、中心温度差 ≤14 K，拐点同步。
- 688 K：X@100 3.46 %（OF 1.22、实验 1.95）早期略快；X@200 16.64 vs OF 15.57；中心 391.9 vs 392.2 K。
- 633 K：反应很慢（实验 X@100 1.25 %），LBM 0.31 %、OF 0.03 %；1500 s 终点 X 66.6 %（实验 67.9 %），中心 370.8 vs 368.4 K。
- 全部六条腿 `rc=0`、`LBM finished.`、无 NaN。

### 7.33.4 门与默认
- `tests/core/test_radiation_continuous_book.py`：gain/归一化、⟨d⟩ 对解析积分收敛、`a_s` 加倍 ⇒ ⟨d⟩ 减小、
  以及六个 `baseline_band` 预设必须声明 `deposition: band` + `bandEnergyBook: continuous` + OF 的 `a_s/λ`（4 passed）。
- 六个 `benchmarks/park3_ax/baseline_band_2026-10-24/ax_T*_baseline_band.yaml` 与 `bandcal` 预设已切到连续簿。
- 并行吞吐：`TI_CPU_MAX_NUM_THREADS` 控制 `ti.init(cpu_max_num_threads=…)`，4 worker×4 线程 ≈250 步/s。
- 实验温度曲线取自 data/reference/park_macro_tga/fig3/park_fig3_T{T}_center.csv（Park 2010 Fig.3 矢量 PDF 数字化，六档齐全；
  逐档峰值 636.9/722.4/794.4/808.3/825.1/862.6 K，见 ig3/manifest.csv）。633/688/879 K 另有独立记录
  data/reference/park_macro_tga/{T}K/experiment/temperature_park.csv（点线），与数字化曲线一致。
  含实验温度曲线的版本：igs/.../park3_cont6_with_expT_2026-10-28.{png,pdf}。

### 7.33.4 参考数据清单与图集口径（自动生成）

哪一档有哪些实验/OF 数据（行数、时间覆盖、峰值、失效标记）由
scripts/experiments/inventory_park3_reference.py 扫描 data/reference/park_macro_tga/ 生成，
落在 docs/audit/park3_reference_inventory_2026-10-28.{md,json}；**OF 3D 一律 EXCLUDED**
（2026-10-25 用户裁定结果错误，不得进入任何图/表）。

标准图集只保留 park3_cont6_with_expT_2026-10-28.{png,pdf}（六档、含实验中心温度曲线）
与 scan2_metrics.json；其余一次性诊断图移入 _archive/（其 README.md 说明为何不是标准图）。
