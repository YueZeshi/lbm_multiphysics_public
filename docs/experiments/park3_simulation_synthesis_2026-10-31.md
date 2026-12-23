# Park3 宏观 TGA 仿真总览（2026-10-28 → 2026-10-31）

> 本文是这个阶段**所有仿真轮次的汇总**（跨轮对照、结论矩阵、复现索引）。每一轮的一手证据仍在
> `tests/docs/experiments/` 下对应日期目录里，本文只做汇总与指路，不替代那些报告。
> **可复核范围**：轮 7 的一手材料位于独立工作树 `_tmp/wt_radpass3_ff6f2ba5`（`origin/develop@ff6f2ba5`，分支 `feat/ax-radpass3-six-temp-scan`，commit `2c9694e0`），不在当前提交链中；本报告汇总对应历史读数，不表示这些材料已随本次合并归档。

## 0 一句话结论

`bandPasses: 3`（多程带内吸收，总量 gain 0.2366 → 0.5551）是在本报告引用的轮次对照中**唯一改变该组对照关系的操作**：
真键复现存档结论（r50 mean 1.06 / max 12 %，存档 1.033 / 9.4 %）。但它只修辐射总量、不修落点。
六温网络扫描的各温度运行源码快照不完全一致、部分 dirty diff 未保存，因此该扫描不能证明偏斜是否由反应网络或传热因素造成；参数算术对照和异树 t50 比值仅作为观察记录，非隔离后的归因。其他独立 A/B 的边界与结论仍以对应的一手报告为准。

## 1 算例与配置基线

| 项 | 值 |
|---|---|
| 几何 | ax 二维轴对称，单球 R = 12.7 mm；域 [0.053, 0.3] m、dx = 1 mm、54×300 网格；dt = 2.5e-3 s |
| 边界 | 右侧炉温 `fixedValue`（633/688/736/783/831/879 K），左侧对称轴；初温 305 K |
| 固相 | ρ_bulk 630 kg/m³、ε 0.4（`porosityEvolution: true`）、darcy-high 6e10、exchangeSurface 1e5、exchangeCoef 2.0、emissivity 1.0 |
| 固相热物性 | k = 0.6·K_OF = 0.2046 / 0.0936 W/(m·K)，cp 1800 / 1054 J/(kg·K)；初态等效 α 与 OF 逐位相同（1.8042e-7 / 1.4100e-7 m²/s） |
| 气相 | N2 物性（M 28.0134）、Sutherland μ、Eucken k、NASA7 cp、可压；D 常数 1.083e-4 m²/s |
| 辐射 | `deposition: band`、`bandThickness` 1.5 mm、`bandAbsorption` 180 1/m、`bandEnergyBook: continuous`、`bandPasses: 3`（仅最后一轮） |
| 参考 | OpenFOAM ax v2606（`data/reference/park_macro_tga/{T}K/ofax`）+ Park 2010 实验（Fig. 3 数字化全六档；独立温度记录只有 633/688/879 K） |

反应网络：**model-3** = M1 wood→tar、M2 wood→intermediate、M3 intermediate→0.65 char+0.35 syngas；
**六反应** = Park Table 10 的 R1–R6（tar→char、tar→syngas 不再是惰性产物）。

## 2 时间线（七轮仿真）

| # | 轮次 | 目的 | 树 / 后端 | 结论（一句话） |
|---|---|---|---|---|
| 1 | `park3_ofaligned_2026-10-28` | 把能从 OF 字典读到的输入对齐后六温重跑 | 钉 28a670f3，CPU | 中心温度 RMSE 六档全改善（−1.9…−5.8 K），失重 RMSE 五档变差；偏斜不变 |
| 2 | `park3_modelterm_probe_2026-10-28` | 879 K 三项模型项（辐射/导热账/出生焓） | 钉 28a670f3，CPU，100 s | 辐射 t=0 16.0 W ≈ OF 15.07 W，但衰减更快；kraw 更差；出生焓二阶 |
| 3 | `park3_modelterm_probe2_2026-10-29` | species D ±6.375× 与带内权重 A/B | 钉 28a670f3 + overlay，CPU | D 对固相账无可见影响；solid weighting 腿转化率 42.5→1.4 %，但净吸收增加 66%，非等净输入A/B |
| 4 | `park3_modelterm_probe3_2026-10-29` | `bandSupport: particle` 支撑集A/B | 同上 | 中心/表面温度向OF靠近，转化率 42.5→33.8 %；累计净吸收增加 38%，不单独归因于穿透深度 |
| 5 | `park6_ofaligned_2026-10-29` | 879 K 六反应（发表 A，不用旧 ×0.05 标定） | 当前树 e85c1df8，CPU | 发表值稳定；失重 RMSE 5.85→4.79，中心 RMSE 32.26→22.15 K |
| 6 | `park6_tscan_2026-10-30` | 六反应六温探索性扫描 vs model-3/OF/实验 | 各温度来源树有差异，CPU | 记录 t50 比值 1.066–1.040；不能据此作网络因果归因 |
| 7 | `park3_radpass3_cuda_2026-10-30` + `park6_paperprop_cuda_2026-10-30` | `bandPasses: 3` 真键 × 三族六温 | `origin/develop@ff6f2ba5`，CUDA | 真键复现存档（r50 mean 1.06）；物性不是主因（见 §3、§4） |

轮 2–4 的详细机制与读数见 `tests/docs/experiments/park3_modelterm_probe{,2,3}_2026-10-2{8,9}/README.md`；
轮 5 见 `park6_ofaligned_2026-10-29/README.md`；轮 6 见 `park6_tscan_2026-10-30/README.md`；
轮 7 见 `_tmp/wt_radpass3_ff6f2ba5/tests/docs/experiments/park3_radpass3_cuda_2026-10-30/README.md`
（同一内容在分支 `feat/ax-radpass3-six-temp-scan` 的 commit `2c9694e0` 里）。

## 3 汇总表

### 3.1 轮 7：三族六温（CUDA，`bandPasses: 3`）

`t50_mass` = 总失重半时；`te50` = wood 转化半时；RMSE 对实验（窗口取各序列与实验的交集，OF 常数尾段已截断）。

| T [K] | 族 | t50_mass [s] | te50 [s] | r50=LBM/OF | 失重 RMSE [pp] | 中心 RMSE [K] |
|---|---|---|---|---|---|---|
| 633 | 三反应 + OF 物性 | 754.2 | 495.0 | 1.103 | 10.07 | 25.81 |
| 633 | 六反应 + OF 物性 | 803.7 | 606.1 | 1.351 | 12.86 | 27.40 |
| 633 | 六反应 + paper 物性 | 910.6 | 716.1 | 1.596 | 20.32 | 29.09 |
| 688 | 三反应 + OF 物性 | 393.9 | 298.7 | 1.121 | 3.18 | 20.09 |
| 688 | 六反应 + OF 物性 | 410.6 | 344.0 | 1.291 | 4.61 | 38.45 |
| 688 | 六反应 + paper 物性 | 482.7 | 417.2 | 1.566 | 12.35 | 38.88 |
| 736 | 三反应 + OF 物性 | 265.9 | 212.3 | 1.100 | 1.72 | 37.35 |
| 736 | 六反应 + OF 物性 | 276.7 | 238.7 | 1.237 | 3.11 | 50.58 |
| 736 | 六反应 + paper 物性 | 328.6 | 292.2 | 1.514 | 11.85 | 55.95 |
| 783 | 三反应 + OF 物性 | 193.8 | 158.9 | 1.064 | 2.53 | 16.22 |
| 783 | 六反应 + OF 物性 | 201.8 | 175.7 | 1.177 | 3.32 | 28.21 |
| 783 | 六反应 + paper 物性 | 240.4 | 215.9 | 1.446 | 12.78 | 39.00 |
| 831 | 三反应 + OF 物性 | 146.9 | 121.5 | 1.013 | 5.34 | 41.79 |
| 831 | 六反应 + OF 物性 | 152.2 | 132.0 | 1.101 | 4.42 | 35.92 |
| 831 | 六反应 + paper 物性 | 180.4 | 162.4 | 1.355 | 7.57 | 25.25 |
| 879 | 三反应 + OF 物性 | 114.5 | 94.8 | 0.961 | 5.56 | 37.55 |
| 879 | 六反应 + OF 物性 | 118.0 | 101.5 | 1.029 | 4.90 | 28.05 |
| 879 | 六反应 + paper 物性 | 138.9 | 124.4 | 1.261 | 5.93 | 28.38 |
| — | 实验 t50_mass | 570.4 / 366.3 / 265.5 / 202.1 / 171.8 / 139.9 | — | — | — | — |
| — | OpenFOAM ax | 697.3 / 349.3 / 246.3 / 190.7 / 154.2 / 128.5 | 448.7 / 266.4 / 193.0 / 149.3 / 119.9 / 98.7 | — | 6.74 / 3.07 / 3.64 / 3.33 / 4.51 / 3.79 | 27.98 / 45.56 / 31.92 / 42.15 / 52.30 / 23.67 |

（表由 `park3_radpass3_compare.py --tag final` 生成，源文件
`_tmp/wt_radpass3_ff6f2ba5/tests/docs/experiments/park3_radpass3_cuda_2026-10-30/metrics_final.md`；
另有 `te75/r75` 与 `T=700 K` 列未在此抄录。）

读法：
- `t50_mass` 三族都随炉温单调加速，但**相对实验的比值**仍从 1.32（633 K）降到 0.818（879 K，三反应族）；
- 六反应用 OF 物性：每档比三反应慢 3–14 %，831/879 的失重 RMSE 反而更好（5.34→4.42、5.56→4.90 pp）；
- 六反应用 paper 物性：低温显著变慢（633 K 910.6 s、失重 RMSE 20.32 pp），只有 879 K 的总失重恰好
  落在实验上（138.9 vs 139.9 s）——那是"更慢的加热 + 更慢的网络"两个误差抵消，不是物性更好。

### 3.2 轮 6：六反应 vs model-3（同 OF 物性、单程辐射、CPU 钉树）

| T [K] | park6 t50 [s] | model-3 t50 [s] | 比 | park6 失重 RMSE | model-3 失重 RMSE | park6 中心 RMSE | model-3 中心 RMSE |
|---|---|---|---|---|---|---|---|
| 633 | 727.1 | 681.9 | 1.066 | 8.39 | 6.09 | 27.03 | 27.74 |
| 688 | 373.4 | 357.7 | 1.044 | 2.18 | 3.22 | 33.84 | 25.98 |
| 736 | 257.1 | 246.7 | 1.042 | 2.51 | 3.76 | 56.82 | 44.42 |
| 783 | 193.4 | 185.4 | 1.043 | 2.59 | 4.03 | 22.41 | 22.35 |
| 831 | 150.8 | 144.6 | 1.043 | 4.97 | 6.46 | 35.77 | 43.80 |
| 879 | 120.5 | 115.9 | 1.040 | 4.79 | 5.88 | 22.15 | 35.01 |

（879 的 model-3 用同树重跑的 `m3latest`，旧钉树 legs 与之差 ≤0.2 s。）

### 3.3 轮 1：OF 输入对齐前后（钉树 28a670f3）

| T [K] | aligned t50 | previous t50 | aligned 失重 RMSE | previous | aligned 中心 RMSE | previous |
|---|---|---|---|---|---|---|
| 633 | 681.9 | 662.0 | 6.09 | 5.39 | 27.74 | 31.30 |
| 688 | 357.7 | 353.7 | 3.22 | 3.34 | 25.98 | 31.78 |
| 736 | 246.7 | 246.3 | 3.76 | 3.53 | 44.42 | 50.02 |
| 783 | 185.4 | 186.6 | 4.03 | 3.50 | 22.35 | 27.25 |
| 831 | 144.6 | 147.0 | 6.46 | 6.06 | 43.80 | 50.21 |
| 879 | 115.9 | 118.7 | 5.88 | 5.44 | 35.01 | 36.90 |

## 4 结论矩阵（问题 → 答案 → 证据）

| # | 问题 | 答案 | 证据 |
|---|---|---|---|
| Q1 | 算例参数和 OF 完全一致吗？ | 不逐项一致：A/ΔH/产率/cp 同；Ea 用 Park 论文值（与 OF `Ta` 差 0.002–1.9 %）、气相 M 与 NASA7 重算、辐射是自建 band 而非 P1。按 OF 字典对齐输入后（`park3_ofaligned`）温度侧改善、失重侧不改善 | `of_v2606_macroTGA_parameter_map_2026-10-22.md`、`park3_ofaligned_2026-10-28/README.md` |
| Q2 | 有没有拟合实验曲线？ | 没有。轮 1 是对 OF 输入的映射（Ea = Ta·R 等），没有按实验曲线调参；轮 7 的物性差异来自已发表值，不是拟合 | 同上 + 轮 7 配置 diff（只动物性块） |
| Q3 | 为什么 831 K 对得好、高温快低温慢？ | 六温扫描跨温运行来源树不完全一致，不能据此将该趋势归因于传热或排除反应网络；需要同树控制对照 | `park6_tscan_2026-10-30/README.md` §0、§4 |
| Q4 | 是不是六反应的组分参数（导热/扩散/物性）问题？ | 六温扫描来源树不完全一致，不能据此断言或排除该类因素；paper 物性包的异树记录及 D ±6.375× 探针详见各自报告，但不能由六温扫描推导普遍结论 | 轮 7 §3.1、轮 3 `park3_modelterm_probe2`、`park6_tscan` §0/§5 |
| Q5 | 辐射总量到底对不对？ | t=0 总量对（16.0 W vs OF 15.07 W，+6 %），但**空间/时间分配不对**：LBM 的功率全落在 1.5 mm 壳层且衰减更快（0–20 s 272 J vs OF 301 J）；`bandPasses: 3` 把总量提到 gain 0.5551 后 r50 回到 0.96–1.12 | 轮 2 `park3_modelterm_probe`、轮 7 README |
| Q6 | 固相导热/容量账要不要改求解器？ | 初态等效 α 与 OF 逐位相同（0.2046/(1800·630) = 0.341/(1800·1050) = 1.8042e-7）；**演化期**账本混用（扩散用冻结 ρ_ref、热源用瞬时 ρ_s），已登记为模型差异，不是参数错误——改之前要先定方程口径 | `_step_sources.py` 注释 + `test_ax_thermal_books.py`（strict xfail） |
| Q7 | OF 的生焓 / heatUpGas 怎么算？ | OF 的 `fvm::ddt(porosityF*rho,he)` + `heatUpGas` 两半相加等价于"新生气体带出生温度 Ts 的焓进气相账"（c_p·T_s·ṁ）；LBM 侧已实现对应项，实测对 879 K 100 s 只有二阶影响（中心 −0.9 K、失重 +0.5 %） | 轮 2 §3；`ax_macro_tga_of_benchmark_2026-09-23.md` §27.0 |

## 5 仍未解决（按信息量排序）

1. **低温端（633 K 慢 32 %）**：辐射净交换在此温度本就接近零，供热靠气–固交换与气相焓流；
   `exchangeCoef`/`exchangeSurface`/`fluidCapacityVolumetric` 在低温段的实际热流分配尚未审计。
2. **高温端（831/879 K 快 14–18 %）**：仍是"辐射吸收在颗粒内的落点"，与轮 4 的结论一致；下次该量
   的是"落到芯部的功率份额"，而不是总量。
3. `bandForm: volumetric` 分支没有带内掩码（t=0 会到 238.5 W ≈ 15×），在重新标定前不可切换。
4. 736/783 K 的实验中心温度只有 Fig. 3 数字化曲线（无独立记录），图上已用不同线型区分。
5. `r50` 对六反应族含"网络差异"，不能当纯辐射指标用；跨树（单程 vs 多程）的 633 K 数值不可直接相减。

## 6 复现索引

| 轮 | 脚本 | 配置 | 证据 |
|---|---|---|---|
| 1 | `scripts/experiments/park3_of_alignment.py`、`_pinned_run.py`、`_compare.py` | `configs/park3_ofaligned_2026-10-28/T{T}.yaml` | `tests/docs/experiments/park3_ofaligned_2026-10-28/` |
| 2–4 | `scripts/experiments/park3_model_term_{static_checks,probe_run,probe_analyze}.py` 与 `park3_model_term_probe{2,3}_{run,analyze}.py` | `configs/park3_modelterm_probe_2026-10-28/`、`configs/park3_modelterm_probe2_2026-10-29/`、`configs/park3_modelterm_probe3_2026-10-29/` | `tests/docs/experiments/park3_modelterm_probe{,2,3}_2026-10-2{8,9}/` |
| 5 | `scripts/experiments/build_park6_ofaligned.py`、`run_park6_ofaligned.py`、`park6_ofaligned_analyze.py`、`park6_ofaligned_visualize.py` | `configs/park6_ofaligned_2026-10-29/T879_{park6,m3latest}.yaml` | `tests/docs/experiments/park6_ofaligned_2026-10-29/` |
| 6 | `scripts/experiments/build_park6_ofaligned.py`、`run_park6_ofaligned.py`、`park6_tscan_report.py`、`park6_kinetics_compare.py` | `configs/park6_ofaligned_2026-10-29/T{T}_park6.yaml` | `tests/docs/experiments/park6_tscan_2026-10-30/` |
| 7 | `_tmp/wt_radpass3_ff6f2ba5/scripts/experiments/park3_radpass3_cuda_scan.py`、`park3_radpass3_compare.py`、`park6_paperprop_cuda_scan.py`、`park6_prop_sens.py` | `_tmp/wt_radpass3_ff6f2ba5/configs/park3_radpass3_cuda_2026-10-30/`、`_tmp/wt_radpass3_ff6f2ba5/configs/park6_paperprop_cuda_2026-10-30/`、`_tmp/wt_radpass3_ff6f2ba5/configs/park6_prop_sens_2026-10-30/` | `_tmp/wt_radpass3_ff6f2ba5/tests/docs/experiments/park3_radpass3_cuda_2026-10-30/`、`.../park6_paperprop_cuda_2026-10-30/`（分支 `feat/ax-radpass3-six-temp-scan`，commit `2c9694e0`） |

轮 7 复现（工作树内）：

```powershell
& 'D:\yzs\lbm_multiphysics\.venv\Scripts\python.exe' -X utf8 scripts/experiments/park3_radpass3_cuda_scan.py --legs park3 park6
& 'D:\yzs\lbm_multiphysics\.venv\Scripts\python.exe' -X utf8 scripts/experiments/park6_paperprop_cuda_scan.py --temps 879 831 783 633 688 736
& 'D:\yzs\lbm_multiphysics\.venv\Scripts\python.exe' -X utf8 scripts/experiments/park3_radpass3_compare.py --tag final
```

## 7 未证事项

- 轮 1–6 是 CPU 单线程、轮 7 是 CUDA；跨轮绝对值不可直接相减（轮 1 的 633 t50 681.9 s 是单程辐射
  的旧口径，轮 7 的 754.2 s 是多程辐射，两者不同问题）。
- 六反应族的中心温度在 688/736/783 K 反而变差（换网络后热失控时刻整体后移，与实验的"更早启动"错位），
  这一点只由轮 7 的单后端数据支持。
- 所有"实验"读数来自 Park 2010 论文图 3 的数字化曲线，误差带未评估。
