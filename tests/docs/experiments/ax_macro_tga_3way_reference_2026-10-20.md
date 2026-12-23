# ax macro-TGA 三方参考数据集与对比工具（）

本报告交付 **六温度（633 / 688 / 736 / 783 / 831 / 879 K）Park macro-TGA 参考数据集**与
**LBM × OpenFOAM × 实验三方对比工具**，作为「物性对齐 OpenFOAM 后按温度扫描」任务的参考侧与
判决工具。所有读数由脚本生成、可重跑，未手抄。

- 参考长表：`tests/docs/experiments/data/park_macro_tga_reference.csv`（642 行，
  sha256 = `cfd9cb7bdcaf7790341ac42c99d3b9f7d7dd5db82d3891c7e73b1a4a6d3d952b`）
- 生成脚本：`scripts/experiments/build_park_macro_tga_reference.py`
- 对比脚本：`scripts/experiments/compare_park_macro_tga_scan.py`
- 独立复核脚本：`scripts/experiments/verify_park_macro_tga_reference.py`
- 图与指标表：`tests/docs/experiments/figs/park_macro_tga_3way/`

## 1 数据来源与版本

原始数据在 `data/reference/park_macro_tga/`，由 `scripts/cases/import_park_macro_tga_benchmark.py`
生成 `manifest.json`；本报告**只读**该目录，不改动原始 CSV。

| 资产 | 路径 | 说明 |
|---|---|---|
| 实验失重 | `{T}K/experiment/massdrop_{T}K_column.csv` | Park macro-TGA 失重，列 `time_s, m_over_m0`（1−m/m0 的补） |
| 实验温度史 | `{T}K/experiment/temperature_park.csv` | 仅 633 / 688 / 879 有；`time_s, T_surface_K, T_center_K` |
| OpenFOAM ax | `{T}K/ofax/{mass_yields.csv, temperature_probes_1s.csv, meta.json}` | `mass_yields` 5 s 网格；`probes` 1 s 网格、表头在 `#` 注释行 |
| OpenFOAM 3D | `{T}K/of3d/...` | 同上；3D 与 ax 是两条独立腿 |
| Fig.3 数字化 | `fig3/park_fig3_T{T}_{center,surface}.csv` | Park 2010 Fig.3 的中心 / 表面温度曲线（唯一全温度实验温度史） |
| 锚点 | `anchors.csv`、`summary_yields.csv` | `scripts/cases/of_macro_tga_anchors.py` 的口径；本工具与之交叉验证 |
| 说明 | `manifest.json`、`README.md`、`REPORT.md` | 来源、标定、口径 |

关键来源事实（来自 `manifest.json` / `README.md`，本工具运行期断言）：

- 炉温六档 633 / 688 / 736 / 783 / 831 / 879 K；`ofax` 的广延量已 ×120（360°/3°）还原为整轴对称体，
  `theta_scale_for_extensive_quantities = 120`；`of3d` 为 1。两者初始生物质质量不同：
  `m0(ofax) = 5.341410e-03 kg`，`m0(of3d) = 5.426060e-03 kg`（逐温度有 1e-9 级差异，以各温度 `mass_yields` 首行为准）。
- OpenFOAM 腿的 `endTime` 并不都是 600 s 以上：`ofax/of3d` 的 **879 K 只到 500 s**，783/831 到 600 s，
  736 到 800 s，688 到 1200 s，633 到 1500 s。
- `fig3` 的曲线是论文 **638 K 炉次**的数字化结果（`README.md` 已注明，源文件 `638K_temperature_park.dat`），
  本项目把它放在 **633 K** 档，所以 633 K 行的 Fig.3 读数只能当「638 K 炉次」用。CSV 的 `notes` 列与
  对比图的图注都标注了这一点。

## 2 口径定义（与 `anchors.csv` / `of_macro_tga_anchors.py` 一致）

| 量 | 定义 |
|---|---|
| `m0` | `m_total_kg[0]`（OpenFOAM，t=5 s 首行）；LBM 侧 `wood+intermediate+char` 全域积分首行之和 |
| 转化率 `X` | OpenFOAM：`100·(1 − (m_wood + m_char1 + m_char)/m0)`；实验：`100·(1 − m_over_m0)`；LBM：同 OpenFOAM 口径 |
| `y_solid` | `(m_wood + m_char1 + m_char)/m0` |
| `te_Ys_XXX` | `y_solid` 首次 ≤ 0.90 / 0.75 / 0.50 / 0.25 的时刻（线性插值） |
| `te_wood_XXXX` | `m_wood` 首次 ≤ 0.50 / 0.10 / 0.01 / 0.001 · m0 的时刻 |
| `te_char_090` | `m_char` 首次达 **终值 90 %** 的时刻（`0.90·m_char[-1]`，与 anchors 同口径） |
| `conversion_end_pct` | 末样本的 `X`；**实验的 783/831/879 档不是收敛值**（见 §3.4） |
| `char_frac_end` | `m_char[-1]/m0` |
| 峰值 / 峰时 | **只看填充平台起点之前的数据**；OpenFOAM 探针尾部是逐行相同的填充值（§3.1），直接用 `max` 会读出平台值 |
| `T_*_at_XXXs` | 该时刻线性插值；超出该序列 `t_end` 时写空值并在 `notes` 说明（不静默外推） |

## 3 已知缺陷与处置（全部写进 CSV `notes` 列）

### 3.1 探针尾部是重复填充值，不是数据

`temperature_probes_1s.csv` 每个温度、每条 OF 腿的**尾部逐行完全相同**（4 位小数），这是
`probe_resample_stride_s = 1.0` 重采样时把末样本向前填充的结果，不是稳态。平台起点（按 `Ts_solid_center_K` 列）：

| 源 | 633 | 688 | 736 | 783 | 831 | 879 |
|---|---|---|---|---|---|---|
| `ofax` | 957 | 546 | 384 | 281 | 251 | 244 |
| `of3d` | 835 | 553 | 386 | 283 | 249 | 238 |

（任务书里提到的「ofax ≈ 388 s / of3d ≈ 389 s」是 **736 K 的 `Ts_solid_surface_K` 列**；`solid_center`
列是 384 / 386。633 K 的 1498 / 1500 s 同样是 `T_gas_*` 列，solid 列是 957 / 835。）

处置：`build_park_macro_tga_reference.py` 用 `plateau_start(t, y)` 找「末尾精确相等段」的起点，
峰值 / 峰时只取 `t < plateau_start` 的数据，并断言「峰时 < 平台起点 − 20 s」；同时把
`probe_plateau_start_s` 作为指标写进长表，对比图用金色阴影标出该段（图例
“OF probe tail filled (frozen)”）。`T_*_at_600s` 若落在平台内，`notes` 写
`platform value since t=<X> s (frozen probe tail, not new data)`。

证据（831 K `ofax`）：228–240 s 的 `Ts_solid_center_K` 为 687.9 → 712.9 → 742.9 → 878.9 → 931.7 →
898.7 → 837.6，251 s 之后恒为 824.7754；而同期 `mass_yields.csv` 的 `Ts_avg_K` 一直到 600 s 仍在变化
（末值 827.7）。即尾部冻结是重采样伪迹。

注意 **不是所有档都是伪迹**：736 K 的 `mass_yields` 里 `m_total` 最后变化于 t≈380 s、`m_char` 于
t≈390 s（of3d 385 / 395 s），这条腿在 380 s 后确实进入物理上的「产率冻结」阶段；633 K 则到 1500 s
两端都还在变化。

### 3.2 Fig.3 数字化曲线有 chunk 边界重复时间戳

`fig3/park_fig3_T*_*.csv` 在 chunk 拼接处出现**完全相等的时间戳**（非严格递增）：633 center 2 个
（t=401.14、1001.07）、633 surface 1 个（600.97）、688 center 3 个（401.14 / 800.95 / 1001.08）、
688 surface 1 个（1001.08）、736 center 2 个（800.95 / 1001.08）、736 surface 1 个（201.01）、
783 center / 783 surface / 879 center 各 1 个（201.01）。处置：`read_series` 只断言「非递减」，
`drop_duplicate_times()` 保留每个重复时间戳的首个样本，去重后断言严格递增；去重个数与重复点温度差
写在 `n_rows` 指标的 `notes` 里。Fig.3 的峰值 / 峰时与 `fig3/manifest.csv` 逐位一致（12 行全
ΔK=0.000、Δt=0.00），说明去重没有改变峰值读数。

### 3.3 633 K 的实验温度曲线其实是 638 K 炉次

`fig3` 与 `experiment/temperature_park.csv` 同源（中心温度在 t ≥ 40 s 上最大差 633 K 1.60 K、
688 K 1.58 K、879 K 0.91 K；峰差 0.08 / 0.42 / 0.42 K），且 633 档的源文件名为
`638K_temperature_park.dat`。另：633 K 的 `temperature_park.csv` 里 `T_surface_K` 与 `T_center_K`
两列**完全相同**（都 637.0 K @ 940 s），是重复列，不能当表面温度用；表面温度只有 Fig.3 数字化曲线。

### 3.4 实验失重表覆盖不全，`conversion_end_pct` 对部分温度不是收敛值

| 温度 | 实验末样本 t | 实验 `m/m0` | 实验 `X` | 备注 |
|---|---|---|---|---|
| 633 | 1000 s | 0.321 | 67.90 % | 未到平台，但 Fig.3 曲线到 1199 s |
| 688 | 1000 s | 0.242 | 75.80 % | |
| 736 | 600 s | 0.211 | 78.90 % | 源表只到 600 s |
| 783 | 320 s | 0.226 | 77.40 % | **未收敛**，勿当终值 |
| 831 | 320 s | 0.191 | 80.90 % | **未收敛** |
| 879 | 360 s | 0.171 | 82.90 % | **未收敛** |

783 / 831 / 879 的实验读数停在中途（对应 OF 已到 600 s 末值），所以「实验终值」与 OF 末值在这三档
不可直接比；判据用**同窗口**比较（见 §6）。633 K 的 `te_Ys_025` 不存在（实验 `y_solid` 未降到 0.25），
参考表里三源同为 `NaN` 并带 `notes`。

### 3.5 OpenFOAM 879 K 只跑到 500 s

`anchors.csv` 与 `mass_yields.csv` 都显示 879 K 两条 OF 腿 `t_end = 500 s`（不是 600 s）。参考表
`T_*_at_600s` 仍给值（= 冻结平台值）但 `notes` 明确写 `probe series ends at t=500 s`；对比图图注写
“OpenFOAM 879 K leg runs to t=500 s only; 600 s rows are the frozen tail value”。

## 4 每温度三方关键读数

以下表全部可从 `tests/docs/experiments/data/park_macro_tga_reference.csv` 直接筛出（`T_furnace_K` +
`source` + `metric`），本报告数值由脚本打印，未手抄。

### 4.1 终点转化率 `conversion_end_pct` [%]（实验终值口径见 §3.4）

| source | 633 | 688 | 736 | 783 | 831 | 879 |
|---|---|---|---|---|---|---|
| `exp_mass` | 67.90 | 75.80 | 78.90 | 77.40 | 80.90 | 82.90 |
| `ofax` | 69.29 | 76.99 | 78.72 | 79.92 | 80.87 | 81.64 |
| `of3d` | 68.76 | 76.98 | 78.76 | 80.00 | 81.00 | 81.83 |

### 4.2 终值焦炭分数 `char_frac_end`（OF 两源）

| source | 633 | 688 | 736 | 783 | 831 | 879 |
|---|---|---|---|---|---|---|
| `ofax` | 0.1813 | 0.2301 | 0.2128 | 0.2008 | 0.1913 | 0.1836 |
| `of3d` | 0.1723 | 0.2302 | 0.2124 | 0.2000 | 0.1900 | 0.1817 |

### 4.3 中心 / 表面温度峰与峰时（K @ s；OF 已去掉填充尾）

| source | 633 | 688 | 736 | 783 | 831 | 879 |
|---|---|---|---|---|---|---|
| center `fig3` | 636.9 @ 960 | 722.4 @ 720 | 794.4 @ 435 | 808.3 @ 368 | 825.1 @ 327 | 862.6 @ 354 |
| center `ofax` | 629.9 @ 956 | 993.9 @ 447 | 958.9 @ 326 | 933.8 @ 270 | 931.7 @ 233 | 961.4 @ 206 |
| center `of3d` | 621.9 @ 834 | 948.3 @ 457 | 948.9 @ 331 | 947.6 @ 271 | 938.0 @ 232 | 940.9 @ 204 |
| surface `fig3` | 621.5 @ 956 | 678.8 @ 726 | 729.9 @ 465 | 770.9 @ 419 | 817.0 @ 409 | 868.9 @ 346 |
| surface `ofax` | 634.2 @ 956 | 700.8 @ 446 | 738.8 @ 326 | 789.1 @ 186 | 849.9 @ 140 | 919.2 @ 109 |
| surface `of3d` | 633.8 @ 834 | 697.1 @ 456 | 737.5 @ 331 | 783.1 @ 241 | 834.9 @ 156 | 890.7 @ 124 |

Fig.3 的表面曲线带有明显数字化噪声（736 K 后段 ±5 K 抖动），所以表面峰值只作量级参考。
**Fig.3 是实验侧唯一的中心温度史**（`temperature_park.csv` 只有 633 / 688 / 879 三档，且 633 的表面列是重复列）。

### 4.4 转化时标 `te_Ys_050` / `te_wood_010` [s]

| 指标 · source | 633 | 688 | 736 | 783 | 831 | 879 |
|---|---|---|---|---|---|---|
| `te_Ys_050` `exp_mass` | 570.4 | 366.3 | 265.5 | 202.1 | 171.8 | 139.9 |
| `te_Ys_050` `ofax` | 582.8 | 310.7 | 221.1 | 171.0 | 137.6 | 114.1 |
| `te_Ys_050` `of3d` | 603.1 | 320.0 | 221.3 | 168.4 | 132.8 | 107.4 |
| `te_wood_010` `ofax` | 646.9 | 361.7 | 270.7 | 220.3 | 186.8 | 163.2 |
| `te_wood_010` `of3d` | 662.5 | 369.7 | 273.3 | 220.0 | 184.7 | 159.9 |

### 4.5 中心温度采样点 [K]（前段升温与后段平台）

| source · 时刻 | 633 | 688 | 736 | 783 | 831 | 879 |
|---|---|---|---|---|---|---|
| `fig3` @250 s | 483.4 | 523.9 | 568.8 | 618.6 | 635.6 | 663.6 |
| `fig3` @300 s | 514.2 | 565.1 | 632.7 | 639.2 | 650.8 | 858.4 |
| `fig3` @400 s | 569.5 | 623.7 | 664.6 | 783.3 | 815.8 | —（曲线止于 357 s） |
| `fig3` @600 s | 618.1 | 669.6 | 732.8 | —（曲线止于 517 s） | —（401 s） | —（357 s） |
| `ofax` @250 s | 525.2 | 576.8 | 607.8 | 641.4 | 824.9¹ | 866.1¹ |
| `ofax` @300 s | 555.3 | 599.7 | 633.6 | 814.7¹ | 824.8¹ | 866.1¹ |
| `ofax` @400 s | 586.8 | 628.8 | 749.9¹ | 814.7¹ | 824.8¹ | 866.1¹ |
| `of3d` @250 s | 512.9 | 568.7 | 606.3 | 643.2 | 827.7¹ | 865.9¹ |
| `of3d` @600 s | 600.1 | 702.4 | 750.5¹ | 815.3¹ | 827.7¹ | 865.9¹ |

¹ 落在填充平台内（平台起点见 §3.1），是冻结值不是新数据。

## 5 LBM 侧实测（当前唯一完整腿：736 K）

LBM 采样在 `runs/benchmarks/park3_ax/ax_T736_park3_v1/sampling`（161 个样本，0–800 s，5 s 间隔；
旧物性腿，早于本次 `tscan_ofprops` 臂）。`m0 = 0.0054055554792 kg`（wood+intermediate+char 首行和），
`X = 100·(1 − (wood+intermediate+char)/m0)`。

| 量 | fig3 | ofax | of3d | exp | LBM | LBM−ofax | LBM−of3d | LBM−exp |
|---|---|---|---|---|---|---|---|---|
| `conversion_end_pct` [%] | — | 78.7232 | 78.7618 | 78.90 | 79.0806 | +0.357 | +0.319 | +0.181 |
| `char_frac_end` | — | 0.212768 | 0.212382 | — | 0.209194 | −0.003574 | −0.003188 | — |
| `m0_kg` | — | 0.00534141 | 0.00542606 | — | 0.00540556 | +6.4e−5 | −2.1e−5 | — |
| `te_Ys_090` [s] | — | 107.78 | 132.44 | 131.37 | 122.27 | +14.49 | −10.17 | −9.10 |
| `te_Ys_050` [s] | — | 221.06 | 221.32 | 265.46 | 203.06 | −18.00 | −18.26 | −62.39 |
| `T_center_peak_K` | 794.40 | 958.91 | 948.93 | — | 786.92 | −172.0 | −162.0 | −7.48¹ |
| `T_center_peak_t_s` | 434.92 | 326 | 331 | — | 325 | −1 | −6 | −109.9¹ |
| `T_center_at_250s` | 568.78 | 607.81 | 606.33 | — | 629.75 | +21.9 | +23.4 | +61.0¹ |
| `T_center_at_300s` | 632.72 | 633.56 | 632.34 | — | 665.13 | +31.6 | +32.8 | +32.4¹ |
| `T_center_at_400s` | 664.60 | 749.89 | 750.49 | — | 740.19 | −9.7 | −10.3 | +75.6¹ |
| `T_center_at_600s` | 732.80 | 749.89 | 750.49 | — | 736.47 | −13.4 | −13.4 | +3.7¹ |
| `T_surface_peak_K` | 729.94 | 738.81 | 737.50 | — | 735.57 | −3.24 | −1.93 | +5.63¹ |
| `T_surface_peak_t_s` | 464.98 | 326 | 331 | — | 335 | +9 | +4 | −130¹ |
| `Tgas_center_peak_K` | — | 886.10 | 900.48 | — | 774.69 | −111.4 | −125.8 | — |

¹ 与 Fig.3（实验侧唯一中心温度史）比；Fig.3 的峰更晚更缓（435 s），LBM 与 OF 都在 325 / 326 s 出现
反应放热尖峰，属于「同一物理族」的峰时对齐，不能拿 Fig.3 的 435 s 当同族判据。

**读数解读**（736 K，供判决用）：

1. **转化率 / 焦炭**：LBM 与 OF 两源差 0.32–0.36 个百分点，与实验差 0.18 个百分点；`char_frac_end`
   低 0.0032–0.0036。这是目前最稳的一条腿。
2. **中心温度峰**：LBM 786.9 K，比 OF 低 162–172 K，但比 Fig.3 只低 7.5 K。OF 在 326 s 的反应放热
   尖峰（958 / 949 K）是 LBM 没有的（LBM 峰 786.9 K @ 325 s，几乎同一时刻、量级低一半）。
   **这是三方对比里最大的偏差项**，优先排查（放热源强度 / 热容 / 探针位置的口径差）。
3. **表面温度**：LBM 735.6 K @ 335 s，与 OF（738.8 / 737.5）和 Fig.3（729.9）都在 10 K 内。
4. **前段升温**：250–300 s LBM 比 OF 高 22–33 K（升温更快），400 s 之后反低 10–13 K。
5. **合成气中心温度峰**：LBM 774.7 K vs OF 886 / 900 K，差 111–126 K，与中心温度峰同向。
6. **转化时标**：`te_Ys_050` LBM 203 s vs OF 221 s（早 18 s）、vs 实验 265 s（早 62 s）。

## 6 「什么算对上」判据建议

用 **OF ax vs OF 3D 两腿之间的差**当噪声地板（同一物理、不同维度），判据必须明显宽于它，否则会把
「维度差」判成「LBM 错」。

| 量 | OF 两腿差（六温度 max / mean） | 建议 LBM vs OF 判据 | 建议 LBM vs 实验/Fig.3 判据 |
|---|---|---|---|
| `conversion_end_pct` | 0.53 / 0.16 pt | ≤ 1.0 pt | ≤ 2.0 pt（同窗口） |
| `char_frac_end` | 0.0090 / 0.0022 | ≤ 0.010 | 仅量级（实验无 char 分解） |
| `te_Ys_050` | 20.4 / 7.3 s | ≤ 25 s | ≤ 40 s |
| `te_Ys_090` | 31.5 / 22.1 s | ≤ 40 s | ≤ 60 s |
| `T_center_peak_K` | 45.7 / 17.4 K | ≤ 60 K | ≤ 30 K（对 Fig.3；736 K 现为 7.5 K） |
| `T_center_peak_t_s` | 122 / 23.5 s | ≤ 25 s（同族峰形下） | ≤ 120 s（Fig.3 峰形不同，宽松） |
| `T_center_at_250s/300s` | 12.2 / 4.4 K；9.9 / 3.1 K | ≤ 30 K | ≤ 60 K（Fig.3 前段明显更慢） |
| `T_surface_peak_K` | 28.5 / 9.2 K | ≤ 30 K | ≤ 30 K（Fig.3 表面噪声大） |
| `Tgas_center_peak_K` | —（参考表无 3D 侧对比列，用 ofax/of3d 两列） | ≤ 60 K（当前 736 K 差 111–126 K，**不达标**） | 实验无此量 |

判据使用规则建议：

1. **先看 `te_Ys_050` 与 `conversion_end_pct`**：转化率对不上时，温度/峰值对比没有解释力（先定反应进度）。
2. **同族比峰**：LBM 与 OF 都出现反应放热尖峰时，用峰时 ±25 s + 峰值 ±60 K 判；不要用 Fig.3 的峰时
   （它被数字化平滑、峰更晚）。Fig.3 只用来判「量级 + 后段平台」。
3. **同窗口比**：783 / 831 / 879 的实验表只到 320–360 s、OF 879 只到 500 s，比较必须截到公共窗口
   （`min(exp_t_end, of_t_end, lbm_t_end)`），否则「跑到没跑到」会被读成「物理差」。
4. **平台值单独标注**：任何 600 s 后的 OF 探针读数、879 K 的 600 s 行、以及 633 K 的 Fig.3 读数，
   必须在表里标「填充值 / 638 K 炉次」，不得进误差统计。
5. **升温前段可以单独判**：250–300 s 的中心温度差对热物性（Sutherland + Eucken 等效 κ）最敏感，
   736 K 现为 +22 / +32 K，属「方向一致但偏快」，建议先把这段压到 ±15 K 再谈峰值。

## 7 复现命令

```powershell
# 1) 生成参考长表（~1 s；无数据时响亮失败，带 6 温度/行数/单调性/anchors 交叉断言）
.venv\Scripts\python.exe scripts/experiments/build_park_macro_tga_reference.py

# 2) 三方对比 + 指标表 + 图（默认扫全部六温度；缺腿会打印 missing 并画红字）
.venv\Scripts\python.exe scripts/experiments/compare_park_macro_tga_scan.py
.venv\Scripts\python.exe scripts/experiments/compare_park_macro_tga_scan.py `
    --temperatures 736 `
    --lbm-dir 736=runs/benchmarks/park3_ax/ax_T736_park3_v1/sampling
.venv\Scripts\python.exe scripts/experiments/compare_park_macro_tga_scan.py --require-all  # 缺腿或腿未跑完 exit 2（CI 用）

# 3) 独立重算复核（不共享工具函数，8 项全 PASS 才 exit 0）
.venv\Scripts\python.exe scripts/experiments/verify_park_macro_tga_reference.py

# 4) 风格检查（scripts/ 不在 make lint 的 ruff 范围，需显式跑）
.venv\Scripts\python.exe -m ruff check scripts/experiments/build_park_macro_tga_reference.py `
    scripts/experiments/compare_park_macro_tga_scan.py scripts/experiments/verify_park_macro_tga_reference.py
```

LBM 腿解析优先级（`--lbm-dir` > `tscan_ofprops/T{T}_park3_ofprops` > 任意
`*_T{T}_park3*/sampling`）。`--require-all` 用于「六腿都必须在」的门禁；不加时缺腿只报告不失败。
stdout 的**最后一行**是单行 JSON（`ok` / `missing` / `legs` / `figures` / `metrics_csv`），可直接
`| Select-Object -Last 1 | ConvertFrom-Json`。

产物（`tests/docs/experiments/figs/park_macro_tga_3way/`）：

| 文件 | 说明 |
|---|---|
| `park_macro_tga_3way_T{T}K.png` / `.pdf` | 3 面板：中心温度 / 表面温度 / 转化率；PNG 1600×1920 px、242–275 KB，PDF 39–45 KB，灰度 std 35–38（非空白门） |
| `metrics.csv` | 96 行 = 6 温度 × 16 量，含 5 源值 + LBM + 4 组偏差 + 腿目录 |
| `summary.json` | 腿解析结果（`origin` / `t_end_s` / `truncated`）、缺腿、图尺寸与校验值 |

当前（ 01:0x）`tscan_ofprops` 臂还在跑，所以全量扫描的 `summary.json` 里
`ok=false`、`missing=["T688","T783","T831","T879"]`，633 K 用的是刚开始的 tscan 腿（30 s，`truncated=true`），
736 K 回退到 `ax_T736_park3_v1`（800 s，完整）。等六腿落盘后重跑同一条命令即可刷新，无需改代码。

## 8 独立重算核对（不共享生成脚本的函数）

`verify_park_macro_tga_reference.py` 用 `np.genfromtxt` / `pandas` **按列位置**读原始 CSV（不走
生成脚本的按列名读取器），穿越点用逐行手写线性插值，冻结尾用「末尾连续相等段的最后一个变化点」
独立判定：

| 检查 | 独立重算 | 产物值 | Δ | 容差 | 结果 |
|---|---|---|---|---|---|
| Fig.3 736 K 中心峰 [K] | 794.401 | 794.401 | 0 | 0.01 | PASS |
| Fig.3 736 K 中心峰时 [s] | 434.92 | 434.92 | 0 | 0.05 | PASS |
| 实验 633 K `te_Ys_050` [s] | 570.4 | 570.4 | +1.1e−13 | 0.05 | PASS |
| `ofax` 736 K `T_center@300s` [K] | 633.5594 | 633.5594 | 0 | 0.02 | PASS |
| `ofax` 736 K `char_frac_end` | 0.212767977 | 0.212768 | −2.3e−8 | 1e−6 | PASS |
| `of3d` 879 K 去尾峰 [K] | 940.8552 | 940.8552 | 0 | 0.01 | PASS |
| LBM 736 v1 `conversion_end_pct` [%] | 79.0805827 | 79.0806 | −1.7e−5 | 0.01 | PASS |
| LBM 736 v1 `char_frac_end` | 0.209194173 | 0.209194 | +1.7e−7 | 1e−6 | PASS |

## 9 缺口与下一步

1. **六腿扫完前不要出「全温度结论」**：本报告只对 736 K 的完整 LBM 腿给出偏差数字；其余五档
   `summary.json` 标记为 missing / truncated。腿落盘后 `compare_park_macro_tga_scan.py` 直接重跑。
2. **736 K 中心温度峰差 162–172 K（vs OF）是最大未解释项**：建议下一步先核对 LBM 探针位置与
   OF `Ts_solid_center_K` 的几何定义（是否同一 `r=0` 中心线、是否固体温度 vs 气体温度），再查
   放热源项量级；本报告已把 `Tgas_center_peak_K` 一并纳入指标表以便区分「固体峰」与「气体峰」。
3. **`T_*_at_600s` 的 879 K notes 可再精确**：当前写 `probe series ends at t=500 s`，理想文案是
   「frozen plateau since t=<X> s; series ends at t=500 s」（值本身正确，只是说明不够完整）。
4. **Fig.3 的表面曲线噪声**：736 K 后段 ±5 K 抖动，表面峰值判据应放宽到 ±30 K，或改用平滑后的
   曲线（本轮未平滑，保留原始数字化值）。
5. 若后续新增「旧物性对照臂」（`tscan_baseprops/T{T}_park3_baseprops/sampling`），
   直接 `--lbm-dir T=<path>` 即可三臂/四臂对比；脚本不写死腿名。
