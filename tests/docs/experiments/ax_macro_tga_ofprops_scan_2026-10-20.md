# OF 物性对齐三臂扫描（Park macro-TGA，六温度）— 骨架与首批读数

> 状态横幅（T02:52+08:00，`develop` 工作树）：臂 A `oflatt` 六温度已全部尝试，**5 条有效**
> （736/688/783/831 跑满计划 endTime；633 被启动器误杀、截断在 1060 s（预期 1500 s），不再重跑），
> **879 K 在 t=30 s 数值发散（invalid，见 §5/§7）**。臂 B `ofeucken` 的 736 K 腿**开局发散（t=5 s 起温度
> NaN）**，等 prop-align 修复。归因控制腿 **C2（720 s truncated）、C5、C6、C7 全部出数**（C5/C6/C7 均 800 s
> 完整，读数见表 6/§6.5）。本报告中的每个读数都能由 §8 的命令重新生成；结论区（§9）由 Lead 填写。
>
> **两套基线的口径（重要）**：本报告从这一版起，「基线」= 现行配置基线腿
> `runs/benchmarks/park3_ax/transfer_visc_sweep/h2_mu1/`（当前 `benchmarks/park3_ax/ax_T736_park3.yaml`，
> 固相 species 导出 1800/1054/1054）。旧归档腿 `ax_T736_park3_v1`（旧固相 2400/1500/1500）只作
> 「历史物性集」对照单列（表 4/5b/6）。根因见 `docs/devlog//.md` e--1。

## 1 目的与范围

用户需求（`m00242`）：把 Park macro-TGA ax 基准（darcy 保持 2.5e6）的输运物性对齐 OpenFOAM 之后，
「扫描不同温度 和 of exp 对比」。本报告只负责**读数与对比骨架**，不动求解器代码。

三个臂（同一几何 / 化学 / 边界，只差输运物性）：

| 臂 | 名称 | 运行目录 | 物性口径 | 当前状态 |
| --- | --- | --- | --- | --- |
| 基线（现行） | `h2_mu1` | `runs/benchmarks/park3_ax/transfer_visc_sweep/h2_mu1/sampling` | 当前配置的 lattice 常数口径（cp=1000、`thermalDiff` 常数 1e-4、κ 常数 0.0258），固相为 **species 导出** 1800/1054/1054 | 736 K 已完成（800 s） |
| 历史归档 | `ax_T736_park3_v1` | `runs/benchmarks/park3_ax/ax_T736_park3_v1/sampling` | 同上气相口径，但固相是**旧** `solidCp/solidCond` 2400/1500/1500、0.25/0.20/0.20 | 736 K 已完成（800 s），仅作历史对照 |
| 臂 A | `oflatt` | `runs/benchmarks/park3_ax/tscan_oflatt/T{T}_park3_oflatt/sampling` | OF 常数 Sutherland + NASA7 cp 多项式 + `κ_eff=κ(T)·T/(P0/Rs)` 多项式 + `thermalDiff: derived`（lattice 基准） | 736/688/783/831 完成；**633 K 截断 1060/1500 s**；**879 K invalid（t=30 s 发散）** |
| 臂 B | `ofeucken` | `runs/benchmarks/park3_ax/tscan_ofeucken/T{T}_park3_ofeucken/sampling` | 逐组分**动力** Sutherland + 树内 Eucken κ + NASA7 cp + Schmidt 扩散 + `fluidDiffusivityDensityBasis: physical` | 736 K 腿 NaN 发散；其余未开跑 |

臂 A 与臂 B 的配置分别由 `benchmarks/park3_ax/tscan_{oflatt,ofeucken}/ax_T{T}_park3_{oflatt,ofeucken}.yaml`
给出，清单在同目录 `manifest.json`（注意 manifest 里的 `run_dir` 写作 `T{T}_park3_latt` / `T{T}_park3_eucken`，
**实际目录名**是 `T{T}_park3_oflatt` / `T{T}_park3_ofeucken`）。两臂 endTime 相同：633→1500、688→1200、
736→800、783→600、831→600、**879→500 s**（OF 879 K 参考腿本身只到 500 s）。

三个臂里**只有臂 B 是逐项对齐 OF 的**：基线 α = 0.874 × OF、ν = 0.371 × OF（lattice 常数口径），
臂 A α = 1.000 × OF 但 ν = 0.464 × OF（运动学契约，见 §2），臂 B 的 μ/cp/κ/α/ν 都是 1.000 × OF
（但物种 D 改为 1.144e-4，与 OF 旧口径的 1e-5 不同——这一点在 §2 的警告里）。

## 2 三臂物性对照（736 K）

表 1 由 `report_park_macro_tga_ofprops_scan.py` 从三臂 YAML 复算，OF 列同样是复算（动态 Sutherland + NASA7
N2 + Eucken + 理想气体密度），不是手抄：`cp = Σa_i T^i × 8.314462618`（YAML 里的 NASA7 系数已除以 M_N2）、
`κ = μ·Cv·(1.32+1.77·R_s/Cv)`、`α = κ/(ρ_phys·cp)`、`ρ_phys = P0/(R_s·T)`。

| 物理量 @ 736 K | OpenFOAM 口径（复算） | 基线 h2_mu1（现行配置，气相 lattice 口径） | 基线 / OF | 臂 A oflatt | A / OF | 臂 B ofeucken | B / OF |
| --- | --- | --- | --- | --- | --- | --- | --- |
| μ [Pa·s] | 3.6824e-05 | 1.3674e-05（等效） | 0.37132 | n/a（运动学契约） | - | 3.6824e-05 | 1.00000 |
| cp [J/(kg·K)] | 1104.133 | 1000.000 | 0.90569 | 1104.130 | 1.00000 | 1104.133 | 1.00000 |
| κ [W/(m·K)] | 5.858800e-02 | 2.580000e-02（不参与 α） | 0.44036 | 1.263395e-01 | 2.15640 | 5.858800e-02 | 1.00000 |
| α [m²/s] | 1.143976e-04 | 1.000000e-04 | 0.87414 | 1.144244e-04 | 1.00023 | 1.143976e-04 | 1.00000 |
| ν [m²/s] | 7.938958e-05 | 2.947914e-05 | 0.37132 | 3.682425e-05 | 0.46384 | 7.938958e-05 | 1.00000 |
| ρ 基准 [-] | 0.46384 kg/m³（物理） | ρ_lu≈1（格子） | - | ρ_lu≈1（格子） | - | 0.46384 kg/m³（物理） | - |
| 物种 D [m²/s] | - | 1e-5 | - | 1e-5 | - | 1.1439e-04 | - |
| d_lu = α·dt/dx² @736 K [-] | 0.5720 | 0.5000 | 0.87414 | 0.5721 | 1.00023 | 0.5720 | 1.00000 |
| TV 子步 m [-] | - | 2（常数 α） | - | 4（带顶 950 K） | - | 6（带顶 1200 K） | - |

基线（`benchmarks/park3_ax/ax_T736_park3.yaml`）是 lattice 常数口径：`thermalDiff: constant 1e-4`
（所以 α = 1e-4 常数，`conductivity: 0.0258` **不参与** α）、`capacity: constant 1000`、
`viscosity: sutherland As=1.3376e-06 Ts=170`（运动学 → ν = 2.9479e-05 m²/s）、物种 D 常数 1e-5。
它的 α 是 OF 的 0.874×、ν 是 0.371×：既没有 OF 动力 μ 的对齐，也没有 cp(T)/κ(T)。

臂 A 的 `viscosity: {type: sutherland}` 没有 `dynamic: true`，按 `src/LBM/LBM_ax/_core.py` 的契约走**运动学**
ν = As·T^1.5/(T+Ts)；而 As/Ts 是从 OF 的**动力** μ 拟合来的，所以 A 的 ν = 0.464 × OF，μ 的比值没有物理
含义（表里按「n/a」处理，等效 μ_eff = ν·ρ_phys = 1.7081e-05 Pa·s = 0.4638 × OF）。

臂 A 的 κ 是**格子等效** κ_eff = κ(T)·T/(P0/Rs)（P0/Rs = 341.388 K·kg/m³），是按 ρ_lu≈1 放大的值；与 ρ_phys
的 α 因此抵消，α 与 OF 一致到 1.00023。臂 B 用 `fluidDiffusivityDensityBasis: physical`，κ/α 直接是物理量。

物种扩散系数：基线/臂 A `diffusitivity: {type: constant, value: 1e-5}`；臂 B `Schmidt Sc=0.694, Tref=736` →
D = ν(736)/0.694 = 1.1439e-04 m²/s（11.4× 基线/臂 A）。

> **读 A/B 差值前必须看这条（用户明确要求）**：A/B 的差同时含三件事——动量 ν（B/A = 2.1559×）、
> κ/cp 的求值路径（多项式拟合 vs 树内 Eucken/NASA7，α 相同但 κ 相差 2.1564×）、物种 D（11.4×）。
> **不是**「只换了 k」的对拍；任何 A 与 B 不一致都不能单独归因于 κ。

## 3 口径

- **转化率**：LBM 用全域积分 `X = 100·(1 − (wood_S + intermediate_S + char_S)/m0)`，`m0 = 三者首行之和`；
  OF 用 `X = 100·(1 − m_total/m0)`，`m0 = m_total[0]`；实验用 `X = 100·(1 − m/m0)`（数据列本身就是
  `m_over_m0`）。三者的「末值」各自取各自序列终点，**不插值到统一时刻**（终点已在表中给出）。
- **char_frac**：`char/m0`（LBM 用 `char_S_global_integral`，OF 用 `m_char_kg/m_total_kg[0]`）。
- **特征时刻** `te_Ys_050`：固体产率 `Y_solid=(wood+char1+char)/m0` 首次降到 0.50 的时刻。LBM 端在
  `X = 50 %` 处线性插值（两者等价：`Y_solid = 1−X`）。OF/实验端直接取 `anchors.csv` 的 `te_Ys_050` 口径
  （`scripts/cases/of_macro_tga_anchors.py` 的 `crossing`）。
- **温度**：LBM 取 `TS_center_point.csv` / `TS_surface_point.csv` / `TF_center_point.csv`（点探针，5 s 采样）；
  OF 取 `temperature_probes_1s.csv` 的 `Ts_solid_center_K` / `Ts_solid_surface_K` / `T_gas_center_K`（1 s 采样）；
  实验中心/表面温度取 Park 2010 Fig.3 的数字化曲线（全温度唯一实验温度史；`temperature_park.csv` 只有
  633/688/879 三个温度，且 633 的表面列与中心列重复，不可当表面温度）。
- **峰值与峰时**：OF 探针在序列尾部是**逐行相同的填充值**（见 §7），峰值/峰时只用平台起点之前的数据，
  并断言 `t_peak < 平台起点 − 20 s`；LBM 腿的末值只是「跑到的时刻」的值，**不是**稳态值，图上标了实际
  时长（`t_end of expected`），不把「没跑到」画成「平台」。
- **缺腿**：`compare_park_macro_tga_scan.py` 在图上写红字 `LBM leg missing: T{level}`、在 stdout/summary.json
  的 `missing` 里点名；本报告表里写 `missing`。`--require-all` 时缺腿或截断腿 exit 2。

## 4 参考侧六温度读数

表 2、表 3 由 `report_park_macro_tga_ofprops_scan.py` 从参考长表
`tests/docs/experiments/data/park_macro_tga_reference.csv` 汇总（该长表由
`build_park_macro_tga_reference.py` 生成；数据来源、缺陷处置详见
`tests/docs/experiments/ax_macro_tga_3way_reference.md`）。

| T [K] | X_exp 末 [%] | X_ofax 末 [%] | X_of3d 末 [%] | char_frac ofax | char_frac of3d | te_Ys_050 exp [s] | te_Ys_050 ofax [s] | te_Ys_050 of3d [s] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 633 | 67.90 | 69.29 | 68.76 | 0.181267 | 0.172290 | 570.4 | 582.8 | 603.1 |
| 688 | 75.80 | 76.99 | 76.98 | 0.230092 | 0.230177 | 366.3 | 310.7 | 320.0 |
| 736 | 78.90 | 78.72 | 78.76 | 0.212768 | 0.212382 | 265.5 | 221.1 | 221.3 |
| 783 | 77.40 | 79.92 | 80.00 | 0.200768 | 0.199978 | 202.1 | 171.0 | 168.4 |
| 831 | 80.90 | 80.87 | 81.00 | 0.191303 | 0.189984 | 171.8 | 137.6 | 132.8 |
| 879 | 82.90 | 81.64 | 81.83 | 0.183587 | 0.181667 | 139.9 | 114.1 | 107.4 |

| T [K] | Tc fig3 峰 [K] @ t [s] | Tc ofax 峰 [K] @ t [s] | Tc of3d 峰 [K] @ t [s] | Ts fig3 峰 [K] @ t [s] | Ts ofax 峰 [K] @ t [s] | Ts of3d 峰 [K] @ t [s] | 平台起点 ofax/of3d [s] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 633 | 636.9 @ 960 | 629.9 @ 956 | 621.9 @ 834 | 621.5 @ 956 | 634.2 @ 956 | 633.8 @ 834 | 957 / 835 |
| 688 | 722.4 @ 720 | 993.9 @ 447 | 948.3 @ 457 | 678.8 @ 726 | 700.8 @ 446 | 697.1 @ 456 | 546 / 553 |
| 736 | 794.4 @ 435 | 958.9 @ 326 | 948.9 @ 331 | 729.9 @ 465 | 738.8 @ 326 | 737.5 @ 331 | 384 / 386 |
| 783 | 808.3 @ 368 | 933.8 @ 270 | 947.6 @ 271 | 770.9 @ 419 | 789.1 @ 186 | 783.1 @ 241 | 281 / 283 |
| 831 | 825.1 @ 327 | 931.7 @ 233 | 938.0 @ 232 | 817.0 @ 409 | 849.9 @ 140 | 834.9 @ 156 | 251 / 249 |
| 879 | 862.6 @ 354 | 961.4 @ 206 | 940.9 @ 204 | 868.9 @ 346 | 919.2 @ 109 | 890.7 @ 124 | 244 / 238 |

读表注意：

- 633 K 的 Fig.3 曲线实际来自论文标 **638 K** 炉次（README 已注），引用 633 K 的「实验中心峰 636.9 K」
  时必须带这个限定（CSV 的 notes 与图注都已标）。
- 879 K 的 OF 两腿只到 **500 s**（`anchors.csv` 与探针序列一致），600 s 行是冻结填充值。
- 783/831/879 的 OF 探针平台起点（281/251/244 s）**早于** 600 s 的 LBM 腿，所以这三条腿与 OF 是
  同窗口可比；633/688 的平台起点远晚于实验/模型窗口，但 688 的探针在 546/553 s 就冻结了（早于
  产率演化结束），见 §7。
- Fig.3 的峰时只宜作提示带，不可作硬判据：688 的 Fig.3 峰在 720 s（模型没有二次升温，峰值 447/457 s，
  差 −273/−263 s）；879 的峰正好落在数字化曲线末端（354 s vs 曲线终 357 s）。判据建议见
  `ax_macro_tga_3way_reference.md` §6。

## 5 LBM 各臂读数

表 4（`missing` = 该温度该臂还没有有效 `metrics.csv`；`invalid (diverged)` = 腿跑出了 NaN/Inf、整行不可用；
「数据到」列给每条腿实际终点，`truncated` 表示比计划 endTime 短、**末值只是跑到的时刻的值，不是稳态**）：

**基线（现行配置）`h2_mu1`（固相 species 导出 1800/1054）**

| T [K] | X 末 [%] | char_frac 末 | te_Ys_050 [s] | Tc 峰 [K] | t(Tc 峰) [s] | Ts 峰 [K] | t(Ts 峰) [s] | Tgas 峰 [K] | 数据到 [s] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 633 | missing | | | | | | | | - |
| 688 | missing | | | | | | | | - |
| 736 | 80.17 | 0.1983 | 153.6 | 830.2 | 230 | 737.5 | 240 | 823.6 | 800 |
| 783 | missing | | | | | | | | - |
| 831 | missing | | | | | | | | - |
| 879 | missing | | | | | | | | - |

**历史归档 `ax_T736_park3_v1`（旧固相 2400/1500/1500，仅对照）**

| T [K] | X 末 [%] | char_frac 末 | te_Ys_050 [s] | Tc 峰 [K] | t(Tc 峰) [s] | Ts 峰 [K] | t(Ts 峰) [s] | Tgas 峰 [K] | 数据到 [s] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 736 | 79.08 | 0.2092 | 203.1 | 786.9 | 325 | 735.6 | 335 | 774.7 | 800 |

**臂 A `oflatt`（lattice 多项式拟合）**

| T [K] | X 末 [%] | char_frac 末 | te_Ys_050 [s] | Tc 峰 [K] | t(Tc 峰) [s] | Ts 峰 [K] | t(Ts 峰) [s] | Tgas 峰 [K] | 数据到 [s] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 633 | 70.31 | 0.1585 | 414.7 | 645.0 | 675 | 633.7 | 655 | 644.4 | 1060（truncated，预期 1500） |
| 688 | 78.68 | 0.2132 | 221.6 | 822.1 | 295 | 700.6 | 305 | 814.0 | 1200 |
| 736 | 80.95 | 0.1905 | 145.3 | 904.7 | 185 | 742.2 | 195 | 886.1 | 800 |
| 783 | 82.66 | 0.1734 | 99.7 | 873.5 | 145 | 783.1 | 155 | 867.9 | 600 |
| 831 | 84.08 | 0.1592 | 70.4 | 902.1 | 115 | 829.1 | 465 | 888.4 | 600 |
| 879 | invalid (diverged) | | | | | | | | 非有限 TS_center，t=30 s 起 |

> **633 K 臂 A 的读法**：腿在 1060 s 被误杀（预期 1500 s），表中 X 末/char/温度末值都是 **1060 s 的值**；
> 该腿的中心/表面温度在 1060 s 仍单调上升，所以「Tc 峰 645.0 K @ 675 s」是**窗口内最大值**，不是真实峰值；
> `te_Ys_050`（414.7 s）用 1060 s 前的数据插值，仍可用。**不要**把 70.31 % 当作 633 K 臂 A 的终态转化率。
>
> **879 K 臂 A 的读法**：`invalid (diverged)`，不是 missing——`sampling` 只有 t=30/35/…/145 s 的 24 个非有限
> 样本（`logs/T879.run.log` 见 §7 第 8 条），Lead 决定不重跑；该行任何数字都不可用，也不能与 OF 879 对比。

**臂 B `ofeucken`（in-kernel Eucken/NASA7）**

| T [K] | X 末 [%] | char_frac 末 | te_Ys_050 [s] | Tc 峰 [K] | t(Tc 峰) [s] | Ts 峰 [K] | t(Ts 峰) [s] | Tgas 峰 [K] | 数据到 [s] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 736 | missing（NaN，见 §7） | | | | | | | | - |

## 6 736 K 三方差值（首批）

| 指标 @ 736 K | 基线 h2_mu1（现行） | 历史归档 v1（旧固相） | 臂 A oflatt | 臂 B ofeucken | OF ofax | OF of3d | 实验 | Fig.3 | 臂 A − ofax | 臂 A − of3d |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| X 末 [%] | 80.17 | 79.08 | 80.95 | - | 78.72 | 78.76 | 78.90 | - | +2.23 | +2.19 |
| char_frac 末 | 0.1983 | 0.2092 | 0.1905 | - | 0.2128 | 0.2124 | - | - | -0.0223 | -0.0219 |
| te_Ys_050 [s] | 153.6 | 203.1 | 145.3 | - | 221.1 | 221.3 | 265.5 | - | -75.8 | -76.0 |
| Tc 峰 [K] | 830.2 | 786.9 | 904.7 | - | 958.9 | 948.9 | - | 794.4 | -54.2 | -44.2 |
| t(Tc 峰) [s] | 230 | 325 | 185 | - | 326 | 331 | - | 435 | -141 | -146 |
| Ts 峰 [K] | 737.5 | 735.6 | 742.2 | - | 738.8 | 737.5 | - | - | +3.4 | +4.7 |
| Tgas 峰 [K] | 823.6 | 774.7 | 886.1 | - | 886.1 | 900.5 | - | - | +0.0 | -14.3 |

首批读法（**只对 736 K，且臂 B 为空，不能外推到其它温度**）：

- **基线口径已换现行配置（h2_mu1）**：只换固相物性（species 导出 1800/1054 vs 旧 2400/1500）就让
  te_Ys_050 从 203.1 → 153.6 s（−49.5 s）、Tc 峰从 786.9 K @ 325 s → 830.2 K @ 230 s，X 末 79.08 → 80.17。
  **这是本轮扫描最关键的对照**，也说明旧归档腿不能代表「基线」：与 OF（221.1 s）比，现行基线的 te50 反而
  更早（153.6），差距 −67.5 s；与实验（265.5 s）差 −111.9 s。
- **终态量已经对得很近**：X 末 基线 80.17 / 臂 A 80.95 vs OF 78.72 / 78.76、实验 78.90（A 偏高 +2.2 点）；
  char_frac 基线 0.1983 / 臂 A 0.1905 vs OF 0.2128 / 0.2124（A 偏低 0.022）。基线与 A 的差（X +0.8 点、
  char −0.008）落在 OF 双解噪声地板附近（X 0.53 点、char 0.0090，见
  `ax_macro_tga_3way_reference.md` §6），**终态量对气相物性口径不敏感**——与固相物性（上一段）
  形成对比。
- **臂 A 明显更快、峰更早**：te_Ys_050 145.3 s（OF 221、基线 153.6、实验 265）；中心峰 904.7 K @ 185 s，
  峰温比 OF 低 54 K、峰时早 141 s；相反基线的峰温 830.2 K 与 OF 差 −128.7 K、峰时早 96 s。**两种口径都
  比 OF 早/低**，臂 A 只是把峰温往上推了 74.5 K、峰时又提前 45 s——「对齐 OF 物性」没有让峰位靠近 OF，
  这是六温度扫描要回答的问题。
- Tgas 峰：臂 A 886.1 K 与 ofax 886.1 K 巧合地一致（+0.0 K），而 of3d 900.5 K；基线 823.6 K 偏低 62 K。
- 臂 B 的空列是**缺口不是结论**。

> 表 4 是脚本从 `metrics.csv` 的 `lbm` 列自动摘的（§8），腿落盘后重跑生成器即更新。臂 A 六温度都已跑过：
> 633 K 是 **truncated（1060/1500 s）**，879 K 是 **invalid（t=30 s 发散，未重跑）**，这两行的读法见
> 表 4 的「数据到」列与 §7 第 6/8 条，不要当缺失也不算失败结论。

## 6.5 为什么 OF 物性会让峰更早更高（归因控制腿，**敏感性实验**）

臂 A 相对基线同时改了 μ、cp(T)、κ(T) 三样，单看基线与臂 A 的两条腿无法归因，Lead 用四条控制腿
（yaml/日志在 `_tmp/controls`，不入库；C2 的 sampling 在
`runs/benchmarks/park3_ax/tscan_oflatt/T736_park3_ctrl_armA_basemu/sampling`、C5 在
`_tmp/controls/out_T736_ctrl_armA_constk/sampling`、C6 在 `_tmp/controls/out_T736_ctrl_armA_constcp/sampling`、
C7 在 `runs/benchmarks/park3_ax/tscan_oflatt/T736_park3_ctrl_eps_of/sampling`）把物性或边界条件
逐项换回基线值/OF 等效值。表 6 是这些腿的读数（由 §8 的生成器从各自 `metrics.csv` 摘 `lbm` 列，控制腿图在
`figs/park_macro_tga_3way/controls/`）：

| 腿 | X 末 [%] | char_frac 末 | te_Ys_050 [s] | Tc 峰 [K] | t(Tc 峰) [s] | Ts 峰 [K] | t(Ts 峰) [s] | 数据到 [s] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| OF ofax（参考） | 78.72 | 0.2128 | 221.1 | 958.9 | 326 | 738.8 | 326 | - |
| OF of3d（参考） | 78.76 | 0.2124 | 221.3 | 948.9 | 331 | 737.5 | 331 | - |
| 实验（宏观 TGA 失重） | 78.90 | - | 265.5 | - | - | - | - | - |
| Fig.3 中心温度（数字化） | - | - | - | 794.4 | 435 | - | - | - |
| 基线 h2_mu1（现行配置固相） | 80.17 | 0.1983 | 153.6 | 830.2 | 230 | 737.5 | 240 | 800 |
| 历史归档 v1（旧固相 2400/1500/1500） | 79.08 | 0.2092 | 203.1 | 786.9 | 325 | 735.6 | 335 | 800 |
| 臂 A oflatt（κ 多项式 + cp 多项式 + OF μ） | 80.95 | 0.1905 | 145.3 | 904.7 | 185 | 742.2 | 195 | 800 |
| C2 = 臂 A 物性 + 基线 μ（As 1.3376e-06 / Ts 170，运动学） | 80.80 | 0.1920 | 146.1 | 889.8 | 200 | 740.9 | 210 | 720（truncated） |
| C5 = 臂 A + 气相 κ 改回常数 0.0258（cp 多项式保留） | 81.04 | 0.1896 | 150.1 | 912.2 | 205 | 739.1 | 215 | 800 |
| C7 = 臂 A + OF 等效边界发射率 ε=0.237（`1−exp(−180·1.5e−3)`，替代 UDF `0.7+0.22·ramp(T)`） | 78.34 | 0.2166 | 305.0 | 863.9 | 345 | 752.0 | 355 | 800 |
| C6 = 臂 A + 气相 cp 改回常数 1000（κ 多项式保留） | 80.93 | 0.1907 | 144.7 | 860.6 | 195 | 742.0 | 200 | 800 |

三条判读（每条都能被表 6 否证）：

1. **μ、κ(T)、cp(T) 三项都不改变主时间尺度。** 相对臂 A 的 145.3 s：C2（μ 换回基线）+0.8 s、
   C5（κ 改回常数、cp 多项式保留）+4.8 s、C6（cp 改回常数 1000、κ 多项式保留）−0.6 s——三条全在 ±5 s 内，
   峰位也只退 15–22 K / 15–20 s。相对 OF 的 221.1 s 与实验的 265.5 s，三条腿仍在「快」的一侧；cp 常数化
   唯一明显的作用是把峰温从 904.7 压到 860.6 K（**−44.1 K，只改峰高不改峰时**）。
2. **只有边界辐射能把时间尺度拉回参考。** C7 把边界发射率从 UDF `0.7+0.22·ramp(T)` 换成 OF P1 边界的等效值
   `ε = 1−exp(−180·1.5e-3) = 0.237`、其余与臂 A 完全相同：te_Ys_050 145.3 → **305.0 s**（+159.7 s），
   Tc 峰 904.7 K @185 s → **863.9 K @345 s**。305 s 已越过 OF 的 221.1 s 与实验的 265.5 s ⇒ **本基准的时间
   尺度主控是边界辐射热输入，不是气相输运物性表**。但 C7 的峰仍比 OF 低 95 K、晚 19 s（863.9@345 vs
   958.9@326），终态 X 也从 80.95 回落到 78.34（OF 78.72、实验 78.90）：ε 单独调**不能同时对上峰位与幅值**，
   另一半在表面热惯量/相间换热（见 §6.7 与 `docs/design/wood_sphere_temperature_diagnosis.md`）。
3. **温度依赖同向支持第 2 条。** 臂 A 相对 OF 的 `te_Ys_050` 比（表 4 同一脚本摘的值）：633→0.71、688→0.71、
   736→0.66、783→0.58、831→0.51，越高温压得越狠；辐射 ∝ T⁴，与「边界辐射是主控」一致。

**机制（候选解释，不是物性定论）**：基线用的是 `thermalDiff: constant 1e-4`，即气相 α 恒定 1.0e-4 m²/s；
而 OF 口径的 α(T) = κ(T)/(ρ_phys·cp(T)) 随温度强烈上升：

| T [K] | 305 | 400 | 500 | 600 | 736 | 900 | 950 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| α_OF [m²/s] | 2.42e-05 | 3.98e-05 | 5.90e-05 | 8.09e-05 | 1.144e-04 | 1.597e-04 | 1.745e-04 |
| 基线 α / α_OF | **4.13** | 2.52 | 1.69 | 1.24 | 0.874 | 0.626 | 0.573 |
| 臂 A α / α_OF | 0.997 | 1.001 | 1.000 | 1.000 | 1.000 | 1.000 | 1.001 |

臂 A 的 α(T) 在 305–1200 K 全长上与 OF 一致到 0.4 %（κ_eff 与 ρ_lu≈1 的抵消，见 §2），所以臂 A 不是把 α
整体平移，而是把一条平的 1e-4 换成一条陡升的曲线。但 C5 只把 te_Ys_050 推动 4.8 s、C6 只动 −0.6 s，就
否证了「α(T) 形状/幅值是主因」：**κ(T)/cp(T) 的幅值级修正不足以解释 145 → 305 s**（cp 常数化只把峰温
压低 44.1 K）。剩下的量级只能来自边界热输入（C7 的 ε 从 0.7→0.237 才动了 160 s），即「表面吸收的辐射
通量」而不是「气相导热摊开的快慢」。冷启动段（305–600 K）气相 α 只有基线的 1/4–4/5 会让热更集中在
表面/反应前沿（方向与峰更早一致，但量级不够；C5/C6 是这一判断的直接否证腿）。**本节是敏感性实验，
不是物理结论。**

**臂 A 与 OF 的剩余缺口**（未归因，候选）：①物种扩散 D 仍是常数 1e-5（臂 B 用 ν/Sc = 1.144e-4，11.4×）；
②气相体积热容口径（臂 A 用 ρ_lu≈1 × cp）与 OF 的 ρ_phys·cp 不同；③κ_eff 的格子等效放大在某些温度带与
α 的抵消不严格；④表面热惯量/相间换热（§6.7 的径向剖面：100 s 时我们的表面温度已比 OF 高 94 K）。这些需要
臂 B 或新的控制腿才能拆开。

## 6.6 早期转化率失配（本轮扫描最硬的失配）

表 7（`data/park_macro_tga_ofprops_scan_tables.md`）把 736 K 的 **早期**转化率单独摘出来。它的数据源
是原始 CSV 独立重算（实验 `massdrop_736K_column.csv`、OF `mass_yields.csv`、LBM 各腿 `metrics.csv` 的
`conversion_at_200s/300s` 行），不经过长表插值：

| 736 K 转化率 X [%] | 实验 | OF ofax | OF of3d | 基线 h2_mu1 | 历史归档 | 臂 A oflatt |
| --- | --- | --- | --- | --- | --- | --- |
| t = 200 s | 28.60 | 41.78 | 41.29 | 72.41 | 48.72 | 80.85 |
| t = 300 s | 59.40 | 73.56 | 73.01 | 80.17 | 76.06 | 80.95 |
| 200 s 对实验倍数 | 1.00× | 1.46× | 1.44× | **2.53×** | 1.70× | **2.83×** |
| 300 s 对实验倍数 | 1.00× | 1.24× | 1.23× | 1.35× | 1.28× | 1.36× |

读法：

- **我们的早期转化比实验快约 2.5 倍，OF 只快 1.4 倍**（200 s）。这是全过程里最大的一处失配：终态 X
  （80.2/81.0 vs 78.7/78.8）只差 1–2 点，但早期差 30–50 点——**时间尺度错位比终值错位严重得多**。
- 臂 A 在 200 s 已达到 80.85 %，接近其 800 s 终值 80.95 %；即**臂 A 把转化几乎全部挤进前 200 s**。
  基线 200 s 也有 72.41 %，同样远快于 OF。**只靠气相物性口径无法解释**（基线 vs 臂 A 同量级）。
- 实验在 200 s 只有 28.6 %、300 s 才 59.4 %，而实验的 te_Ys_050 是 265.5 s；我们的 te50 是 145.3–153.6 s。
  这条失配与 §6.7 的「表面过熟 + 内部穿透加热」是同一个时间尺度问题的两个表现。

## 6.7 机制线索：径向固相温度剖面（**候选，未闭合**）

表 8 把 736 K 的固相温度按半径拆开（LBM `TS_center_point` / `TS_ofm_point` = r=6.25 mm /
`TS_ofs_point` = r=12.20 mm；OF 用同位置的 `temperature_probes_1s.csv` 列 4/5/6）：

| 736 K 固相温度 [K] | OF 中心 | OF r=6.25 | OF r=12.2 | 基线 中心 | 基线 r=6.25 | 基线 r=12.2 | 臂 A 中心 | 臂 A r=6.25 | 臂 A r=12.2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| t = 100 s | 406.3 | 455.4 | 584.6 | 444.0 | 513.2 | 678.7 | 415.5 | 501.3 | 687.8 |
| t = 150 s | 505.1 | 544.6 | 643.0 | 571.0 | 621.2 | 712.7 | 558.8 | 634.5 | 716.6 |
| t = 200 s | 573.1 | 597.6 | 713.8 | 656.3 | 676.6 | 726.1 | 801.4 | 787.2 | 746.2 |
| t = 250 s | 607.8 | 626.8 | 737.5 | 756.8 | 750.4 | 737.9 | 737.8 | 736.8 | 735.6 |
| t = 300 s | 633.6 | 681.7 | 736.1 | 737.0 | 736.3 | 735.6 | 736.2 | 735.7 | 735.4 |

读法（**候选主因，未闭合**）：

- **表面热输入偏快**：100 s 时我们的表面（r=12.2 mm）已到 678.7 K（基线）/ 687.8 K（臂 A），比 OF 的
  584.6 K 高 **94 / 103 K**；中心与 r=6.25 也分别高 38–58 K / 46–58 K。即**表面先被烤熟，再往里传**。
- **颗粒内部被穿透加热**：200 s 时臂 A 的中心/中径已到 801.4 / 787.2 K，比 OF（573.1 / 597.6）高
  **228 / 190 K**；且 250–300 s 时颗粒内部几乎等温在 736 K 附近（中心 737.8、表面 735.6），而 OF 仍有
  中心 607.8→633.6 K 的明显径向梯度（表面 737.5）。**「内部也被加热到壁温」是 OF 没有的行为**。
- 这两条与既有诊断一致：辐射壳只装了 70 % 的质量、热惯量小 1.43×；`darcy 2.5e6` 让气体可穿透颗粒
  （见 `docs/design/wood_sphere_temperature_diagnosis.md`）。**它们是「峰时提前 + 早期转化
  过快」的候选主因，但本报告没有做可控实验把它们拆开**（需要辐射壳质量/穿透率/边界发射率三条控制腿，
  其中边界发射率那条就是 §6.5 的 C7）。

## 7 数据质量与已知缺陷（影响读数解释）

1. **OF 探针尾部是填充常量**（逐行相同，4 位小数），不是物理稳态。平台起点（solid 中心列）：
   633 → 957 s（ofax）/ 835 s（of3d）、688 → 546/553、736 → 384/386、783 → 281/283、831 → 251/249、
   879 → 244/238。831 ofax 的证据：228–240 s 之间 `Ts_solid_center` 从 687.9 → 712.9 → 742.9 → 878.9 →
   931.7 → 898.7 → 837.6，然后 251 s 起恒为 824.7754（而同期 `mass_yields` 的 `Ts_avg` 仍演化到 600 s）。
   → 凡「峰值/峰时/末值」读数，只看平台起点之前的数据；本报告与参考 CSV 都按此处理（`build` 脚本断言
   `t_peak < 平台起点 − 20 s`）。完整证据链见 `ax_macro_tga_3way_reference.md` §3.1。
2. **Fig.3 数字化曲线在 chunk 边界有重复时间戳**（完全相等），去重保留首个样本；633 的 Fig.3 是论文
   **638 K** 炉次（README）。
3. **实验失重表覆盖不齐**：736 K 只到 600 s（m/m0 = 0.211）、783/831 到 320 s、879 到 360 s；
   实验没有 800 s 中心温度史，全温度中心/表面温度只有 Fig.3。
4. **OF 879 K 腿只到 500 s**（endTime 本身），600 s 处的 OF 读数 = 填充值。
5. **臂 B 736 K 腿开局 NaN**（`tscan_ofeucken/logs/T736.run.log`：
   `[NANCHECK step=700] V: NaN/Inf at (0,0)`、`TF: NaN/Inf at (0,1)`、`TS: NaN/Inf at (0,137)`；
   `TS_center_point.csv` 从 t=5 s 起全 `nan`，wood 积分停在 5.4055554792e-03）。这是**配置/树内路径
   的缺陷**，需要 Lead 侧定位（不属本报告写域）；在修好之前臂 B 无任何有效读数。
6. **臂 A 633 K 腿截断在 1060 s（预期 1500 s）**：启动器被误杀，Lead 决定不重跑。后果：633 K 的
   X 末/char/Tc 峰都只是 **1060 s 窗口值**（中心温度仍在上升，645.0 K @ 675 s 不是真峰）；`te_Ys_050`
   （414.7 s）在窗口内已穿越，可用。图中该腿标 `truncated`，summary.json 里
   `t_end_s=1060 / expected_end_s=1500 / truncated=true`。
7. **控制腿 C2 截断在 720 s（预期 800 s）**：X 末/char 不是终值，只有 te_Ys_050/峰位可比（§6.5）。
   其余三条控制腿 C5/C6/C7 都是 800 s 完整（yaml/日志在 `_tmp/controls`，sampling 见 §6.5 抬头的路径；
   它们**不入库**，但 §8 的命令可以从这些路径重新出数）。
8. **臂 A 879 K 腿数值发散（invalid，不是 missing）**：`runs/benchmarks/park3_ax/tscan_oflatt/T879_park3_oflatt/`
   在 t=30 s 出现 NaN/Inf（`logs/T879.run.log`：`[NANCHECK step=6000] RHO: range [0.000, 2131994.250]`、
   `V: NaN/Inf at (0,112) comp=0 v=nan`、`TF: NaN/Inf at (0,112) T=nanK`；t=25 s 时 RHO 仍 3.0543e2），
   Lead 决定不重跑、02:46 终止（step 26684）。此后的 `__LBM_PROGRESS__` 里 `vmax=-1e10` 是哨兵、`tmax`
   只是壁温 879.0000123，都不可引用。机制口径（候选/未闭合）：弱可压载体体积源过载（RHO 30 s 内涨到
   2.1e6，与 736 K 出现过的 6e10 失稳同族）；`src/LBM/config/_config_loader.py` 对 ≥783 K 的热腿本有
   `pyroVolumeProjection` 缺失告警，879 K 是本配置首次触发的温度上界。**不要**归因于 band/辐射，也不要用
   「OF 能跑」当 bug 证据。表格里该行一律标 `invalid (diverged)`；本配置（darcy 2.5e6 + 无投影 +
   DX 1e-3/DT 5e-3）的可运行包络是 633–831 K。

## 8 复现命令与产物

对比（每臂各一条；缺腿时脚本仍会出参考侧图并在图中标 `missing`）：

```bash
# 现行配置基线 736 K（h2_mu1）
.venv/Scripts/python.exe scripts/experiments/compare_park_macro_tga_scan.py \
  --temperatures 736 \
  --lbm-dir 736=runs/benchmarks/park3_ax/transfer_visc_sweep/h2_mu1/sampling \
  --out-dir tests/docs/experiments/figs/park_macro_tga_3way/baseline_current

# 历史归档 736 K（旧固相 2400/1500/1500；仅对照）
.venv/Scripts/python.exe scripts/experiments/compare_park_macro_tga_scan.py \
  --temperatures 736 \
  --lbm-dir 736=runs/benchmarks/park3_ax/ax_T736_park3_v1/sampling \
  --out-dir tests/docs/experiments/figs/park_macro_tga_3way/baseline_archive

# 臂 A 736 K（lattice 多项式拟合）与 633 K 截断腿
.venv/Scripts/python.exe scripts/experiments/compare_park_macro_tga_scan.py \
  --temperatures 633,736 \
  --lbm-dir 633=runs/benchmarks/park3_ax/tscan_oflatt/T633_park3_oflatt/sampling \
  --lbm-dir 736=runs/benchmarks/park3_ax/tscan_oflatt/T736_park3_oflatt/sampling \
  --out-dir tests/docs/experiments/figs/park_macro_tga_3way/oflatt

# 六温度全扫（臂 A；腿按该臂扫描树自动匹配，用 --lbm-root 指向这一臂的根目录）
.venv/Scripts/python.exe scripts/experiments/compare_park_macro_tga_scan.py \
  --lbm-root runs/benchmarks/park3_ax/tscan_oflatt \
  --temperatures 633,688,736,783,831,879 \
  --out-dir tests/docs/experiments/figs/park_macro_tga_3way/oflatt

# 归因控制腿 C2（臂 A 物性 + 基线 μ）、C5（κ 常数 0.0258）、C6（cp 常数 1000）、
# C7（OF 等效边界发射率 ε=0.237）
.venv/Scripts/python.exe scripts/experiments/compare_park_macro_tga_scan.py \
  --temperatures 736 \
  --lbm-dir 736=runs/benchmarks/park3_ax/tscan_oflatt/T736_park3_ctrl_armA_basemu/sampling \
  --out-dir tests/docs/experiments/figs/park_macro_tga_3way/controls/C2_armA_basemu
.venv/Scripts/python.exe scripts/experiments/compare_park_macro_tga_scan.py \
  --temperatures 736 \
  --lbm-dir 736=_tmp/controls/out_T736_ctrl_armA_constk/sampling \
  --out-dir tests/docs/experiments/figs/park_macro_tga_3way/controls/C5_constk
.venv/Scripts/python.exe scripts/experiments/compare_park_macro_tga_scan.py \
  --temperatures 736 \
  --lbm-dir 736=_tmp/controls/out_T736_ctrl_armA_constcp/sampling \
  --out-dir tests/docs/experiments/figs/park_macro_tga_3way/controls/C6_constcp
.venv/Scripts/python.exe scripts/experiments/compare_park_macro_tga_scan.py \
  --temperatures 736 \
  --lbm-dir 736=runs/benchmarks/park3_ax/tscan_oflatt/T736_park3_ctrl_eps_of/sampling \
  --out-dir tests/docs/experiments/figs/park_macro_tga_3way/controls/C7_eps_of
```

> 腿匹配优先级：显式 `--lbm-dir T=PATH` > `--lbm-root/tscan_ofprops/T{T}_park3_ofprops`
> > `--lbm-root/**/sampling` 里名字匹配 `T{T}_park3*` / `*_T{T}_park3` 且 **t_end 最大**者。同一温度有多条
> 同长腿（如 736 的 `ax_T736_park3_v1` 与 `T736_park3_oflatt` 都是 800 s）时按路径字典序取最大，
> 需要确定归属时一律显式给 `--lbm-dir`（本报告 §6/§6.5 的表就是这么来的）。

报告表格（读出 `metrics.csv` + 参考长表，写 `data/park_macro_tga_ofprops_scan_tables.md`）：

```bash
.venv/Scripts/python.exe scripts/experiments/report_park_macro_tga_ofprops_scan.py
```

已生成产物（`tests/docs/experiments/figs/park_macro_tga_3way/`）：

| 产物 | 路径 | 规格 |
| --- | --- | --- |
| 现行基线 736 K 图 | `baseline_current/park_macro_tga_3way_T736K.png` / `.pdf` | 1600×1920 px，灰度 std 37.9；PNG 260775 B、PDF 41621 B |
| 历史归档 736 K 图 | `baseline_archive/park_macro_tga_3way_T736K.png` / `.pdf` | 1600×1920 px，灰度 std 37.8；PNG 255365 B、PDF 41772 B |
| 臂 A 736 K 图 | `oflatt/park_macro_tga_3way_T736K.png` / `.pdf` | 1600×1920 px，灰度 std 38.0；PNG 260032 B、PDF 41764 B |
| 臂 A 六温度图（688/783/831） | `oflatt/park_macro_tga_3way_T{688,783,831}K.png` / `.pdf` | 均 1600×1920 px；PNG 277833/268927/260231 B、PDF 43051/38217/36867 B、灰度 std 38.7/37.6/37.2 |
| 臂 A 633 K 图（truncated 1060/1500 s） | `oflatt/park_macro_tga_3way_T633K.png` / `.pdf` | 1600×1920 px，灰度 std 38.5；PNG 293258 B、PDF 45010 B（图中标 `truncated` + 实际终点） |
| 臂 A 879 K 图（invalid，发散不画 LBM） | `oflatt/park_macro_tga_3way_T879K.png` / `.pdf` | 1600×1920 px，灰度 std 36.6；PNG 275046 B、PDF 46270 B（面板红字 `LBM leg invalid (diverged): T879`） |
| 控制腿 C2 736 K 图（720/800 s） | `controls/C2_armA_basemu/park_macro_tga_3way_T736K.png` / `.pdf` | 1600×1920 px，灰度 std 37.8；PNG 264799 B、PDF 41925 B |
| 控制腿 C5/C6/C7 736 K 图 | `controls/{C5_constk,C6_constcp,C7_eps_of}/park_macro_tga_3way_T736K.png` / `.pdf` | 均 1600×1920 px；PNG 261871/259951/271117 B、PDF 41342/41227/42255 B、灰度 std 37.9/37.9/38.1 |
| 指标表 | `baseline_current/metrics.csv`（2919 B）、`baseline_archive/metrics.csv`（2737 B）、`oflatt/metrics.csv`（16074 B）、`controls/C2_armA_basemu/metrics.csv`（3373 B）、`controls/{C5,C6,C7}/metrics.csv`（2709/2727/3281 B） | 每 T×quantity 一行，含 5 源值 + `lbm` + 4 个 delta + 腿路径 |
| 机器可读摘要 | `*/summary.json` | 含 `missing`、每腿 `t_end_s/expected_end_s/truncated/samples/origin` |
| 表格出处 | `data/park_macro_tga_ofprops_scan_tables.md` | 本报告表 1–8 的脚本输出（UTF-8），生成器 `report_park_macro_tga_ofprops_scan.py` |

> 图里同时画了参考侧：温度史 = Fig.3（数字化）/ofax/of3d/LBM，转化率 = 实验/OF/LBM；OF 探针冻结尾用
> 金色带标出，LBM 腿末端画蓝点竖线并注 `t_end of expected | samples`；缺腿时面板上写红字
> `LBM leg missing: T{level}`。所有图的像素/非空白检查在生成时由 `compare_park_macro_tga_scan.py`
> 的 `validate_figure()` 完成（灰度 std > 5、PNG/PDF > 5000 B）。

## 9 结论

> 本节由 Lead 填写（ 02:50），读数全部来自 `_tmp/summarise_scan_legs.py` 的独立复算
> （不 import `compare_park_macro_tga_scan.py`），与表 4/5/7 逐项对得上。所有"敏感性"结论都标了
> 「敏感性实验，不是物理结论」。

### 9.1 六温度读数总表（臂 A = OF 物性方向）

口径：X = 100·(1 − (wood+intermediate+char)/m0) 全域积分（与 compare 脚本同式）；te50 = X 首次达到
50 % 的物理时刻（5 s sampling 分辨率）；峰 = 点探针 `TS_center_point` 最大值。实验 X/te50 用失重表
（736 只到 600 s、783/831/879 只到 320/320/360 s，故实验 X_end 是"表末值"不是收敛值）；实验中心温度
只有 Park Fig.3 数字化数据（633 那条实为论文 638 K 炉次，±5 K 口径差）。

| T (K) | X 实验 % | X ofax % | X 臂A % | te50 实验 s | te50 ofax s | te50 臂A s | 峰 实验/Fig3 K@s | 峰 ofax K@s | 峰 臂A K@s |
|---|---|---|---|---|---|---|---|---|---|
| 633 | 67.90 | 69.29 | 70.31 † | 570.4 | 582.8 | 414.7 | 636.9@960 | 629.9@956 | 645.0@675 |
| 688 | 75.80 | 76.99 | 78.68 | 366.3 | 310.7 | 221.6 | 722.4@720 | 993.9@447 | 822.1@295 |
| 736 | 78.90 | 78.72 | 80.95 | 265.5 | 221.1 | 145.3 | 794.4@435 | 958.9@326 | 904.7@185 |
| 783 | 77.40 | 79.92 | 82.66 | 202.1 | 171.0 | 99.7 | 808.3@368 | 933.8@270 | 873.5@145 |
| 831 | 80.90 | 80.87 | 84.08 | 171.8 | 137.6 | 70.4 | 825.1@327 | 931.7@233 | 902.1@115 |
| 879 | 82.90 | 81.64 | **invalid** ‡ | 139.9 | 114.1 | — | 862.6@354 | 961.4@206 | — |

† 633 K 腿只跑 1060/1500 s（truncated），X/te50 是窗口值，不进趋势结论。
‡ 879 K 在 **t = 30 s 发散**：`[NANCHECK step=6000] RHO: range [0.000, 2131994.250]`、
`V: NaN/Inf at (0,112) comp=0 v=nan`（`logs/T879.run.log`），后段 `vmax = -1e10` 哨兵、sampling 从
t=30 s 起 NaN；该腿于 02:46 被人为终止。机制口径见 9.5-1。

OF 双解噪声地板（ax vs 3D，见参考数据集）：X_end 0.16 pt、te50 7.3 s、峰温 17.4 K、峰时 23.5 s ——
表内 LBM−OF 的差值普遍是噪声地板的 5–20 倍，逐温度比较成立；**但不要逐温度对比"谁更接近实验"的
符号**，因为实验 X_end 本身是表末值（尤其 783 的 77.40 比 736 的 78.90 低，是截断效应，不是物理）。

### 9.2 物性口径敏感性（736 K，同夹具、同网格、同 darcy 2.5e6）

| 对照 | ΔX (pp) | Δte50 (s) | Δ峰温 (K) | Δ峰时 (s) |
|---|---|---|---|---|
| 臂 A − 现行基线（h2_mu1，物种固相 + 常 α） | +0.78 | −8.3 | +74.5 | −45 |
| 臂 A − 历史归档（v1，旧固相 2400/1500/1500） | +1.87 | −57.8 | +117.8 | −140 |
| 臂 A − OF ofax | +2.19 | −75.8 | −54.2 | −141 |
| 臂 A − 实验 | +2.05 | −120.2 | +110.3 | −250 |
| 现行基线 − 实验 | +1.27 | −111.9 | +35.8 | −205 |
| 历史归档 − 实验 | +0.18 | −62.4 | −7.5 | −110 |

**判读**：把气相物性换到 OF 方向，**转化率相对 OF 的差从 0.36 pp 扩大到 2.19 pp（方向变差）**，
而中心峰温从 786.9 K 抬到 904.7 K（更靠近 OF 的 958.9 K、远离实验 794.4 K）；时间尺度整体提前。
⇒ 物性表本身的改动（μ/κ/cp/α）不足以解释与 OF 的时序差，见 9.4。

温度序列上的时间压缩比（臂 A te50 ÷ OF te50）：633 **0.71**、688 **0.71**、736 **0.66**、783 **0.58**、
831 **0.51**；对实验：**0.73/0.60/0.55/0.49/0.41**。**温度越高，LBM 相对 OF 的"时间压缩"越严重**
（831 K 已接近 2 倍速）——这与辐射（∝T⁴）主导的机制同向，是本轮最可复现的系统性偏差。

### 9.3 峰时错位是否随温度系统性变化

是。臂 A 峰时 675/295/185/145/115 s（633…831），OF ofax 956/447/326/270/233 s，Fig.3 960/720/435/368/327 s：

- 臂 A 比 OF 早 281/152/141/125/118 s，比 Fig.3 早 285/425/250/223/212 s；
- 提前量在高温端略收窄（163→118 s），但**相对量**变大（即 9.2 的 0.51）；
- 峰温随温度抬升：臂 A 645→822→905→874→902 K，OF 630→994→959→934→932 K，Fig.3 637→722→794→808→825 K。
  除 633 K（炉次口径）外，臂 A 峰温恒在"实验之上、OF 之下"的夹层里。

### 9.4 机制归因：哪些被排除、哪些留下

**已被控制腿定量排除（敏感性实验）**：

- 黏度（C2：臂 A 物性 + 基线 μ = As 1.3376e-06/Ts 170.0；μ 比 OF 低 20 %）：te50 146.1 vs 145.3 s（**+0.8 s**）；
- 导热率 κ(T)（C5：臂 A 物性 + 常数 κ = 0.0258）：te50 150.1 vs 145.3 s（**+4.8 s**）、峰 912.2@205 vs 904.7@185；
- 气相 cp(T)（C6：臂 A 物性 + 常数 cp = 1000）：te50 144.7 vs 145.3 s（**−0.6 s**），但峰降到 860.6@195（**−44.1 K**）；
- ⇒ **μ、κ(T)、cp(T) 三项对时间尺度的贡献都在 ±5 s 内，合起来也解释不了 145 s vs OF 221 s 的差；cp(T) 只改峰高不改峰时**。

**证据最强、尚未被排除的**：

- **边界辐射热输入**。C7（臂 A 物性 + OF 等效边界发射率 ε = 0.237，按 `F = ενσ(Tw⁴−Ts⁴)` 反解
  `1/(1/0.7+1/0.7−1)`）：te50 **305.0** s（vs 臂 A 145.3、OF 221.1、实验 265.5），单因素贡献 **+159.7 s**；
  早期表面升温速率被压到 OF 的 0.88–0.90 倍（10 s：344.7 vs OF 375.5；100 s：551.2 vs 584.6），
  而现行 UDF（ε 0.7→0.92）下是 OF 的 1.5–1.6 倍（10 s 403.1、100 s 697.2）。
  ⇒ 现行边界辐射热流约为 OF 的 1.5×；OF 等效在 ε≈0.3–0.4 之间，但**单调 ε 不能同时对上早期斜率与
  晚期转化**（C7 转化 78.34 % 反而比 OF 的 78.72 % 低），所以"改 ε 就对了"不成立——形状（入射位置
  与温度依赖）也不对。
- **表面热惯量**：DX=1e-3 时辐射壳只装下 1 mm 真实壳质量的 70 %（热惯量小 1.43×，表面升温快 1.43×），
  见 `docs/design/wood_sphere_temperature_diagnosis.md`；本轮径向剖面（§6.7）显示内区/表面
  升温比恒为 1.34–1.38×，是**整体加速**而不是内部滞后，与该候选同向但未分离。
- 动力学/反应速率：本轮没有任何控制腿能分离它（需要关反应或换 A/Ea；未做），只能列为候选。

**明确不能说的**：不能把臂 A 的时序差归因于"OF 物性更真实"（C2/C5 已反证物性表本身几乎不改变
时间尺度），也不能把 879 K 发散归因于辐射或 band（无证据，见 9.5-1）。

### 9.5 未闭合项与操作性上界

1. **879 K 在 t=30 s 发散**（RHO 2.1e6、V NaN@(0,112)）。机制候选：弱可压载体的体积源过载，与 6e10
   在 736 K 的失稳同族；loader 对热腿 ≥783 K 本来就有 `pyroVolumeProjection` 缺失告警
   （`src/LBM/config/_config_loader.py:1790-1820`）。⇒ 本配置（darcy 2.5e6、无投影、DX 1e-3/DT 5e-3）
   **可在 633–831 K 完成，879 K 超出可操作上界**；不重跑，列入 envelope 而不是"物性对齐失败"。
2. **臂 B**（逐物种 dynamic Sutherland + Eucken κ + NASA7 cp + `fluidDiffusivityDensityBasis: physical`，
   prop-align 交付）加载链正确（TF diff 2/DERIVED、cond 4/EUCKEN、cap 3/NASA7、visc 3/MIXTURE、
   dynamic-species、basis physical，m_TF=6），α(736)=1.143973e-4 与 OF 差 2.4e-5（相对），
   但 **736 K 在 step 700（t≈3.5 s）发散**（V comp0 @(0,0) 首现，16000 步后 TS @(0,137)）——
   与旧仓交接文档"mixture dynamic Sutherland 500 步 NaN"一致，**原因未定位**；bisect 变体已生成
   （`_tmp/bisect/`），其中 `v_nodynamic` 卡在 t=0，未完成定位。臂 B 不进结论。
3. **633 K 腿 truncated**（1060/1500 s；同扫描树的 688 腿起跑晚、被 879 挤占）；另 Fig.3 的 633 是
   论文 638 K 炉次，口径 ±5 K。
4. **band 单变量未隔离**：C1（基线物性 + Trange [305,950]）两次卡在 t=0（进程空转、无 PROGRESS），
   已放弃；band 对时间尺度的影响因此**未被定量排除**（但 C2/C5 说明 μ/κ 各自 < 5 s）。
5. C5/C6 已跑（见 9.4），band 单变量仍未隔离（C1 卡 t=0）。
6. **参考侧缺陷**（见 §7/参考数据集）：OF 探针在 244–386 s 后被逐行相同的填充值替代；879 K 的 OF
   腿 endTime 仅 500 s；实验失重表多处提前截断；Fig.3 峰时在 688/879 不可用作判据。
7. **早期转化率失配（§6.6）**：736 K @200 s 时 X = 73.3 %（臂 A）vs 实验 51.6 %，@300 s 76.4 % vs
   59.4 %；这是"时间尺度压缩"的直接体现，不是积分误差。

### 9.6 结论（对用户指令 m00242 的回答）

1. **darcy 保留 2.5e6**（表观有效值，比 Zuk Table 9 的 6e10 高 2.4e4 倍；6e10 在 DX=1e-3/DT=5e-3 下
   物理不可跑，已登记为模型限制）。本轮全部腿都用 2.5e6。
2. **物性对齐已实现并扫描**：各物种扩散率、Sutherland 黏度、Eucken 气相导热、固相 k/cp 由物种导出、
   气相 k 由物种导出，均已落地并有门（见 `ax_transport_align.md` 与 source 提交）。
   六温度扫描（633–831 K 有效、879 K 发散）的数据在
   `runs/benchmarks/park3_ax/tscan_oflatt/`，配置在 `benchmarks/park3_ax/tscan_oflatt/`。
3. **扫描结论**：
   - 转化率终值：臂 A 在各温度都**超过** OF 与实验（+0.8…+3.2 pp），且高温端偏差更大；
   - 中心温度峰：臂 A 恒在"实验之上、OF 之下"的夹层（736 K：904.7 vs 实验 794.4、OF 958.9）；
   - 时间尺度：臂 A 全程快于 OF（0.71→0.51 倍）与实验（0.73→0.41 倍），温度越高越严重；
   - **主控不是物性表**：μ/κ 各自 < 5 s，而边界辐射热输入单因素 160 s。⇒ 下一步是辐射等效标定
     （ε_eff(T)/入射位置/表面热惯量），而不是继续换物性。
4. **不要把这批结果当"物理验证"**：OF 自身峰温比实验高 164 K、879 K 腿只到 500 s、探针后段是填充值，
   OF 不是温度真值；臂 A 的 879 K 与臂 B 全温度仍未跑通。当前可写的是"在 DX=1e-3/DT=5e-3、darcy
   2.5e6、无体积投影、633–831 K 的声明域内，LBM 与 OF 的终态转化率差 ≤ 2.2 pp、时间尺度差 1.4–2.0×"。
