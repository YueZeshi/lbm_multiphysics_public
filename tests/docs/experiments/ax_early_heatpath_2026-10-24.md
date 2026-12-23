# ax Park 木球：前期反应进度为什么慢（）

> 结论一句话：**慢的不是动力学，是颗粒表面的升温**。测到的分叉点在表面温度，而表面冷的直接原因是
> **辐射能量只落在固相壳层、落在气相的那一份是零**——OpenFOAM 的 P1 把吸收源同时投进气相能量方程与固相。

读数树：`develop`（工作树，HEAD `174bdf00` 之后未提交改动不涉及热路径），腿
`benchmarks/park3_ax/baseline_band/ax_T879_baseline_band.yaml`（band 沉积、ε=1、
`a_s=180 1/m`、`λ=1.5 mm`、darcy 6e10、DT 2.5e-3、DX 1e-3）。对照
`data/reference/park_macro_tga_of_v2606/of_ax_level879.csv` 与 `exp_level879.csv`。

## 1 分叉点：表面温度，不是动力学

| t [s] | m/m0 我们 / OF / 实验 | wood/wood0 我们 / OF | Ts_表面 我们 / OF / 实验 | Ts_中心 我们 / OF / 实验 |
|---|---|---|---|---|
| 25 | 0.953 / 0.962 / 0.971 | 0.943 / 0.949 | **387 / 668 / 638** | 305 / 306 / 313 |
| 50 | 0.908 / 0.845 / 0.906 | 0.886 / 0.803 | **458 / 805 / 717** | 324 / 331 / 348 |
| 100 | 0.752 / 0.608 / 0.670 | 0.685 / 0.493 | **574 / 907 / 786** | 438 / 472 / 444 |
| 150 | 0.483 / 0.424 / 0.462 | 0.343 / 0.256 | **643 / 908 / 826** | 557 / 574 / 529 |
| 200 | 0.234 / 0.281 / 0.296 | 0.058 / 0.084 | 832 / 897 / 852 | 633 / 610 / 622 |

- 25 s 之前我们甚至比 OF 快（m/m0 0.953 < 0.962），**50 s 起 OF 越过我们**：OF 的表面 50 s 已到
  805 K，我们只有 458 K。表面温度是先行指标，失重是滞后指标。
- 我们的表面在 150→200 s 之间从 643 K 跳到 832 K（延迟点火），中心随之过冲到 842 K（OF 656 K）
  ——这正是「前期慢、后期补涨」的形状，与表面被憋住一致。
- 动力学本身已排除：park M3 的 A/Ea/计量/ΔH 与 OF `solidReactions` 逐字一致（`docs/audit/ax_reaudit/`）。

## 2 换热系数不是瓶颈（已测，非推断）

同一时刻、同一位置的固/气温度（`runs/sampling_ax_T879_baseline_band/`）：

| t [s] | 10 | 25 | 50 | 100 | 150 |
|---|---|---|---|---|---|
| Ts_surface | 340 | 387 | 458 | 574 | 643 |
| Tf_surface | 346 | 393 | 461 | 573 | 628 |
| ΔT | 6 | 6 | 3 | −1 | −15 |

`h·SAV = 2.0 × 1e5 = 2e5 W/(m³·K)`，表面格固相容量 `cp·rhos ≈ 1.13e6 J/(m³·K)` ⇒ 松弛时间 ~1.3 s；
实测 ΔT 全程 1–15 K ⇒ **固气已经热平衡**。把 h 调大不会让表面更热（交换功率 `h·SAV·ΔT ≈ 3 W`，
而表面需要的是 20–40 W 量级）。所以瓶颈在「有多少能量来到表面」，不在「能量怎么从气相进固相」。

## 3 能量去哪了（t=50 s 实测）

- 颗粒储热：`Σ cp·rhos·(T−305)·V` 在 0→50 s 增加 **1494 J ⇒ 平均 30 W**。
- 辐射（`scripts/experiments/ax_rad_bench_879.py`）：`A_rad = 6.718 cm² = 0.33·4πR²`，
  `P_rad = 22 W`（早期）→ **14.3 W**（50 s）；同刻 `P_conv = −4.0 W`（固相已经在向气相倒热）。
- 表面壳层向内部导热：`4πR²·k_bulk·(dT/dr) ≈ 13 W`（r=12.5 mm 处 Ts=566 K，r=11.5 mm 处 532.6 K，
  `k_bulk = 0.2046 W/(m·K)`）。
- ⇒ 早期热量的三条腿是「辐射进壳层 ~22 W → 其中 ~13 W 立刻被导入冷芯 → 表面只剩个位数 W」，
  气相那条腿在 50 s 之后是**负**的。

球内气相温度剖面（t=50 s，z=150 mm 截面）也说明同一件事：固相 323 K（心）→566 K（表面），
球外 1 mm 气相 611.8 K，r=20 mm 754 K，壁面 879 K。**颗粒周围的冷边界层是结果**（气相被冷颗粒
持续抽热、只能靠气相导热从远处补；`α_g ≈ 1.5e-4 m²/s`、u=10 mm/s ⇒ 边界层厚度 ~17 mm）。

## 4 与 OpenFOAM 的结构性差别：辐射落在哪一相

- OF：气相能量方程里有辐射源项 ——
  `porousGasificationFoam/EEqn.H:41: + radiation->Sh(thermo, he)`；`heterogeneousP1` 另建
  `radiationSolidSh`（`heterogeneousP1.C:189`），并且其扩散系数用
  `1/(3(a + as·whereIs + borderAs·surfF))`（`heterogeneousP1.C:323`）——**边界吸收按表面面积场
  `surfF` 加权，且气/固两侧都有源**。
- 我们：`src/LBM/app.py::_border_layer_sv` 的掩码是 `shell = (s > 0) & (dist > 0) & (dist <= λ/dx)`，
  写的是 `TS_radiation_surface`（`app.py:95`）——**只有固相格拿到辐射热，同一个格子里的
  孔隙气相拿到的是 0**。气相在整个 band 里唯一的能量来源是固相通过 `h·SAV` 传给它。
- 量级后果：同样的瓦数，落在固相壳层（`C ≈ 1.13e6 J/(m³·K)`）还是先落在气相（`C ≈ 261 J/(m³·K)`），
  瞬态完全不同：落在气相 ⇒ 气相瞬间升温 ⇒ `ΔT(T_g−T_s)` 把热量以大通量推给固相、并沿表面横向
  铺开（气相导热），表面整体升温；落在固相壳层 ⇒ 局部热点立刻沿固相导进冷芯，表面涨不起来。
  这与实测吻合：我们的表面气相被固相拉到 461 K，OF 同一时刻是 766 K。

## 5 待验证 / 下一步

1. **把 band 吸收按相分配**（新增 `radiationProperties.depositionTarget: solid | mixture`，
   默认 `solid` 保持逐位不变）：`mixture` 时按格内 `1−solid`（气相体积分数）把 `ε·σ(S/V)(T⁴−T_s⁴)`
   拆给 `TF_dS`，其余给 `TS_dS`。879 K 单腿 A/B，判据：25/50/100 s 的 `Ts_surface` 与 `m/m0`
   是否向 OF/实验靠拢，同时 te50 与早期斜率两个判据不能反向恶化。
2. 判别腿 `ax_T879_hp_difphys`（`fluidDiffusivityDensityBasis: physical`，α_g ×2.575）与
   `ax_T879_hp_hx3`（`exchangeCoef` 2.0→6.0，预期 null）已生成在
   `benchmarks/park3_ax/heatpath_879/`；第一次跑因 GPU 4 路争用（13 min 不到 2000 步）
   被中止，等网格收敛腿结束后单独跑。
3. 探针口径提醒：`TS_surface` 采样点是球顶极点 `(r=0, z=162 mm)`，是本仓最冷的表面位置；
   同一时刻赤道面 r=12.5 mm 的固相是 566 K（比极点高 108 K）。与 OF 的 `T_solid_surface_K`
   对比时必须声明探针位置，否则会读成「我们冷 200 K」这种偏大的差。

## 6 复现

```text
.venv/Scripts/python.exe scripts/experiments/ax_gaspath_compare.py --level 879 --tag baseline_band
.venv/Scripts/python.exe scripts/experiments/ax_heatpath_probe.py --ckpt runs/ckpt_ax_T879_baseline_band --step 20000
.venv/Scripts/python.exe scripts/experiments/ax_rad_bench_879.py --ckpt runs/ckpt_ax_T879_baseline_band --dx 1e-3 --radius 0.0127
.venv/Scripts/python.exe scripts/experiments/ax_heatpath_leg_maker.py
```
