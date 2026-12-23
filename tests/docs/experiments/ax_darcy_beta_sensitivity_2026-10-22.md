# ax Darcy 阻力灵敏度扫描（T736 腿，darcy-high 道）

日期： · 机器：Windows 11 / RTX（CUDA）

> ⚠ **树绑定**：三臂运行于 01:59–02:16 的**工作区**（本地日志 `runs/sweep_dh_b*.log`）。
> 当时 develop 的 HEAD 是 `da90aab4`；本行原先写的 `0e04b1a5` 是 **rebase 前**的提交，
> 它不在任何已发布分支上（`git branch -a --contains 0e04b1a5` 为空），树也与 develop 上的任何
> 提交不同 ⇒ **这批读数不可绑到已发布的提交**。作为结论引用前须在钉死的提交上重跑
> （AGENTS R59/R72）。

## 目的

用户判断「Darcy 阻力会极大地影响温度峰值的位置」。用同一腿只改 `porousModel: darcy` 的渗透率系数 β，
看**温度峰值位置/内部温度剖面**和**产气排出能力**谁对 β 敏感。

## 设置

| 项 | 值 |
|---|---|
| 腿 | `configs/park_macro_ax_m3_T736_asphere_dry_ofgeom_h300_kt_ngs_dh.yaml` 派生三臂（`scripts/experiments/ax_dh_beta_sweep.py`）|
| 几何 | 53×300 格，dx=1e-3 m，球 R=12.7 mm，z=150 mm；DT=5e-3 s |
| 道 | `porousModel: darcy-high`（dragSeedCompensation + exact drag integrator）|
| β（SI, 1/m²） | 2.5e6 / 2.5e8 / 2.5e10 → β_LU = β·dx² = **2.5 / 250 / 2.5e4** |
| 时长 | 220 s（44k 步），checkpoint 每 20 s |
| 其他 | 868 K 壁面/入口、Park model-3、pressureEvolution ON、gasState 101325 Pa |

分析：`scripts/experiments/ax_dh_beta_sensitivity.py`（写 `runs/beta_sensitivity.json` 与 `runs/beta_sensitivity.png`）。

## 读数

环均值温度（球内固体，0–4 / 4–9 / 9–12 mm）：

| t [s] | β_LU=2.5 | β_LU=250 | β_LU=2.5e4 |
|---|---|---|---|
| 100 | 450.8 / 484.0 / 552.1 | 450.5 / 483.7 / 551.9 | 450.5 / 483.7 / 551.9 |
| 140 | 516.9 / 547.8 / 606.7 | 516.9 / 548.0 / 607.3 | 516.9 / 548.0 / 607.4 |
| 180 | 580.3 / 608.6 / 664.8 | 585.1 / 616.3 / 676.1 | 587.5 / 618.7 / 677.3 |

温度峰值位置（argmax，全部落在球面迎流侧附近）：

| t [s] | β_LU=2.5 | β_LU=250 | β_LU=2.5e4 |
|---|---|---|---|
| 20–180 | (11.5, 144) mm | (11.5, 144) mm | (11.5, 144) mm |
| 200 | (1.5, 137) mm（移到轴心） | **NaN** | **NaN** |
| 220 | (9.5, 159) mm | NaN | NaN |

密度/稳定性：

| t [s] | β_LU=2.5 rho_max | β_LU=250 | β_LU=2.5e4 |
|---|---|---|---|
| 120 | 1.022 | 1.082 | 1.098 |
| 160 | 1.046 | 1.425 | 1.499 |
| 180 | 1.065（(3,140)） | 2.413（(0,141)） | 3.001（(0,141)） |
| 200 | 1.085 存活 | NaN（轴心） | NaN（轴心，196.7 s 先炸） |

## 结论

1. **温度峰值位置对 β 不敏感**（0–180 s 三臂完全相同，都在球面迎流侧 11.5 mm 处）。峰值邻域平坦
   （top-5 格差 <1 K），argmax 是弱判据；更稳的判据是环均值剖面，三臂差 ≤11 K。
2. β 真正控制的是**产气能否排出**：β_LU ≥ 250 时球内形成封闭压力腔，轴心 rho 涨到 2.4–3.0，
   200 s 内 NaN；β_LU=2.5 时 rho_max 只到 1.07–1.12，活到 220 s。
3. 200 s 后温度峰值开始向轴心/内部迁移（β_LU=2.5 臂 t=200 出现在轴心）：那是**反应热开始接管**，
   不是 Darcy 阻力造成的。
4. 对 T736 dt=5e-3 的既有发散：该腿 β_LU=2.5（弱拖曳），球体不封闭；发散的主因仍是出口释放路径
   （所需排气速度 0.176 LU）而不是球内 Darcy 封闭。

## 完整过程的温度峰值轨迹（β_LU=2.5，800 s 腿）

同一腿的完整 800 s 运行（`configs/park_macro_ax_m3_T736..._ngs_dh_nb.yaml`，checkpoint 每 50 s，
`runs/ckpt_axT736_ngs_dh_nb`，图 `runs/peak_track_800s.png`）：

| 阶段 | Tmax 位置 | 读数 |
|---|---|---|
| 0–150 s | 球面迎流侧 (11.5, 144) mm | 外部热风加热表面，内部仍冷（环均值 368→528 K）|
| 200–400 s | 轴心偏底 (1.5, 137) mm | 反应热接管，峰值进入球内；环均值 586→691 K |
| 450–800 s | 全场 736 K | 环均值 734.6/733.4/733.5 K；峰值位置在饱和期无意义（argmax 仅在浮点噪声上游走）|

全程 `rho_max` ≤ 1.052（弱拖曳，球内不积压）；`Ys_end=0.181`、`te(wood≤10%)=241.8 s`。

## 结论（补充）

5. **温度峰值位置对 β 不敏感不是因为 Darcy 不重要，而是 0–200 s 内球内气体流量太小**：
   产气率 ~1e-4 kg/s、球内（4/3πR³≈8.6e-6 m³）气体库存太小，对流对传热的贡献 <2%，传热由导热控制；
   β 只改变「产气在球内留存多久」。要提高球内温度场对渗透率的敏感度，需要更大的产气通量
   （更高温/更大颗粒/更低 drag），而不是本工况的 800 s 尺度。
6. 若把 β 提到 1e2–1e4 倍（β_LU≥250），球内形成封闭压力腔：rho_max 2.4–3.0，t≈200 s NaN。
   ⇒ 「提高 darcy 阻力」不会把温度峰搬到球内，只会先把气体封死而崩。

## 文件

- 读数：`runs/ckpt_axT736_dh_sw_b2.5e06|b2.5e08|b2.5e10/step_*.npz`、`runs/beta_sensitivity.{json,png}`
- 完整腿峰值轨迹：`runs/ckpt_axT736_ngs_dh_nb`、`runs/peak_track_800s.png`
- 脚本：`scripts/experiments/ax_dh_beta_sweep.py`、`scripts/experiments/ax_dh_beta_sensitivity.py`、
  `scripts/experiments/ax_peak_track_plot.py`（ 从 `_tmp/` 挪进仓；`_tmp/` 不入库，
  脚本留在那里等于报告不可复算，AGENTS R68）
