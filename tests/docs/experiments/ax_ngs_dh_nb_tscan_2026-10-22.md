# ax darcy-high × 无生焓 T 扫描（633–879 K）

日期： · 机器：Windows 11 / RTX（CUDA）

## ⚠ 树绑定状态（先读这一段）

**本报告的读数不是「绑在某个提交上」的读数。** 六个腿都是 ** 工作区运行**：

| 腿 | 运行窗口（本地日志） |
|---|---|
| T736 锚点 | 00:24:22 → 00:48:30（`runs/ngs_dh_nb_prod.log`）|
| T633 / T688 / T783 / T831 / T879 | **03:14:39 → 03:54:59 / 04:17:37 / 04:17:41 / 04:17:30 / 04:17:27**（`runs/level_<T>.log`，五腿并行）|

五个新腿的**启动时刻 03:14:39 早于「密度簿收成唯一一本」那笔提交 `31a02eaf` 的提交时间 03:33:24**
⇒ 启动时工作区是否已含那笔修复**无法从提交记录反推**（提交时间是提交动作的时间，不是改代码的时间）。
T736 锚点跑在 00:24–00:48，则确定在 `31a02eaf` 之前。

⇒ **量级参考可以用；要作为结论引用，先在钉死的提交上重跑**（见 §未结项）。
这条横幅在拿到重跑读数之前不许删（AGENTS R59「读数要写明哪棵树/哪个 commit/哪一天」、R72）。

**另一条并行会话的改动（ 05:30 前后，工作区）**：T736 那条**恒黏度**腿的配置
`configs/park_macro_ax_m3_T736_asphere_dry_ofgeom_h300_kt_ngs_dh_nb.yaml` 已被另一个并行会话
改造成 **Sutherland 黏度**变体（`viscosity.type: sutherland`、`basic.name` 加 `_suth` 后缀、
输出目录加 `_suth` 后缀）。⇒ 表里 T736 那一行对应的是**入库版本**的恒黏度腿
（`c0ebd1b0` 引入，此后该文件未改），复算它要用入库版本
（`git show c0ebd1b0:configs/park_macro_ax_m3_T736_asphere_dry_ofgeom_h300_kt_ngs_dh_nb.yaml`），
**不要**直接跑工作区当前的 `_suth` 变体；本报告未把那笔改动算进来。

## 设置

| 项 | 值 |
|---|---|
| 腿 | `configs/park_macro_ax_m3_T{633,688,736,783,831,879}_asphere_dry_ofgeom_h300_kt_ngs_dh_nb.yaml` |
| 腿名 | 表里的 `leg` 列取自采样 CSV 的 `#` 溯源行。T736 那行的溯源行记的是 `..._T736..._ngs` —— 那是**运行时**配置里的 `basic.name`（当时与另一条腿重名，`2ba9d092` 才把它改成与文件名一致的 `..._ngs_dh_nb`）；文件与输出路径始终是 `_nb` 那条（`runs/sampling_axT736_ngs_dh_nb`）|
| 几何 | 53×300 格，dx=1e-3 m，球 R=12.7 mm；z=150 mm；DT=5e-3 s |
| 道 | `porousModel: darcy-high` + `basic.dragSeedCompensation: true`（darcy-high 自己 arm 阻力道，必须配 true）|
| 焓 | `basic.pyroMassSourceEnthalpy: false`（**关**生焓伴随项）——本扫描的对照轴 |
| 投影 | `basic.pyroVolumeProjection: false`（显式钉死 OFF；与 `pressureEvolution` 互斥，见 `docs/design/ax_pressure_evolution.md`）|
| 时长 | `endTime: 800.0` s（161 个采样点）|
| 采样 | `runs/sampling_axT<T>_ngs_dh_nb/*.csv`（`runs/` 不入库，本地机可复算）|

## 读数

表由脚本生成（AGENTS R68：发表成表的读数必须脚本生成，每行都能被脚本否证）：

```
.venv/Scripts/python.exe scripts/experiments/ax_ngs_dh_nb_tscan_readings.py
```

| T (K) | leg | t_end (s) | wood_center final (kg/m3) | char_center final (kg/m3) | TS_center peak (K) @ t (s) | TS_surface peak (K) @ t (s) | wood_S final | char_S final | syngas cum (kg) | tar cum (kg) |
|---|---|---|---|---|---|---|---|---|---|---|
| 633 | `park_macro_ax_m3_T633_asphere_dry_ofgeom_h300_kt_ngs_dh_nb` | 800.0 | 375.8587 | 0.5458 | 579.54 @ 800.0 | 611.00 @ 800.0 | 1.498867e-03 | 3.350465e-05 | 2.817004e-05 | 3.755445e-03 |
| 688 | `park_macro_ax_m3_T688_asphere_dry_ofgeom_h300_kt_ngs_dh_nb` | 800.0 | 104.0496 | 5.3914 | 623.94 @ 800.0 | 681.15 @ 800.0 | 3.981862e-05 | 5.606470e-04 | 5.228362e-04 | 5.967811e-03 |
| 736 | `park_macro_ax_m3_T736_asphere_dry_ofgeom_h300_kt_ngs` | 800.0 | 0.0000 | 135.2559 | 750.09 @ 460.0 | 736.28 @ 485.0 | 9.916860e-18 | 1.103357e-03 | 4.681893e-04 | 2.160347e-03 |
| 783 | `park_macro_ax_m3_T783_asphere_dry_ofgeom_h300_kt_ngs_dh_nb` | 800.0 | 0.0000 | 143.0819 | 783.13 @ 800.0 | 783.21 @ 775.0 | 9.914878e-18 | 1.114098e-03 | 1.209935e-03 | 6.641935e-03 |
| 831 | `park_macro_ax_m3_T831_asphere_dry_ofgeom_h300_kt_ngs_dh_nb` | 800.0 | 0.0000 | 137.1956 | 831.07 @ 800.0 | 831.23 @ 725.0 | 9.901558e-18 | 1.052451e-03 | 1.153937e-03 | 6.850364e-03 |
| 879 | `park_macro_ax_m3_T879_asphere_dry_ofgeom_h300_kt_ngs_dh_nb` | 800.0 | 0.0000 | 132.0437 | 879.12 @ 800.0 | 879.27 @ 740.0 | 9.871654e-18 | 1.000181e-03 | 1.103390e-03 | 7.017724e-03 |

(legs read: 6/6; samples per leg: 161; identity check: centre wood density starts at 630.0000 kg/m3
(pinned 630.0 kg/m3, R = 12.7 mm particle))

**列的读法**：`wood_center` / `char_center` 是**物理密度 kg/m³**（不是百分比；固体物种的 `*.S`
采样是密度，见 `scripts/experiments/ax_centre_species_probe.py`）。脚本自带两道牙：
① 球心木密度初值必须等于几何钉死的 630.0 kg/m³（m0=5.4056e-3 kg，R=12.7 mm），否则拒印该腿；
② 该腿必须真的跑到 800 s，否则「终值」只是中途快照。
`wood_S` / `char_S` 是全固体积分（kg），`*_cum` 是出口累计质量（kg）。

## 读出来的物理

1. **800 s 只够烧完 T ≥ 736 K。** 633 K 还剩 375.86 kg/m³（初始 630 的 **59.7 %**），
   688 K 还剩 104.05 kg/m³（**16.5 %**），≥ 736 K 三腿的 `wood_center` 终值 **0.0000 kg/m³**
   （`wood_S` 终值 9.9e-18 kg，即数值零）。
2. **633 / 688 K 两腿是「时间不够」而不是「烧不动」**：它们的 TS_center 在 t_end 仍在爬
   （579.54 @ 800 s、623.94 @ 800 s，峰值时刻都落在窗口末端）⇒ 想比完全转化率必须延长 endTime。
3. **736 K 的放热峰是唯一的过冲**：TS_center 峰值 **750.09 K @ t = 460 s**，比壁面高 **+14.1 K**；
   TS_surface 峰 736.28 K @ 485 s。≥ 783 K 时 TS_center 贴着壁面走（783.13 / 831.07 / 879.12 K），
   表面探针只比中心高 0.1–0.2 K ⇒ **没有可见过冲**。
   ⇒ 「关生焓也会过冲」在这组读数里**不成立**：过冲是 736 K 附近生焓项的贡献，
   高温端反而被壁温上限压平。

## 与别的读数的关系

- T736 锚点另有专篇：`tests/docs/experiments/ax_T736_darcy_high_rhop.md`。
- β（Darcy 阻力）灵敏度另有专篇：`tests/docs/experiments/ax_darcy_beta_sensitivity.md`。
- 本族各腿的读数与「收簿」前后的差异见 `docs/devlog//.md`。

## 文件

- 腿（配置）：`configs/park_macro_ax_m3_T{633,688,783,831,879}_asphere_dry_ofgeom_h300_kt_ngs_dh_nb.yaml`（本次入库的五条新腿）+ T736 恒黏度腿的**入库版本** `configs/park_macro_ax_m3_T736_asphere_dry_ofgeom_h300_kt_ngs_dh_nb.yaml`（`c0ebd1b0` 引入；工作区当前已被并行会话改成 Sutherland 变体，未随本次入库，见顶部横幅）
- 读数脚本：`scripts/experiments/ax_ngs_dh_nb_tscan_readings.py`
- 运行日志（本地，不入库）：`runs/level_{633,688,783,831,879}.log`、`runs/ngs_dh_nb_prod.log`
- 采样 CSV（本地，不入库）：`runs/sampling_axT<T>_ngs_dh_nb/`

## 未结项

1. **在钉死的提交上重跑这六腿**，把本表的树绑定补上（当前是工作区读数，见顶部横幅）。
2. 633 / 688 K 两腿延长 `endTime` 后重跑，比较完全转化所需时间。
3. 生焓 ON 的对照轴在同一 T 扫描上还没跑（只跑了 736 K 的 `..._dh6e10` 族）⇒
   「生焓关/开」的 T 依赖目前只有 T736 一个点。
