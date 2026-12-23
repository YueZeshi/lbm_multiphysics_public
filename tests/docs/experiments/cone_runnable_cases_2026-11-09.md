# 均匀流+多孔床 与 锥形收口「能跑」算例/版本清单

日期：2026-11-09 ｜ 分支：`develop` ｜ 当前 HEAD：`ddc27b70`（2026-11-08）

> 两个问题：
> 1. **均匀流 + 多孔床能不能跑？**
> 2. 列出**能跑锥形收口的算例（配置）和对应代码版本（git commit）**。

---

## 1. 均匀流 + 多孔床：✅ 能跑

判定来自统一冒烟矩阵（`scripts/experiments/run_status_matrix.json`，flow-only / cpu / 4000 步）：

| id | 多孔模块 | 床 solid 峰值 | rho 带 | 状态 |
|---|:---:|---:|---|:---:|
| `uniform_clean` | 关 | 0.00 | [0.99890,1.00005] | OK |
| `straight_bed` | **开** | **0.60**（石英棉+生物质床） | [0.99919,1.00002] | **OK** |

`straight_bed` 用的是 `configs/ax_qz350_ifc_nocone.yaml`（直筒 + 石英棉/生物质床、无锥、多孔模块 ON），
入口为均匀速度入口、出口 `outlet_pressure`。**带床的均匀流全程有限、rho 带极紧，可放心跑。**

> **重要区分**：「能跑多孔床」要看入口类型——
> - ✅ **均匀流 + 多孔床**（`straight_bed`）：OK。
> - ✅ **锥形收口全炉**（ifc 配置本身就在床+锥里跑，均匀-ish 入口）：OK（见第 2 节）。
> - ⚠ **射流 + 多孔床**（`jet_poro_bed`，2mm 喷嘴高速射流入口 + 床 + 自由射流 `outlet_convective` 无密度锚）：
>   短跑 4000 步无 NaN，但密度带单调扩张（rho_max 1.10→1.14）超保守阈值判 FAIL，需 ≥3 万步长腿复核。
>   床是密度漂移的触发项，不是「均匀流+多孔床」的问题。

---

## 2. 能跑锥形收口的算例与版本

### 2.1 算例清单（配置 → 网格 → 类型 → 状态）

| 算例 | 配置 | 网格 (DX) | 类型 | 入口 / 出口 | 状态 |
|---|---|---|---|---|:---:|
| 全炉生产口径（粗） | `configs/ax_qz350_ifc.yaml` | 49×700 (0.5mm) | flow + full | velocity ramp / `outlet_pressure` | ✅ 跑通 |
| 全炉生产口径（细，dx025 孪生） | `configs/ax_qz350_ifc_dx025.yaml` | 97×1400 (0.25mm) | flow + full | 同上 | ✅ 跑通 |
| 直筒 vs 收口锥 A/B（flow） | `run_qz350_cone_ab.sh`：A=`ifc_nocone` / B=`ifc` | 49×700 | flow-only | 同上 | ✅ 四腿完赛 |
| 直筒 vs 收口锥 A/B（full） | 同上 | 49×700 | full（热解） | 同上 | ✅ 四腿完赛 |
| 锥出口长腿稳定性 | `run_qz350_full.py flow` + `ifc.yaml`（100k+300k 步） | 49×700 | flow-only | 同上 | ✅ 300k 步无 NaN |
| 全物理生产长腿（热解） | `run_qz350_full.py full` + `ifc.yaml` | 49×700 / 97×1400 | full | 同上 | ✅ 需 react_zone 闸门 |

`ifc.yaml` 与 `ifc_nocone.yaml` 的区别仅在于几何（`outlet_cone` + 初始 `solid.cone`）与初始条件里的 `solid.cone`；
DT、入口速度、ramp、阻力（darcy-high）、换热、内边界**完全一致**，因此 A/B 是对拍干净的。

### 2.2 版本里程碑（让锥「能跑」且「能跑对」的提交）

| commit | 日期 | 作用 | 对锥形收口可跑性的影响 |
|---|---|---|---|
| `47dc8cc6` | 2026-11-01 | 锥内温度跟炉温 ramp、入口速度 ramp、环隙填固相（含体素尺寸修复） | 锥几何 + 边界雏形 |
| `cafa3487` | 2026-11-01 | 出口口径定案 4.0mm（半角 7.782°），粗细网格离散读数写进配置头 | 出口几何锁死 |
| `22478162` | 2026-11-01 | 「全掩膜」口径固化为生产配置（含 DX=0.25mm 孪生），脚本默认切过去 | **生产配置基线** |
| `1140e0b7` | 2026-11-02 | 修复 `type:ramp` 从不推进 → 主循环调 `_apply_ramps` | 否则边界永远钉 start（白跑） |
| `63dc4977` | 2026-11-06 | `react_zone` 化学闸门（化学只在生物质床内跑，气相/石英不产固） | **full 热解可跑**，否则气相 char 爆到 6.79e16、TS NaN |
| `290c9697` | 2026-11-07 | 全炉切 `darcy-high`（default darcy 床段轴线速度异常 ~10×） | **锥流场中心速度恢复正常**（临界版本） |
| `247118d5` | 2026-11-07 | `outlet_convective` 加密度锚（强 Darcy 通道质量无界增长修复） | 锥用 `outlet_pressure` 不踩；配套修复 |
| `59f59590` | 2026-11-07 | dx025 第一条全物理生产腿（等时 t=12.5s 粗细对拍） | 细网格锥 full 跑通 |
| `0d31bc26` | 2026-11-07 | dx025 全物理腿 t=25s 终态完赛 | 细网格锥 full 稳定 |
| `0d09f9a6` | 2026-11-08 | 直筒 vs 收口锥严格 A/B（flow-only 腿完成） | A/B flow 收官 |
| `b50d9df4` | 2026-11-08 | 直筒 vs 收口锥 A/B 全物理腿完赛，四腿严格对拍 | A/B full 收官（出口面积 B/A=28.44×、流量守恒） |
| `ddc27b70` | 2026-11-08（HEAD） | 锥 300k 步 / t=150s 稳定性实据 + 出口锥加厚 A/B | **最新稳定版**，无 NaN |

> **临界版本说明**：在 `290c9697`（darcy-high）**之前**用 default `darcy` 的锥流场中心速度异常（约 10×），
> 其输出**不能作为正确结果**（已归档 `_legacy_default_darcy`）。
> 因此「能跑锥形收口」的有效版本指 **`290c9697` 之后、当前 HEAD `ddc27b70`**。
> full（热解）算例还需 **`63dc4977`（react_zone）** 之后，否则气相产固爆炸。

### 2.3 关键口径 / 避坑

- **阻力**：四个 `initialCondition.solid.*.porousModel` 必须 = `darcy-high`（精确守恒）；default `darcy` 在床段轴线速度失真。
- **化学闸门**：`react_zone` 掩膜 = 初始有固相反应物的格（生物质床）；气相/石英棉不跑反应，避免把气相变多孔、改流场。
- **ramp 必须显式推进**：`run_qz350_full.py` 主循环调 `runner._apply_ramps(lb)`；否则 `*.thermalFluid: {type: ramp}` 只钉在 start。
- **出口**：锥用 `outlet_pressure`（有密度锚）；rho 稳定。自由射流（`ax_jet_*`）才用 `outlet_convective` 且**故意不开**密度锚。
- **阶梯**：粗网格（DX0.5）斜边台高 0.5/1.0mm、出口读到 4.50mm；细网格（DX0.25）台高减半、出口 4.00mm 逐格吻合设计。
  对喉口/出口面积敏感的量一律走 dx025 孪生。「加厚锥盒子」**不能**消阶梯。

### 2.4 复现命令

```bash
cd D:/YZS/lbm_multiphysics

# (a) 统一冒烟矩阵：三族 6 腿，含 straight_bed（均匀流+多孔床）与 cone_coarse/cone_fine
PYTHONPATH=. TI_CPU_MAX_NUM_THREADS=4 \
  .venv/Scripts/python.exe -u scripts/experiments/check_run_status_matrix.py --steps 4000
# 产物：scripts/experiments/run_status_matrix.json

# (b) 直筒 vs 收口锥 A/B 四腿（flow + full）
bash scripts/experiments/run_qz350_cone_ab.sh

# (c) 锥出口长腿稳定性（100k + 300k 步）
PYTHONPATH=. TI_CPU_MAX_NUM_THREADS=8 \
  LBM_QZ_CFG=configs/ax_qz350_ifc.yaml LBM_QZ_RUN=qz350_cone_stabA \
  LBM_QZ_SNAP=20000 .venv/Scripts/python.exe -u scripts/experiments/run_qz350_full.py flow 100000
# (stabB 改 SNAP=50000、步数 300000)

# (d) 全物理生产长腿（热解，需 react_zone 闸门版本 63dc4977 之后）
PYTHONPATH=. TI_CPU_MAX_NUM_THREADS=8 \
  LBM_QZ_CFG=configs/ax_qz350_ifc.yaml LBM_QZ_RUN=qz350_full_prod \
  .venv/Scripts/python.exe -u scripts/experiments/run_qz350_full.py full 240000
```

### 2.5 产物 / 参考文档

- `scripts/experiments/run_status_matrix.json` / `runs/run_status_matrix.log`：三族冒烟原始数据（2026-11-09，工作树未提交，父提交 `ddc27b70`）。
- `tests/docs/experiments/qz350_cone_thickness_stability_2026-11-08.md`：锥稳定性 + 加厚/阶梯量化。
- `tests/docs/experiments/qz350_cone_ab_2026-11-08.md`：直筒 vs 收口锥 A/B 对拍。
- `tests/docs/experiments/poiseuille_health_2026-11-07.md`：均匀流基核体检（含多孔模块 ON/OFF 零阻力逐位相同，证明多孔模块本身无害）。
- 图件：`qz350_cone_stability.png`、`qz350_cone_thickness.png`、`qz350_cone_ab_geometry_flow.png`、`qz350_cone_ab_physics.png`。

---

## 3. 一句话总结

- **均匀流 + 多孔床**：✅ 能跑（`straight_bed`，多孔 ON、床 solid=0.6、rho 带 ≤5e-3）。
- **锥形收口**：✅ 能跑（粗/细网格均 OK，长腿 300k 步无 NaN，A/B 四腿完赛，full 热解需 react_zone 版本之后）。
- 有效版本：**darcy-high 切换 `290c9697` 之后、HEAD `ddc27b70`**；full 热解还需 **`63dc4977`** 之后。
- ⚠ 唯一待复核的是**射流 + 多孔床**（`jet_poro_bed`），与均匀流/锥无关。
