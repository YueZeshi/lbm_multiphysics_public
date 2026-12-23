# qz350 / 射流 多工况「能不能跑」状态报告

日期：2026-11-09 ｜ 分支：`develop` ｜ 口径：**flow-only 冒烟 + 既有长腿证据**

> 用户提问：当前状态是什么？**射流可不可以跑、锥形收口可不可以跑、普通均匀流可不可以跑？**
> 本报告用一套统一口径（flow-only、arch=cpu、4000 步、关闭输出）对三族共 6 条腿实跑冒烟，
> 并叠加既有长腿（锥 300k 步、射流 32812 步）与 Poiseuille 体检结论，逐族给出「能不能跑」的判断。

---

## 0. 结论速览（直接回答三个问题）

| 工况 | 能不能跑 | 实据 | 备注 |
|---|:---:|---|---|
| **普通均匀流** | ✅ 能跑 | `uniform_clean` / `straight_bed` 均 OK，rho 带 `[0.999,1.000]` | 干净直管与直筒+床都稳定；基核精度 R²=1.0000000 |
| **锥形收口** | ✅ 能跑 | `cone_coarse`(DX0.5) / `cone_fine`(DX0.25) 均 OK；长腿 300k 步/t=150s 无 NaN | 弱可压缓慢发展，非严格稳态；粗网格斜边有阶梯 |
| **受限射流（无床）** | ✅ 能跑且长时稳定 | `jet_confined_ax` OK；长腿 32812 步 `SURVIVED`，rho `[0.999,1.031]` | 半角实测 9.01°，与受限射流理论一致 |
| **受限射流 + 多孔床** | ⚠ 待复核 | `jet_poro_bed` 短跑无 NaN，但密度带单调扩张（rho_max 1.10→1.14）超保守阈值 → FAIL | 自由射流无密度锚出口 + Darcy 床的耦合；多孔模块单步开销 ~40× |

**一句话**：均匀流与锥形收口可放心跑；受限射流本身稳定；**射流+多孔床组合**在 4000 步短跑内未见发散但密度持续漂移，需长腿（≥3 万步）复核后才能下「可长时间跑」的结论。

---

## 1. 统一冒烟矩阵（flow-only，arch=cpu，4000 步）

`scripts/experiments/check_run_status_matrix.py --steps 4000` 产物：`scripts/experiments/run_status_matrix.json`

| id | 族 | 网格 | DX(mm) | t(s) | rho 带 | \|u\|max | NaN | 状态 |
|---|---|---|---:|---:|---|---|:---:|:---:|
| uniform_clean | A 均匀流 | 49×700 | 0.500 | 2.000 | [0.99890,1.00005] | 0.00190 | 否 | **OK** |
| straight_bed | A 均匀流 | 49×700 | 0.500 | 2.000 | [0.99919,1.00002] | 0.00185 | 否 | **OK** |
| cone_coarse | B 锥形收口 | 49×700 | 0.500 | 2.000 | [1.00000,1.00648] | 0.03016 | 否 | **OK** |
| cone_fine | B 锥形收口 | 97×1400 | 0.250 | 1.000 | [1.00000,1.00428] | 0.01550 | 否 | **OK** |
| jet_confined_ax | C 射流 | 76×1200 | 0.100 | 0.0267 | [0.91077,1.09739] | 0.12678 | 否 | **OK** |
| jet_poro_bed | C 射流 | 76×1200 | 0.100 | 0.0267 | [0.94514,1.13854] | 0.13004 | 否 | **FAIL** |

判据：全程有限 + rho 带不失控（rho_max≤1.10 且 rho_min≥0.90）+ 速度不爆。
`jet_poro_bed` 在 4000 步内最后样本 rho_max=1.13854 > 1.10 → FAIL（无 NaN）。

---

## 2. A 族：普通均匀流 —— ✅ 能跑

两条腿都 OK，rho 带极紧（≤5e-3），说明等温直管/直筒床在启动后迅速进入守恒状态：

- **uniform_clean**：剥掉全部几何与多孔区的干净直管，均匀入口 + `outlet_pressure`，rho `[0.99890,1.00005]`。
- **straight_bed**：直筒 + 石英棉/生物质床（无锥），多孔模块 ON，rho `[0.99919,1.00002]`。

**交叉验证（Poiseuille 体检 2026-11-07）**：生产配置路径下压力出口 `q_out/q_in = 1.0008`（质量守恒），
速度剖面 `R²=1.00000`。诊断还发现并修好了两类历史缺陷：
① `outlet_convective` 无密度锚会在干净管里线性充气（M 30000 步→3.04×），qz350 生产用 `outlet_pressure` 不踩坑；
② 均匀速度入口被壁角点截掉最外圈流量（nr=20 时少 9.3%），改用 `velocityProfile: parabolic` 后误差降到 O(1/n²)。
基核本身精确（2D/AX 周期+Guo 力 Poiseuille：`u_max/u_ana` 误差 ~1e-4，`R²=1.0000000`），**求解器流体没有坏**。

---

## 3. B 族：锥形收口 —— ✅ 能跑

粗细网格两条腿冒烟均 OK，且叠加长腿证据：

- **cone_coarse**（生产口径 24mm 实心锥，DX=0.5mm）：rho `[1.00000,1.00648]`，\|u\|max 0.030 m/s。
- **cone_fine**（同一锥的 dx025 孪生，DX=0.25mm）：rho `[1.00000,1.00428]`，\|u\|max 0.0155 m/s。
- **长腿**（100k+300k 步合并，t 到 150s）：**全程无 NaN**，rho 带始终 `[1.000000,1.0106]`，
  \|u\|max 从 0.053（10s）→0.068（150s），增速逐段递减（弱可压正常发展，非严格稳态）。

**阶梯问题（与「能不能跑」独立，但影响精度）**：粗网格斜边台高 0.5/1.0mm、与设计壁线偏差 max 0.522mm、
出口气相半径读到 4.50mm；细网格 dx025 台高减半、偏差 0.302mm、出口 4.00mm 逐格吻合设计。
**「加厚出口锥盒子」不能消阶梯**（台阶由 DX 体素化决定，与盒厚无关；错误加厚还会把出口喉口从 4.50 吃到 0.50mm 导致必发散）。
真正平滑的方案是切到 `configs/ax_qz350_ifc_dx025.yaml`（已有配置，且对喉口/出口面积敏感量本就要求走 dx025 孪生）。

> 图：`qz350_cone_stability.png`（锥出口长腿 rho/\|u\| 演化）、`qz350_cone_thickness.png`（阶梯量化）、
> `qz350_cone_ab_geometry_flow.png` / `qz350_cone_ab_physics.png`（直筒 vs 收口 A/B）。

---

## 4. C 族：射流 —— ✅ 射流本身能跑；⚠ 射流+多孔床待复核

### 4.1 受限圆形射流（无床）✅
- **jet_confined_ax**（2mm 喷嘴 / 15mm 管，Re≈12.5，DX=0.1mm）：冒烟 OK，rho `[0.91077,1.09739]`（自由射流 `outlet_convective` 出口无密度锚，带宽是设计预期）。
- **长腿复核**（`jet_stability_cpu.log`，32812 步 / 2.37e9 cell-steps / 102s）：`SURVIVED`，rho 稳态段 `[0.9989,1.0307]`，
  半角实测 **9.01°**（受限射流非自由射流 5.7°，与理论一致），`Q(last)/Q(0)=1.3386`、`M(last)/M(0)=1.3264` 为轴向空间通量比（近场穿透/回流建立），非时间漂移。

### 4.2 受限射流 + 多孔床（jet_poro_bed）⚠
短跑 4000 步（物理时长仅 **0.0267s**）内 **无 NaN**，但密度带**单调扩张**：

| step | rho_min | rho_max | \|u\|max |
|---:|---:|---:|---:|
| 500 | 0.90906 | 1.09692 | 0.12636 |
| 2000 | 0.93879 | 1.13029 | 0.12773 |
| 4000 | 0.94514 | 1.13854 | 0.13004 |

rho_min 与 rho_max 同步单调上升，增速约 1.2e-5/步。在 0.027s 内就触及 1.14 阈值，
按保守判据判 **FAIL**。成因：**自由射流 `outlet_convective` 无密度锚** + **多孔床 Darcy 阻力**的耦合——
床的阻力建立压强/密度梯度，而锚定出口缺位使该梯度持续累积（与 Poiseuille 体检③「强阻力把格子密度撑大」同源）。
注意 `jet_confined_ax`（无床）长腿 rho 始终 `[0.999,1.031]`，说明**床是密度漂移的触发项**，而非射流本身。

**结论**：射流+多孔床组合**短跑不发散但趋势不利**，不能直接下「可长时间跑」论断；需补一条 ≥3 万步长腿看漂移是否饱和。
另外该腿单步开销 **~40×**（多孔 ON：4000 步 1163s vs 多孔 OFF 29s），提示多孔模块逐步进的阻力计算开销偏大，属性能待查项（与稳定性无关）。

---

## 5. 综合判定与遗留

**已确认可跑（放心使用）**：
1. 普通均匀流（干净直管 / 直筒+床）。
2. 锥形收口（粗、细网格；长腿 300k 步无 NaN）。
3. 受限圆形射流（无床），长时稳定。

**待复核 / 注意**：
- ⚠ `jet_poro_bed`：补 ≥3 万步长腿，确认密度漂移是否饱和；若该组合确为生产所需，考虑给出口加锚或缩小床阻力 Ma。
- ⚠ 锥出口 150s 时 \|u\|max 仍在缓慢爬升，长生产腿（~2500s）需把 rho 上界/\|u\|max 纳入进度日志持续监控。
- 阶梯：生产口径建议整体切 `ax_qz350_ifc_dx025.yaml` 消斜边台阶（喉口面积敏感量已要求走 dx025）。
- 性能：多孔模块逐步进开销 ~40×，影响 `jet_poro_bed` 等带床算例的周转，建议排查。

## 6. 复现命令

```bash
cd D:/YZS/lbm_multiphysics
# 三族统一冒烟矩阵（6 腿 × 4000 步，约 30 min，arch=cpu）
PYTHONPATH=. TI_CPU_MAX_NUM_THREADS=4 \
  .venv/Scripts/python.exe -u scripts/experiments/check_run_status_matrix.py --steps 4000
# 产物：scripts/experiments/run_status_matrix.json

# 射流稳定性长腿（CPU 适配层，自带 NaN tripwire）
PYTHONPATH=. .venv/Scripts/python.exe -u \
  scripts/experiments/check_jet_stability_cpu.py --tag stability_cpu --seconds 0.35 --every 2000

# 锥出口稳定性长腿（两条：100k + 300k 步）
PYTHONPATH=. TI_CPU_MAX_NUM_THREADS=8 \
  LBM_QZ_CFG=configs/ax_qz350_ifc.yaml LBM_QZ_RUN=qz350_cone_stabA \
  LBM_QZ_SNAP=20000 .venv/Scripts/python.exe -u scripts/experiments/run_qz350_full.py flow 100000
```

## 7. 产物清单

- `scripts/experiments/run_status_matrix.json` / `runs/run_status_matrix.log`：三族冒烟原始数据。
- `runs/jet_stability_cpu.log`：射流长腿稳定性原始日志。
- `tests/docs/experiments/qz350_cone_thickness_stability_2026-11-08.md`：锥稳定性与加厚/阶梯量化。
- `tests/docs/experiments/poiseuille_health_2026-11-07.md`：均匀流基核体检。
- 图件：`qz350_cone_stability.png`、`qz350_cone_thickness.png`、`qz350_cone_ab_geometry_flow.png`、`qz350_cone_ab_physics.png`。
