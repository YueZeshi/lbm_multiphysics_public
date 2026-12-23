# 当前代码状态下 LBM_ax vs LBM3D 热解行为差异检测 

> 分支: feat/ax-strict-axisym | 算例: R=3 mm 闭炉球体 (thick_particle), proposed model
> 六反应, 873 K 恒温壁, 无辐射, 45 s。ax 与 3D 配置物理完全一致, 仅格式不同
> (轴对称圆柱域 vs 全三维立方域)。当前代码状态 (含 §9.3 按相温度 Arrhenius、
> §10.7 uncapped omega 等修复)。

## 1. 设置与复现

```bash
python scripts/compare_pyrolysis_2d_ax_3d.py --format ax --config configs/thick_particle_ax.yaml \
  --arch cpu --steps 45000 --out output_ax3d_compare
python scripts/compare_pyrolysis_2d_ax_3d.py --format 3d --config configs/thick_particle_3d.yaml \
  --arch cpu --steps 45000 --out output_ax3d_compare
# ax 延长诊断 (90 s, 满转化收敛)
python scripts/compare_pyrolysis_2d_ax_3d.py --format ax --config configs/thick_particle_ax.yaml \
  --arch cpu --steps 90000 --out output_ax3d_compare_ax90
python scripts/compare_ax_vs_3d.py --dir output_ax3d_compare --ax-long output_ax3d_compare_ax90
```

输出: `output_ax3d_compare/{ax,3d}_timeseries.csv`、`*_final.json`、`ax_vs_3d.png`、`ax_vs_3d_compare.csv`。

## 2. 观测到的差异

### 2.1 同一物理时刻 (45 s) 的差异 — 大

| 量 | ax (45s) | 3D (45s) | 3D−ax / 比 |
|---|---|---|---|
| conv | 0.9887 | 1.0000 | 3D 已满转化 |
| char_mf | 0.0652 | 0.1440 | 3D = **2.21×** |
| intermediate_mf | 0.0799 | 0.0000 | ax 残留中间体 |
| tar_mf | 0.0289 | 0.0000 | ax 残留 tar |
| syngas_mf | 0.7956 | 0.8560 | 3D 略高 |
| TS_c | 752.7 K | 875.1 K | **+122.5 K** |
| TS_s | 775.0 K | 875.1 K | +100.0 K |

### 2.2 升温轨迹差异

| t (s) | ax TS_c | 3D TS_c | ΔK |
|---|---|---|---|
| 5 | 363.6 | 418.1 | +54.5 |
| 10 | 432.9 | 514.6 | +81.7 |
| 20 | 553.7 | 649.5 | +95.8 |
| 30 | 652.6 | 720.4 | +67.8 |
| 35 | 688.9 | **876.1** | +187.1 (3D 放热失控) |
| 40 | 717.4 | 884.5 | +167.1 |
| 45 | 752.7 | 875.1 | +122.5 |

3D 转化时序整体提前 ~15 s (30s X: 0.688 vs 0.088; 35s: 1.000 vs 0.374)。

### 2.3 ax 满转化后的收敛 (关键诊断)

ax 延长到 90 s 满转化后:

| 量 | ax (满) | 3D (满) | Δ |
|---|---|---|---|
| char_mf | **0.1469** | **0.1440** | **+0.0029 (~2%)** |
| syngas_mf | 0.8390 | 0.8560 | −0.017 |
| intermediate / tar | ≈0 | ≈0 | 一致 |
| 满转化时刻 | ~50 s | ~35 s | 3D 早 ~15 s |

## 3. 成因分析

1. **升温差异的主因 = 边界拓扑, 非求解器数值差异**:
   - 3D: 16 mm 立方, 球心 (8,8,8), 6 面热壁均距球表面 **5 mm** — 球被热壁全向包围。
   - ax: 16 mm 圆柱域, 球在 r=0 轴上, 轴向壁距 5 mm 但**径向壁距 13 mm**
     (r=16 mm) — 径向传热路径长, 等效热壁立体角小 → 升温慢。
   - 加热段 3D 快 55-95 K, 与旧报告 §4.3 结论一致 ("3D 立方 6 面热壁 vs ax
     圆柱 3 面" 边界拓扑效应)。
2. **产物差异 = 温度驱动的级联, 非机理差异**: 3D 升温快 → 更早进入高温段 →
   中间体 (R4) 与 tar (R5/R6) 完全消耗, char 保留 0.144; ax 45 s 时中间体 0.080 +
   tar 0.029 尚未转化完 → char 仅 0.065。**ax 延长至满转化后 char 0.147 ≈ 3D
   0.144 (差 2%)**, 证明两格式热解终态行为一致, 45 s 差异是时间滞后。
3. **闭炉挥发物滞留**: 两格式都闭炉 → 挥发物滞留, R6 (tar→syngas) 主导 →
   syngas 都最高 (0.80-0.86); 3D 温度更高裂解更彻底 (tar≈0)。
4. **满转化后放热失控**: 两格式 TS_c 均超炉温 (ax 90s 978 K, 3D 45s 875 K) —
   闭炉 + 二次放热 (R4 Δh=−300) 的已知行为; ax 失控更晚更长 (升温慢)。
5. **u_max**: ax 6.1e-4 vs 3D 1.1e-7 — ax 轴心有微弱径向流动伪影 (量级小,
   非热解主因), 3D 闭盒几乎静止。

## 4. 与 旧报告的对比 (代码状态影响)

旧报告  ax 闭炉 45 s 满转化 char 0.136 / TS_c 823 K; **现在 ax 45 s
仅 0.989 转化、char 0.065、TS_c 753 K**。差异来自期间代码修复:
- §9.3 按相温度 Arrhenius (固体反应用 TS 而非 max(TF,TS)) → 固体热解放缓;
- §10.7 uncapped omega (TS 热扩散恢复物理值) → 内部升温放缓。
3D 行为变化较小 (依旧 40 s 内满转化)。因此"现在"的 ax vs 3D 时序差比旧报告更大,
但**满转化终态一致性的结论不变** (ax 0.147 vs 3D 0.144)。

## 5. 结论

1. **终态热解行为一致**: 两格式满转化后 char_mf 0.147 vs 0.144 (Δ2%)、syngas
   0.839 vs 0.856 — 轴对称与全三维求解器的热解产物预测互验通过。
2. **动力学时序不同 (物理成因)**: 3D 因立方域 6 面热壁更近, 升温快 ~55-95 K、
   满转化提前 ~15 s; ax 圆柱域径向壁远, 升温/转化滞后。
3. **用 ax 做定量时序预测需注意**: ax 的等效热壁几何 (径向壁距) 决定升温速率;
   与实验/3D 对比时序时应匹配边界拓扑 (或改用球面/柱面壁距一致的域)。
4. **剩余差异**: ax TS_s 过热 (绝热包裹, §10.9)、轴心径向流伪影 (u_max 差异),
   均非本次热解行为差异的主因。

## 复现输出

`output_ax3d_compare/`: `ax_vs_3d.png` (含 ax-long 叠加虚线)、`ax_vs_3d_compare.csv`、
`{ax,3d}_timeseries.csv`、`{ax,3d}_final.json`; `output_ax3d_compare_ax90/`: ax 90 s 延长。

## 6. 匹配壁距的"一模一样"对比 ( 续)

### 6.1 尝试: ax 径向域缩小到 8mm (5mm 壁距, 与 3D 立方一致)

新建 `configs/thick_particle_ax_r8.yaml` (径向 8mm), 使 ax 径向壁距 = 3D 立方的
5mm。结果: **ax 在 t≈39-40 s (满转化放热段) 数值爆炸**:

| 阶段 | 症状 | 探针定位 (`scripts/probe_ax_ts_collapse.py`) |
|---|---|---|
| 修复前 | char→5.4e14, 全场冻结 | 未细分 (一步爆炸) |
| 加 VELOCITY_LIMIT 后 | char 有限但 TS 塌到 300K | 首个异常在**气体相**: step 39000 rho 扰动 (0.28→1.48), 随后 TF→2e19 |

**根因 (两层, 均镜像 3D 已有修复)**:
1. **ax 流碰撞无 VELOCITY_LIMIT 速度限幅** (3D §3.8 有) — `LBM_ax/_chemical.py`
   注释自认 "the ax flow collision has no VELOCITY_LIMIT guard like 3D"。
   紧壁距 → 升温快 → 闭炉挥发物射流更强 → BGK 超音速失稳。
2. **ax TF/TS 恢复无上限钳制** (3D §3.9 有 min(S,1.0)) — 紧几何快失控下
   TF 无界增长 → 2e19 → NaN → `max(0,NaN)` 把 TS 拖到 300K 地板。

**修复** (`src/LBM/LBM_ax/_collision.py` + `_flow.py`):
- 新增 `limit_velocity_axial` (NaN-safe, 镜像 3D), 应用于 AB 恢复
  (`macro_from_G`)、AA 恢复 (`macro_from_G_aa`)、4 个 AA 碰撞内核
  (BGK/MRT × even/odd)。
- TF/TS 恢复加 `min(max(0,S),1.0)` 上限钳制 (AB `step_ab_macro_scalar` +
  AA `_aa_scalar_temp_field`)。
- 验证: ① ax_r8 的 TF 爆炸消除 (不再 2e19), TS 塌陷延迟一步; ② **ax16 原版
  用当前代码重跑逐位一致** (TS_c=752.7K, conv=0.9887) — 钳制从未触发, 不破坏
  稳定算例。

**残余**: ax 紧几何 (5mm) 的**气体相密度 (rho) 失稳** (→1e10) 仍在 — 3D 的
VELOCITY_LIMIT 能压住 3D 的密度误差, 但 ax 的 r-缩放流送在紧壁距下无法仅靠
速度限幅抑制。属 ax 研究级稳定性问题 (轴向 D2Q5 r 缩放, 见 §10.8/12)。

### 6.2 最终方案: 3D 箱体匹配 ax 原版壁距 (13mm/5mm)

**不强行用 ax 不稳定的 5mm**, 反向让 3D 匹配 ax 稳健的 13mm/5mm 壁距:

| 格式 | 域 | 球表面壁距 |
|---|---|---|
| ax (`thick_particle_ax.yaml`) | 圆柱 16mm 径向 × 16mm 轴向 | 径向 13mm / 轴向 5mm |
| 3D (`thick_particle_3d_r13.yaml`) | 箱体 32×32×16mm | 横向 13mm / 轴向 5mm |

两格式壁距**完全一致** (13mm/5mm), 消除边界拓扑差异; 球 R=3mm、机理、物性、
边界全部相同。3D 网格 64×64×32 = 131k 格。

运行与对比 (进行中):
```bash
python scripts/compare_pyrolysis_2d_ax_3d.py --format ax --config configs/thick_particle_ax.yaml \
  --arch cpu --steps 45000 --out output_ax3d_matched
python scripts/compare_pyrolysis_2d_ax_3d.py --format 3d --config configs/thick_particle_3d_r13.yaml \
  --arch cpu --steps 45000 --out output_ax3d_matched
python scripts/compare_ax_vs_3d.py --dir output_ax3d_matched
```

预期: 壁距匹配后 ax 与 3D 的升温/转化时序应大幅收敛 (此前 3D 快 ~15 s / TS_c
高 ~120 K 主要来自 13mm vs 5mm 壁距差); 残余差异反映**圆柱 vs 箱体包络 +
轴对称 vs 全三维** 的格式本质差异。

### 6.3 结果 (壁距匹配后) — 关键修正

| t (s) | ax TS_c | 3D_r13 TS_c | ΔK | ax X | 3D X |
|---|---|---|---|---|---|
| 10 | 432.9 | 502.8 | +69.9 | 0 | 0 |
| 20 | 553.7 | 635.7 | +82.0 | 0.001 | 0.023 |
| 30 | 652.6 | 708.4 | +55.8 | 0.088 | 0.534 |
| 40 | 717.4 | 894.0 | +176.6 | 0.792 | 1.000 |
| 45 | 752.7 | 876.9 | +124.3 | 0.989 | 1.000 |

| 量 | ax | 3D_r13 | 3D 立方 (5mm, 旧) |
|---|---|---|---|
| char_mf (45s) | 0.065 | **0.145** | 0.144 |
| TS_c (10s) | 433K | 503K | 515K |
| TS_c (40s) | 717K | 894K | 885K |
| 满转化时刻 | ~50s | ~40s | ~40s |
| m0 (球离散质量) | 4.81e-5 kg | 4.24e-5 kg | 4.20e-5 kg |

**核心发现 (修正 §4 结论)**:
1. **壁距不是 ax/3D 差异主因**: 3D 立方 (5mm 壁) 与 3D_r13 (13mm 壁) 结果几乎
   相同 (TS_c@10s 515 vs 503K, char 0.144 vs 0.145) — 3D 对壁距不敏感; 而 ax 与
   3D 的差 (~80-120K) 远大于壁距效应 (~12K)。§4 把差异归因于 13mm vs 5mm 壁距
   **不成立**。
2. **差异是轴对称 vs 全三维的固有属性**: 壁距完全匹配 (13mm/5mm) 后, 3D 仍升温
   快 ~80-120K、满转化早 ~10-15s。候选机制: ① 球离散质量差 (ax 环积分 4.81e-5
   vs 3D 体素 4.24e-5, +13%, ax 球离散偏大); ② 轴对称气体导热 vs 三维导热;
   ③ ax TS 绝热包裹 (TS 仅固体格演化, 靠交换加热, §10.9) — 三者均为格式固有,
   非边界几何。需场级探针 (TF 近球面温度) 进一步归因。
3. **终态产物仍一致**: ax 延长满转化 char 0.147 ≈ 3D 0.145 (Δ1.5%) — 与壁距无关,
   "轴对称与全三维终态热解行为一致" 的结论稳健。
4. **同一时刻对比误导**: 45s 时 3D 已满转化 (char 0.145) 而 ax 未完成 (char 0.065
   + 残留中间体/tar) — 2.2× 差是时序差 (ax 慢 ~10s), 非产物差。

### 6.4 副产品: ax 数值修复 

匹配几何尝试中发现并修复 ax 两个缺口 (镜像 3D §3.8/§3.9):
- **速度限幅** `limit_velocity_axial` (6 处宏量恢复点): 防闭炉挥发物射流超音速
  BGK 失稳 (ax_r8 5mm 壁 39s 爆炸)。
- **TF/TS 上限钳制** `min(max(0,S),1.0)` (AB+AA): 防紧几何快失控下 TF 无界增长。
- 验证: ax16 用修复后代码重跑**逐位一致** (钳制从未触发, 无行为回归)。
- 残余: ax 紧几何 (5mm) 气体相 rho 失稳 (1e10) 未修复 — 3D 的 VELOCITY_LIMIT
  能压住 3D 密度误差但 ax 的 r 缩放流送不够, 属研究级 (轴向 D2Q5 r 缩放)。
