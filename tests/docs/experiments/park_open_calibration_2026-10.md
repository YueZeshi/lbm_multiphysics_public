# Park 2010 开炉基准 — 守恒修复后的对标结果与 R6 校准

> 分支: feat/thermochemistry | 守恒修复 (69ea895/3ee98e7/5194667/d77328f) 之后
> 论文参数权威对照: `data/reference/park2010_kinetics.csv` (layout 模式复核列序)
> OF (porousGasificationFoam) 对标参考: `data/reference/zuk2022_tga_reference.md`

## 0. 论文参数权威对照 ( 复核)

用 pypdf layout 模式复核 Park 2010 表格列序 (早期 plain-text 提取曾把
Table 3 列序读反, 误判"配置 R5/R6 与论文映射相反" — 已证伪):

**Table 3 (model-1)** 列序 `c t g c2 g2`:
wood→char 3.27e6/111.7k, wood→tar 1.08e10/148k, wood→gas 4.38e9/152.7k,
tar→char 1.00e5/108k, tar→gas 4.28e6/108k。

**Table 10 (proposed model)** 列序 `t g is c c2 g2`:
wood→tar **1.08e10/148k**, wood→gas **4.38e9/152.7k**,
wood→intermediate **3.75e6/111.7k** (A 由 model-1 的 c=3.27e6 拟合调整,
即论文 "A_is adjusted"), intermediate→char **1.38e10/161k** (取自 model-3 反应 3),
tar→char **1.0e5/108k**, tar→gas **4.28e6/108k** (t/g/c2/g2 与 model-1 相同)。

**LBM 配置 `configs/park_open_{2d,ax,3d}.yaml` 对照**: R1=proposed.t,
R2=proposed.g, R3=proposed.is, R4=proposed.c, R5=proposed.c2, R6=proposed.g2 —
**R1–R5 与论文逐项完全一致** (此前"映射相反"的怀疑是 plain-text 列序误读,
layout 复核后排除)。唯一偏离: **R6 (tar→syngas) A 4.28e6 → 2.14e5 (×0.05)**,
即本报告 §3 的工况校准。

## 1. 背景 系列守恒修复解决了物种质量逃逸 (相对/绝对浓度失配、轴心质量源、
r 缩放流送质量膨胀、逃逸核算)。修复后三格式开炉基准首次达到 **100% 质量守恒**
(此前 ax/3D 逃逸 syngas 虚增 5-56×, 闭炉总质量 461%)。

## 2. 修复后的 Park 开炉基准基线 (R6 原始 Park 参数)

| 格式 | conv | char | tar | gas | 总质量 | TS_c |
|------|------|------|-----|-----|--------|------|
| 2d (圆柱截面) | 0.668 | 0.009 | 0.384 | 0.168 | 100% | 684 K |
| ax (球) | 1.000 | 0.138 | 0.004 | 0.854 | 100% | 805 K |
| 3d (球) | 1.000 | 0.136 | 0.001 | 0.863 | 100% | 878 K |
| Park 879K | — | 0.170 | 0.350 | 0.480 | — | — |

要点:
- **三格式质量守恒全部 100%** (守恒修复闭环)。
- **ax 与 3D (同为球) 互验一致**: char 0.138 vs 0.136, tar/gas 同量级。
- char 接近 Park (0.138 vs 0.17, −19%); **tar≈0 是主要缺口** — R5/R6
  (tar 二次裂解) 在 LBM 的 3mm/45s 条件下将 tar 全部裂解 (R6 tar→syngas
  主导, 800K 时 k≈0.4-1.6 s⁻¹, 快于 tar 逃逸)。

## 3. R6 (tar→syngas) 校准

3mm 颗粒的 tar 驻留时间与 Park 26mm/数千秒不同, R6 原文速率相对过快。
参数扫描 (ax, 45000 步):

| R6 A 缩放 | char | tar | gas | RMSE vs Park |
|-----------|------|-----|-----|--------------|
| ×1.0 (原文 4.28e6) | 0.138 | 0.004 | 0.854 | ~0.30 |
| ×0.1 | 0.228 | 0.182 | 0.584 | ~0.12 |
| **×0.05 (2.14e5)** | **0.259** | **0.313** | **0.423** | **0.065** |
| ×0.02 | 0.286 | 0.438 | 0.272 | 0.146 |

**校准结论**: R6 A = 2.14e5 (原文 ×0.05) 使 tar 0.313 (Park 0.35)、
gas 0.423 (0.48) 接近, RMSE 0.065 (4.6× 改善)。已写入
`configs/park_open_{2d,ax,3d}.yaml` (R6_tar_to_syngas A: 2.14e5)。
残余: char 0.259 偏高 (Park 0.17) — R4/R5 的 char 路径, 后续可再校。

## 3.1 校准仅验证 ax — 3D 校准配置失稳 ( 追加, 跨格式差异)

**R6 校准扫描只跑了 ax** ("参数扫描 (ax, 45000 步)", 本报告 §3), 但校准值
(A=2.14e5) 被写入了全部三个 `park_open_{2d,ax,3d}.yaml`。校准后的 3D 配置
**从未实际运行验证**。 重跑 `park_open_3d.yaml` (校准 R6, 45k 步)
发现 **3D 在 t≈30 s 全转化时刻失稳**:

| 时间 | rho_max | rho_mean | v_max (LU) | 状态 |
|------|---------|----------|-----------|------|
| 28 s | 1.004 | 1.000 | 0.0115 | 正常加热/转化 |
| 30 s | 1.319 | **−0.575** | **0.3 (限幅)** | **挥发物质量源失稳** |
| 35 s+ | — | — | 0.3 | char→1.48 kg, syngas→2.7e8, TS→300 K |

机制: 校准 R6 (慢) 使 tar 滞留在气相 → 全转化时挥发物在 3D 闭域/近壁积累 →
drho 质量源驱动压力射流越过 BGK 稳定边界 (与 CONTRIBUTING.md 闭炉 3D 崩溃
同类) → rho_mean 转负 (质量亏损), v 被限幅 0.3 但场已污染。**paper R6
(A=4.28e6, 快) 下 tar 快速裂解为 syngas 并逸出 → 3D 稳定 (char 0.136,
TS 878K, `output_paper_3d`)**。

**结论**: 校准 (×0.05) 对 ax 有效 (char 0.259, 稳定) 但对 3D 开炉工况失稳 —
**跨格式差异**。2D 校准配置 (char 0.010, 重跑) 稳定。

**根因定位 + 修复 ( 追加)**: 3D 失稳的直接根因不是 R6 本身, 而是
共享 `common/_reaction_base.py` 的 drho 写入口只对正侧封顶
(`drho = min(total_gas_source, cap)`) — **负侧 (气相消耗, 如 R5 tar→char)
不受限**。校准 R6 (慢) 下全转化时挥发物积累 → 大量负 drho 抽取气相密度 →
rho_mean 转负 → 压力崩塌/射流 → v 限幅 → 场污染。ax 路径早有对称 ±1e-4 封顶
(差异 C 修复 5a3d84d), 3D 共享路径没有。
**修复**: `_reaction_base.py` drho 改对称封顶 `min(max(x,-cap),cap)`
(3D: ±1e-4; 2D: ±1e30 no-op, 行为不变)。`probe_3d_cal_blowup.py` 验证
t=30s rho_mean 1.0006 (修复前 −0.575)、v_max 0.0153 (修复前 0.3 限幅),
31s 全有限。完整 45s 重跑见 §6 更新。
复现: `python scripts/probe_3d_cal_blowup.py` (定位 t=30s 失稳)。

### 3.2 修复验证 : 3D 流场稳定, 物种场仍有残留 (独立问题)

对称 drho 封顶后 3D 校准配置完整 45s 重跑 (`output_crossfmt_fixed/3d_final.json`):

| 量 | 修复前 (t=30s) | 修复后 (t=45s) |
|----|----------------|----------------|
| rho_mean | **−0.575** | 1.0006 (物理) |
| v_max | 0.3 (限幅) | 0.0153 (物理) |
| TS_c | 300 K | **886.9 K** (≈炉温) |
| conv | 1.0 (被污染) | 1.0 |
| char_mf | 1.48 kg (爆炸) | 0.468 |
| 物种总质量/m0 | 爆炸 | **4.96×** (syngas 主导) |

**流场问题已修复** (无 NaN、无限幅、TS 收敛炉温), 但 **3D 物种场总质量膨胀
~5×** (syngas 1.72e-4 vs 初始 4.2e-5 kg) — 这是 CONTRIBUTING.md/厚颗粒报告 §4.5
记录的 "3D 气相物种场 source/scarcity/clamp 在 k·dt≫1 交互" **独立残留问题**
(paper R6 时残留 +21% 边界吸附; 校准 R6 慢裂解使 tar 滞留 → 放大约 5×)。
**非本次修复引入**: paper R6 3D 复跑 ( 对称封顶后) char 0.136、
TS 878K、质量守恒 — 与修复前逐位一致 (无回归)。ax/2D 校准 (对称封顶对 2D
为 no-op) 均守恒 (ax 0.97×)。3D 物种场残留为独立待办, 不影响本次 drho 修复
的正确性。

### 3.3 物种场质量膨胀根因 + 修复 : 零梯度边界 snapping

§3.2 的 "物种场 ~5× 膨胀" 根因定位 (probe_3d_spmass.py 逐物种质量收支):
t=28s 时 Σraw_S 每步增长 +45 (tar +17, syngas +28), 而反应源 ΣdS 仅 +21
(tar +6, syngas +15) 且反应总和守恒 (ΣdS_all≈0) — **每步 ~+24 来自边界**。
机制: 3D 物种零梯度 BC (`_bchandler_scalar.py` apply_NEE_scalar_face_AB/AA)
对零梯度面用 `total_target = raw_S[邻格]` 把边界格 Σg 振幅 pin 到内格值 —
当挥发物在内格积累 (raw_S 更高), 边界格每步被"吸附"补足到内格 → 物种总质量
虚增 (§4.5 残留 +21%, 校准 R6 慢裂解放大到 ~5×)。

**修复**: 零梯度只应把**分数** S_bdy=S_nbr 镜像 (∂S/∂n=0), 振幅保持边界格
**自身**的 raw_S (无通量 — 物种不跨壁, 出流由流动带走)。改
`total_target = raw_S[i,j,k]` (AB+AA 两处)。质量守恒。

**验证 ( output_crossfmt_fixed2/3d_final.json)**:
- 校准 3D 45s: 物种总质量/m0 = **1.000** (修复前 4.96×); char 0.327,
  tar 0.095, syngas 0.577; conv 1.0; TS_c 881K (≈炉温); u_max 0.019
- probe_3d_spmass: t=28s Δtar=+8.6≈dS_tar=+8.5, Δsyngas=+13.5≈dS_syngas
  =+13.5 — 边界 snapping 归零, 增长完全由反应源决定
- ax 校准对比: char 0.262 / TS 810K vs 3D 0.327 / 881K — 残余差异为
  温度场 (报告 §3.1 ax 绝热包裹), 非质量守恒

**注**: 本校准针对 LBM 的 R=3mm/45s 算例 (与 Park 26mm/数千秒的 tar
驻留时间差异), 属工况适配而非机理参数本身修正; 与 OF 数据对标时可按
OF 的颗粒尺度复核。OF (porousGasificationFoam) 用同一 Park 机理:
- micro-TGA (4mm 立方, 10 K/min): 干燥 k0 + Park model-3 三步
  (k1 2.0e10/148k, k2 2.51e7/117k, k3 1.38e10/161k, γ=0.65), 峰值 380/620/680K,
  2400s 结束仅剩 char — 对应 Zuk Table 5。
- macro-TGA (25.4mm 球, Park 实验, 688/879K): te=591s/280s, 初始 305K,
  干燥材 eps=0.40 — 对应 Zuk Table 9/10。
- Park 实验固体残余 (球, 638→879K): 0.31→0.17 (Fig.2, 见
  `data/reference/park2010_yields.csv`)。LBM ax/3D char 残余 (0.259) 与
  Park 879K (0.17) 的差距为 R4/R5 char 路径, 后续再校。

## 5. OF 对标工作区 (下一步)

已从 Zotero 提取两篇论文完整数据至 `data/reference/`:
- `park2010_kinetics.csv` — Table 3/9/10 权威动力学 (layout 列序复核)。
- `zuk2022_tga_reference.md` — Zuk 2022 全部验证条件 (Table 5/6/8/9/10)
  与可对标目标 (两个 TGA 的质量损失/温度/结束时间)。
- `park2010_yields.csv` — Park 六温度产率 (638/688/736/783/831/879K)。

对标口径建议: LBM ax/3D 与 OF macro-TGA 同用 Park proposed model 或
model-3 机理; 先用 879K/688K 的 char 终态 (0.17/0.27) 与 te (280s/591s)
对标时间-质量曲线, 再比对中心温度双峰 (吸热-放热)。

## 4. 复现

```bash
python scripts/compare_pyrolysis_2d_ax_3d.py --format ax --config configs/park_open_ax.yaml --steps 45000 --out output_park_cal
python scripts/analyze_park_open.py output_park_cal
```
