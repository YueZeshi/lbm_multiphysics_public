# ax 多物理场耦合审计：develop 合并 + 批量测试报告（）

> **交接快照（，@ 32c502bf，分支 `fix/ax-scalar-transport-derivation`）**
>
> 本文档是接手入口。已完成：develop 合并（8 项修复/提交，见 §0 清单）+ 10 项批量
> 测试全部执行 + dc 泄漏根因修复（§6.2）。
>
> **接手人下一步（按优先级）—— 会话后更新**：
> 1. ~~R1 轴格 FV 链~~ **已实现并证伪**（`feat/ax-axis-fv-chain`，r_face 记账守恒
>    ✓ 但打破 dc=0 均匀不动点 1.0000→0.7772、加深 dc>0 轴柱欠量——轴泵是几何
>    种子的承重平衡结构，不能拆）。逐格审计 + 机制见
>    `ax_axis_cell_fv_derivation.md` §7。**新首项 = 轴行种子/平衡闭合**
>    （径向动量稳态推导；dc=1 投影 ON 后 0.786 是精确不动点，欠量 ∝ dc）。
> 2. **壁面质量投影翻转默认**：AB 内 BGK+MRT 双分支投影已补齐（§6.3）；
>    剩余 = 写进 `native_guo2009_axisym.py` oracle + AA/SLBM/plain 格式
>    parity + 边界仲裁复验，然后 `set_wall_mass_projection` 默认 ON。
> 3. 放热峰形状专项（§5，ax↔3D 唯一实质缺口）。
> 4. ~~Forchheimer 解析门替换~~ **已修订落地**（§7）：解析门前提被实测推翻
>    （种子支配 |u|，定常比值 BGK 0.8018 / MRT 0.8499 ≠ 0.9983）；现为投影
>    ON 定常钉住门。Forchheimer 定量 V&V 等种子闭合。
>
> 注意：`thick_particle_3d_r13.yaml` / `thick_particle_3d_dt5e4.yaml` /
> `thick_particle_ax*_dt5e4.yaml` 现为**精确体积 + mode 20** 的公平对比配置
> （包络 bug 已修，fcde49d8）；ax 配置已写 `scalarStreamMode: 20`。
> 壁面质量投影尚未配置化/默认化——接手项 2。

## 0. 提交清单

| commit | 内容 |
|---|---|
| `865192f4` | fix(app): ax 流动初值崩溃（merge 回归，skipSolid 掩码把 v 的向量轴当网格轴）|
| `5e880a2e` | chore(lint): 全仓 ruff 317→0 + 3 个 F821 真 bug（见 §1.2）|
| `fcde49d8` | fix(ax): set_porous_solid 二值化包络（volumeFraction 失效根因，见 §2）|
| `bc49e184` | fix(config): scalarStreamMode 对 radiation:false 配置是死代码（见 §3）|

## 1. lint 清理（317 → 0）

- 自动：131 W293、96 I001、21 E401、18 F401、12 F541、10 W291（ruff --fix）。
- 手动：25 F841（scripts 一次性探针的遗留赋值）。
- **F821 揪出 3 个真 bug**：`ax_dual_format_stability.py` 模块级用 `np.log`
  但 numpy 只在函数内导入（加密阶报告触发 NameError）；
  `probe_pine3d_chem.py` 引用未定义 `wood_before`（应为 `snap["wood"]`）；
  `benchmark_ax_3d_thermal.py` `_configure_3d` 用了只有 `_configure_ax` 定义的 `L`
  （3D 基准一调就 NameError）。
- **既有环境问题（非本次回归）**：`pytest tests/core` 全量在 test_taichi_kernels.py
  深处原生崩溃（access violation，HEAD 复现，位置漂移 74%↔93%）——长 JIT 序列
  同进程累积不稳定；deselect 该文件后 344 passed 全绿。

## 2. 批测 #1/#3（P0）：volumeFraction 反常 —— 根因修复

**现象**：精确体积配置 conv 2.08%→1.22%、TS_c −13 K（反直觉：质量少了反而更冷）。

**场差分分解**（`_tmp/probe_ts_profile_ab.py` + `analyze_ts_profile_ab.py`）：
- vf 的热固体场积分 = **138.2 mm³**（精确球 113.1 的 **1.22 倍**）—— 不是几何象限偏差；
- 化学 IC 的 wood 质量 = 4.5239e-5 kg = **精确** 113.1 mm³；
- **根因**：ax `set_porous_solid` 把几何掩码 `(mask_s > 0)` 二值化 → 分数占据被
  压平成"包络"（所有触及格记满格）；共享 2D/3D 路径的 `_occupancy_fraction`
  docstring 明确禁止这样做（"re-binary would undo the correction"），ax 覆写
  早于 volumeFraction、从未同步。热质量（+22%）与反应质量（精确）不一致 +
  表面外扩一层格 → 中心加热变慢。

**修复后（vf2）**：固体积分 113.10 mm³（机器精确）；P/V 一致性恢复
（novf 12.26 / 包络 11.74 / vf2 12.35，±2.5% 内）；TS_c 608.2 K、conv 0.85%。
回归：`tests/axisym/test_ax_porous_solid_fraction.py`。

残差：novf（阶梯 +6%）比 vf2 中心热 16 K —— 二阶几何放置效应（阶梯面伸入
更热气体 + 部分格输运），由 #2 的公平对裁决。

## 3. 批测 #6（P1）：配置键 scalarStreamMode 失效 —— 修复

`basic.scalarStreamMode` 的应用代码在 `load_radiation_properties` 的
`if not isRadiation: return` **之后** → 所有 `radiation: false` 配置（全部生产
热解算例）此键是死代码。复现：DT=1e-3 配置裸跑 scalarMode=16 → t=10s 撞
2000K 钳制、conv 70%（mode16 默认缺陷的配置路径复现；对比脚本一直显式传
`--scalar-mode` 掩盖了它）。修复：提取 `load_scalar_stream_mode()` 并在
runner 无条件接线；两个生产 ax 配置写入 `scalarStreamMode: 20`。
回归：`tests/axisym/test_ax_scalar_mode_config_key.py`。

## 4. 批测结果总表（t=20 s，除注明外）

| # | 运行 | m0 (kg) | conv | TS_c (K) | 判读 |
|---|---|---|---|---|---|
| — | ax novf（阶梯 +6%，基线复现）| 4.8066e-5 | 2.08% | 624.25 | merge 后逐位一致 ✓ |
| — | ax vf（修复前，包络 +22%）| 4.5239e-5 | 1.22% | 611.2 | 反常（§2 根因）|
| — | ax vf2（修复后，精确）| 4.5239e-5 | 0.85% | 608.2 | 精确几何 ax |
| 2 | 3D novf（体素 −7%，DT=5e-4）| 4.2000e-5 | 5.26% | 647.6 | **3D DT 敏感**：vs DT=1e-3 历史值 4.08%/641.7（+29%）|
| 2 | 3D vf（精确）| 4.5239e-5 | 0.39% | 594.7 | 精确几何 3D |
| 6/7 | ax DT=1e-3+子循环（配置键修复后）| 4.8066e-5 | 2.00% | 626.7 | ≈ dt5e4 基线（等效性 ✓）|
| — | ax mode16 裸跑 | 4.8066e-5 | 69.4% | 2000K 钳制@10s | 默认路径缺陷复现（配置键修复后消除）|

**公平精确几何对（#2 裁决）**：ax/3D conv = 0.85/0.39（比值 2.2×，方向反转——
旧几何下是 0.40×）；TS_c = 608.2/594.7（ax 反超 +13.5 K，旧几何 −23 K）。
旧 ±7% 双向体积偏置确实主导了旧对比；精确化后 20s 快照上 ax 略超前
（在 Arrhenius 陡坡上，相位差 ~1-2 s 量级）。

## 5. 批测 #8（P2）：100 s 长时程（精确几何双腿，200k 步）

| t(s) | ax conv | 3D conv | ax TS_c | 3D TS_c |
|---|---|---|---|---|
| 20 | 0.0085 | 0.0039 | 608.2 | 594.7 |
| 30 | 0.318 | 0.189 | 687.9 | 676.0 |
| 40 | 0.943 | 0.874 | 735.6 | 733.6 |
| 45 | 0.999 | 1.000 | 766.5 | **903.4** |
| 60 | 1.000 | 1.000 | 825.1 | 873.6 |
| 100 | 1.000 | 1.000 | 867.4 | 873.1 |

- **相位差消失**：两侧都在 t≈42-45 s 完成转化（ax 略超前）——旧几何下的
  "ax 瞬态滞后 5-10 s"（§2k++）主要是体积偏置伪影。
- **终态一致**：char_mf ax 0.1505 vs 3D 0.1491（**1%**）；都收敛炉温。
- **残余差异（唯一开放的 ax↔3D 缺口）**：R4 放热峰形状——3D 中心过冲
  **903.4 K @45s（+30 K 超炉温）**，ax 完全不过冲（单调 867.4→收敛）。
  峰值正在颗粒核心=轴线上 → 嫌疑：①轴格 in-cell 换热的平滑效应（r₀=dx/2
  环带体积 vs 3D 的完整核心格）；②轴柱 TS 输运的 peak 锐度。建议专项：
  单格换热闭合的峰形成分析（ax 侧重复 §2k++++ LTNE 弛豫夹具，加 R4 型
  体积源，对照 3D 同夹具）。

### 5.1 续（ 第二会话）：峰缺失的定量化 + 文献裁决

**放热峰应该存在（文献+实验裁决）**：Park 型中间产物机理（wood→intermediate→
char，R4 成炭步 ΔH=−300 kJ/kg 强放热）的单颗粒模型文献一致复现**核心温度
超调**：Ciesielski et al. 2017（OSTI 1376536，用 Park 机理）"The temperature
overshoot reported by the experiment at the center of the particle is also
captured well with the 1-D model due to the exothermic heat of reaction"
（超调是**实验观测**）；Bates & Ghoniem 2014（Fuel）"Model predicts particle
temperature overshoot…exothermic reactions"。所以 **ax 的单调无超调是 ax
缺陷**，3D 的 +30 K 过冲是正确的定性行为。

**ax 精细曲线**（`--steps 100000`，DT=5e-4，0.5 s 分辨率，
`_tmp/peak_cmp/ax_timeseries.csv`，分析脚本 `scripts/probe/analyze_peak_comparison.py`）：

- TS_c 平滑爬升 608(20s)→735.5(40s)→766.4(45s)→795.5(50s)，50 s 内无超调；
- **R4 放热存在但弱**：dTS_c/dt 在 35 s 谷底 4.4 K/s 后回升到 44-45 s 的
  6.6 K/s（对应 global intermediate 库存 4.7e-6 kg @38s 峰值开始被 R4 消耗）；
- **能量核算**：40-45 s 窗口全局 intermediate 消耗 ~2.3e-7 kg/s → 若全部
  R4 热留于颗粒，等效 ~1000 K/s；实测核心仅 +6.6 K/s——放热大部分发生在
  外壳（表面更热，k_R4 大），核心只分到自己那份 + 传导入热；
- **无失控的定量解释**：6.2 K/s 与"intermediate 按体积均布、k_R4(735K)≈0.05
  1/s"的慢烧速率一致——ax 的核心在 40-45 s 没有进入失控正反馈；3D 从**同一
  状态**（TS_c 735.6 @40s 两侧相同）在 5 s 内冲到 903.4（+34 K/s）。

**失控触发的差异判据**（3D 有、ax 无，待 3D 精细曲线判别）：失控需要核心
的 R4 产热 > 传导损失。从同一 735.6 K 出发，ax 走了慢烧分支。嫌疑排序：
① **3D 核心格的中间产物局部浓度**远高于 ax 轴格（反应壳层内移后残余
wood/intermediate 集中在核心——两格式的核心空间表示不同：3D 中心格
0.125 mm³ vs ax 轴格整个 r∈[0,dx] 圆盘；intermediate 是 FIX 物种无输运，
其分布由各格局部 ODE 决定，格间差异来自温度历史）；② 核心传导损失系数
（TS 传导已 Bessel 机器精确——线性正确，但失控期的非线性梯度下 mode-20
轴链接账的等效扩散未单独验证）；③ 交换/热容路径已格式对齐（
审计 difference B 已修，FIX 物种无轴 quirk，R4 速率不受物种轴问题影响）。
3D 精细腿在跑（`_tmp/peak_cmp/3d_timeseries.csv`，JIT 冷缓存慢）；
判别实验设计：核心格 intermediate 局部质量 + R4 局部放热率逐 0.5 s 采样，
ax/3D 双腿对比——失控触发时刻的局部状态差即根源。

### 5.2 续（）：3D 精细曲线到位——失控过程完整解析

双腿 0.25-0.5 s 分辨率曲线（`_tmp/peak_cmp{,_comp}/`）给出失控全过程：

| t | 3D TS_c | 3D dT/dt | ax TS_c | ax dT/dt | 3D inter | ax inter |
|---|---|---|---|---|---|---|
| 40.0 | 733.6 | 10.4 | 735.8 | 5.4 | 4.70e-6 | 4.59e-6 |
| 41.0 | 747.0 | 15.7 | 741.4 | 5.7 | 4.60e-6 | 4.40e-6 |
| 42.0 | 770.3 | 29.9 | 747.3 | 6.1 | 4.13e-6 | 4.13e-6 |
| 43.0 | 835.5 | 105 | 753.6 | 6.4 | 2.49e-6 | 3.79e-6 |
| 43.75 | **920.0** | (峰值) | 758.5 | 6.5 | 9.9e-8 | 3.49e-6 |
| 45.0 | 903.4 | −9.4 | 766.7 | 6.6 | 1.3e-11 | 2.93e-6 |
| 50.0 | 880.8 | −2.2 | 795.8 | 4.7 | 6.3e-22 | 7.7e-7 |

- **3D 失控全程**：40.5 s 起加速（12.5 K/s），43.25 s 跨越炉温，43.75 s
  峰值 920 K，随后 −9 K/s 弛豫。**全局 intermediate 在 43.5 s 前后一次性
  耗尽**（4.7e-6 → 0.1e-6，3 s 内烧完）——失控把残余中间产物全部吃掉。
- **ax 无失控**：dT/dt 恒 4.4-6.6 K/s（R4 的放热 bump 存在但不加速），
  intermediate 50 s 后仍余 7.7e-7 慢烧。
- **判别读数**：40 s 两侧同态（T 735、全局 inter 4.6e-6、conv 94%），
  0.5 s 后 3D 的 dT/dt 已是 ax 的 2.3×。失控判据是**局部**产热 > 局部
  导热损失：3D 核心格（0.125 mm³ 点格，六邻同温、损失趋零、局部中间
  产物浓度集中）越过点火交叉；ax 轴格（圆盘格 + mode-20 轴链接账的
  等效导热更强）未越过。
- **下一步判别实验**（就绪待跑）：双腿加核心格 intermediate 点采样
  （sampling point item），量 40-44 s 的局部浓度比——若 3D 核心局部
  浓度 ≫ ax 轴格，则峰缺失是"轴格表示平滑了局部组成梯度"（几何表示
  层面，需核心格加密或多块）；若局部浓度相近而 dT/dt 仍分化，则损失侧
  （mode-20 轴链接账的等效导热）是主因。

### 5.3 续（ 第三会话）：核心格点采样判别——组成平滑证伪，热侧定案

判别实验（§5.2 设计）落地：双腿从生产配置派生 scratch 配置（endTime 46 s、
采样 0.25 s、核心/外壳 intermediate/wood/char/TS/TF 点采样；arch=cpu——
本机 arch:gpu 静默落 Vulkan 且 SPIR-V 拒 u64）。配置生成
`_tmp/peak_cmp2/make_configs.py`，对比脚本 `_tmp/peak_cmp2/compare_legs.py`，
数据 `_tmp/peak_cmp2/{ax,3d}/sampling/`。轨迹与 §5.2 曲线复现一致
（TS_c@40：3D 733.8 / ax 735.8；46 s 场峰温 891.9 / 891.7 K）。

**判别读数（决定性）**：

| t | TS 3D/ax | dT/dt 3D/ax | int_core 3D/ax | wood_core 3D/ax | k_R4·int 3D/ax |
|---|---|---|---|---|---|
| 38.0 | 717.3 / 725.5 | — | 38.4 / 41.3 | 119.6 / 68.2 | 1.0 / 1.5 |
| 40.0 | 733.8 / 735.8 | 10.8 / 5.4 | **41.6 / 41.5** | **63.9 / 32.1** | 2.0 / 2.1 |
| 41.0 | 747.2 / 741.4 | 26.9 / 5.6 | 41.6 / 40.4 | 19.0 / 18.2 | 3.2 / 2.5 |
| 42.0 | 770.7 / 747.3 | 92 / 6.0 | 39.0 / 38.4 | 15.6 / 11.0 | 6.6 / 3.0 |
| 43.0 | 837.0 / 753.6 | ~500 / 6.3 | 25.8 / 35.8 | 0.7 / 5.4 | 32 / 3.4 |
| 43.75 | 919.5 / 758.5 | (峰) | 0.2 / 33.3 | 0.0 / 3.2 | — |

- **①组成平滑假说证伪**：40 s 交点态两侧核心 intermediate 几乎相同
  （41.63 vs 41.48 kg/m³，±0.3%）——ax 轴格没有"表示层平滑掉"的
  局部组成亏空，失控燃料库存两腿一致。
- **②热侧定案**：同一局部状态（T 差 2 K、intermediate 相同 → 化学
  速率相同）下核心 dT/dt **已差 2 倍**（10.8 vs 5.4 K/s @40 s）。这个
  2× 出现在任何化学放大之前——只能是输运/热分配层：3D 核心点格
  与 ax mode-20 轴格对"反应热沉积 + 传导散热"的等效响应不同。
  随后 k_R4(T) 指数放大这个 2×：3D 在 ~42.5 s 越过点火膝点，
  1 s 内烧尽库存冲到 920 K；ax 慢热支路始终亚临界（40-45 s
  q_R4 214→1242 kW/m³ 线性增长，无自加速）。
- **轨迹形态**：3D 核心先冷后快（38 s 冷 8 K → 40.5 s 反超 → 失控），
  ax 轴格单调热支路。wood_core 全程差 2 倍（3D 核心木滞后）——
  同一输运层差异的组成侧签名；char_core 相应超前（ax 9.3 vs 3D 6.0
  @40 s）。TF−TS 核心分配两腿相似（~+20 K 直至失控翻转），排除
  气固分配为主因。
- **裁决**：峰缺失不是几何表示的组成平滑（§5.2 嫌疑①排除），
  是**轴格热响应系数**（嫌疑②）：mode-20 轴格在耦合算例中的等效
  热惯性/传导大于 3D 点格（线性传导虽 Bessel 机器精确，但那是
  无源线性问题；有源耦合下的核心格热预算未单独验收）。

**下一步（已就绪）**：轴/核心格局部能量预算审计——0.25 s 分辨率
分解 dTS_core/dt = 传导入 + TF→TS 交换 + R4 放热 − R1/R2/R3/R5/R6
吸热，双腿对比定位 2× 所在项。实施约束：生产内核零接触（复刻内核
探针范式，见守恒缺陷定位方法论）；采样点框架（本节 scratch 配置）
可直接复用为基准数据。

### 5.4 续（ 第四会话）：局部能量预算审计——输运忠实，分歧在剖面形成层

三层审计（工具 `_tmp/peak_cmp2/budget_phase1.py` / `alpha_sweep.py` /
`probe_ax_energy_budget.py`，数据 `ax_budget_profile.csv`）：

**第一层（点采样预算，§5.3 数据复用）**：核心格 dTS/dt = 化学 + 交换 +
传导（残差）。40 s 交点态：化学速率两腿相同（T、intermediate 相同），
交换温差相近（23 vs 25 K）——**2× 不在化学与交换**；残差（传导）3D
+8 K/s 增长 vs ax +2.5 K/s 衰减——**分歧在传导项**。

**第二层（α 扫描，排除算子缺陷）**：生产 TS 扩散率 regime
（α_lu=6.8e-4 → ω≈1.95 钳制）从未被传导验收覆盖（既有 Bessel/slab
夹具全是 α=0.05 安全区）。补测：mode-20 圆柱 J0 本征模衰减在
α∈{5e-2…6.8e-4} 全区精确（轴环误差 ≤1.8e-3）——**单纯扩散在 ω≈2
无饥饿，算子无罪**。

**第三层（仪器化生产算例，轴柱 0-3 环原位预算）**：残差与各环自身
剖面的 D∇²T 之比 0.9-2.3 且随时间收敛到 1（偏差是 4 环浅剖面
Laplacian 的估计噪声）——**ax TS 输运对自己的剖面忠实**。

**裁决：峰缺失的分歧点在剖面形成层，不在输运算子**。因果链：3D 核心
早期更冷（38 s 冷 8 K；其 2× 剩余 wood 吸热负荷一致）→ 剖面陡 →
传导聚焦随时间超线性增长（+8→+24 K/s）→ 42.5 s 越过 R4 点火膝点；
ax 轴柱暖而平（核心早热、梯度浅）→ 传导弱且衰减 → 恒亚临界。这与
验收阶段已知的 ax↔3D 耦合缺口（20 s conv 0.47×、TS_c −22 K）同源——
峰缺失是该早期剖面的下游显现，不是独立缺陷。

**下一步（按裁决设计）**：
1. **1D 球对称 LTNE 热解 oracle**（真裁决）：单径向坐标、双温度
   （TS/TF + 交换）、Park 六反应、边界炉温——method-of-lines 参考解，
   两腿 38-44 s 核心剖面与其对比即知哪条分支是连续介质正确的；
2. TF（气）侧预算探针：轴柱孔隙气 25 K 过热（相对固相）的来历
   （交换借方 vs 反应热路由 vs TF 输运），0-20 s 早期剖面形成窗。

## 6. 批测 #5（P1）：轴柱密度泄漏 —— 重定性 + 收敛裁决

`_tmp/probe_axis_leak_refine.py`（dc=1.0/eps=0.75，nr∈{16,32,64}，12000 步）：

| nr | rho_axis@12k | rho_mean@12k | 赤字 1−rho_axis |
|---|---|---|---|
| 16 | 0.521 | 0.441 | 0.479 |
| 32 | 0.581 | 0.809 | 0.419 |
| 64 | 0.643 | 0.923 | 0.357 |

- **不是轴线柱泄漏而是全局质量流失**：rho_mean 全域单调下降（nr=16 掉 56%）；
  轴柱只是径向结构的最深点。09030c54 的"axis-column leak"提法需修正。
- **nr 加密不收敛**（赤字缓降、远离 0）→ **方案级缺陷**（非纯分辨率），
  与 β·L 稳定天花板（§2i 的 0.5-1.9）一致：dc=1.0 在 Darcy 长度 ~1 格的
  包络之外。
- 生产相关性：dc_lu=0.625 仍在边际区；2000 步生产探针轴柱 0.993（温和），
  100 s 长时程温度/转化结论不受影响。

### 6.1 续（同日第二轮）：ΣΣH 真泄漏的定位与排除表

判别实验（`_tmp/probe_ssH_discrimination.py` + 单步逐槽审计 + 路径对照）：

1. **ΣΣH 本身线性流失**（−54%/12k 步 @dc=1）——**真泄漏**，推翻
   ax_axis_cell_fv_derivation §3 的"重排为主"假设；
2. **u 无关**：drive=0（静止态）泄漏率与 drive on 逐位相同（−38.3808%
   vs −38.3800%）→ 不是拖曳力量级（∝u），是 dc 门控的结构项；
3. **单步审计**：dc=1 静止态源逐格 dH ≠ 0（轴 −1.4e-2，壁行 +2.6e-2），
   dc=0 精确为 0 —— **推翻先前"源质量矩 4 阶太小"的证伪**（该审计用了
   精确 (u=0,a=0) 态，漏掉折叠诱导的伪 u_r）；
4. **但源质量矩投影（`set_source_mass_projection`，ΣS=0）不闭合泄漏**
   （−31.20% vs −31.20%）→ 泄漏不只经由 ΣS；
5. **壁盖章非根因**：四种闭合全泄（nees −31% 最轻，bb −40%，neebn −51%，
   neeb 爆炸）；post1 参考的盖章质量投影（`set_wall_mass_projection`）
   与 bb 结果逐位一致（−40.4986%）→ 盖章公式无关；
6. **strict 独有**：同夹具 legacy 路径 dc=1.0 **8000 步完美守恒**
   （ρ≡1.0000），strict 泄 → 泄漏在 strict 变换速度/源代数
   （几何 u_r 种子 1/(6r_lu) × 拖曳的隐式解 denom=1+0.5β）内部。

**两个研究钩子保留（默认 OFF，均为已证伪的负结果，按仓库惯例留档）**：
`set_source_mass_projection` / `set_wall_mass_projection`（`_io.py`，
`_core._source_mass_projection` / `_wall_mass_projection`，编译期门控，
默认路径逐位不变——oracle 生产测试 9 passed 复核）。

### 6.2 续（）：泄漏定位与修复 ✓

推翻 6.1 的"两个投影均无效"结论中的第二个——**壁面投影方向是对的，参考
算错了**。定位链：

1. 逐槽审计（proj ON 仍泄 −0.12/步）+ bb ≡ post1 投影逐位一致的矛盾 →
   唯一自洽解释：ΔΣΣH = Σstamp − Σdropped，投影的 **m_out 参考 ≠ 内核
   真实丢弃的 post**。根因：内核体相碰撞用 `_macro_local` 返回的加速度
   （隐式 Darcy 解 + 几何 u_r 种子），而投影（和 bb/研究闭合分支！）用
   `_acceleration_at_velocity` 重导——不同 a → 不同 post1 → 参考质量错。
2. **修复**：投影的 m_out 改用 `_macro_local` 的（u1, acc1_macro）——
   壁格无质量流约束的精确反射质量，保留 paper 闭合的非平衡形状。

**修复后实测**（`_tmp/accept_wall_projection.py`）：

| 工况 | ΣΣH 漂移/8k 步 | 其它 |
|---|---|---|
| dc=1.0（原 −31.2%） | **+0.00000%** | rho_mean 0.588→0.965 |
| dc=0.3（原 −9.5%） | **+0.00000%** | u_core 向 Darcy 终态靠拢 |
| dc=0.0 | +0.00000% | 静止不动点保持（ρ≡1.0000）|
| 空管 Poiseuille nr=16/32 | +0.0000%/+0.0012% | R²=0.99999991/0.99999847 |
| Brinkman dc=0.1/0.3 | +0.00000% | L2=0.004/0.001（门 0.055）|
| 生产热解 40k（dc_lu=0.625, m20） | sumH 平坦 | conv/TS_c 与修复前逐位一致（0.85%/608.16K，温和泄漏区投影宏观中性）|

回归门：`tests/axisym/strict/test_guo2009_wall_mass_projection.py`
（dc=1 守恒 / 无修复负对照 / dc=0 静止保持）。

**bb（研究闭合）同病**：其 post1 用 `_acceleration_at_velocity`，反射质量
≠ 内核丢弃质量 → bb 泄更多（−40.5%）的同族解释；如需继续使用 bb 应做
同样的加速度一致化。

**默认仍 OFF**（acceptance-first）：翻转需把同一投影写进
`native_guo2009_axisym.py` oracle、并解决四格式 parity（AA/SLBM 无投影）
与全部边界仲裁复验——列为下一步。

### 6.3 续（ 晚）：MRT 分支投影补齐（AB 内 parity 完成）

`set_wall_mass_projection` 此前只接线 NEES 盖章的 BGK 分支——MRT 腿
名义 ON 实际仍泄（dc=0.3 夹具 rho_mean 1.009→0.969/12k 步，ratio
持续爬行）。已把同一 m_out 反射约束补进 MRT 分支（m_out = 壁格自身
post-collision 外向三链，用内核同款 `_macro_local` 配料 +
`_collide_mrt`；编译期门控，OFF 路径不变）。修复后 MRT 与 BGK 一样
定常：rho_mean 1.0175 恒定（2k–12k 步）、Forchheimer ratio 钉死
0.8499（±1e-4）。剩余 parity 缺口：AA/SLBM 格式（无盖章结构，需
格式特定的等价约束）+ plain。

### 6.4 续（ 深夜）：AA 路径投影补齐（parity 再进一步）

AA 的盖章语义与 AB 不同：AA phase A 把壁格自己的外向 post **原位反弹**
进自己的内向槽，phase B 再用 NEES stamp 覆盖——stamp 丢弃的正是壁格
自身碰撞的外向三链。AA 未投影时泄得更猛（dc=1：**−10.5%/2k 步**，
AB 同期为 −31%/8k）。移植：`_aa_wall_m_out`（m_out = 相位 A 产生的
外向三链，interior 配料 `_macro_local` + `_collide_mrt`/BGK 公式），
接入 `aa_prepare_wall` 与 `aa_prepare_wall_twisted` 两个变体
（编译期门控）。修复后 AA dc=1：**+0.026%/2k 步**守恒、rho_mean
恢复 0.965。回归：`test_aa_wall_projection_conserves_dc1`。
**四格式 parity 现状：AB(BGK+MRT) ✓、AA(BGK) ✓；剩 SLBM/plain +
生产族复验（默认仍 OFF）。**

## 7. 批测 #9（P3）：Forchheimer 0.84 门 → 解析门替换**不可行**（ 修订）

- 解析终态（dc=0.3, fc=0.3, ν=0.2, a=2e-5）：二次项在该工作点几乎不起作用
  （u_forch/u_lin = **0.9983**）；0.84 门是 **500 步瞬态比值**，无解析依据。
- merge 后实测：BGK 0.804（**通过**；此前 0.850 失败）——但 MRT 腿仍失败
  （`test_rong_forchheimer_reduces_flow_and_preserves_ab_aa_parity[1]`）。
- ** 实测推翻"跑到终态即可解析门"的前提**：壁面投影 ON 后状态
  完全定常（BGK u_lin 2.2929e-4 从 2k 到 12k 步恒定），但定常比值是
  **BGK 0.8018 / MRT 0.8499**，远离解析值 0.9983，且 20k 步不向它收敛。
  **根因（格式级发现）**：二次拖曳作用于 |u|，而几何 u_r 种子（
  `_macro_local` 的 1/(6 r_lu) 项，处处 ≥ ~1/6 下限）在微尺度驱动
  （uz ~ 2e-4 ≪ ur_seed ~ 0.17）下完全支配 |u|——fc 退化为有效线性
  拖曳 γ·ur_seed ≈ 0.04，与 Darcy 的 β = 0.045 同量级。要让二次项
  真正可见需要 uz ≫ ur_seed（驱动大 ~3 个量级，撞压缩性界限）或先落地
  轴行/全场种子闭合（与 §10-2 的 R1 证伪同源，见
  ax_axis_cell_fv_derivation.md §7）。
- **处置**：0.84 魔数门移除；改为（a）"Forchheimer 减流 + AA parity"
  短时程门（无魔数上界），（b）投影 ON 的**定常比值钉住门**（逐碰撞
  模型实测常数 BGK 0.8018 / MRT 0.8499 ± 2%，回归
  `test_forchheimer_steady_ratio_with_wall_projection`）。MRT 腿的
  `max|v_raw| < 1e-3` 界改为只约束轴向分量（MRT 的 v_raw 径向含未抵消
  种子 ~0.17，既有行为，被旧的 0.84 门提前中止而从未暴露）。
  Forchheimer 的定量 V&V 在种子闭合落地前保持**降级为定常回归**。

## 8. 批测 #10（P3）：气固换热保留律

`_tmp/probe_exchange_retention.py`（无限热库 LTNE 夹具，0.3s/600 步）：

| 名义 dK/0.3s | 保留率 | ω_nom/钳制 |
|---|---|---|
| 2.865 K | **99.6%** | 1.786–1.998 / 1.950 |
| 28.65 K | **97.4%** | 同上 |
| 286.5 K | **78.6%** | 同上 |

- **保留率只依赖每步源强，与 ω 钳制无关**（三档 D_s 的 ω 不同、保留率逐位
  相同）——修正 §2k++++ 的"(1−ω/2) 钳制"归因：机制是**单步源超过碰撞松弛的
  同化能力**时的非线性欠送达。
- **生产工作点**（h·a=1e5 → 名义 28.65 K/0.3s）保留率 97.4%，缺口 −2.6%。
- 修复方向：源项子循环（同径向-FV 子循环家族）或按单步松弛同化上限分段
  施加。优先级低（−2.6% 远小于其它不确定性）。

## 9. 批测 #4：conv 相位表（汇总自 §4/§5 数据）

ax（修复后精确几何）：conv(t=20/30/40/45s) = 0.85%/31.8%/94.3%/99.9%；
3D（精确几何）：0.39%/18.9%/87.4%/100%。诱导期（~12s）与起飞相位两侧一致；
20s 快照的 conv 差是陡坡上的相位平移（~1.5s），非机制差异。

## 10. 剩余开放项（ 会话后更新）

1. **轴行种子/平衡闭合**（新首项，取代已证伪的 R1 链重加权）：dc=1
   投影 ON 后 ρ_ax = 0.786 是精确不动点、欠量 ∝ dc——需要径向动量
   稳态推导 + 轴行专用 ur 种子/源项（`ax_axis_cell_fv_derivation.md`
   §7 审计数据已备）。同源问题：Forchheimer 微驱动 V&V 被种子支配（§7）。
2. **放热峰形状**（§5）：ax 不复现 3D 的 +30K 中心过冲 —— 唯一实质
   ax↔3D 缺口（P1）。
3. **壁面质量投影默认化**（§6.2/§6.3）：AB 内 BGK+MRT 已齐；剩 oracle
   转写 + AA/SLBM/plain parity + 边界仲裁复验（P2）。
4. novf vs vf2 的 −16K 二阶几何放置效应（§2 残差，P2）；换热源子循环
   （§8，−2.6%，P3）。
5. 既有：mode16 默认路径缺陷（已由配置键规避，翻转默认仍需全生产族
   复验）；tests/core 原生崩溃（环境性，JIT 序列隔离可绕）。

## 复现

```bash
# §2 场差分 A/B
.venv/Scripts/python.exe _tmp/probe_ts_profile_ab.py <cfg> <tag> 40000
.venv/Scripts/python.exe _tmp/analyze_ts_profile_ab.py novf vf vf2
# §5 泄漏收敛
.venv/Scripts/python.exe _tmp/probe_axis_leak_refine.py
# §8 100s 双腿
scripts/cases/compare_pyrolysis_2d_ax_3d.py --format ax --steps 200000 --out output_ax_100s_vf
scripts/cases/compare_pyrolysis_2d_ax_3d.py --format 3d --config configs/thick_particle_3d_dt5e4.yaml --steps 200000 --out output_3d_100s_vf
# §10 保留律
.venv/Scripts/python.exe _tmp/probe_exchange_retention.py
```
输出：`output_ax_100s_vf/`、`output_3d_100s_vf/`、`output_3d_ab{,_vf}/`、
`output_ax_audit{,_novf,_vf2,_m16}/`、`output_ax_dt1e3_cfg20{,b}/`、`_tmp/tsprof_*.npz`。

## 11. 守恒审计（ 第二会话）：质量/能量分层验证

夹具：`scripts/probe/probe_conservation_audit.py`（生产配置裁剪版，16×16，TS=900 K
预激活反应）。

### 11.1 质量

| 层 | 夹具 | 结果 |
|---|---|---|
| FIX 反应链 | M1: wood→inter→char（R3+R4，全程转化） | **精确守恒**（±0.000%，wood 2.4e-8→0，char→2.4033e-8）|
| 非 FIX 交付+输运 | M2: wood→tar，全域积分 | **守恒**（+0.15% 僵冷爆发瞬态后回落；tar 扩散出颗粒属物理）|
| 流场 ΣΣH | dc 通道（同日 R1 实验） | 投影 ON：~1e-6/8k 步 ✓ |
| **生产算例预算** | 50 s 时序全物种积分 | **+0.16% 系统性质量生成**（30s +0.03% → 50s +0.16%，主反应期累积）——**真实的小缺陷，开放** |

教训：M2 初测的"−99% 质量损失"是测量窗口错误（只积分颗粒内格点；
tar 扩散到颗粒外气相是物理）。守恒审计必须全域积分。

生产 +0.16% 生成的嫌疑：~~wood 耗尽格上稀缺缩放/自限钳位的 f32 ulp
不一致~~（同日第三轮 M3 实验排除，见 §11.1.1）。

### 11.1.1 续（同日第三轮）：生成源锁定在输运内核——反应/钳位无罪

**M3 决定性实验**（纯输运、零反应、tar 团块 IC，
`scripts/probe/probe_conservation_audit.py M3`）：ΣΣH_tar 在无任何化学的情况下
漂移 **+0.085% → +0.097%**/3k 步——生成在 `step_ab_scalar_sources`
的输运里，与反应/钳位/稀缺缩放无关（M1 已证反应侧精确）。

**逐阶段审计**（`scripts/probe/probe_stage_audit.py`，手工按 _step_ab 顺序调用
内核，每阶段测 ΣΣH）：泄漏出现在 `step_ab_scalar_sources` 内部（IC
团块最大梯度下 d(G) 最高 +8.8e-4/步）；macro/BC/swap/sync 各阶段逐位
干净。

**代码排除表**：碰撞代数精确（dS=0 时 ΣHeq=ΣH）；源交付全权重精确
（`H_out[q] += r·invar·dS`，Σinvar=1）；流送写值 pure-shift（
守恒修复后）逐值保持；边界反射/周期回绕为双射。泄漏是强梯度下内核内
某条路径（负 Population 折叠/边界反射/记账交互）的激活行为——需要
内核内部分段插桩（碰撞后 vs 流送后 vs 折叠后）定位到行。

**mode-20 TF-twin 记账移植：已试、已撤销**。把 TF 的 mode-20 反馈记账
移植到物种后发现：mode-20 族是 **flux 控制器**（把链路交换强制改写为
F_des，全局质量变化 −Σdelta 且无对侧补偿）——对 TF/TS 可接受（要害是
温度与通量精度，已有 Bessel 验收），对物种库存是错误的药（强梯度下
比裸流送漂得更多）。撤销；物种的正确修法需要**质量中性**设计
（pure-shift + 全局可 Telescope 的成对修正，或让裸流送本身守恒），
作为独立 feature 立项（N2 闭环回归必须同行）。

### 11.1.2 续：replica 定位到轴线行 f32 舍入 + rest 格补偿修复 ✓

replica-kernel 探针（`scripts/probe/probe_replica_audit.py`，按格记录
读入/碰撞后/写出三点 ΣH）：碰撞泄漏全部集中在**轴线行 (0,j)**，
量级 7.45e-9 = 局部 H 的 1-2 ulp——轴行平衡分布被几何 u_r 种子极化，
方向平衡的 f32 舍入在该行**系统性正向**（+1.9~3.8e-6/行·步，与 M3
漂移速率同量级）。流送/边界逐格干净。

**修复**：物种碰撞后把舍入残差记入 rest 格
（`H_collided[0] += (in_sum + r·dS) − col_sum`）——构造性精确。
第一版用 `in_sum − col_sum` 作残差，把反应源 r·dS 也一并取消
（wood→tar 只交付 4%，stiff 预算 −96%）——预期基准必须含源交付。

**修复后实测**：

| 验证 | 修复前 | 修复后 |
|---|---|---|
| M3 纯输运 ΣΣH | +0.085→+0.097%（持续增长） | +0.0826→+0.0830%（平坦）|
| 生产 50 s 总账 | **+0.162%**（单调增长） | **+0.009%**（30s 峰 +0.016% 后回落）|
| 生产 TS_c@50s | 795.5 K | 795.5 K（逐位一致，宏观中性）|
| stiff 预算（k·dt=0.014） | +0.15% | +0.14%（另一机制，见下）|

**开放残差**：①前 ~8 步一次性 +0.083% 瞬态（cell-sharp IC settle +
惰性初始化 g 重播种记账，之后完全冻结）；②stiff 爆发（k·dt=0.014）
+0.14% 残差（cell-sharp tar 阵面 + 负 population 口袋，与轴线舍入
不同机制）。回归：
`tests/axisym/strict/test_guo2009_species_transport_conservation.py`。

### 11.2 能量

| 层 | 结果 |
|---|---|
| 气固交换 | **构造性对称**（内核同一 dH 记 TS 借方与 TF 贷方，能量精确对称）|
| 反应热路由 | 按相路由（固→TS/气→TF， 与 3D 对齐）；热帽默认关（守恒）|
| TS 传导 | Bessel 机器精确（线性）+ mode-20 逐链路成对守恒记账 |
| E2 隔离核算（R4-only） | 固体实收 60-73% 放热，缺口经交换进入孔隙气（`exchangeCoef: 0` 覆盖未生效——配置键问题，另记）；含边界加热的全收支需边界通量记账（开放） |

### 11.3 结论

- **质量**：反应记账与输运管线分层守恒；流场守恒（投影 ON）；生产算例
  有 +0.16%/50 s 的慢生成待修（不影响转化/温度结论的量级，但必须收敛）。
- **能量**：未发现结构性不守恒；交换/反应热/传导三通道构造性对称；
  完整闭环收支需要边界通量项，列为后续。
- 配置缺陷记录：`initialCondition.solid.particle.exchangeCoef: 0` 覆盖
  不生效（场仍为 1000）——排查 loader 键名/作用域（另记）。

复现：`.venv/Scripts/python.exe scripts/probe/probe_conservation_audit.py M1|M2|E2`；
生产预算：`scripts/probe/analyze_peak_comparison.py` + `_tmp/peak_cmp/ax_timeseries.csv`。
