# LBM_ax vs OpenFOAM (Zuk 2022) macro-TGA 对比与问题定位（）

问题（用户）：拿 OpenFOAM 数据对比，看哪里有问题。
基准：Zuk et al. 2022 (CPC 278:108407) `porousGasificationFoam`——Park
25.4 mm 木球、管式炉（106 mm/300 mm）、N2 0.01 m/s、壁温 879 K、辐射；
锚点 = te=280 s@879 K（Y_char=1 首达）/ 591 s@688 K，char 终态 0.17
（Park Fig.2 实验），中心 ~800 K @ ~400 s（Zuk Fig.9a）。仓库参考：
`data/reference/zuk2022_tga_reference.md`；旧对比表
`data/reference/macro_tga_timeline.csv`（）。

## 发现 1：旧基准配置在当前代码下已失效（mode-16 轴线坍缩）

`configs/park_macro_ax_m3*.yaml` 早于轴线闭合工作（无 flowFormat /
scalarStreamMode 键）。当前代码默认 mode 16 + 持续体积源（辐射/交换）
→ 轴心 TS 直接坍缩到归一化地板 300.0 K（t=0 读 305 正常，t≥5 s 恒
300）——AGENTS 记载的 mode-16 + 源病理。结论：该配置族必须升级到
strict + mode 20 + 闭合键（DT=1e-3 时 TF d_lu=0.4 超窗由子循环自动
接管）。8 月旧对比数据的管线已不存在，其结论不能直接外推。

## 发现 2：辐射只辐照轴行的表示 bug（已修 + 回归）

50 步初始升温剖面探针（修复前）：ring 0 +1.9 K/s，rings 1-13 **全部
+0.000 K/s**——SURFACE_UNIFORM 辐射块嵌在 `step_ab_macro_scalar` 的
i==0 elif 里，"体积 S/V 辐射"实际只加热一个格列。块内注释（"radiation
stays skipped at i=0"）描述的是代码从未有过的意图。修复 = i>0 固格
分支执行同一辐射块；radiation-off 配置经 `ti.static` 编译消除、零影响。
验证：修复后全环 +2.07 K/s，与 εσ(T_amb⁴−T⁴)·S/V/(cp·ρ) 解析精确一致
（ε=0.6, S/V=100 → 2.1 K/s）。回归
`tests/axisym/test_ax_radiation_uniform.py`（config 驱动 mini 算例）。

## 发现 3：修复后时间线 ≈ 旧代码——数值侧洗清

| 量 | 修复后当前代码 | 旧代码 (8/19) | OF/Park |
|---|---|---|---|
| te90 | 95.1 s | 98.2 s | — |
| te50 | 121.6 s | 126.9 s | — |
| te25 | 146.7 s | 151.5 s | — |
| char 终态 | 0.164 | 0.172 | 0.170（Park 实验）|
| 中心 800 K | >170 s（~190 外推）| 194 s | ~400 s |

辐射修复几乎不改变整体时间线（壁面 879 K + 热流对流主导供热），char
产率对齐 Park 实验——**LBM 数值管线（strict+mode20+闭合键）无罪**。

## 发现 4：剩余 ~2× 快的归因 = 固相热容缺额（cp 1500 vs Zuk 2400）

Zuk Table 6 木材 cp=2400 J/kgK；LBM 配置取折中 cp=1500（配置头注释自
述）→ 体积热容差 1.6×。敏感性腿（cp=2400，thermalDiff=1.36e-7）：
te90 95.1 → **146.0 s（×1.53）**，te75 106.7 → 164.1 s（×1.54）——
与热容比精确一致。折算 te50 ≈ 188 s、te25 ≈ 226 s vs OF te=280 s：
差距从 2.2× 收敛到 **~20%**。剩余 ~20% 候选：辐射剖面（LBM 体积 S/V=
100 均匀 vs Zuk 表面层吸收 180 1/m/1.5 mm）、单固相物性折中、ε 取值。

## 建议

1. `park_macro_ax_m3*.yaml` 族升级：`flowFormat: strict` +
   `scalarStreamMode: 20` + 两闭合键 + cp=2400 + thermalDiff=1.36e-7
   （跑批前先单腿验收）。
2. 厚球时间线对标统一用 Y(t) te 系（te90/75/50/25）+ 中心温度曲线，
   te 以 Zuk Fig.9 数字化为准（当前只有 te=280 单锚点）。
3. 管道场景（thick_particle_ax_pipe）如需 OF 对标：Zuk micro-TGA
   （4 mm 立方、10 K/min ramp、2400 s）是天然第二锚点。

工具/数据：`_tmp/of_cmp/`（配置、探针、对比脚本），879 K 三腿
（mode16 坏轴 / mode20 / mode20+cp2400）。


## 7. Park 2010 原文参数核对（，Zotero 全文）

拿到 Park et al. 2010 原文（Zotero GV6K253M）核对：

- **动力学逐字一致**：我们的 Park-6 族（thick_particle/pipe）= 原文 Table 10
  proposed model 逐字一致（1.08e10/148000/+80、4.38e9/152700/+80、
  3.75e6/111700/+80、1.38e10/161000/−300、1e5 与 4.28e6/108000/±42）；
  macro 的 m3 = 原文 Table 9（Park 自己拟合的 model-3）逐字一致
  （2.0e10/148000/+110、2.51e7/117000/0、1.38e10/161000/−210）。
  两族动力学都是"他们的"，无拟合。
- **过冲的实验事实**：model-3/proposed 的中心温度峰**随炉温升高而减小**，
  与实验一致——**879 K 是六工况里过冲最小者，688 K 才是最显著者**。
  我们 879 K 的 +6.9 K 中心过冲因此并非异常；强过冲验证应做 688 K 腿。
- **材料参数差异清单（Table 7 vs 我们配置）**：k_radial 0.1046 vs 我们
  0.20487（**2×，直接贡献时间线偏快**）；Cw=1500+1.0T 温变（300K 时
  1800，800K 时 2300）vs 我们常数 2400（偏高 5-30%）；ε wood=0.7/char=0.92
  vs 我们 0.9；**渗透率 B_w=5e-16 / B_c=1e-13 m²**（dc=2e15..1e13 m⁻²，
  且 Park 用压力驱动 Darcy 内流 Eq.(10)——挥发分高压出流是模型核心特征）
  vs 我们 dc=2.5e6（差 7-9 个量级）；h=20 W/m²K（表面对流）；**Park 假设
  局部热平衡（LTE 单温度）**——非 LTNE。
- **对"我们算得对不对"的回答**：中心放热峰复现困难是原作者亲述的共性
  难点（model-2 用最优拟合反应热仍"peak magnitude small compared with
  the experiments"）；879 K 工况实验过冲本身最小，我们的 +6.9 K 量级
  合理。强过冲验证用 688 K 腿（实验最显著）+ Park 的分相 k/cp(T) 材料表。
