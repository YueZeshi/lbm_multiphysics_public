# Park3 模型项第二轮：species D(T) 定界腿 与 带内权重 ·V→·f·V 腿（879 K，100 s）

> 2026-10-29 · 机器：本机 Windows 原生 · 源码树：pin `28a670f3` + 3 文件 overlay（见 §2）
> 目的：执行 2026-10-28 报告 §6 列出的两个未测项，判断它们是否解释"高温偏快 / 低温偏慢"与"壳层过热"。

> **后续勘误（2026-10-31）**：本报告数值适用于 879 K、100 s 与 28a670f3 + overlay。solid weighting 腿累计净吸收量增加 66%，因此与 base 的温度/转化率差异不能解释为严格等净输入的单因素效应；只支持记录本工况下的相关读数。见第三轮 [bandSupport 报告](../park3_modelterm_probe3_2026-10-29/README.md)，该腿净吸收也改变，不能隔离为仅穿透深度效应。
> 上一轮（静态核对 + base/kraw/nobirth 三腿）：`tests/docs/experiments/park3_modelterm_probe_2026-10-28/README.md`。

## 0 结论（一句话一条）

1. **species D(T) 不是杠杆**：D 上下各变 6.375×（`(879/305)^1.75` 两端），100 s 时固相质量比差
   ≤ 1e-6、三个探针温度差 ≤ 2e-3 K、辐射功率差 ≤ 1e-5 W。气相物种场确实变了
   （100 s 时 `specie_tar_S` 最大差 0.80、`specie_syngas_S` 0.12），但固相能量/失重账不动。
   ⇒ "把 D 改成 D(T)" 不能解释高低温偏差方向，**不要**为它改内核。
2. **带内权重是**一阶**杠杆，而且比所有参数调整都大**：把功率按固相体积（`·f·V`）而非格体积（`·V`）
   分给带内格子后，100 s 转化率从 42.5 % 掉到 1.4 %、带内最高温从 878.3 K 掉到 632.7 K、
   表面探针 742.8→609.8 K、中心 448.5→374.6 K。
   ⇒ 上一轮说的"壳层过热"不是数值 bug 的边角，而是**决定整条曲线的机制**。
3. **两个极端都不等于 OF**：OF@100 s 是转化 39.2 %、中心 471.7 K、表面 611.1 K。base 的表面太热、
   芯部偏冷、转化偏快；solid 腿表面温度**恰好**落到 609.8 K，但芯部 374.6 K、转化 1.4 % 远低于 OF。
   ⇒ 缺的不是"再分配一次百分比"，而是**穿透深度/相间分配**（OF 的 P1 在颗粒内部扩散，LBM 的带被
   1.5 mm 硬截断），属模型口径，需单独立项，不能在配置里"调"出来。
4. **净吸热也随落点变**：同样 16.0 W 的带内总功率，solid 腿 0–100 s 累计净吸热 1447 J vs base 874 J
   （+66 %）。原因是 `(T_amb⁴−T⁴)`：把功率堆在 878 K 的表面格上，反辐射几乎吃光净通量；摊到冷格上则
   净吸收更大。⇒ "总功率一致"**不等于**"吸收能量一致"，引用 §1 的 16.0 W ≈ OF 15.07 W 时必须带这个限定。
5. **方程口径（`ddt(ρc_pT)` vs `dT`、出生焓）仍未被这两腿证伪，但已降级为二阶**：本轮看到的
   245 K / 41 个百分点的落点效应，是上一轮量到的 `T·d(ρc_p)/dt` 全局峰值 21.84 W 所无法解释的量级。
   ⇒ 顺序应当是"先定落点口径，再谈方程改写"。

## 1 机制：为什么"格体积"权重会把薄切格烧穿

`src/LBM/GEO/sdf.py:85-143` 的 `continuous_band_weights` 用
`w_i = a_s·exp(−a_s·d_i)` 后按 `cell_volume` 归一（`Σw=1`），`app.py` 再令
`sv_i = gain·A_eff·w_i / V_i`，即**每格体积**拿到同样的功率密度；而固相能量方程除以
`cp_s·ρ_s`，`ρ_s ∝ f_i`（PLIC 占用率）。于是

    dT/dt|_i ∝ w_i·V_i⁻¹ / (cp·ρ_s,i)  ⇒  薄切格（f 小）按 1/f 放大

879 K 真实 t=0 场（`manifest.json` 的 `inertness_check`）：带内 84 格、`Σf=281`、
`f_min=2.59e-3`，`dT/dt` 展布 **295.8×**（cell 权重）vs **1.278×**（solid 权重），
两者 `gain` 完全相同（0.23662050566314685）——**总量不变、只改剖面**。

## 2 实现（opt-in，默认路径逐位不变）

| 位置 | 改动 |
|---|---|
| `src/LBM/GEO/sdf.py:85-143` | `continuous_band_weights(..., cell_volume=None, solid_fraction=None)`：给 `solid_fraction` 时先乘 `clip(f,0,1)` 再归一（总量守恒）；形状不符 `ValueError`；默认 `None` 保持旧路径 |
| `src/LBM/app.py:1875-1939` | `_band_sv_continuous(..., volume_weighting="cell")`，`sv=gain·A_eff·w/V`；非法值 `ValueError`；diag 打出 `volume_weighting` |
| `src/LBM/app.py:2254-2262` | `_resolve_radiation_deposition` 把 `bandVolumeWeighting` 纳入 band 键族（非 band 时响亮报错）并校验取值 `{cell, solid}` |
| `src/LBM/app.py:2468-2483` | 调用点传 `rad_cfg.get("bandVolumeWeighting", "cell")` |
| `src/LBM/config/_config_validator.py:473-509` | stray 列表 + 取值校验（`unrecognized (expected: cell | solid)`） |

门（`tests/core/test_radiation_continuous_book.py` 7 passed、`test_radiation_deposition_flag.py` 20 passed）：
solid 权重总功率不变且 `dT/dt` 均匀化、默认路径与手算 cell 书**逐位相同**、契约响亮失败（未知值 /
无 `deposition: band` 时报 "only mean something"、缺省写回 `cell`）。
注意 PLIC 占用率夹具必须乘 `dx` 取子采样（本轮踩过：漏乘 dx 得到全空/假占用）。

## 3 三条腿的设置

| 腿 | 改动（相对 `configs/park3_ofaligned_2026-10-28/T879.yaml`） | 配置 | 墙钟 |
|---|---|---|---|
| `dlow` | 4 个 fluid species 的 D ÷ 6.375 ⇒ 1.699015877294207e-05 m²/s（305 K 端） | `configs/park3_modelterm_probe2_2026-10-29/T879_dlow.yaml` | 1015.6 s |
| `dhigh` | D × 6.375 ⇒ 6.904131624116578e-04 m²/s（879 K 端） | `T879_dhigh.yaml` | 1196.4 s |
| `solid` | `radiationProperties.bandVolumeWeighting: solid` | `T879_solid.yaml` | 998.1 s |

公共改动：`endTime 500→100`、`sampling 10→2`、`ckpt 1e9→10`、输出改到
`runs/park3_modelterm_probe2_2026-10-29/*`；其它（k、ρ_ref=630、ε=1.0、`Tambient=879`、
band thickness 1.5 mm / absorption 180、反应集、Sutherland μ、Eucken k_g、NASA7、porous、
`pyroMassSourceEnthalpy: true`）与六温对齐腿完全相同。

源码树：`_tmp/wstmp/park3_phase2_source_28a670f3_overlay/src`（`28a670f3` + 3 个 overlay 文件的
sha256 见 `manifest.json`）。选这套的理由：`git diff 28a670f3 e85c1df8 -- src/LBM/app.py` 为空，
overlay 只加新键，不影响旧路径；`inertness_check` 用真实 t=0 场证明 `cell` 权重逐位不变，
因此 **base 腿（phase 1）可以直接当参照**。三腿 `returncode` 全 0、轨迹 finite、覆盖 0–100 s。

## 4 结果（探针温度取 r=0.5/6.25/12.2 mm，z=150 mm；OF 取 `temperature_probes_1s.csv`）

| t | 腿 | m/m0 | Ts_centre | Ts_mid | Ts_surface | 带内最高 | P_rad (W) | Σ净吸热 (J) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 20 s | OF | 0.9870 | 305.4 | 307.8 | 356.3 | — | — | — |
| | base | 0.951099 | 305.05 | 309.54 | 432.65 | 877.17 | 11.592 | 271.56 |
| | dlow | 0.951099 | 305.05 | 309.54 | 432.65 | 877.17 | 11.592 | 271.56 |
| | dhigh | 0.951099 | 305.05 | 309.54 | 432.65 | 877.17 | 11.592 | 271.56 |
| | solid | 1.000000 | 305.04 | 308.25 | 406.22 | 414.26 | 15.552 | 315.89 |
| 50 s | OF | 0.8449 | 330.7 | 362.1 | 488.4 | — | — | — |
| | base | 0.852013 | 321.74 | 375.96 | 581.79 | 877.60 | 8.390 | 561.32 |
| | dlow | 0.852012 | 321.74 | 375.96 | 581.79 | 877.60 | 8.390 | 561.32 |
| | dhigh | 0.852013 | 321.74 | 375.96 | 581.79 | 877.60 | 8.390 | 561.32 |
| | solid | 1.000010 | 311.25 | 344.59 | 503.32 | 520.65 | 14.577 | 768.31 |
| 100 s | OF | 0.6082 | 471.72 | 513.24 | 611.08 | — | — | — |
| | base | 0.574607 | 448.47 | 535.13 | 742.85 | 878.26 | 4.532 | 873.91 |
| | dlow | 0.574606 | 448.47 | 535.13 | 742.85 | 878.26 | 4.532 | 873.91 |
| | dhigh | 0.574607 | 448.47 | 535.13 | 742.85 | 878.26 | 4.532 | 873.91 |
| | solid | 0.986477 | 374.58 | 443.36 | 609.76 | 632.68 | 12.546 | 1447.45 |

差分（100 s，相对 base）：`dlow` 质量 −9.5e-7、T_centre +8.6e-4 K、T_surface +9.2e-5 K；
`dhigh` 质量 −6.1e-7、T_centre −1.4e-3 K、T_surface +6.1e-4 K。全部落在求解器噪声底之上但远低于
任何判据分辨率——**D 对固相账无可测影响**。

## 5 判读

- **D 腿**：上下 6.375× 在本报告条件下仍不动固相账，说明此配置里 `D` 主要影响气相/固相内惰性物种的分布。上一轮把 species D 列为当时未测项是合理的；本轮结果表明它在此配置中未显示影响目标读数，但不排除其他工况或其他模型项。
- **权重腿**：本轮观察到 `·V` → `·f·V` 后温度/转化率显著变化：带内最高 632.7 K，100 s 转化率 42.5 % 降到 1.4 %。累计净吸收亦增加 66%，所以不能用“同一份输入”或严格单因素因果来解读；它记录的是该完整模型组合下的响应。
- **OF 在本轮对照中不由任一腿同时匹配**：OF 表面温度 ≈ solid 腿（611 vs 610 K），中心 471.7 K、转化 39.2 %。本轮OF P1与LBM旧带截断的支持/落点不同，但因净吸收变化，不能据此把base壳热/芯冷唯一归因于穿透深度，也不能推断高低温档的普遍偏差原因。
- **净吸热随模型腿改变**（+66 %）：以后比较“吸收功率”要同时报“净吸收能量”和表面温度；总量初值相近不等于能量输入匹配。

## 6 方程口径（本轮不判决，只给排序依据）

上一轮已把 OF 的写法核到行：`EEqn.H:22 fvm::ddt(porosityF*rho, he)`、`EEqn.H:37-40` 显式源含
`heatUpGas`、`volPyrolysis.C:1389-1424` 的 `tempSh/hSh_` ⇒ 净效果 `c_p·T_s·ṁ`；LBM 侧对应项在
`_chemical.py:888-949` + `basic.pyroMassSourceEnthalpy`，只是"两半相加恰等于 `c_pT_sṁ`"仅在准稳态
极限成立，非稳态残差量级 = `T·d(ρc_p)/dt`（本算例全局峰值 21.84 W、均值 7.05 W）。

本轮把它排到**二阶**的理由是量级：本轮落点效应 = 245 K 表面温度、41 个百分点转化率、573 J 净吸热差；
21.84 W 的瞬时残差在 100 s 上界不过 ~2 kJ，但它是**双向可正可负**的高频项，无法产生"稳定偏快/偏慢"。
因此结论是：**先把落点（穿透深度/相间分配）定下来，再讨论方程是否需要改写**；反过来做会拿二阶项
去追一阶偏差。

## 7 复现

```powershell
# 三腿（约 55 min，串行；固定源码树 + overlay）
.venv/Scripts/python.exe scripts/experiments/park3_model_term_probe2_run.py
# 出表（读 ckpt 场 + 六温采样 CSV + OF 参考）
.venv/Scripts/python.exe scripts/experiments/park3_model_term_probe2_analyze.py
```

产物：`probe2_analysis.json`、`dlow/dhigh/solid.log`、`*_exit.json`、`manifest.json`；
运行体在 `runs/park3_modelterm_probe2_2026-10-29/`（采样 CSV + `ckpt_<leg>/step_*.npz`）。

## 8 未证 / 不要当已证引用

1. `solid` 腿质量比在 20 s 是 1.0000000、50 s 是 1.0000096（>1，量级 1e-5）。这不是判读依据，
   但说明"质量比"在这些腿上不是严格闭合量（气/固物种交换与孔隙演化的记账细节未查），
   引用质量比请只取 1e-4 以上的差。
2. 本轮只有 100 s、单温 879 K。它观察到权重改变与温度/转化率变化相关，**没有**证明"改落点就能同时修好六温"——
   六温验证要等候选方案先定。
3. OF 侧没有可直接对账的"吸收功率时间序列"；上述对照用的是 OF 的探针温度与质量产率。
4. `solid` 权重下净吸热 +66 % 是**结果**（冷格反辐射少），不是输入错误；但它意味着这条腿与 base 的
   能量输入不同，两者不能当"只改了分配"的严格 A/B 引用——要严格，需要同时钉住净通量。
