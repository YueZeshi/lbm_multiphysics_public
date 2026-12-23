# Park3 879 K 第三轮：把辐射吸收的支撑集从壳层扩到整颗颗粒（`bandSupport`）

日期 2026-10-29 · 算例 T879（对齐输入 `configs/park3_ofaligned_2026-10-28/T879.yaml`）
· 源码 `28a670f3` + 三文件 overlay · 探针 100 s（采样 2 s、检查点 10 s）

> **后续勘误（2026-10-31）**：以下读数仅适用于此 879 K、100 s 历史探针。particle-support 腿累计净吸收量增加 38%，故温度与转化率变化不是仅改变穿透深度的等累计输入因果比较；保留为单工况观测，后续气/固分配仍需配对验证。

## 0 结论

1. 新增 opt-in 键 `radiationProperties.bandSupport: shell | particle`（默认 `shell`，默认路径逐位不变）。
   `gain` 与 support 无关 ⇒ 改动只决定**同一份吸收功率落在哪里**，不改变吸收总量。
2. 879 K/100 s 的 A/B（`deepcell` = particle + 历史格体积分摊）把**温度场两端同时拉回 OF**：
   中心 448.5 → **474.0 K**（OF 471.7，残差 −23.3 → **+2.3 K**），表面 742.8 → **642.8 K**
   （残差 +131.8 → **+31.7 K**），中部 535.1 → 543.1 K（OF 513.2）。
3. **但转化率反而更远离 OF**：42.5 %（`base`）→ **33.8 %**（`deepcell`），OF 39.2 %；|Δ| 3.3 → 5.4 pp。
   原因可量化：转化由热尾驱动，`base` 有 14.8 % 的固相质量在 700 K 以上，`deepcell` 只有 9.0 %。
   ⇒ "中心/表面都对了" 不等于 "转化对"；两者对落点剖面的要求相反。
4. 再叠加 `bandVolumeWeighting: solid`（`deepsolid`）塌到 **0.1 %** 转化，`shell+solid`（`solid` 腿）也只有
   1.4 %：按吸收固相体积分摊会把驱动热皮摊平到 633 K 以下，热解几乎不发生。
   ⇒ 确认**不要翻转 `bandVolumeWeighting` 默认值**（与 `e-2026-10-29-01` 的结论一致，现在有直接机理）。
5. 剩下的缺口是**内部整体加热量**，不是固相内部再分配：OF 在 100 s 的平均固体温度 `Ts_avg = 654.2 K`，
   而 `base` 610.8 K、`deepcell` 613.1 K —— 任何"只在固相内部重分配同一份功率"的书都到不了。
   OF 的机制是 P1（G 在整颗颗粒内求解）+ 气相吸收 + 气固换热；下一步候选应是**吸收功率的气/固分配**（相间分配），
   而不是继续调固相权重剖面。

## 1 机制与实现

`bandEnergyBook: continuous` 的权重是 `a_s·exp(−a_s·d)`，历史上只给 `d ≤ bandThickness` 的格子
（`src/LBM/GEO/sdf.py:85-143` 的 `in_band` 掩码）。`bandSupport: particle` 把掩码放开到整颗固相，
权重表达式不变、再归一化 ⇒ `gain = 1 − exp(−a_s·λ)` 不变、`sum(w) = 1` 不变。

t=0 真场（`runs/park3_ofaligned_2026-10-28/ckpt_T879/step_0000000.npz`，281 个固相格）：

| 书 | 参与格数 | 带外功率份额 | 核心（d>8 mm）份额 | dT/dt 展布 | 换算 |
|---|---|---|---|---|---|
| shell + cell（`base`） | 85 | 0 | 0 | 295.8× | 现基准 |
| shell + solid（`solid`） | 85 | 0 | 0 | 1.28× | 摊平热皮 |
| particle + cell（`deepcell`） | 281 | 0.4326 | 0.00105 | 2003.9× | 穿透但保留薄切格 1/f |
| particle + solid（`deepsolid`） | 281 | 0.5421 | 0.0013 | 8.66× | 穿透且摊平 |

静态预判（`scripts/experiments/park3_band_support_static.py` →
`tests/docs/experiments/park3_modelterm_probe3_2026-10-29/band_support_static.json`）解释了为什么两条腿
都跑：`particle+cell` 会把 `1/f` 放大到 2004×（危险但保留热尾），`particle+solid` 是平滑剖面但没有任何热尾。
动态结果（§4）与静态预判一致。

代码触点：`src/LBM/GEO/sdf.py`（`continuous_band_weights(..., support=)`）、`src/LBM/app.py`
（`_band_sv_continuous(..., support=)`、`_resolve_radiation_deposition` 校验并写回）、
`src/LBM/config/_config_validator.py`（stray 列表 + `shell|particle` 取值校验）、
`docs/config/thermal.md` §6.4。

门（`make test-fast` 相关子集，2026-10-29，`.venv`）：

- `tests/core/test_radiation_continuous_book.py`：新增 `test_particle_support_keeps_the_total_and_reaches_the_core`
  （shell 在带外权重严格为 0；particle 带外份额 >5 %、核心 >1e-3；`gain`/`sum(w)` 不变；未知值 raise）
  与 `test_band_support_contract_is_loud`；
- `tests/core/test_radiation_deposition_flag.py`：accept/write-back/default/loud + validator 腿；
- 辐射 + config 回归：`tests/core/test_radiation_{continuous_book,deposition_flag,surface_sv}.py`、
  `tests/axisym/test_ax_radiation_band_form.py`、`tests/misc/test_config_corpus_helper.py`、
  `tests/core/test_ax_fixture_operating_point.py` ⇒ **107 passed**。

## 2 三条腿的设置与可追溯性

| 腿 | 相对 `base` 的改动 | 配置 |
|---|---|---|
| `deepcell` | `bandSupport: particle`（权重仍 `cell`） | `configs/park3_modelterm_probe3_2026-10-29/T879_deepcell.yaml` |
| `deepsolid` | `bandSupport: particle` + `bandVolumeWeighting: solid` | `configs/park3_modelterm_probe3_2026-10-29/T879_deepsolid.yaml` |

参照腿：`base`（shell+cell，`runs/park3_modelterm_probe_2026-10-28`）、`solid`（shell+solid，
`runs/park3_modelterm_probe2_2026-10-29`）。三者共用同一份对齐输入与同一套采样/检查点节拍。

源码树 = `git archive 28a670f3 src` + 三文件 overlay（`sdf.py`/`app.py`/`_config_validator.py`），
`manifest.json` 的 `inertness_check` 记录：`weights_bit_identical=true`、`gain_identical=true`、
`support_gain_identical=true`、`support_weights_sum=1.0000000000000002`、`band_cells=85`、
`solid_cells=281`、`power_share_beyond_band=0.4326`、`power_share_core=0.00105`。
两腿 `returncode=0`，墙钟 1082.7 s / 991.2 s，检查点 0–100 s 每 10 s、采样每 2 s，全部有限。

## 3 结果（OF 取 `data/reference/park_macro_tga/879K/ofax`，探针 r = 0.5/6.25/12.2 mm）

| t | 腿 | m/m0 | Ts_c | Ts_m | Ts_s | P_rad [W] | 累计吸收 [J] |
|---|---|---|---|---|---|---|---|
| 20 | OF | 0.9870 | 305.4 | 307.8 | 356.3 | – | – |
| 20 | base | 0.9511 | 305.1 | 309.5 | 432.6 | 11.592 | 271.6 |
| 20 | deepcell | 0.9719 | 312.8 | 323.1 | 397.4 | 14.057 | 301.5 |
| 20 | deepsolid | 1.0000 | 314.8 | 325.9 | 375.4 | 15.801 | 318.2 |
| 50 | OF | 0.8449 | 330.7 | 362.1 | 488.4 | – | – |
| 50 | base | 0.8520 | 321.7 | 376.0 | 581.8 | 8.390 | 561.3 |
| 50 | deepcell | 0.8921 | 343.0 | 388.9 | 521.9 | 11.717 | 687.5 |
| 50 | deepsolid | 1.0000 | 341.5 | 374.1 | 456.7 | 15.300 | 785.1 |
| 100 | OF | 0.6082 | 471.7 | 513.2 | 611.1 | – | – |
| 100 | base | 0.5746 | 448.5 | 535.1 | 742.8 | 4.532 | 873.9 |
| 100 | deepcell | 0.6623 | 474.0 | 543.1 | 642.8 | 8.776 | 1204.6 |
| 100 | deepsolid | 0.9992 | 420.5 | 472.3 | 559.4 | 14.008 | 1520.4 |

100 s 残差（LBM − OF）：`base` −23.3/+21.9/+131.8 K；`deepcell` **+2.3**/+29.9/+31.7 K；
`deepsolid` −51.2/−40.9/−51.6 K。

100 s 转化率与温度分布（同一检查点场，`specie_*_S` 与 `rhos` 体积分）：

| 腿 | 转化率 | 质量加权平均 Ts | 质量份额 T>600 K | T>650 K | T>700 K |
|---|---|---|---|---|---|
| OF | 39.2 % | 654.2 K | – | – | – |
| base | 42.5 % | 610.8 K | 53.2 % | 28.9 % | 14.8 % |
| deepcell | 33.8 % | 613.1 K | 59.5 % | 23.8 % | 9.0 % |
| solid | 1.4 % | 532.1 K | 21.3 % | 0 | 0 |
| deepsolid | 0.1 % | 519.4 K | 0 | 0 | 0 |

功率的深度分布（100 s，按 SDF 深度切）：`base` 只有 6.2 % 的功率在 1.5 mm 以外、0 % 在 8 mm 以外；
`deepcell` 29.8 % 在 1.5 mm 以外、2.0 % 在 8 mm 以外 —— 这说明动态上确实发生了穿透重分配。

## 4 判读

- **穿透深度是真杠杆（温度）**：把支撑集放开后，中心从"冷 23 K"变成"几乎重合"，表面过热从 +132 K 降到 +32 K；
  同时因为表面变冷、`T⁴` 项降得慢，运行时吸收功率从 4.53 W 升到 8.78 W、累计吸收 +38 %（873.9 → 1204.6 J）。
- **但转化对它是反的**：热解速率对温度是非线性的，转化几乎完全由 700 K 以上的热尾贡献
  （`base` 14.8 % 质量 >700 K ⇒ 42.5 %；`deepcell` 9.0 % ⇒ 33.8 %）。把功率摊开就必然削峰、削转化。
  所以"同时修好三个探针温度"和"修好转化率"在这一个旋钮上是**互相冲突**的，不能靠调 support 收敛。
- **`solid` 权重不是物理解法**：`shell+solid` 1.4 %、`particle+solid` 0.1 % —— 它把带内 `dT/dt` 均匀化到
  633 K/559 K，低于有效热解温度，热尾消失。这也解释了 `e-2026-10-29-01` 里那 1.4 % 的来源，并给出
  "不要翻转默认值"的机理依据。
- **残余差异是"平均温度"**：OF 的 `Ts_avg` 在 100 s 是 654.2 K，比 `base`/`deepcell` 高 40 K 以上；
  它的探针（472/513/611 K）却与 `deepcell` 接近。即 OF 把热量铺到**探针线以外**的更多质量上
  （P1 的 G 在整颗颗粒内解，且气相参与吸收再回传给固相），而 LBM 的辐射只写固相壳层。
  这一项无法用任何固相内部权重复现，属相间/气相分配问题。

## 5 仍未证 / 下一步

1. **只测了 879 K、100 s**；`deepcell` 在更长时间是否会追平转化（热尾虽小但持续）未测；六温未重跑。
2. OF 没有吸收功率时间序列，累计吸收只能与 0–20 s 台账（301.4 J）及 `Ts_avg` 间接对照。
3. `solid`/`deepsolid` 两腿的质量比出现 1e-2 量级的非严格闭合（`solid` 100 s 0.9865、`deepsolid` 0.9992），
   与 `e-2026-10-29-01` 登记的"质量比不是严格闭合量"同一现象，不用于判读。
4. 建议的下一步立项（按信息量）：**吸收功率的气/固两相分配** —— 让一部分 `G·A` 进入气相能量（与 OF 的
   P1 气相吸收 + 气固换热对应），先做 0 %/25 %/50 % 三档 100 s 定界，看 `Ts_avg`/转化能否同时向 OF 靠；
   固相内部权重到此为止，不再继续调。

## 6 复现

```powershell
# 静态预判（四本书的份额/展布）
.venv/Scripts/python.exe scripts/experiments/park3_band_support_static.py

# 两条 100 s 腿（约 18 min/腿，串行）
.venv/Scripts/python.exe scripts/experiments/park3_model_term_probe3_run.py

# 与 base/solid/OF 对比
.venv/Scripts/python.exe scripts/experiments/park3_model_term_probe3_analyze.py
```

证据：`probe3_analysis.json`（全部快照与 OF 参考）、`{deepcell,deepsolid}.log`、`*_exit.json`、
`manifest.json`、`band_support_static.json`。
