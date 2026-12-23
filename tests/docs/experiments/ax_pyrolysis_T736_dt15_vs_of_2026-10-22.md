# ax 736 K 薄球热解：DT=1.5e-3 稳定化与 OF/实验对表（）

## 0 结论先行

1. **DT=5e-3 的爆点是「格子速度量级」问题，不是格式/拖曳道问题**：同一物理腿把 DT 降到
   1.5e-3（同一物理速度的格子值降 3.3×）后，200000 步跑到 t=300 s 全程存活，vmax 稳态
   0.0447（DT=5e-3 在 255 s 撞 0.30 钳位后 NaN）。DT=1.5e-3 在 t≈263 s 仍有一个瞬态尖峰
   （vmax 0.10、Tmax 942 K），但 2 s 内自回落，不再放大。
2. **换 DT 不改读数**：与 DT=5e-3 的 255 s 窗口比，te 判据差 <1%（te90 155.8 vs 157.0、
   te50 213.0 vs 214.9、te25 250.0 vs 250.6）⇒ 之前那套对表数字不是数值伪影。
3. **对表形态**：早段慢（te90 1.18×，球心 120 s 399 K vs OF 437 K）、210 s 附近交叉、晚段反超
   （te25 0.81×、wood1 0.81×、终值 Ys 0.181 vs OF 0.212）；300 s 时球心 768 K vs OF 632 K
   ——LBM 内部后期过热，是「反超」的直接来源。
4. 完整 600 s 腿（含 char/ash 平台）已启动（`runs/ngs_dt15_600_prod.log`），用于确认平台值
   与中心温度的过冲是否会回落。

## 1 腿配置

`configs/park_macro_ax_m3_T736_asphere_dry_ofgeom_h300_kt_ngs_dt15.yaml`

- `= ..._kt_mbal.yaml`（现代固相物性）+ `basic.pressureEvolution: true` +
  `flowProperties.gasState.referencePressure: 101325`（锚点 T* = P0/R = 341.25 K）；
- `DT = 1.5e-3`（其余全部不动：DX=1e-3、aggressive 不变、porousModel darcy、darcy 2.5e6、
  736 K 壁/入口、入口 0.005 m/s → u_LU = 0.0075）；
- `endTime = 600`（本文件为 600 s 全腿；§2–§3 的 300 s 窗口用同一配置、`endTime=300` 跑出，
  因此 300 s 处曲线在采样里自然截断）。300 s = 200000 步；600 s = 400000 步。

## 2 读数（`runs/ngs_dt15_prod.log`，GPU/CUDA）

- 200000 步 1073 s（985 MLUPS），`t=300 s`：vmax 0.0447、Tmax 767.0 K；
- vmax 时序：100 s 0.038 → 200 s 0.038 → 250 s 0.044 → **263 s 尖峰 0.10** → 270 s 0.0447 稳态；
- Tmax 时序：263 s 尖峰 942 K → 767 K；
- 采样 `runs/sampling_axT736_ngs_dt15`，checkpoint `runs/ckpt_axT736_ngs_dt15`；
- 图：`runs/ax_dt15_bench.png`（Ys/wood+char/Ts vs OF+exp）、`runs/ax_dt15_vmax.png`
  （两 DT 的 vmax/Tmax 对照）。

## 3 对表（`bench_lbm_vs_of_macro_tga.py runs/sampling_axT736_ngs_dt15 --level 736`）

| 判据 | LBM | of3d | ofax | exp | LBM/of3d |
|---|---|---|---|---|---|
| te(Ys≤0.90) | 155.8 | 132.4 | 107.8 | 131.4 | 1.18× |
| te(Ys≤0.75) | 179.8 | 164.6 | 158.1 | 187.8 | 1.09× |
| te(Ys≤0.50) | 213.0 | 221.3 | 221.1 | 265.5 | 0.96× |
| te(Ys≤0.25) | 250.0 | 309.0 | 306.2 | 411.9 | 0.81× |
| te(wood≤50%) | 193.4 | 185.3 | 182.8 | — | 1.04× |
| te(wood≤10%) | 240.6 | 273.3 | 270.7 | — | 0.88× |
| te(wood≤1%) | 258.2 | 317.4 | 313.7 | — | 0.81× |
| Ys 终值 | 0.181 | 0.212 | 0.213 | 0.211 | 0.85× |

轨迹（同刻）：

| t[s] | Ys LBM | Ys of3d | Ys ofax | Ts_c LBM | Ts_c of3d | Ts_c ofax |
|---|---|---|---|---|---|---|
| 30 | 1.000 | 1.000 | 1.000 | 305.3 | 306.9 | 336.5 |
| 60 | 1.000 | 1.000 | 0.988 | 315.4 | 329.8 | 331.1 |
| 120 | 0.987 | 0.943 | 0.870 | 399.5 | 437.2 | 448.2 |
| 180 | 0.749 | 0.678 | 0.663 | 508.7 | 540.7 | 550.4 |
| 240 | 0.314 | 0.434 | 0.432 | 616.9 | 600.6 | 602.7 |
| 300 | — (run 结束) | 0.270 | 0.264 | 768.0 | 632.3 | 633.6 |

- t=300 s ΔT(表−心) = −28.1 K（LBM 表面比球心冷），OF 为 +103.7 K（表面=壁温）。
- 交叉点约在 t≈210 s；此前 LBM 转化慢、此后快，最终多转化 15%（Ys 0.181 vs 0.212）。

## 4 判读

- **早段慢（te90 +18 %）**：与球心升温慢一致（120 s 399 K vs 437 K、180 s 509 vs 541）。
  热阻/热容口径（界面换热或固相有效导热）偏保守，反应 600–700 K 窗口来得晚。
- **晚段快（te25 −19 %）**：球心温度在 240 s 后反超 OF（617 vs 601 K），300 s 时 768 vs 632 K；
  高温区更大 ⇒ 反应更快 ⇒ 终值转化更多。来源候选：生焓伴生源（`pyroMassSourceEnthalpy`）
  在内部累积、OF 的固定体积温度方程口径差、或反应热 `deltaH` 的分配。
- DT=1.5e-3 的 263 s 尖峰与 DT=5e-3 的 255 s 爆炸同源（同一个热瞬态），只是格子速度量级足够
  小、没有撞钳位 ⇒ 自恢复。这与「产气排气速度 = u_LU ∝ DT」的定量判读一致（见
  `ax_pyrolysis_T736_darcy_high.md` §7）。

## 5 文件

- 日志 `runs/ngs_dt15_prod.log`；采样 `runs/sampling_axT736_ngs_dt15`；
- 图 `runs/ax_dt15_bench.png`、`runs/ax_dt15_vmax.png`；
- 脚本 `scripts/experiments/bench_lbm_vs_of_macro_tga.py`、
  `scripts/experiments/plot_ax_vs_of_macro_tga.py`、`scripts/experiments/plot_ax_pyrolysis_runaway.py`；
- 配置 `configs/park_macro_ax_m3_T736_asphere_dry_ofgeom_h300_kt_ngs_dt15.yaml`。

## 6 未做 / 下一步

- 600 s 全腿（char/ash 平台 + 中心温度回落）：已启动 `runs/ngs_dt15_600_prod.log`。
- 早段慢的归因：界面换热系数 / 固相导热 / 固相热容口径 A/B（需要 design 层改动）。
- 生焓伴生源的正确形式（是否扣混合稀释项、与 OF `ṁ·h_s` 口径差）——见上篇报告 §6。
