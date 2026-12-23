# 完整热解实验 vs OpenFOAM / Park 实验（736 K 宏观 TGA 球，ax 新格式）

日期：
树：`develop`（HEAD 含 `1b413d9e` 之后的在职改动；本轮未提交）
命令：`python scripts/experiments/bench_lbm_vs_of_macro_tga.py runs/sampling_axT736_ngs --level 736`

## 1 判据与腿

- 腿：`configs/park_macro_ax_m3_T736_asphere_dry_ofgeom_h300_kt_ngs.yaml`
  （= `..._kt_mbal.yaml` 迁移到现代固相物性 + `arch: cuda` + `pressureEvolution: true`
  + `flowProperties.gasState.referencePressure: 101325`）
- 几何：ax，DX=1e-3 m，53×300，球 R=12.7 mm（25.4 mm 直径，Zuk 2022 macro-TGA），
  壁面 736 K，入口 0.005 m/s 736 K，出口 p 型；DT=5e-3 s，endTime 800 s。
- 对照：`data/reference/park_macro_tga/736K/{of3d,ofax,experiment}`（逐秒轨迹与 anchors）。
- 判据脚本 `scripts/experiments/bench_lbm_vs_of_macro_tga.py`（只做读数，不改内核）。

## 2 读数（LBM 窗口 0–285 s；t≈256.6 s 后 NaN，见 §3）

| 判据 | LBM | of3d | ofax | exp | LBM/of3d |
|---|---|---|---|---|---|
| te(Ys≤0.90) [s] | 157.0 | 132.4 | 107.8 | 131.4 | 1.19× |
| te(Ys≤0.75) [s] | 181.3 | 164.6 | 158.1 | 187.8 | 1.10× |
| te(Ys≤0.50) [s] | 214.9 | 221.3 | 221.1 | 265.5 | 0.97× |
| te(Ys≤0.25) [s] | 250.6 | 309.0 | 306.2 | 411.9 | 0.81× |
| te(wood≤50%) [s] | 195.1 | 185.3 | 182.8 | — | 1.05× |
| te(wood≤10%) [s] | 241.8 | 273.3 | 270.7 | — | 0.88× |
| Ys 终值 | 0.206 | 0.212 | 0.213 | 0.211 | 0.97× |
| char/m0 终值 | 0.153 | 0.212 | 0.213 | — | 0.72×（截断） |

关键轨迹（同刻）：

| t [s] | Ys_LBM | Ys_of3d | Ys_ofax | wood_LBM | Ts_c_LBM | Ts_c_of3d |
|---|---|---|---|---|---|---|
| 60 | 1.000 | 1.000 | 0.988 | 1.000 | 315.3 | 329.8 |
| 120 | 0.988 | 0.943 | 0.870 | 0.978 | 398.8 | 437.2 |
| 180 | 0.760 | 0.678 | 0.663 | 0.652 | 506.9 | 540.7 |
| 240 | 0.324 | 0.434 | 0.432 | 0.112 | 614.6 | 600.6 |

## 3 失稳（为什么没有完整 800 s）

两条 GPU 腿都在**峰值脱挥发分**附近热爆（vmax 撞 VELOCITY_LIMIT=0.3 LU 后 NaN）：

| 腿 | 首次 NaN t | 爆前 vmax 轨迹 | 爆前 Tmax |
|---|---|---|---|
| unarmed（无 pressureEvolution） | 154.53 s | 0.168→0.30（5 s 内） | 956.7 K |
| armed（新格式） | 256.59 s | 0.124→0.30（5 s 内） | 878.9 K |

读数来自 runner 的 `__LBM_PROGRESS__` 行（`_tmp/find_onset.py`）。
- 两臂同机制：vmax 撞 0.3 钳位 → 质量/动量守恒在钳位处断开 → NaN。Tmax 先冲到 879–957 K
  （壁面 736 K）再掉回 736（NaN 后哨兵）。
- 新格式把爆点从 154.5 s 推到 256.6 s（+66 %），但没有消除：峰值源强没变，只是密度账更一致。
- 与库内台账一致：`docs/design/numerical_guard_triage_plan.md` §3.21–3.22 记录
  879 K 家族在 DT=5e-3 上 step 3700 即发散、战役改用 DT=1.5e-3 变体；
  736 K 家族只有 DT=5e-3 的配置。**本次是这条家族性失稳在 736 K 上的首次直接观测。**

## 4 结论

1. 趋势对：LBM 的 Ys/wood/Ts 三条曲线与 OF3D/OFax 同形，终值 Ys 0.206 vs 0.212（0.97×）。
2. 早段慢、晚段快：te(Ys≤0.90) 晚 19 %、te(wood≤10 %) 反而早 12 %；t=240 s 时
   LBM 已到 Ys 0.324 而 OF 还 0.434 —— LBM 中后段反应偏快，且此时 Ts_center 已高于 OF
   （614.6 vs 600.6 K）⇒ 热反馈在推着反应走，正是爆点前兆。
3. 完整 800 s 未达成：DT=5e-3 下峰值产气速度越界，属家族性失稳，不是本次格式改动引入的
   （unarmed 同样爆，且更早）。可运行路径：DT=1.5e-3（战役口径，3.3× 步数）。

## 5 复现

```
python _tmp/run_leg.py configs/park_macro_ax_m3_T736_asphere_dry_ofgeom_h300_kt_ngs.yaml runs/ngs_prod.log
python scripts/experiments/bench_lbm_vs_of_macro_tga.py runs/sampling_axT736_ngs --level 736
python scripts/experiments/plot_ax_vs_of_macro_tga.py runs/sampling_axT736_ngs --level 736 \
    --out runs/ax_ngs_bench/vs_of_736_ngs.png
```
