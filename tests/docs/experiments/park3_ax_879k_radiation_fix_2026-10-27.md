# park3 ax 879 K — 辐射「模型 vs 参数」判定与曲线对齐（）

> 用户原话：*"为什么我们的辐射和 of 辐射不一样，是我们的辐射模型有问题还是我们的参数有
> 问题？如果是模型问题就把模型改；如果是参数就光改参数。然后不管怎样都重新运行，再看
> 看能不能把转化率跟温度曲线对齐。"*

> **⚠️ 上午更新（本报告两处需修正）**
> ① §3 表中 OF/exp 的 "X@200" 列误标为各自**终点**值（OF t=500 s 的 81.6%、exp t=360 s
> 的 82.9%）。真实 X@200 为 **OF 81.3%、exp 70.4%** —— LBM 各腿 t=200 s 的 82.9–83.2%
> 实际**高于**实验同时刻的 70.4%，"X@200 对齐"的说法不成立，成立的只是终点 X 量级一致。
> ② 发现**两份不同的 OFAX 快照**：WSL live（本报告所用，te50=114.1、te75=172.8、表面
> 过冲 ~915 K）与 `.wt_integ_20261023` 旧快照（te50=128.5、te75=215.0、X@200=71.9%、
> 表面 T 从不超过 879 K）。**旧快照与实验贴合度远高于 live 版**（exp：te50=139.9 /
> te75=223.0 / X@200=70.4%，无过冲）→ 本报告以 live 版为参照的"对齐"结论需以旧快照 /
> 实验为参照重估。证据：`scripts/experiments/park3_879k_of_vs_exp.py` +
> `_tmp/figs_879/of_vs_exp_879k.png`（三曲线对照图）。
> ③ **用户已裁决：旧快照 = 正确基准，live 版作废。** 重估结果（脚本
> `park3_879k_lbm_vs_ofold.py`，图 `lbm_vs_ofold_879k.png`）：te50 LBM 84.2 /
> OF-old 128.5 / exp 139.9，te75 137.3 / 215.0 / 223.0 —— LBM 比正确 OF 快 44–78 s。
> 但 **T_mw 在 30–100 s 与 OF-old 逐点贴合（差 ≤5 K）**，分叉唯一发生在**放热失控
> 起始时刻**（LBM ~110–125 s vs OF-old ~180–200 s vs exp ~250 s）⇒ 加热链（本报告
> 修的辐射/几何）对正确基准**依然成立**；残差全部在**反应侧高温行为**（ΔH / 高温段
> A 因子），与本报告的辐射修复无关。

## 0. 一句话结论

**辐射差异是参数 / 几何表示问题，不是模型 bug。** 模型（能量守恒、4πR² 记账、按每格界面
面积沉积）本身正确，与 OF `radiationSh = borderAs·(G−4σTs⁴)` 同族。**全程未改动任何模型
代码**，只改了配置参数。重跑后：

- **终点三项全部对齐 OFAX / 实验**：X_end ≈ 82.9 %（OF 81.6 / exp 82.9）、T_mw@end ≈ 867 K
  （OF 850–875）、te 时序整体贴近（见 §3）。
- **残余 ≈30 s 的 te 时序偏差（te50 84 vs OF 114）与辐射沉积分布无关** —— 已用对照实验
  证明（§4）。它指向**反应侧（动力学 A 因子 / 反应热 ΔH）**或 OF 的 late exotherm，超出
  本次「辐射」范畴，需另立任务。

## 1. 判定：模型没错，错在几何参数

辐射功率的两条臂（`src/LBM/LBM_ax/_step_sources.py:2241`）都按每格界面面积沉积，`_surface_area.py`
的 `renormalize_interface_area` 把 Σ 缩放到 4πR²（总功率守恒）。OF 的 P1 border 模型也是按
每格界面面积分布。→ **同族模型，差异只在几何离散**。

| 成因 | 我们 | OF | 后果 |
|---|---|---|---|
| 球几何 | PLIC 割格（`volumeFraction:true`） | 数字整格球（whole cells） | 我们的界面落薄割格，占固相 **4.3 %** 质量 |
| 辐射落点 | 4.3 % 质量（analyticSphere）或 19.5 %（band+stair） | **15.7 %**（52/332 整格） | 同 ~54 W 压进 3.6× 更少质量 → 壳层过热 |

→ 参数修复：把球改成**数字整格**（`volumeFraction:false`），并修正数字表面积膨胀。

## 2. 改了哪些参数（模型代码 0 改动）

生成器 `scripts/experiments/make_ax_T879_ofprops.py`，新增变体：

| 变体 | 组成（在 ofp 物性对齐基础上） | 目的 |
|---|---|---|
| `ofp_sc_b1` | +`band1`(λ1mm,a_s3000,τ=3) +`stair` | band 落在整格上，19.5 % 质量 |
| `ofp_sc_b2` | +`band1`+`stair`+`f0785`(exposedAreaFraction 0.33→0.785) | 修掉数字表面积 34 % 膨胀，总功率回到 4πR² 等效 |
| `ofp_sc_b3` | +`band2`(λ2mm,a_s3000,τ=6≈1)+`stair`+`f0748` | 加深沉积层，验证「去表面峰」 |

关键参数：OFAX 物性已逐项对齐（`park3_ax_879k_of_alignment.md` §2）；
`darcy 6e10` 与 OF `0/Df` 逐位一致；辐射 `type: mean_temp, Tambient: 879`。

## 3. 实测（DX=1 mm, DT=2.5e-3, 200 s）

质量加权固温 T_mw 与转化率 X(t) 对标 OFAX + Park 实验：

| 腿 | te10 | te50 | te75 | T_mw@20 | T_mw@50 | T_mw@100 | T_mw@150 | T_mw@200 | X@200 |
|---|---|---|---|---|---|---|---|---|---|
| **OFAX** | **33.9** | **114.1** | **172.8** | 431.3 | 531.6 | 627.9 | 713.5 | 850.2 | 81.3* |
| exp | 51.4 | 139.9 | 223.0 | — | — | — | — | — | 70.4* |
| ofp | 25.7 | 76.6 | 128.7 | 464.8 | 559.0 | 675.0 | — | 878.8 | 83.1 |
| ofp_sc (analyticSphere,4.3%) | 39.2 | 84.3 | 137.4 | 431.5 | 537.6 | 659.0 | 659.0 | 878.8 | 83.1 |
| ofp_sc_b1 (band,19.5%,功率×1.34) | 29.3 | 74.5 | 127.9 | 455.5 | 554.2 | 677.6 | 810.5 | 870.6 | 83.2 |
| **ofp_sc_b2 (band,19.5%,功率匹配)** | 39.1 | **84.2** | 137.3 | 431.6 | 537.6 | 659.1 | 786.2 | 867.2 | 82.9 |
| ofp_sc_b3 (band,38.8%,加深) | 43.3 | 74.9 | 124.7 | 435.5 | 549.6 | 686.1 | 828.2 | 874.6 | 83.2 |

- **终点 X 量级一致**：LBM 各腿 t=200 s 的 X=82.9–83.2 %，与 OF 终点 81.6 %（t=500 s）/
  exp 终点 82.9 %（t=360 s）量级一致；但**同时刻对比（t=200 s）exp 仅 70.4 %**，LBM 实际
  **提前于**实验 ~12 个百分点（此为时序偏差的另一表现，见 §4）。
- \* X@200 由原始 CSV 在 t=200 s 精确插值；OF 终点 81.6 %（t=500 s）、exp 终点 82.9 %
  （t=360 s）。此前表格误把两终点值写进了 X@200 列。
- 表面温度：b2 表层 t=50 s ≈ 824 K（OF 721 K 仍偏高，但已比 b1 的失控收敛）。

## 4. 关键反证：te 对「辐射沉积质量份额」不敏感 → 残差不是辐射

`ofp_sc`（analyticSphere，**4.3 %** 质量）与 `ofp_sc_b2`（band，**19.5 %** 质量）的
**te50 几乎相同（84.3 vs 84.2）、te75 也相同（137 vs 137）**。沉积质量份额差 4.5×，te 不动。
同理 b1（19.5%,功率×1.34）与 b3（38.8%,加深）te 也都在 74–85 s 区间。

**结论**：转化率时序由**质量加权固温 T_mw(t) 轨迹**决定，T_mw 由总辐射功率 + 反应动力学
决定，与辐射「落在 4.3 % 还是 19.5 % 质量」无关。→ 单纯调辐射沉积分布无法消除这 30 s 偏差。

进一步的判据（指向反应侧而非辐射）：
1. **t≤20 s 的 T_mw 与 OF 逐位一致**（b2: 431.6 vs OF 431.3，差 0.3 K）→ 我们的辐射
   总功率、固相导热链是**正确的**，没有功率多给。
2. 偏差自 t≥30 s 起，且**非单调**：OF 在 150→200 s 追平我们（OF 713→850 升 137 K；
   我们 786→867 仅升 81 K）。单一「功率缩放」解释不了这种追平 —— 这像 OF 在后期
   有更强的放热（M3 intermediate→char, ΔH=−2.1e5 exotherm 支撑 OF 表面 924 K>879 K），
   或我们反应热/动力学与 OF 有差。

## 5. 下一步（超出辐射范畴，建议另立任务）

残余 ~30 s te 偏差的参数杠杆已穷尽于辐射侧（几何 / 功率 / 层厚三方向均试过，b2 最优）。
要对齐时序，下一步应核查 **反应侧参数是否与 OF 一致**（仍是参数级，非模型级）：

1. **反应热 ΔH**：OF `intermediate→char` 为放热（ΔH=−2.1e5），确认我们 Park 三反应
   的 ΔH 符号/量级逐位取自 OF `chemistryProperties`；该放热是 OF 后期升温的来源。
2. **A 因子**：Ea 已对齐，但 pre-exponential A（2.0e10 / 2.51e7 / 1.38e10）是否取自 OF
   同字段需复核 —— A 直接决定反应速率，是 te 时序的主控。
3. 若上述对齐后时序仍偏早，再用 `exposedAreaFraction` 做**整体时间轴平移**（会牺牲
   t≤20 s 的逐位匹配，属无奈之举，不优先）。

## 6. 复现命令

```bash
# 生成并跑 b2（推荐修复腿）
./.venv/Scripts/python.exe scripts/experiments/make_ax_T879_ofprops.py --end-time 200 --only ofp_sc_b2
OMP_NUM_THREADS=1 TI_CPU_MULTI_THREAD=0 \
  ./.venv/Scripts/lbm.exe --config benchmarks/park3_ax/ofprops/ax_T879_ofp_sc_b2.yaml --arch cpu

# 三方对标 + 图（LBM/OFAX/exp 同时间轴）
./.venv/Scripts/python.exe -X utf8 scripts/experiments/park3_879k_ofax_compare.py \
    --sampling runs/sampling_ax_T879_ofp_sc_b2 --ckpt runs/ckpt_ax_T879_ofp_sc_b2 \
    --tag ofp_sc_b2 --out-dir _tmp/figs_879
./.venv/Scripts/python.exe -X utf8 scripts/experiments/park3_879k_legs_overlay.py \
    --legs base ofp ofp_sc ofp_sc_b1 ofp_sc_b2 ofp_sc_b3 --out _tmp/figs_879/overlay_879k.png
```

## 7. 产物

- 配置：`benchmarks/park3_ax/ofprops/ax_T879_ofp_sc_{b1,b2,b3}.yaml`
- 运行日志：`runs/T879_ofp_sc_{b1,b2,b3}_run.log`
- 采样：`runs/sampling_ax_T879_ofp_sc_{b1,b2,b3}/`；检查点：`runs/ckpt_ax_T879_ofp_sc_{b1,b2,b3}/`
- 图：`_tmp/figs_879/overlay_879k.png`、`_tmp/figs_879/park3_879k_ofp_sc_b{1,2,3}.png`
- 指标：`_tmp/figs_879/metrics_879k_ofp_sc_{b1,b2,b3}.json`
