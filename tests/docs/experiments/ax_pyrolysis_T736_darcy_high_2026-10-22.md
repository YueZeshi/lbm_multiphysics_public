# ax 736 K Park 腿：darcy-high 拖曳道能否救回跑飞？——不能；跑飞的杠杆是「生焓伴生源」

日期： · 树：develop `d8fcdf9c`（工作区另有并发会话未提交改动）
问题（用户）：m03716「试试 darcy-high」。前情：736 K 完整热解腿在 `porousModel: darcy` + 新格式下
t≈256.6 s 跑飞（vmax 撞 0.30 = VELOCITY_LIMIT，随后 NaN），解作「产气在低渗透球内积压 → 弱可压
密度扰动上界被顶穿」。

## 1 做了什么

| 腿 | config | 与 ngs 基线的唯一差异 |
|---|---|---|
| A `darcy + birth` | `..._kt_ngs.yaml`（上一轮） | —（参考） |
| B `darcy-high + birth` | `..._kt_ngs_dh.yaml` | `porousModel: darcy-high` |
| C `darcy-high, no birth` | `..._kt_ngs_dh_nb.yaml` | 以上 + `basic.pyroMassSourceEnthalpy: false` |
| D `darcy, no birth` | `..._kt_ngs_nb.yaml` | 仅 `basic.pyroMassSourceEnthalpy: false` |

`darcy-high` 在本树 ax 上的语义**不是**改系数（`_io.py:3044-3115` `arm_darcy_high_lane`）：
它原子地打开 `dragSeedCompensation`（派生拖曳速度约定）与 `darcyExactIntegrator`（`du/dt = F−βu`
的精确指数积分 `exp(−β)`），系数保持 `darcy: 2.5e6` 不变。运行时自证（log）：
`drag lane (effective after arming): porousModel=darcy-high poro_model=3 seedCompensation=True exactExponential=True darcy=2500000.0`。

## 2 稳定性结果（`__LBM_PROGRESS__` 解析）

| 腿 | 结局 | 首次 vmax=0.30 | 首次 NaN | t=250 s 的 rho_max / vmax |
|---|---|---|---|---|
| A darcy + birth | 跑飞 | ~256.6 s | 256.6 s | 1.300 / 0.116 |
| B darcy-high + birth | 跑飞 | ~254.8 s | 254.8 s | **1.433 / 0.135** |
| C darcy-high, no birth | **跑完 800 s** | — | — | （平滑）vmax 0.045–0.052，Tmax 739.3 K |
| D darcy, no birth | 未跑完（JIT 编译锁被并发会话占用） | — | — | — |

D 的归因由并发会话的 600 s 探针臂覆盖（§2 末）：`H_darcy2p5e6_on_nobirth` = 纯 `darcy` + 关生焓，
同样活到 600 s ⇒ **不需要 `darcy-high` 道，杠杆只有生焓伴生源**。

- `darcy-high` 单换**没有救回来**，反而把 t=250 s 的球内积压顶得更高（rho 1.43 vs 1.30、vmax 0.135
  vs 0.116）——精确指数积分改变了拖曳的**时间响应**，但没有改变「源强 ≫ 排气能力」这个不平衡。
- 关掉**生焓伴生源**（`pyroMassSourceEnthalpy: false`，即气体质量源不再把 `T_s·drho/ρ_g` 的焓源
  塞进气体温度方程）后，同一 `darcy-high` 道跑满 800 s：vmax 全程 0.045–0.052，Tmax 739.3 K
  （壁温 736 K + 3 K），没有 0.3 钳位、没有 NaN。
- 并发会话的 600 s 探针臂独立复现了同一条归因：`E_dh6e10_on_nobirth` 与 `H_darcy2p5e6_on_nobirth`
  都活到 600 s（produced 0.00430/0.00430 lattice），而带生焓的 `B_dh6e10_on` 在 t≈190 s 就 NaN。

## 3 与 OF / Park 实验对表（C 腿，跑满 800 s）

```
判据                        LBM     of3d     ofax      exp   LBM/of3d
Y_solid<=0.90 [s]       167.4    132.4    107.8    131.4      1.26x
Y_solid<=0.75 [s]       203.8    164.6    158.1    187.8      1.24x
Y_solid<=0.50 [s]       266.9    221.3    221.1    265.5      1.21x
Y_solid<=0.25 [s]       396.6    309.0    306.2    411.9      1.28x
wood<=50%   [s]         224.7    185.3    182.8      —      1.21x
wood<=10%   [s]         326.3    273.3    270.7      —      1.19x
wood<=1%    [s]         397.7    317.4    313.7      —      1.25x
char<=90%终值 [s]       447.8    317.1    313.6      —      1.41x
char/m0 终值              0.204    0.212    0.213      —      0.96x
Y_solid 终值              0.204    0.212    0.213      —      0.96x
```

- 终态对得上：`Y_solid` / `char` 终值 0.96×OF（0.204 vs 0.212），与实验 0.211 差 3 %。
- 中段 `te_Ys_050` = 266.9 s，**几乎等于实验 265.5 s**（1.01×），比 OF3D 慢 21 %。
- 早段慢、晚段追平：`te_090` 1.26×OF3D（experiment 131.4 s，LBM 167.4 s）；到 50 % 时与实验重合。
- `t=800 s` 表-心温差：LBM +0.1 K（静态均匀），OF3D −14.2 K。
- 与「带生焓」的 A/B 臂相比（同窗口 0–285 s：`te_050` 214.4 s、`te_025` 249.3 s），关掉生焓后
  中后段整体推后约 40–50 s——生焓伴生源对 te 的影响是**一阶**的，不是可忽略的数值细节。

## 4 结论

1. `darcy-high` 道（不换系数）**不是**这条跑飞的解药：爆点 254.8 s vs 256.6 s，且积压峰值更高。
2. 跑飞的真正杠杆是**气体生焓伴生源**（`pyroMassSourceEnthalpy`）：它给反应格气体注入
   `T_s·drho/ρ_g`（实测 32 K/step 量级）的局部热源，把反应前沿的产气强度进一步推高，最后越过
   弱可压密度/速度上界。关掉它，`darcy` 与 `darcy-high` 两种拖曳道都能活到 600 s 以上。
3. 关掉生焓后完整 800 s 腿与 OF/实验对表：终态一致（3–4 %），中段与实验一致（1 %），早段偏慢
   （26 %）——「能不能对上」的答案是**能对到曲线形状与终值，早段热惯性偏慢**。

## 5 读数与文件

- 腿 C 日志 `runs/ngs_dh_nb_prod.log`（160000 步，1448 s，vmax_end 0.0447，Tmax 739.3 K）；
  采样 `runs/sampling_axT736_ngs_dh_nb`；checkpoint `runs/ckpt_axT736_ngs_dh_nb`。
- 腿 B 日志 `runs/ngs_dh_prod.log`（爆于 t=254.8 s）；checkpoint 可用于比积压（t=250 s：rho 1.433）。
- 图：`runs/ax_ngs_dh_nb_bench/vs_of_736_dh_nb.png`（Ys/wood+char/Ts vs OF/exp）、
  `runs/ax_ngs_dh_nb_bench/runaway.png`（vmax/Tmax 三臂对照，0.3 钳位标注）。
- 脚本：`scripts/experiments/plot_ax_pyrolysis_runaway.py`（日志→vmax/Tmax 图）；
  `bench_lbm_vs_of_macro_tga.py`（对表，本次未改）。
- 配置：`configs/park_macro_ax_m3_T736_asphere_dry_ofgeom_h300_kt_ngs{_dh,_dh_nb,_nb}.yaml`。

## 6 未做 / 开放

- 腿 D（`darcy, no birth`，800 s）结果：未跑完（编译锁被并发会话占用），归因由并发会话的
  `H_darcy2p5e6_on_nobirth` 600 s 臂覆盖。
- 生焓伴生源的正确物理形式（是否应扣掉混合稀释项、OF 的 `ṁ·h_s` 与固定体积温度方程的口径差）
  未裁决——当前只是把开关关掉做归因。
- `dt=1.5e-3` 路线（把同一物理速度压到 1/3.3 LU）未跑。

## 7 失稳位置的可视化取证（t=250 s checkpoint，`runs/ckpt_axT736_ngs_dh/step_0050000.npz`）

问题（用户）：「表面超压怎么处理？释放怎么处理？速度钳位出现在表面吗？」
取证实现在 `scripts/experiments/plot_ax_runaway_picture.py`（只读 checkpoint，不改内核），
图 `runs/ax_runaway_picture.png`：

| 量 | 读数 | 说明 |
|---|---|---|
| `rho` max | **1.4327** @ r=2.5 mm, z=150.0 mm（球心上方） | 积压在**球心**，不在表面 |
| `|u|` max | **0.1345 LU** @ r=2.5 mm, z=156.0 mm（球内） | 钳位点先出现在**球内反应区** |
| `drho`（产气源）max | 0.1509 @ r=2.5 mm, z=154.0 mm | 源区与速度峰同位置 |
| 球面赤道（z=150, r=12.5→13.5） | rho 1.0073 → 1.0076；u_r 0.0623 → 0.0520 | **球面没有密度跳变**，密度几乎连续 |
| 轴向排气通量 | z=170/200/250/298 mm 均为 **7.15e-5 m³/s** | 释放路径是通的（顶部 `outlet_pressure`） |
| 产气质量率（由上式换算） | ρ_g·Q ≈ 3.4e-5 kg/s（736 K 下 ρ_g≈0.48） | 与探针的产率同量级 |
| 球面所需排气速度 | Q/(4πR²) = 0.035 m/s = **0.176 LU** | 弱可压 LBM 里对应的 Ma≈0.30 |

结论（修正上一轮「表面释放」的猜测）：

1. **钳位不在表面，在球内**：t=250 s 时速度峰在球心上方 6 mm 的源区外侧；球面只有它的一半。
   250→255 s 这段，球内积压（rho 1.43）与源动量把 u 从 0.135 推到 0.30 钳位 → NaN。
2. **表面并不积压**：球面内外密度连续（1.0073 vs 1.0076），因为多孔拖曳把积压锁在源区附近
   （压力松弛长度 δ≈1 格）。
3. **释放路径本身没问题**：气体经球面进入自由环隙、沿柱向上、从顶部 `outlet_pressure` 排出，
   轴向通量在 z=170..298 mm 守恒在 7.15e-5 m³/s。
4. **真正的瓶颈是「排气速度量级」**：产气没有别的出路，必须通过颗粒表面以 ~0.18 LU 排出；
   而 DT=5e-3 下这个物理速度（0.035 m/s）就是 0.18 LU（Ma≈0.3），已越过弱可压精度/稳定边界。
   所以这不是「表面 BC 写得不对」，而是「格式装不下这个产气速率」。
5. 处理选项（按代价排序）：① `DT=1.5e-3` 重跑（u_LU 降 3.3× 到 ~0.05，唯一不改物理的直路）；
   ② 球面加 2–3 格 porosity ramp / 界面阻力，降低界面梯度（治标）；③ 增大颗粒/域尺度
   （u_LU ∝ 1/DX，但 DX=1e-3 是分辨率需要）；④ 体积源格式（投影/压力基），但投影在积压时
   同样顶穿（见 `ax_pyrolysis_T736_projection_*` 系列），除非同时缩小 DT。

