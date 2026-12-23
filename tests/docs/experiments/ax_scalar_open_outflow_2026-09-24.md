# ax 定向开口面的输运标量 BC = 缺失种群重建（#18 结案，）

分支 `feat/ax-zh-on-develop`（工作树 `D:/YZS/lbm-wt-axzh`，基线 = `gitee/develop`
@`34dddbc6` + 流场 Zou-He 面闭合 `2a61f6ed`）。本文只讲**标量**开口面；流场侧见
`ax_directed_z_open_face_zou_he.md`。

## 1. 病灶（不依赖任何口径换算的一条反证）

`ax_macro_tga_of_benchmark.md` §19.7：strictzh 600 s 腿上，tar 的**域内
积分在增长**（`dM_arr/dt = +1.92e-8 kg/s` @600 s），而同一 `c` 数组、同一环权重算出的
出口面 NET 报 **+1.85e-5 kg/s 净离开** ⇒ 特征清空时间 τ = 196 s，600 s 该换气 ~3 次
（掉 95 %），实测 150 s 窗口内变化 **+0.04 %**，差 **~1e3 倍**。同一家族 1200 s 腿
末帧 `gas/m0 = 0.7913`（固相早已全转化）⇒ 产物从未离开域。

采样器累计列更荒诞：`*_outlet_cumulative` 在 t=600 s 报到 **3 752…9 248 % m0**
（四腿），而固相全转化最多产生 1 m0 —— 它是「截面平均浓度 × 平均速度 × 面积」的毛
流量积分，不是边界账（§19.7 第 3 条；根因含物种浓度与载流 ρ 解耦，第 4 条）。

## 2. 机理：`_reseed_scalar_face` 把整列 5 个种群覆写成零速平衡态

`sync_scalar_g_at_boundary` 对面 2/3（z=0 / z=L）的 fixedValue / zeroGradient 处理是
「整列重播 `H_q = r·w5[q]·S`」——包括 4 个已由内部流送到达的种群。后果两条：

1. **对流漂移被擦掉**：出口列上 `H_{+z}/(w·r·φ)` 实测 **0.973**，而管道中段同一
   各向异性比值 **1.083**（OFF 腿，`_tmp/ax_open_outflow_evidence.py` A 段）——
   面列被拉回各向同性，`φu` 的净内容不在种群层；
2. **速度无关的进口洞**：每步写入 `w·r·φ`（与 u 无关），生产 `u_in = 0.02` 下即
   `1/(6u) = 8×` 该面应有的净对流量；这个洞又被 `apply_scalar_BC` 面 3 的
   zeroGradient 镜像（用邻格值覆写 `sp_S`）下一拍补回来 ⇒ **环流而非出流**。

⇒ §19.7 的「宏观面通量照常非零、种群却不过面」正是这两条的合成读数。

## 3. 修复 = 只重建「会从域外流进来」的那一个种群

与流场侧 Zou-He 缺失种群重建同构（同一思想、同一门控面名单）。

- 新 `@ti.func _open_z_scalar_missing(g_comp, i, j, r, φ, u_z, q_miss)`：
  `H_{q_miss} = max(r·w5[q_miss]·φ·(1 + 3 e_z u_z), 0)`，`q_miss = 2`（+z）在 z-min 面、
  `q_miss = 4`（−z）在 z-max 面（D2Q5 `E5 = [(0,0),(1,0),(0,1),(-1,0),(0,-1)]`）。
  其余 4 个从内部到达的种群**原样保留**。于是该面通量
  `H_arriving − H_rebuilt = r·w·φ·[(1+3u) − (1−3u)]/6 = r·φ·u_z`（`w=1/6`）
  —— 与采样器宏观口径**逐字相同**；u=0 时通量恒 0 ⇒ 均匀场是**精确不动点**。
- `_reseed_scalar_face` 的调用移进 `else:` 分支（OFF 路径语句序列不变）；
  `apply_scalar_BC` 面 3 的 zeroGradient 镜像对 **TF + 物种**在开口出口跳过
  （输运值权威，与轴面读出同规则），出口重建用的 `φ` 因此是本列恢复值而非邻格值。
- **TS 不动**：固相温度被限制在固格内、从不跨越开口气面。
- 门控：`open_zmin/zmax = ti.static(_open_z_scalar_bc and int(lbm.bc[2|3]) in
  _Z_FACE_DIRECTED)`，`_Z_FACE_DIRECTED = {outlet, outlet_convective, inlet,
  inlet_flow, pressure_inlet}`（`outlet` 与 `outlet_pressure` 同 IntEnum 值 ⇒ 覆盖）。

开关与接线：`set_open_z_scalar_bc(bool)`（编译期，首次 `step()` 前）/
`flowProperties.openZScalarBC`（2D/3D 请求 → `ValueError`，不静默降级）。
**默认 OFF** ⇒ 全部归档 ax 腿（park_macro / ax688 家族）数字逐字不变。

## 4. 证据（`_tmp/ax_open_outflow_evidence.py`， 04:0x 实测；探针
`scripts/probe/ax_scalar_tracer_flush_probe.py --every 1 --steps 1600`）

夹具 = 13×41 直管、strict AB-BGK、mode 20、单一被动示踪种（无反应无温度）、
入口清洁载气（`inlet_c = 0` fixedValue）、`nu = 0.03`、`u_in = 0.02`、`d_lu = 0.01`。
真值 = 域内库存 `I = 2π ΣH` 一个数；面通量按**每步**积分（`--every 1`），
`loss/net_claim` 因此是恒等式检查而非两个不同窗口的读数相除。

| 腿 | I/I0 @1600 步 | loss | ∫claim_out−∫claim_in | loss/net | 逐步 drain/claim | aniso 中/出口 |
|---|---|---|---|---|---|---|
| **OFF**（整列重播） | **1.0000** | −1.5625e-01（/I0=−6.2e-6） | 1.0350e+03 = **4.1 % I0** | −0.0002 | −0.0000 | 1.083 / 0.973 |
| **ON**（缺失种群） | **0.2450** | 1.9061e+04（75.5 % I0） | 1.4169e+04 | **1.3453** | 1.2517 | 1.052 / 1.158 |

⇒ OFF 腿精确复现生产签名：**面报 4.1 % 库存的出流，而库存一动没动**；
ON 腿同一夹具 1600 步冲掉 75.5 %。

冲率随通过流量（ON，d_lu=0.01，1600 步；`exp(-1.1·u·T/nz)` = 单程停留时间的粗估）：

| u_in | I/I0 | 粗估 exp | loss/net |
|---|---|---|---|
| 0.01 | 0.5131 | 0.6510 | 1.8218 |
| 0.02 | 0.2450 | 0.4238 | 1.3453 |
| 0.04 | 0.0797 | 0.1796 | 1.1942 |

不动点与扩散率扫描（ON）：

| 腿 | 读数 |
|---|---|
| u=0，400 步 | max&#124;φ−1&#124; = **2.301e-05**，&#124;ΔI&#124;/I = **4.719e-06** |
| u=0 OFF，400 步（对照） | max&#124;φ−1&#124; = 8.023e-05，&#124;ΔI&#124;/I = 2.321e-06 |
| d_lu=0.002 @u=0.02 | I/I0 = 0.2483，loss/net = **1.2365**，drain/claim = 1.1618 |
| d_lu=0.01 | I/I0 = 0.2450，loss/net = 1.3453，drain/claim = 1.2517 |
| d_lu=0.05 | I/I0 = 0.2109，loss/net = **1.9473**，drain/claim = 1.6800 |

## 5. `loss/net_claim` = 1.2…1.9 的定性：**不是**泄漏，是宏观口径漏掉的边界非平衡项

实得排出 / 宏观 `φ·u_z` 声明 = **1.19…1.95**，随 `d_lu` 单调上升（0.002→1.24、
0.01→1.35、0.05→1.95）、随 `u` 下降而上升（0.01→1.82）。这正是出口列**浓度梯度**
经向界面输运的非平衡部分：重建式只按 `1+3e_z u_z` 的一阶平衡态给缺失种群，
而真实到达分布含 `(φ_{nb} − φ_{own})/6` 量级的梯度项（探针 `claim_up` 读的就是
邻列口径）。梯度越陡（`d_lu` 大、`u` 小 ⇒ 边界层厚）差得越多；平坦剖面下趋于 1。
⇒ 口径结论：**「面通量 = φuA」在开口面只是零阶读数**，与 §19.7 第 3 条
「`outlet_flux` 采样器不可作边界账」同族；验收一律用**库存预算**。

（本轮撤回：会话早期出现的「ON 腿 3× 超排」是**瞬时** `claim_out` 除以 200 步
**平均**排出率的窗口错配，改成每步积分后该倍数消失，留下的就是上表 1.2…1.9。）

## 6. 回归与无回归

`tests/axisym/test_ax_scalar_open_outflow.py`（模块 `pytest.mark.slow`，仓库默认
`-m 'not slow'` 会整体 deselect ⇒ 必须 `-m slow`），5 个测试全绿：

1. `test_open_outlet_flushes_the_tracer` — ON 腿 `I/I0 < 0.35`（实测 0.2450）；
2. `test_legacy_full_face_reseed_freezes_the_inventory` — OFF 腿 `I/I0 > 0.999`
   **且**同面宏观声明 `> 1.0`（钉住「报出流但不交付」这一对，防两口径同时漂移）；
3. `test_uniform_field_at_rest_is_an_exact_fixed_point` — u=0、400 步
   max&#124;φ−1&#124; < 1e-4、&#124;ΔI/I&#124; < 1e-4；
4. `test_flush_rate_follows_the_through_flow[0.01/0.04]` — 冲率在
   `[0.3·exp, 1.9·exp]` 带内（exp = 单程停留时间粗估；带宽即 §5 的口径带）。

**OFF 无回归**（同一棵树、6 个标量模块、`-m slow`）：
`test_ax_physical_units_scalar` / `test_ax_scalar_closure_operator` /
`test_ax_scalar_subcycle` / `test_ax_axis_readout_consistency` /
`test_ax_conduction_analytic` / `test_ax_aa_scalar_closure` =
**19 passed, 4 skipped, exit 0**（462.9 s，`_tmp/off_noregress.log`）。
**合并 develop（`3b483dbd`）后在同树复跑同一套 = 19 passed / 4 skipped / exit 0**
（904.4 s，`_tmp/off_noregress_postmerge.log`；拉长是 6 个作业并发的 CPU 争用，
不是新失败）；另外新模块自身 5 测（129.2 s）与流场侧
`strict/test_guo2009_directed_z_bc.py` 6 测（95.7 s）在合并后全绿，develop 侧
新增的 `test_ax_solid_k_species.py` 亦 6 passed。⇒ 合并无语义冲突。

## 7. 与流场 ZH 面的耦合关系（本分支存在的原因）

标量透明闭合**假设面上有真实向外出流**。develop 树上整列盖章的入口不自洽
（历史只交付 78.1 % 标称流量），在它之上开 `openZScalarBC` 会让入口侧按
`u_z(inlet stamp)` 反号重建缺失种群 ⇒ 环流换成累积。ZH 面把交付抬到 99.5 %
之后，两侧的 `φ`/`u_z` 才与到达分布自洽。⇒ **这条标量 BC 与流场 ZH 面成套**，
按用户决定只留在 `feat/ax-zh-on-develop`，不并入 develop。

## 8. 下一步（本支的验收腿）

`configs/ax688_long_offullzh_scalaron.yaml`（= 归档 `ax688_long_offullzh` 唯一差
`flowProperties.openZScalarBC: true`，600 s）：**判据按 §19.7 处方写成库存预算**——
修复后 `d(Σ tar+syngas)/dt` 的斜率须与固相失重率 `−d(wood)/dt` 在 1 % 内匹配
（OFF 腿实测 ≈1e-8 对 1e-4，差 4 个量级），并核 te / char / Σ 闭合是否随之移动
（预期**会**移动：气相停留时间影响二级反应与热账——这与 §17.2 的「入口载荷不敏感」
不矛盾，出口是另一个旋钮）。

### 8.1 判据仪器已入库：`scripts/experiments/ax_gas_export_budget.py`

四条量并排（只读归档/在跑腿的 CSV，无求解器）：`P = m0 − (wood+inter+char)` 产量、
`G = tar+syngas` 域内气相库存、**`E_real = P − G` 净排出（质量守恒给的，不看边界
读数）**、`E_claim =` 采样器累计面通量。判别 = 二者之比。三条 OFF 归档腿实测：

| 腿 | E_real 末帧 [kg] | G/P | E_claim 末帧 [m0] | real/claim |
|---|---|---|---|---|
| `ax688_long_offullzh` 600 s | **−3.02e-6** | 1.0007 | 92.48 | ~1e-5 |
| `ax688_long_strictzh` 600 s | **−4.13e-6** | 1.0010 | 48.05 | ~1e-5 |
| `ax688_long1200_oftransport` | **−9.61e-6** | 1.0023 | 95.42 | ~1e-4 |

92.48 m0 = §19.7 记的 9248 % m0 ⇒ 仪器与既有账**逐位复现**。注意 OFF 的 `E_real`
**为负**（不只是零）：入口 zeroGradient 镜像的再导入比出口声称的排出还多，这与
§19.4 的「镜像腿净失去 ≈0 且微负」是同一件事的库存读法。

### 8.2 在跑状态与续读处方（）

两条腿同一棵树（`feat/ax-zh-on-develop`，合并 develop `3b483dbd` 后 @`48af88fd`），
唯一差 = `openZScalarBC`——刻意**不**用归档 offullzh 当对照，以排除合并进来的 src
改动这第二个变量：

```
configs/ax688_long_offullzh_scalaron.yaml   → sampling_ax688_long_offullzh_scalaron  (_tmp/leg_scalaron.log)
_tmp/ax688_long_offullzh_offbase.yaml       → sampling_ax688_long_offullzh_offbase   (_tmp/leg_offbase.log)
```

判据读法（腿跑满或任一半途时刻都可用）：

```
python scripts/experiments/ax_gas_export_budget.py sampling_ax688_long_offullzh_{scaleron,offbase}
python scripts/experiments/bench_lbm_vs_of_macro_tga.py sampling_ax688_long_offullzh_scalaron --level 688
python scripts/experiments/ax_step_yields.py  sampling_ax688_long_offullzh_{scaleron,offbase}
```

**判决规则**：ON 腿 `E_real` 必须转为正并随时间增长（数量级 = 载体吞吐
`ρ·u_in·A`，0.02 LU 入口在此网格上 ~1e-4 kg/s 级），`G/P` 从 1.00 明显掉下来；
若 ON 腿 `E_real` 仍 ≈0，则本修复只解决了「冻结」的一半（各向同性重播），
剩下的账在入口镜像再导入那一半，需另案。5 000 步耦合 smoke 已过（`--verify`，
零 NaN，日志确认 `Open z-face scalar BC: transparent`）。
