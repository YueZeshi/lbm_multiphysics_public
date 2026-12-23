# Park 879 K ax pellet — 网格精度对辐射/传热的影响，是数值问题还是误差？IBM 能不能改善？

日期：2026-10-29 · 算例：`configs/park3_ax3r_2026-10-28/T879{,_dx20scaled,_dx15scaled,_dx05scaled}.yaml`
全部数字来自四套网格 **t=0 checkpoint 的真实场**（`solid` / `rhos` / `TS_radiation_surface` /
`TS_exchangeSurface` / `TS_exchangeCoef`），不是重算的解析估计。

仪器：
`scripts/experiments/park3_rad_ht_dx_audit.py`（真场审计）、
`park3_band_radiation_dx_audit.py`（band 权重离线复算）、
`park3_grid_numerics_figure.py`（四联图 → `park3_grid_numerics.png`）。

---

## 0. 一句话结论

**总辐射功率、颗粒质量、辐射面积、气固换热面积在四套网格上逐位相同——全局预算是对的。
漂移的是"功率落在哪、按什么容量摊"：全部误差都发生在 PLIC 部分填充格（填充率最低 0.4%），
且全部是 O(dx) 一阶收敛。所以这是数值（离散）问题，不是物理模型误差；
在 dx ≤ 0.5 mm 并修掉下面 §3 的三处记账之前，不能拿"和 OF 差 12 s"去断言模型偏差。**

---

## 1. 网格无关的量（实测，4 套网格逐位相同）

| 量 | 值 | 理论 | 说明 |
|---|---|---|---|
| 颗粒质量 M | **5.406 g** | 630·V_sphere = 5.406 g | PLIC 体积精确 |
| 占据体积 Σocc·V / V_sphere | **1.0000** | 1 | 同上 |
| 辐射面积 A | **2.026830e-3 m²** | 4πR² | PLIC patch 重整化到解析面积 |
| 总辐射功率 P_rad | **15.9991 W** | G·A·σ·ΔT⁴ = 15.9991 W | `gain=0.236621` 与 dx 无关 |
| 气固换热面积 ∫SAV dV | **0.85802** | SAV·V_sphere | 已按填充率修正 ✓ |

`gain = 1-exp(-a_s·λ) = 1-exp(-180×1.5e-3) = 0.236621`，`λ/dx` 从 0.75 到 3 变化时 **P_rad 一位不差**。
这是 `bandEnergyBook: continuous/physical` 设计要达到的目标，达到了。

## 2. 网格相关的量（实测）

| dx [mm] | λ/dx | band 格数 | V_band [mm³] | 壳层升温放大 amp_mw | amp_max | occ_min | P_conv [W] | 对流亏损 |
|---|---|---|---|---|---|---|---|---|
| 2.0 | 0.75 | 25 | 5353 | 4.094 | 224× | 0.007 | 907.8 | **−7.83 %** |
| 1.5 | 1.00 | 42 | 5174 | 2.973 | 153× | 0.012 | 924.3 | −6.17 % |
| 1.0 | 1.50 | 84 | 4103 | 3.117 | **527×** | 0.004 | 944.1 | **−4.16 %** |
| 0.5 | 3.00 | 272 | 3358 | 3.196 | 299× | 0.009 | 965.5 | −1.99 % |

* `V_band` = 全部 16 W 落进去的那些格的**整格体积**；真实 1.5 mm 壳层 = 2695 mm³
  （球体积的 31.4 %）。粗网格把它撑到 2 倍。
* `amp_mw` = 壳层内质量加权 (局部 dT/dt ÷ 整体平均 dT/dt)。收敛值应为
  1/0.314 = **3.185**；dx=0.5 mm 给 3.196（+0.3 %）已收敛，dx=2 mm 给 4.094（**+29 % 过热**）。
* `amp_max` = 单个 band 格的最大放大；`occ_min` = band 内最低填充率。
  填充率 0.4 % 的碎片格拿到整格份额的功率，却只有 1/250 的热容 → **局部升温率是整体平均的 527 倍**。
* 对流亏损 ∝ dx 线性（−7.83/−6.17/−4.16/−1.99 %，除以 dx 得 3.9/4.1/4.2/4.0），干净的一阶收敛。

**量级对比**：对流 985 W vs 辐射 16.0 W ≈ **62 : 1**。辐射在整个算例里只是 5 % 量级的边缘通道
（壳层内 2e5 W/m³K vs 1.03e4 W/m³K）。所以 §3 的第 2 条（对流 4 % 亏损）比辐射的任何一项都重要。

## 3. 三处记账缺陷（都在 PLIC 部分填充格上）

### 3.1 辐射 band 书按"整格体积"分配，而不是按固体份额
`src/LBM/app.py::_band_sv_continuous` → `GEO/sdf.py::continuous_band_weights(cell_volume=vol)`：

```python
w = np.where(in_band, a_s*np.exp(-a_s*np.clip(depth,0,None)), 0.0)
if cell_volume is not None: w = w * cell_volume      # ← 整格体积，没有乘 solid
```

而内核（`LBM_ax/_step_sources.py:2052-2072`）：
`rad = ε·σ·(S/V)·ΔT⁴`，`TS_dS += rad·dt/(cp·rhos)`，`rhos ∝ occ`。
⇒ 功率 ∝ 整格体积，容量 ∝ occ ⇒ **局部 dT/dt ∝ 1/occ**。

同文件的兄弟实现 `_band_sv_physical` **已经修过这一条**（注释 "SHARE BY SOLID, NOT BY CELL
VOLUME (second band fix)"，用 `solid_w = clip(s,0,1)*vols` 加权），`continuous` 没有继承这个修复。
修法：把 `w` 的权重从 `vol` 换成 `clip(s,0,1)*vol`。

### 3.2 `exchangeCoef` 被重复乘了填充率
`src/LBM/common/_shared_io.py:1411-1414`：

```python
self.TS.exchangeSurface.from_numpy(np.maximum(existing_surf, exchange_surface * occupancy))
self.TS.exchangeCoef.from_numpy(np.maximum(existing_coef, exchange_coef * occupancy))
```

`exchangeSurface = SAV·occ` 是对的（单位体积内的界面面积本就 ∝ 固体份额）；
但 `exchangeCoef` 是 h（W/m²K），**强度量，与格内有多少固体无关**，再乘一次 occ 就是重复计数：
`h_sav = h·SAV·occ²`，而容量 `cp·rhos ∝ occ` ⇒ **局部升温率 ∝ occ**（碎片格人为变冷），
总对流功率 = h·SAV·ΔT·Σocc²V < h·SAV·ΔT·V_sphere = 985 W，亏损 2 %→8 %，∝ dx。
ax 的 `LBM_ax/_io.py::set_porous_solid` 有同机制 override，需同步改。

### 3.3 扩散率分母用了被 occ 缩放的表观密度
`LBM_ax/_step_sources.py:550 _solid_diffusivity` 用 `alpha = k/(cp·rhos_ref)`，
而 `rhos_ref` 冻结自 t=0 的 `rhos = 630·occ` ⇒ **α ∝ 1/occ**，碎片格 α 被放大到 233 倍
（occ=0.0043 时 4.2e-5 vs 本征 1.804e-7 m²/s）。
设计注释假定 `rhos_ref = 630`（"0.2046/(630*1800) = 1.804e-7"），对部分填充格这个假设不成立。
注意 `rhos` 一身二用：作**容量**（需要 occ）和作**扩散率分母**（不需要 occ）——这是结构性冲突。

> 3.3 是否算"错"取决于切面面积按整格还是按 occ 削减：若保持整格面积接触，碎片格与邻格
> 快速等温在物理上是对的。但它与 3.1 叠加后，表面碎片格成了"热短路 + 功率陷阱"，
> 见 §4 的实测后果。建议至少加下限 `max(rhos_ref, 0.05·630)`。

## 4. 经验证据：碎片格真的把表面烧穿了

早期（t ≤ 40 s，化学反应尚未启动）探针读数：

| t [s] | dx=2.0 | dx=1.5 | dx=1.0 | dx=0.5 |
|---|---|---|---|---|
| 中心 T (10/20/30/40 s) | 305.0/305.3/307.0/**314.7** | 305.0/305.3/307.9/**316.9** | 305.0/305.0/305.9/**310.6** | 305.0/305.0/— |
| 赤道探针 T (10/20/30/40 s) | 428.9/544.1/622.0/675.7 | 460.5/622.1/679.7/734.5 | 366.7/432.6/488.8/539.4 | 390.3/463.7/— |

赤道探针在 r=12.2 mm。dx=2.0 mm 时格心在 r=13 mm（**在球外**，R=12.7 mm），
dx=1.5 mm 时格心在 12.75 mm（**也在球外**）⇒ 这两条读数取自填充率 ~1 % 的碎片格，
20 s 就冲到 544/622 K，而同期球体内部只有 305 K。**这不是物理表面温度，是离散假象。**
dx=1.0/0.5 mm 时格心落在球内，读数才可比（432.6/463.7 K @20 s）。

> 推论：dx=1.5 mm 那条的 te10/te25 之所以比 dx=1.0 mm 早一倍（17.7/39.3 vs 34.9/68.1），
> 主要不是"物理更快"，而是表面碎片格被烧到 620-680 K，Arrhenius 指数项提前点火。

## 5. IBM 能不能改善？能改善什么、不能改善什么

**现有基础设施**：`src/LBM/common/_ibm.py`（641 行）已实现 **direct-forcing IBM**
（Feng & Michaelides 2004，φ4 离散 delta，Guo 力项），支持 2D/3D/**LBM_ax**，
带颗粒动力学与 `ring_volume_weight_lu` 的 ax 环权重修正。

但它有两条硬约束：

1. **它是纯动量 IBM**——全文 `grep TS|TF|thermal|radiat` 零命中。它只能给**流体**加
   无滑移速度边界，**没有任何温度/标量/辐射边界条件**。要用它描述颗粒表面，
   必须新写一套**热 IBM**：TS 的 Dirichlet/Neumann 条件 + 把辐射/对流表面通量用 φ4
   摊回 Euler 格。这不是"引入 IBM"，是"实现第二个 IBM"。
2. **物理上它不能用在流动上**——本算例的颗粒是**多孔介质**（`porousModel: darcy-high`，
   `darcy: 6e10`，气体穿流而过）。IBM 的无滑移面会把流动堵死，与 OF 的
   `porousGasificationFoam` 完全相反。所以 IBM 只能作用于**热/辐射表面**，不能碰流动。

**IBM 能修的**：碎片格。用了锐界面之后每个格要么满固体要么满流体，§3.1 与 §3.3 自动消失，
§3.2 变得无意义。近表面温度梯度也不再是阶梯状的。

**IBM 修不了的（或者说换了个地方重现的）**：
"把表面通量摊给相邻格"这个选择本身躲不掉——辐射的 16 W 和 conv 的 985 W 总得落进某些格，
按什么权重摊仍然是同一个问题，只是从 PLIC 份额搬到了 delta 函数的摊铺核。
§3.1 的修法（按固体份额摊）正是这件事在现有 PLIC cut-cell 上已经做对的版本
（`_band_sv_physical` 就是证据）。

**所以我的判断：IBM 不是这里性价比最高的一步。**

## 6. 建议顺序（便宜 → 贵）

| 优先级 | 动作 | 代价 | 消除 |
|---|---|---|---|
| **P0** | `continuous` band 书权重改为 `clip(s,0,1)*vol`（对齐 `_band_sv_physical`） | ~2 行 | 527× 放大、dx=2 mm 的 +29 % 壳层过热 |
| **P0** | `set_porous_solid` 去掉 `exchangeCoef * occupancy`（同步 ax override） | ~1 行 ×2 | dx=1 mm 的 −4.2 % 对流剂量亏损（主导通道） |
| P1 | `rhos_ref` 加下限，或扩散率分母改用材料表观密度 630 而非 630·occ | ~3 行 | 碎片格 α 放大 233× |
| P1 | band 厚度准则：**λ ≥ 2·dx**（λ=1.5 mm ⇒ dx ≤ 0.75 mm）。实测剖面误差：dx=2 mm 时 0.32、1 mm 时 0.03、0.5 mm 时 0.01 | 0 | 辐射剖面 O(dx) 误差 |
| P2 | 只在 P0/P1 做完后仍有残差时，再做**热 IBM / 保守 cut-cell 热面**：仅作用于温度方程，保留多孔流动 | 大（新增模块 + 6 条温度腿全部重跑） | 阶梯状近表面梯度 |

**P0 两条是纯记账修正，不改变任何已标定的总量**（P_rad、∫SAV dV、M 都不动），
只改变它们在部分填充格之间的分配——因此是低风险、可回归验证的。

## 7. 状态

* dx=0.5 mm 长腿（endTime 150 s，DT 6.25e-4）仍在跑，03:35 启动，t=30 s @04:04，ETA ≈ 06:05。
  它的 te50 是判定"dx 收敛"的预注册判据（与 dx=1.0 mm 的 116.1 s 差 ≤ ±5 s）。
* 上述 P0/P1 修改**尚未实施**，等你确认后再动——它们会改变全部 6 条温度腿的结果，
  需要重跑标定。

---

## 8. 修复记录（2026-10-29 实施）

### 8.1 已修复的两处（P0）

**① 辐射 band 书按固体份额分配** — `src/LBM/app.py::_band_sv_continuous`
调用 `continuous_band_weights(..., cell_volume=vol * occ)`（`occ = clip(s,0,1)`），
与兄弟实现 `_band_sv_physical` 的 "SHARE BY SOLID" 一致。权重归一化保证了总量不变。

**② `exchangeCoef` 去掉重复的填充率因子** — `src/LBM/common/_shared_io.py::set_porous_solid`
与 `src/LBM/LBM_ax/_io.py::set_porous_solid`（ax 孪生实现）。h 是强度量，只保留
`exchangeSurface` 上的那一次 occ。

### 8.2 实测效果（四套网格 t=0 真实场，`park3_radfix_verify.py`）

| 量 | 修复前 | 修复后 | 说明 |
|---|---|---|---|
| P_rad | 15.9991 W | **15.9991 W** | 总量逐位不变 ✓ |
| amp_max（dx=1 mm） | 526.7× | **3.53×** | 碎片格热点消失 |
| amp_max（2.0/1.5/0.5 mm） | 224/153/299× | **4.5/3.4/3.6×** | 同上 |
| 碎片格(occ<0.5)功率份额 | 0.312（质量份额 0.063） | **0.072**（质量份额 0.063） | 功率份额追平质量份额 |
| P_conv（2.0/1.5/1.0/0.5 mm） | 907.8/924.3/944.1/965.5 W | **985.01 W 四网格全同** | O(dx) 亏损归零 |

新 checkpoint 直接验证（`runs/park3_radfix_2026-10-29/ckpt_T879/step_0000000.npz`）：
`exchangeCoef` 唯一值 2.0（原为 2·occ，28 个不同值）、`exchangeSurface/1e5 - occ` 最大偏差 6.6e-8。

### 8.3 一处归因更正（我上一节说错了）

**`amp_mw` 与权重无关**，因此不能用来衡量修复 ①。推导：
amp_mw = Σ(dT_i/body)·m_i / Σm_i，代入 dT_i = rad_i/(cp·rhos_i)、body = P/(cp·M)、m_i = rhos_i·V_i
⇒ **amp_mw = M/M_band**，纯由能量守恒决定。

所以 §2 里"dx=2 mm 壳层过热 +29 %"的真正原因是 **band 覆盖的质量偏少**
（λ=1.5 mm 只有 0.75 个格，格心采样到的实体少于真实壳层 31.4 %），属于
**λ/dx 采样问题**，不是权重问题 → 对应 §6 的 P1 准则 **λ ≥ 2·dx**。修复 ① 消除的是热点
（amp_max 527×→3.5×）和功率错配（碎片格功率份额 5 倍→1.14 倍）。

### 8.4 第 3 条（扩散率分母）**不改**，并下调为观察项

`α = k/(cp·rhos_ref)`、`rhos_ref = 630·occ` ⇒ α ∝ 1/occ，碎片格 α 放大 233×。
但**修复 ①②之后，碎片格拿到的功率 ∝ occ**（辐射 ∝ occ、对流 ∝ occ），
于是 α 偏大只意味着"这块碎片被邻格 isothermal 地拖着走"——**这正是物理上正确的行为**
（贴在大块本体上的一小片固体本就应与之等温）。它的质量只有 0.06 %，不参与能量预算。
反过来把它"修"成 α 与 occ 无关，反而会让碎片格热孤立。
**结论：维持现状，只在 §6 保留 λ ≥ 2·dx 的网格准则。** 若将来要做真正的 cut-cell 面通量
（按切面面积而非整格面积），这条需要连同接触面积模型一起重新推导。

### 8.5 测试

* 新增 `tests/core/test_radiation_continuous_book.py::
  test_the_power_is_shared_by_solid_not_by_cell_volume` —— 双向断言：
  旧权重下碎片格/整格的单位质量功率比 > 10（缺陷在），新权重下落在 0.5–2.0（修好）。
  同时断言两种权重下总功率都 == gain·A（1e-9 相对误差）。
* 更新 `tests/axisym/test_ax_porous_solid_fraction.py:45`：
  `exchangeCoef` 断言由 `1000*0.25` 改为 `1000`（h 不随填充率缩放）。
* 通过：`tests/core/test_radiation_continuous_book.py`(5)、
  `tests/core/test_radiation_surface_sv.py`(44)、`tests/core/test_shared_solid_api.py`(4)、
  `tests/axisym/test_ax_porous_solid_fraction.py`(2)。
* 验证腿：`configs/park3_ax3r_2026-10-28/radfix_dx10.yaml`（879 K、dx=1 mm、30 s）
  → `runs/park3_radfix_2026-10-29/`。

### 8.6 30 s 验证腿实测（dx = 1.0 mm，879 K）

`configs/park3_ax3r_2026-10-28/radfix_dx10.yaml` → `runs/park3_radfix_2026-10-29/`，
exit 0，t=30 s，`tmax=879.16 K`，无 NaN。band 几何日志与修复前逐位相同
（`gain=0.236621 area=0.00202682992 cells=84 depth_max=0.0122`）——只有内部分配变了。

| 探针 | t=10 s | t=20 s | t=30 s | Δ@30 s |
|---|---|---|---|---|
| `TS_surface`（顶点，z=0.162） | 700.2 → **355.2** | 726.5 → 413.1 | 752.5 → 458.3 | **−294 K** |
| `TS_eq_surface`（r=12.2 mm） | 366.7 → 360.2 | 432.6 → 412.9 | 488.8 → 455.5 | −33 K |
| `TS_eq_mid`（r=6.25 mm） | 305.3 → 305.2 | 309.5 → 308.4 | 322.8 → 317.3 | −5.6 K |
| `TS_center` | 305.0 → 305.0 | 305.0 → 305.0 | 305.9 → 305.4 | −0.5 K |

顶点探针原先读到 700 K（同深度赤道只有 367 K，物理上不可能）——那是被闪热的上顶帽碎片格；
修复后 355 K 与赤道 360 K 自洽。**近表面整体略降**（赤道 −33 K @30 s），因为部分填充格
不再按整格体积超额领取功率；内部几乎不动（−0.5 K，30 s 时热渗透深度仅 ~2.3 mm）。

### 8.7 影响面（必须告知）

修复改变了近表面的温度史 ⇒ **te10/te25/te50/te75 会整体右移**，此前 6 条温度腿
（633/688/736/783/831/879 K）的标定结果作废，需要重跑。方向上看，近表面降温会使
转化变慢，879 K 的 te50（旧 116.1 s）大概率向 OF 的 128.5 s 靠拢——但这是推测，
必须跑完 500 s 才能确认。

正在跑的 dx=0.5 mm 长腿（03:35 启动）用的是**修复前**代码，可作"before"对照，
不能与修复后结果混用；判定 dx 收敛需要它用新代码重跑。

---

## 9. 等效积分法（fix ③）：用体积积分取代单点采样（2026-10-29 实施）

用户明确要求："不用单点，用等效积分等方法提高精度"。单点采样指 band 判定用**格心深度**
(`d_i = SDF(centre) <= λ`) 做布尔闸门——整格要么全领、要么全不领。

### 9.1 实现

`src/LBM/GEO/sdf.py::band_cell_integrals(shape, dx, R, z0, a_s, λ, sub=8)` —— 对每格在
球内、`d∈[0,λ]` 部分做**体积积分** `∫_cell a_s·exp(−a_s·d) dV`（中点 sub² 采样，被 `d=0`、
`d=λ` 两个间断切割，O(1/sub) 收敛）。返回 `(integral, fill)`，`fill` = 该格球内体积占比。
`app.py::_band_sv_continuous` 在已知 PLIC 面积（⇒ 解析球 R,z0）时改走积分：
`w = (occ·I/fill)·solid`，归一化后 `sv = gain·A·w/vol`。

**`occ/fill` 调和不可省**：不调和则 `rate ∝ I/occ`，碎片格(occ=0.004)被放大 347×；
调和后 `occ` 在分子分母相消 ⇒ **`rate ∝ I/fill` = 球内部分的连续剖面均值**，与 PLIC 填充率
无关——正是物理正确的固相升温率。

### 9.2 解析极限下严格优于点采样（回归测试锁死）

用纯解析 `fill` 作 occ（隔离"积分 vs 点采样"）：壳层质量分数严格单调递减
`0.538/0.468/0.413/0.369/0.341/0.327 → 解析 0.314`（粗网格从上方逼近）；点采样法
`0.252/0.251/0.275/0.303/0.305/0.311` 首台阶即下跌（**非单调**）、始终停在 0.311。
测试 `test_the_band_is_integrated_over_the_cell_not_point_sampled` 断言：积分法严格单调递减 +
最细网格 <10% 偏差 + 点采样非单调。

### 9.3 真实 PLIC 场上的诚实结论

四套网格 t=0 真场（`park3_band_integral_verify.py`，dx=1 mm 一行）：

| 方案 | P_rad[W] | M_band/M | amp_max | prof_err |
|---|---|---|---|---|
| centre（原 bug） | 15.9991 | 0.321 | **527×** | 0.307 |
| solid（fix①） | 15.9991 | 0.319 | 3.5× | 0.089 |
| integral（fix③） | 15.9991 | 0.412 | 3.6× | 0.081 |

**总量 P_rad 四方案逐位 15.9991 W 不变。** 积分法在真实场上相对 solid 法**几乎无额外收益**
（prof_err 略好、M_band/M 粗网格偏大因"整格计入"擦边格，但 dose 成比例小 ⇒ rate 仍为连续剖面）；
**真正的胜负手是 fix①**（amp_max 527×→3.5×，消除了碎片格热点）。积分法的价值在：理论上消除
带边半格量化偏置、通过解析收敛测试、且是用户明确要求的方向——故保留为"已知面积时"的默认。

### 9.4 端到端验证腿（dx = 1.0 mm，879 K，30 s）

`configs/park3_ax3r_2026-10-28/radfix_int_dx10.yaml` → `runs/park3_radfix_int_2026-10-29/`，
exit 0，`tmax=879.16 K`，无 NaN。日志：`weights=volume-integral (sub=8/cell)`、`cells=98`
（solid 法 84），`gain/area` 逐位不变。t=30 s 探针（积分法 → 对照 solid 法）：

| 探针 | 10 s | 20 s | 30 s |
|---|---|---|---|
| TS_surface（顶点） | 355.2→350.3 (−5.0) | 413.1→405.4 (−7.8) | 458.3→449.1 (−9.2) |
| TS_eq_surface（r=12.2 mm） | 360.2→359.0 (−1.2) | 412.9→411.0 (−1.9) | 455.5→453.1 (−2.4) |
| TS_eq_mid（r=6.25 mm） | 305.2→305.2 | 308.4→308.3 (−0.1) | 317.3→317.1 (−0.2) |
| TS_center | 305.0→305.0 | 305.0→305.0 | 305.4→305.4 |

表面比 solid 法略低（顶点 −9 K @30 s），方向正确（不把剂量过度集中到擦边格）；内部几乎不动。
`_band_sv_continuous` 在 **leg 初始化时调用一次**（非每步），故无每步性能回归。

### 9.5 测试

新增 `test_radiation_continuous_book.py::test_the_band_is_integrated_over_the_cell_
not_point_sampled`（单调收敛 + 点采样非单调）。现有 `radiation_continuous_book(6)`、
`radiation_surface_sv(44)`、`shared_solid_api(4)`、`ax_porous_solid_fraction(2)` 全绿（50 passed）。