# ax 石棉/生物质/石棉薄层算例诊断（）

分支 `feat/ax-reaction-base`。对象 = `configs/thin_layer_tube_ax.yaml`
（管内生物质薄层，两侧大孔隙率石棉塞，圆柱壁面，射流入口，Park 六步动力学）。

> **更正（ 审计）：§3.2 的全部「生效 α」数字都是错的。**
> `bgk_collide_D2Q5_axial` 的 ω 钳位只作用于 `uncapped_omega=False` 那一支，而
> `_step_sources.py:219` 对 **TF/TS 传 `ti.static(not is_specie)` = True** ⇒ 温度场取
> `omega = 1/tau`，**从未被钳**。那个 7.86× / 43× / 1.96× 全部是「被钳 ω 的隐含扩散率」的
> 账面值，**从未支配固相导热**。正确读数只有一个：
>
> | zone | ρ_s | α_phys = κ/(ρ·cp) | **实际用的 α** | used/phys |
> |---|---|---|---|---|
> | wall / plate | 2200 | 6.208e-08 | **3.400e-07**（= 配置值） | 5.5 |
> | plug_in / plug_out | 100 | 1.366e-06 | 3.400e-07 | 0.25 |
> | layer (biomass) | 150 | 9.105e-07 | 3.400e-07 | 0.37 |
>
> ⇒ **§3.2 剩下的、成立的那条缺陷原封不动**：单一全局 `thermalDiff` 配五个 ρ 差 22 倍的
> zone，壁面比它应有的导热快 **5.5 倍**、石棉塞慢 **4 倍**、生物质层慢 **2.7 倍**。
> 方向与结论不变，倍数按上表重算（原报的 43/1.96 是错的，源于同一个误解）。
>
> **不受影响**：§2 产气膨胀 A/B、§3.1 右壁 BC 断开的格点读数、§3.3 辐射逐格作用、
> §4 配置 bug、MLUPS 读数（×240 = nz）、dr==dz 口径。
> develop 的 `3326a4c2`（D2Q5 地板 → 加载期 ValueError）对温度动力学零影响。

---

## 0. 结论（三句话）

1. **「反应产气向外膨胀」在当前工况下不成立**：源项位置正确、体量已增长 17 倍，
   但开/关它对流场的改变 **≤ 0.45 %** —— 因为 50 s 时木头才转化了 **0.69 %**。
   **不能据此排除高转化率下的膨胀**，归档的 90 s 腿（转化 98.6 %）才是检验点，而那里
   ax 已经量到过 `absu|max = 0.216 LU`（入口的 5–10 倍）。
2. **温度设置有三处可量化的缺陷**，其中第一处直接决定了这个算例的物理：
   **右壁 `thermalSolid: fixedValue 873` 打在非固相列上，热学上是断开的** ——
   该列读数恰好 873.0 K，最近的固相列只到 **527.6 K**。
3. **辐射把热量灌进了石棉塞而不是管壁**：`surfaceAreaMode` 回退到 `volumetricSV`，
   五个 zone 全部逐格受照；壁面反而是**最冷**的固相区（387 K 平均）。

⚠ 附带两条：**配置早于 A19，今天重跑它会静默打开产气质量源**（归档腿当时是关的）；
**入口注释与数值差 2.5 倍**。

---

## 1. 跑批与计算时间

两条腿只差一个开关，归档分辨率（nr=57, nz=240, DX=0.25 mm, DT=1e-4 s），50 s。

| 腿 | 开关 | 步数 | JIT | runner Total | 步/s | exit |
|---|---|---|---|---|---|---|
| A `A_drho_on` | 今天的默认（产气质量源 ON） | 500 000 | 116.1 s | 2089.9 s | 239（含 JIT）/ 253（不含） | 0 |
| B `B_drho_off` | `pyroMassSource: false` | 500 000 | 118.7 s | 2087.5 s | 同上 | 0 |

**第三次独立验证 MLUPS 仪器缺陷**：runner 报 `MLUPS=822.31`，真实值
`253.3 步/s × 13680 格 = 3.47`，**膨胀恰为 nz = 240**。
（第一次 ×96 @3168 格，gasification 那轮；此处 ×240 @13680 格。）

---

## 2. 流场：产气膨胀**不是**当前的问题

### 2.1 源项本身是对的

t = 50 s 的 `drho` 场：

```
峰值 4.436e-05 kg/m3/step，正值格 576 个
  r ∈ [0.12, 11.88] mm   z ∈ [13.12, 15.88] mm
  → 100.0 % 落在 zone_layer（唯一带 wood 的 zone）
整层积分 3.710e-10 kg/step = 3.710e-06 kg/s
生长：t=30 s 峰值 2.571e-06  →  t=50 s 峰值 4.436e-05（×17.3）
```

### 2.2 但它几乎不动流场

同一时刻 A / B 的场对照：

| 量 | A（源 ON） | B（源 OFF） | 差 |
|---|---|---|---|
| \|u\| max | 0.055202 LU | 0.055201 LU | −6.7e-8 |
| \|u\| rms | 1.289899e-02 | 1.287986e-02 | 比 1.00149 |
| rho min/max | 0.98818 / 1.07054 | 0.98816 / 1.07052 | 5 位有效数字内一致 |
| max \|Δ\|u\|\| | — | — | **2.49e-04 LU = 峰值的 0.45 %** |

沿轴穿过三层（石棉塞 10–13 / 生物质层 13–16 / 石棉塞 16–19 mm）的 `u_z`，
A 与 B **逐位到小数点后 4 位相同**；唯一系统性差异在上游（z ≤ 12 mm，A 略低 1e-4）。
横穿层中面（z=14.38 mm）的 `u_r` 峰值 +0.0012 LU 出现在 **r ≈ 6 mm**，
那是**孔口边缘的射流扩散**，两条腿一致 —— 不是化学产气。

### 2.3 为什么现在看不见 —— 以及为什么这不能用来排除它

50 s 时 `wood` 从 2.035752e-4 降到 2.021658e-4 kg，**转化率 0.69 %**。
`drho` 峰值在 t=30→50 s 之间涨了 17.3 倍，说明源项正随转化率非线性上升。
按满转化外推，源项还要再大 **~145 倍**。

⇒ **在这个工况下"膨胀不存在"是可以断言的；在 98.6 % 转化的归档腿上则不能。**
而 ax 在那个量级上的历史读数是 `absu|max 0.216 LU`（688 K 家族，`absu|max` 撞限幅）。

### 2.4 一个必须知道的陷阱：这份配置今天重跑，物理已经变了

`thin_layer_tube_ax.yaml` 写于，**没有写** `flowFormat` 和 `pyroMassSource`。
在今天的树上这两个的默认值是：

```
Flow format: strict axisymmetric (transformed Guo 2009)
strict pyrolysis mass source: True (basic.pyroMassSource unset = default)
pyrolysis mass-source enthalpy companion: True (unset = default)
```

而 `_core.py:417` 的 `_pyro_mass_source_strict = True`、`_config_loader.py:489` 的
`if is_ax and not is_slbm: lb.set_strict_flow(True)` 意味着 A19 之后 strict + 产气
质量源是**默认打开**的。⇒ **归档腿是在产气源关闭的状态下跑出来的，今天重跑同一份
配置会把源打开。** 本报告的 B 腿就是把它显式关回去的对照。

---

## 3. 温度与辐射：三处可量化的缺陷

### 3.1 右壁的 873 K 是断开的（本算例最要紧的一条）

几何：`zone_wall` = r ∈ [12, 14] mm，`DX = 0.25 mm` ⇒ 占 i = 48..55。
`nr = int(0.014/0.25e-3)+1 = 57`，所以**右面 BC 落在 i = 56（r = 14.125 mm）**，
它在墙盒之外。实测（t = 50 s）：

```
T_solid max over ALL cells      = 873.0 K at (r=14.12, z=0.12) mm
   该格: solid = False, rhos = 0          ← 打在非固相、零密度的列上
右面列 i=56 : solid=0.0  rhos=0  T_solid=873.0 K
最近的固相列 i=55 (r=13.88 mm): T_solid max = 527.6 K
```

**壁体比它自己的设定值低 345 K**，而且是全场**最冷**的固相区（387 K 平均，
见下表）。这证实了 `tests/docs/experiments/thin_layer_tube_ax.md` §5.2 的登记：
STL 体素化在 r=14 mm 截断、外侧补零列，把壁区和右面 TS BC 隔开了。

场图上直接可见：固相温度的高点在 **z ≈ 13–19 mm、r < 6 mm（轴附近）**，
壁面那条带始终是黑的。

### 3.2 一个全局 α 配五个 ρ 差 22 倍的 zone

```
配置 alpha_s = 3.400e-07 m2/s  →  格子 D_lu = 5.440e-04
D2Q5 地板 (omega<1.95)        =  4.2735e-03
⇒ 实际生效 alpha = 2.671e-06 m2/s = 配置值的 7.86 倍
```

对物理要求的 α = κ/(ρ_zone·cp)（κ=0.20487, cp=1500）：

| zone | ρ_s | α_phys | α_used | used/phys | q_rad W/m³ | h·S/V W/m³K | T_mean K |
|---|---|---|---|---|---|---|---|
| zone_wall | 2200 | 6.208e-08 | 2.671e-06 | **43.0** | 2.849e+06 | 2e+05 | **387.3** |
| zone_plate | 2200 | 6.208e-08 | 2.671e-06 | **43.0** | 6.464e+05 | 0 | 322.5 |
| zone_plug_in | 100 | 1.366e-06 | 2.671e-06 | 1.96 | 2.322e+06 | 1e+05 | 512.6 |
| zone_layer | 150 | 9.105e-07 | 2.671e-06 | 2.93 | 2.416e+06 | 5e+05 | 572.4 |
| zone_plug_out | 100 | 1.366e-06 | 2.671e-06 | 1.96 | 2.005e+06 | 1e+05 | **610.4** |

**壁面比它应有的导热快 43 倍，石棉塞只快 1.96 倍 ⇒ 两者的导热比错了约 22 倍**，
正好把这个算例的设计意图倒过来：管壁本该是屏障，现在它是最容易漏热的那个。

### 3.3 辐射逐格作用，热量进了石棉而不是壁

加载器在 5 个 solid zone 上各打一次：

```
surfaceAreaMode auto -> volumetricSV fallback: S/V acts on EVERY porous cell
```

`radiationProperties.surfaceSV: 100` 覆盖了各 zone 自己的 `exchangeSurface`
（`app.py:1672`），所以 S/V = 100 m⁻¹ **对五个 zone 的每一格都生效**，
包括 `exchangeSurface: 0, exchangeCoef: 0` 的喷孔板（它仍在以 6.5e5 W/m³ 受照）。

按各 zone 热容折算的升温速率：

```
石棉塞 (rho*cp = 1.5e5)  q_rad = 2.6e6 W/m3  →  17.3 K/s @300 K
生物质层 (     2.25e5)              2.9e6       →  13.0 K/s
管壁    (     3.30e6)              2.9e6       →   0.9 K/s
```

⇒ **低密度的石棉塞是热的主路（17 K/s），管壁几乎不动（0.9 K/s）**，
实测温度序 `plug_out 610 K > layer 572 K > plug_in 513 K > wall 387 K` 与此一致。
对流换热项量级更大（生物质层 h·S/V = 5e5 W/m³K，ΔT=200 K 即 1e8 W/m³），
所以固相温度基本被**局部气相温度**牵着走，而气相又是由辐射定温的。

---

## 4. 配置层面的另一条 bug：入口注释与数值差 2.5 倍

```
velocity: [0, 0.1]   # 注释: "ax bc_v is in lattice units: 0.04 LU = 0.1 m/s"
```

`bc_v` 是**字面 LU**（`LBM_ax/_io.py:2096`: `self.bc_v[face] = list(v)`），
所以实际是 **0.1 LU = 0.25 m/s**，不是注释说的 0.1 m/s。
实测 `vmax = 0.0552 LU`（孔口射流进 12 mm 通道后扩散），两条腿一致。

---

## 5. 顺带撞到的一个分辨率悬崖（未深查，登记）

把 DX 0.25 → 0.5 mm、DT 1e-4 → 2e-4 s（两者同倍缩放以保持 u_lu），
**整场在 t = 10 s 前 NaN**：v 有 6912/10440 个 NaN 分量，`rho` 掉到 1e-12 地板。
`darcy` 按 dx² 缩放（2.5e8 → LU 15.6 变 62.5），近封闭壁面的阻尼/惯性比是首要嫌疑，
但**本轮没有查证**。归档分辨率下同一配置正常（两份腿 exit 0）。

---

## 6. 建议的修复顺序（按性价比）

1. **让壁面 BC 真的落到固相上**。两个可选：把 `zone_wall` 的径向范围外扩到
   i = 56（`center r = 13.125 mm, size = 2.25 mm`），或把 `geometry` 的 `Lx` 改成
   `0.01425` 让 nr=57 且墙体覆盖到最后一列。**先做这个**——它决定炉温到底从哪进。
2. **辐射改成面量而不是体量**：给各 box 加 `volumeFraction: true`（PLIC 严格面积），
   或显式写 `surfaceAreaMode`。当前 `volumetricSV` 回退把表面交换重复计入了每个体元。
3. **分 zone 给 α**。单个 `thermalDiff` 配五个 ρ 差 22 倍的 zone 在本框架里做不到；
   现实的折中是把壁面与石棉的 ρ 拉近（例如壁面用"等效保温层"ρ），或者干脆承认
   `Tambient` 辐射才是主加热路、把壁面 BC 从 873 改成它实际能达到的温度。
4. **显式钉住 `pyroMassSource`**。今天的默认是 ON，而归档腿是 OFF；不写清楚，
   任何人重跑这份配置都会得到不同的物理。
5. 修入口数值（0.1 → 0.04 LU）或修注释，二选一。
6. **高转化率下重测产气膨胀**：本报告只到 0.69 % 转化，不能替代 90 s 腿的检验。

---

## 7. 产出与复算

| 文件 | 性质 |
|---|---|
| `scripts/experiments/ax_thin_layer_diag.py` | 新增仪器：场级读数（流场 + drho + 逐 zone 温度/辐射/α） |

```powershell
$env:PYTHONPATH='src'
# 两条腿（只差 pyroMassSource）
.venv/Scripts/python.exe -m cli -c _tmp/A_drho_on.yaml
.venv/Scripts/python.exe -m cli -c _tmp/B_drho_off.yaml
# 场级读数
.venv/Scripts/python.exe scripts/experiments/ax_thin_layer_diag.py \
    --ckpt-dir _tmp/ckpt_A_drho_on --config _tmp/A_drho_on.yaml --out _tmp/diagA.txt
# 场图
.venv/Scripts/python.exe scripts/experiments/plot_ax_pyro_fields.py \
    --ckpt-dir _tmp/ckpt_A_drho_on --config _tmp/A_drho_on.yaml \
    --out-dir _tmp/thin_viz --frames 5 \
    --species "wood:specie_wood_S:magma,intermediate:specie_intermediate_S:magma,char:specie_char_S:magma,tar:specie_tar_S:inferno"
```

**道次**：两条腿 exit 0；新仪器 compileall / ruff F821 / `_gbk_print_scan.py` 全绿。