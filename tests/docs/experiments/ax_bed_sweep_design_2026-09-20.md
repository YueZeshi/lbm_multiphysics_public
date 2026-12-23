# ax 薄层生物质热解：参数灵敏性扫描族（）

状态：**算例族已生成并全部校验，生产批次已在跑（串行 11 腿，预计 ~12 h）**。
本文件先固化设计与换算链；结果段在批次结束后补。

## 1. 目标与几何

需求：轴对称薄层热解，自入口起依次为
**入口射流 → 空腔 → 石英棉多孔介质 → 生物质（颗粒堆积/薄层）多孔介质 → 石英棉多孔介质 → 空腔 → 出口**，
多做几套参数做有价值的灵敏性分析。

该层次与已校验的 `configs/thin_layer_tube_ax_r15.yaml` 完全一致，故整族**以它为唯一基准深拷贝**，
只改少量显式键，几何/网格/动力学/辐射模型/采样布局全族共享 —— 差异可归因。

| 项 | 值（全族相同） |
|---|---|
| 域 | r∈[0,17 mm]（内径 R=15 mm + 2 mm 壁），z∈[0,60 mm]，DX=2.5e-4 → nr=69, nz=240, 16,320 格 |
| 时间 | DT=1e-4 s，90 s（9e5 步） |
| 分区 | `zone_wall` r∈[15,17]；`zone_plate` z∈[0,0.6] mm（孔口 r<7.5 mm）；`zone_wool_in` z∈[10,13]；`zone_layer` z∈[13,18]（5 mm）；`zone_wool_out` z∈[18,21] |
| 边界 | left=r0 轴对称；right=壁 + TS 程序；down=射流入口（300 K N2）；up=outlet_pressure |
| 动力学 | Park 2010 六步（R1–R6，mass-based） |
| 辐射 | SURFACE_UNIFORM(mean_temp)，surfaceSV=100，分区 emissivity |
| 标量流送 | `scalarStreamMode: 0`（该族已验证基线；mode 16 会把轴线列饿死） |

**注意（本轮查明）**：右面 TS 盖章与壁区在实际网格上基本解耦（既有结论），
炉膛加热**主要经辐射 `Tambient`**。故本族的「升温」轴在物理上是**炉膛程序升温**轴，
`thermalSolid` 与 `radiationProperties.Tambient` 同步 ramp 以保证自洽。

## 2. 11 条腿

| 腿 | 轴 | 入口射流 | ε | darcy | S/V | ρ_app | 热边界 |
|---|---|---|---|---|---|---|---|
| `ref` | 对照 | 0.04 LU | 0.90 | 2.5e4 | 5000 | 150 | 固定 873 K |
| `jet_lo` | 射流速度 | **0.02** | 0.90 | 2.5e4 | 5000 | 150 | 固定 873 K |
| `jet_hi` | 射流速度 | **0.08** | 0.90 | 2.5e4 | 5000 | 150 | 固定 873 K |
| `dp1` | 颗粒粒径 | 0.04 | 0.90 | **1.0e5** | **1.0e4** | 150 | 固定 873 K |
| `dp4` | 颗粒粒径 | 0.04 | 0.90 | **6.25e3** | **2.5e3** | 150 | 固定 873 K |
| `eps85` | 床孔隙率 | 0.04 | **0.85** | **7.07e4** | **7941** | **225** | 固定 873 K |
| `eps95` | 床孔隙率 | 0.04 | **0.95** | **5034** | **2368** | **75** | 固定 873 K |
| `ramp15` | 升温速率 | 0.04 | 0.90 | 2.5e4 | 5000 | 150 | **ramp 15 K/s → 873** |
| `ramp8` | 升温速率 | 0.04 | 0.90 | 2.5e4 | 5000 | 150 | **ramp 8 K/s → 873** |
| `ramp3` | 升温速率 | 0.04 | 0.90 | 2.5e4 | 5000 | 150 | **ramp 3 K/s → 873** |
| `T1073` | 炉温平台 | 0.04 | 0.90 | 2.5e4 | 5000 | 150 | **固定 1073 K** |

射流单位：ax 的 `bc_v` 是**格点单位**；dx=2.5e-4、DT=1e-4 时 0.04 LU = 0.1 m/s。

升温速率括号（300 → 873 K 需 573 K）：3 K/s → 191 s、8 K/s → 71.6 s、15 K/s → 38.2 s。
90 s 窗口下 ⇒ `ramp3` 终态炉温仅 570 K（**热供给严重受限**）、
`ramp8` 71.6 s 到顶（中等）、`ramp15` 38.2 s 到顶后保温（接近对照）。
对照腿是「无限快」极限，故该轴实际跨越 **∞ → 15 → 8 → 3 K/s**，
直接分离「热供给受限」与「动力学受限」。

## 3. d_p → ε → Darcy 换算链（本轮新增，仓库此前空白）

### 3.1 框架里 `darcy` 的真实语义

读码确认（`set_poro_Darcy` + Guo 阻力核）：

```
set_poro_Darcy:  coefDarcy *= dx**2
kernel:          beta = eps * nu / rho * coefDarcy ;  a -= beta * u_drag
```

与物理 Darcy 体力 `nu/K`（单位质量）对齐，`nu_lu = nu_phys·dt/dx²`：

```
beta_lu = eps · nu_lu · dc_yaml · dx²   ⟹   dc_yaml = 1 / (eps · K)
```

即 **`darcy` 是阻力而非渗透率，越大越不通** —— 与既有族序一致
（石英棉 2.5e3 < 薄层 2.5e4 < 厚颗粒 2.5e6 < 壁 2.5e8）。

既有 `thick_particle_ax_pipe_r2mm/r4mm` 只改球半径、**没动 darcy 与孔隙率**，
所以本族的换算是新加的。

### 3.2 Carman-Kozeny 及其锚定

`K = d_p² ε³ / (180 (1−ε)²)`，`a_s = 6(1−ε)/d_p`（`exchangeSurface` 就是体积 S/V），于是

```
dc(d_p) = dc_ref · (d_p,ref / d_p)²              ;  ES(d_p) = ES_ref · (d_p,ref / d_p)
dc(ε)   = dc_ref · [(1−ε)²/ε⁴] / [(1−ε_ref)²/ε_ref⁴]
ES(ε)   = ES_ref · [(1−ε)/ε]   / [(1−ε_ref)/ε_ref]
ρ_app   = (1−ε) · 1500  kg/m³                    （基准 150 @ ε=0.90）
```

取 `d_p,ref = 2 mm`，并以基准 (ε=0.90, dc=2.5e4, ES=5000) 锚定 ——
生成器自检 `KC ratio(0.90) = 1.000000`、`a_s ratio = 1.000000`，**对照腿严格复现既有校验值**。

### 3.3 必须说清楚的两点

1. **d_p 轴固定固相分数**（ε 保持 0.90，ρ_app 与 wood 载量不变），只经**孔径**起作用 ——
   渗透率与比表面积；不改变燃料量。
2. **ε 轴才改载量**（ε=0.85 → ρ=225；ε=0.95 → ρ=75），同时经上式改 Darcy 与 S/V。
3. **只借用 Carman-Kozeny 的依赖形式，不冒充绝对标定**：基准 ε=0.90 的层是**纤维状/蓬松**介质
   （φ=0.10 不是任何球堆积所能给出），故 Carman-Kozeny 在此只提供 d_p、ε 的**变化率**，
   绝对量仍沿用既有标定值。这一点在结论里不得含糊。

## 4. 生成与运行

```bash
# 生成（可复现，含锚点自检表）
.venv/Scripts/python.exe scripts/cases/gen_ax_bed_sweep.py            # --dry-run 只打印不写
# 校验
for f in configs/studies/ax_bed_sweep/*.yaml; do .venv/Scripts/python.exe -m cli -c "$f" -k; done
# 生产（串行；并发 Taichi 会内存争用崩退）
bash _tmp/run_ax_bed_sweep.sh
# 分析
.venv/Scripts/python.exe scripts/cases/analyze_ax_bed_sweep.py
```

- 输出隔离：每腿独立 `sampling_ax_bed_<leg>/`、`vtk_ax_bed_<leg>/`；
  **既有的 `sampling_ax_thin_r15/` 绝不覆盖**。
- 采样：原 11 项 + 新增 5 个探针（上游空腔/上游石英棉/下游石英棉的 TS、TF），间隔 0.5 s。
- VTK：间隔 3e5 步（每腿 3 帧）。

## 5. 已做的验证

1. `--check-config`：**11/11 PASS**（含 `type: ramp` 的新键）。
2. 冒烟（缩短 `endTime` 跑通再排 NaN）：`T1073 / dp1 / dp4 / eps85 / eps95 / jet_hi / jet_lo`
   **7 腿 PASS**（16 个采样 CSV 齐全、全程有限值）。
3. **ramp 路径端到端验证**：ramp15 于 endTime=40 s 实跑，MLUPS 790–860（与基准 978 同量级），
   JIT 145 s；`tmax` 由 300.0 K 单调升到 307.7 K（t=13.7 s，炉温程序此时 505 K），
   与「辐射驱动 ∝ T_amb⁴−T_s⁴」的量级一致 —— 确认升温被真正施加。
4. 物理自洽性抽检：`T1073` 层内初始升温 ≈30 K/s vs 基准 873 K 的 ≈13 K/s，
   比值 2.3 ≈ (1073/873)⁴ = 2.28（四次方律）⇒ 辐射通路与参数接线正确。

## 6. 排查记录（四个坑，均可复现）

| 现象 | 根因 | 处置 |
|---|---|---|
| 11 腿全报 `no sampling CSVs`，rc=0 | **`--verify` 会静默关闭采样器**（注册日志照打，目录不建） | 冒烟一律不加 `--verify`；已写入 `lbm-usage` skill |
| 某腿 `exit=1`，stderr 为 `SAFE_DELETE_BULK_CONFIRM_REQUIRED {"count":58,"threshold":50}` | `sampling.clear: true` → `shutil.rmtree`，被宿主 safe-delete 钩子按 **50 文件/回合** 预算拦死 | 全族改 `clear: false`（非 `--restart` 时 CSV 为 `mode="w"` 截断重写，重跑无需删目录） |
| 后台批次只跑 3 腿就静默消失、stdout 为空 | `nohup … &` 在后台任务里保不住进程组 | 用宿主后台机制，不自己 `&` |
| 误判 ramp 腿「病态慢」 | 采样 CSV **不逐行 flush**，只看到 1 行 ≠ 步数少；`tasklist` 的 CPU 时间是**多线程累加** | 以日志里的 MLUPS/eta 为准 |

性能基线：`ref` 单腿 = JIT ≈158 s + 9e5 步 @ ~3800 s ⇒ **~1.1 h/腿**，11 腿 ≈ 12 h（CPU 串行）。

## 7. 分析口径

复用 `scripts/cases/analyze_thin_layer_ax_grid.py` 的指标词汇：
`conversion`、`t10/t50/t90`、`char_mf`、`tar_total_mf`、`syngas_total_mf`、
`mass_closure`、`ts_layer_peak_K`、`ts_layer_peak_t_s`。

- `global_integral` 在 ax 用环权重 `2πr dx²` ⇒ 单位就是 **kg**
  （校验：wood(0) = 5.3014e-4 kg，vs 解析 5 mm·π·(15 mm)²·150 = 5.295e-4）。
- **`outlet_flux` CSV 是三列**：`t, flux(kg/s, distribution-ledger), cumulative(kg)`
  —— 逃逸量取第三列末值，与 `analyze_thin_layer_ax_grid.py` 的账本平衡法一致。
- 灵敏度定义：每轴取 **|Δ|/ref 的最大值**，按轴排序回答「哪个参数最主导」。

产出：`output_ax_bed_sweep/sweep_metrics.{csv,json}` +
`sweep_conversion.png`（分轴转化率曲线）、`sweep_products.png`（产物分配 + 质量闭合）、
`sweep_ramp.png`（层温 vs 炉膛程序 + 点火/半转化时刻）、`sweep_sensitivity.png`（轴×指标热图）。

## 8. 结果

### 8.0 状态重建（跑任何腿之前，先把这一节写清楚）

本族在 的标量流送模式删减（`67883d6d`，提交信息「删 studies/ax_bed_sweep」）
里被**连带删除**，当时 §8 还是空的 —— 也就是说这套灵敏性分析从来没产出过一个数。
生成器/分析器同样只活在 `_tmp/` 之外的位置被删过一次、靠 `git show c3bc6124:<path>` 找回。
驱动脚本这次直接进版本控制：`scripts/cases/run_ax_bed_sweep.py`（§6 四个坑写进它的 docstring）。

重建时对着当前求解器做了三处**必要的口径修正**（不修就跑的是另一道题）：

| 项 | 09-20 写法 | 现在的正确写法 | 依据 |
|---|---|---|---|
| 入口射流 | 往 `velocity` 写 LU 数（0.04） | 基座已 `basic.units: si` ⇒ 写 LU 会被当 m/s，**整轴缩 dx/dt=2.5e-3 倍**；生成器现按基座 DX/DT 换算后写 SI（0.04 LU → 0.100 m/s，与基座声明值逐位同） | AGENTS「yaml 单位制」+「生成器里凡程控写 velocity 的必须写 SI」 |
| VTK 落盘 | `interval: 300000`（当步数理解） | 该键口径是**物理秒** ⇒ 300000 s ≫ 90 s ⇒ 除 step-0 外永不落场。现由 endTime 导出 9 帧（10 s） | 报告 §25.7「全仓没有任何一条该家族腿留过终态场」的同一条坑 |
| 阻力口径 | 吃构造缺省 | 显式钉 `dragSeedCompensation: true` + `wallMassProjection: true`（09-30「拖曳闭合标准流程化」裁定；本族无归档数字可保护） | AGENTS 同名节 + 这两天缺省翻过两次 |
| 开放 z 面标量闭合 | 未声明（= OFF） | 显式钉 `flowProperties.openZScalarBC: true`。基座出口是 `outlet_pressure` + TF/chemical `zeroGradient`，正是 knob-OFF 时「从域外到达的那一格种群没有写入者」的面 ⇒ 出口列恒定冷汇（h300 实测 348 K vs 688 K）且**物种出口账报的是面从未交付的排出**（#18）。本族 §7 的质量闭合口径恰好取 `outlet_flux` CSV 第三列 ⇒ 不钉这个键，P1/P6 判的是伪影而不是物理 | AGENTS「TF zeroGradient 出口面入流槽 = 出口冷带缺陷（ 结案）」+ park h300 同键先例 |

**新增的量测面**（原来 16 个采样项全是热/化学，**dp 与 eps 这两轴没有任何可观察量**）：
`rho_below_layer_axis`、`rho_above_layer_axis`、`rho_domain`、`N2_outlet`。
理由见 P2 —— 床阻力在这套配置里动的是**压降**（弱可压下 `p = cs²ρ_lu`），不是流量。

**标度先算在跑之前**（生成器现在把这两列打进表里）：
`beta_lu/step = eps·ν_phys·dc·dt`（dx 相消），基座 = **3.4e-5**，全族跨 **7.2e-6 … 1.35e-4**；
等效渗透率 `K = 1/(eps·dc)` = **4.4e-5 m²** 基座（dp1 档 1.1e-5）。
对照：2 mm 颗粒、ε=0.9 的 Carman-Kozeny 自身给 1.6e-6 m²，而真实木颗粒床 ε≈0.4 时约 4e-9 m²。
⇒ 本族的 `darcy` 是**标定值、比物理床高数个量级**（§3.3 早就声明过只借 CK 的依赖形式），
所以每步阻力是微扰，床近似透明。这不否定本扫描的意义，但它**预先规定了结论的形状**：
dp/eps 主要动压降、几乎不动转化率；jet/ramp/Tplateau 才是热供给轴。

### 8.1 预登记判据（跑前写死，跑后不改口，只追加）

- **P1 通量由入口规定、不由床决定**：`N2_outlet` 90 s 累计量在
  ref / dp1 / dp4 / eps85 / eps95 之间相对差 **< 5 %**。
  若 > 10 % ⇒ 「入口是速度 BC 所以流量被钉住」这条前提不成立，下面所有读法作废。
- **P2 床阻力确实在算（可达性腿，先证它在测东西）**：
  `|Δρ| = |ρ_above − ρ_below|` 随 `darcy` 近似线性 —— dp1（×4）应读到 ≈4× ref，
  dp4（÷4）≈0.25× ref，eps85（×2.83）≈2.8×。
  若 `|Δρ|` 对各轴**完全不动** ⇒ 不是「灵敏性低」而是 `darcy` 没进床（A9/mask 那一族
  的静默口），那是缺陷、要修，不能记成 null result。
- **P3 射流轴单调**：`conv(jet_hi) ≥ conv(ref) ≥ conv(jet_lo)`，且 t50 随射流变快而提前
  （更多热气载体穿过层）。反向 ⇒ 载气换热不是限速步，需重读 §1 的加热路径。
- **P4 升温轴 = 热供给受限轴**：90 s 时炉温 873 K 的档位（ref/jet/dp/eps/T1073）应显著高于
  `ramp3`（终态仅 570 K）；次序期望 `ref ≈ ramp15 > ramp8 > ramp3`。
  若 ramp3 ≈ ref ⇒ ramp 键没生效（§5.3 那次端到端验证作废），必查 `type: ramp` 通路。
- **P5 平台轴守四次方律**：`T1073` 早期层内升温速率 / ref ≈ (1073/873)⁴ = 2.28
  （§5.4 在短窗上实测 2.3 ⇒ 本判据是复现而非新设）。
- **P6 质量闭合**：每腿 `|wood 损失 − (char + intermediate + tar + syngas 库存增量 + 出口逸出)|`
  / wood 损失 **< 2 %**（park 族在 688 K 战役腿上的实测是 tar 未账 1.3 %、syngas 0.18 %，同量级）。
- **P7 有限性**：任何采样序列出现 NaN/Inf 即该腿判失败并停在当时的时刻报告，
  不得用「跑到过 90 s」的措辞。

**证伪读法**（预先声明，免得事后挑对自己有利的解释）：
P1/P2 一起失败 ⇒ 床根本不参与动量（mask 或 solid 判定问题）→ 修求解器口径，本批作废重跑。
P2 成立而 P3/P4 失败 ⇒ 换热路径不是热供给控制 → §1 的「炉膛加热主要经辐射 Tambient」需要重审。
全部成立而转化量极小 ⇒ 90 s 窗口对这套动力学偏短（Arrhenius 尚未点火）→
下一批加长时间窗，而不是调动力学常数。

### 8.2 结果

（待批次结束后补：各腿指标表、单轴灵敏度排序、物理判读、质量闭合检验。
 批次 = `scripts/cases/run_ax_bed_sweep.py`，11 腿串行；分析 = `scripts/cases/analyze_ax_bed_sweep.py`。）
