# ax 热解仿真跑批报告：`ax_pyro_tga_ramp60`（）

分支 `feat/ax-pyro-viz-report`（从 `develop@c12e4faa` 拉出）。本报告的每个数字都可由
本目录列出的三条命令原样复算；跑批的输入配置、输出目录与日志都在版本控制之外但路径
写死在此。

> **更正（ 审计）**：本报告早期版本与本条注释都写了「固相扩散率被膨胀
> 7.86 倍」，**那是错的**。钳位只作用于 `bgk_collide_D2Q5_axial` 里 `uncapped_omega=False`
> 那一支，而 `_step_sources.py:219` 对 **TF/TS 传的是 `ti.static(not is_specie)` = True**
> ⇒ 温度场取 `omega = 1/tau`，**从未被钳**；被钳的只有物种（且其 D_lu ≈ 0.16 ⇒ ω ≈ 1.23，
> 远低于任何上限，本来也不咬住）。那个 7.86× 是「被钳 ω 的隐含扩散率」的账面值，
> 从未支配温度碰撞。**这也正是合并前后两条腿逐位相同的原因。**
>
> ✅ **已于合并树重测（`develop@1ca7cabb` 之后），温度时间线逐位不变。**
> develop 的 `3326a4c2` 把 D2Q5 地板改成加载期 `ValueError`（地板 4.2735e-3 →
> 3.3333e-5）。合并树重跑 480 000 步：
>
> | t [s] | 合并前 TS_c | **合并树 TS_c** |
> |---|---|---|
> | 160 | 441.3 | **441.3** |
> | 320 | 607.8 | **607.8** |
> | 480 | 770.27 | **770.3** |
> | wood ≤ 10 % m0 | 388.0 s | **388.0 s** |
>
> 计算时间 2501.9 s → **2587 s**；真实吞吐中位数 0.6311 → **0.6316 MLUPS**。
>
> **不受影响**：§1 的 `dr == dz` 构造与两处口径陷阱、§3 的 MLUPS 读数（×96 = nz）、
> 速度分量布局那个坑。

---

## 1. 跑了什么

| 项 | 值 |
|---|---|
| 求解器 | `LBM_ax`（严格轴对称 Guo 2009 变换格式）+ AB 流送 + BGK 碰撞，CPU 单线程 |
| 配置 | `configs/ax_pyro_tga_ramp60.yaml` |
| 物理 | Zuk et al. 2022 (CPC 278:108407) porousGasificationFoam §5.x **micro-TGA**：4 mm 木球（on-axis，z=12 mm），反应器 ⌀16×24 mm，N₂ 吹扫 0.01 m/s @300 K，Park model-3 四步机理 + 干燥步 |
| 网格 | `DX = 2.5e-4` → **nr=33, nz=96 = 3168 格** |
| 时间 | `endTime 480 s`，`DT 1e-3 s` ⇒ **480 000 步** |
| 炉温程序 | **60 K/min**（300 → 780 K @480 s） |
| 采样 | 每 4 s（12 条序列）；checkpoint 每 48 s（11 帧）；VTK 3 帧 |

### 1.1 相对归档基准的**两处有意偏离**（都必须写下来，否则读数会被误当对标值）

1. **升温速率 10 → 60 K/min**。归档配置 `configs/park_micro_tga_ax.yaml` 用 10 K/min，
   转化要在 ~2400 s 跑完 = 2.4 M 步 ≈ **3.4 h**（本机实测 199 步/s 下）。为了让
   干燥 / wood / intermediate / char 四段全部落进一次交互式跑批，速率提到 60 K/min，
   时间轴整体压缩 6×。`radiationProperties.rate` 与右壁 `thermalFluid.ramp.rate`
   两处必须同值——loader 没有单一绑定点，配置里已注明。
   ⇒ **本腿的时间判据（te、char→90 %、dT/dt）不能与 10 K/min 的归档腿同列比较**；
   与之正交的**收率/分支比/守恒读数可以**。
2. **`flowProperties.openZScalarBC: true`**。不开它，出口面 z=L 的 D2Q5 入向种群
   槽没有任何写入者 = 一个永久冷汇，上游会长出一条冻结低温带（启动日志实测会打出
   这条警告）。打开后同时修好物种排出账（ledger #18）。
   ⇒ **可挥发分真的会被出口带走**：本腿 `Σ(热解物种)/m0` 从 1.000 单调降到 0.181，
   而不是归档 600 s 腿读到的 1.0018。这不是漏质量，是排出；域内留下的 0.1805
   与 char 0.1786 只差 0.002。

`basic.pyroMassSource / pyroMassSourceEnthalpy` 保持归档钉位 **false**：严格 AB 路径
本来就不消费 `drho`，打开会进入 §22/§27 那条已知有缺陷的腿（实测 `absu|max` 0.216 LU
= 入口的 5 倍）。代价是**颗粒自己的挥发分不进流场**——本腿看得见的气体运动是 N₂ 吹扫
+ Darcy 穿床过滤，不是热解产气推动的流。

---

## 2. `dr == dz`：不是巧合，是构造保证；但**读坐标轴有一个半格的坑**

`src/LBM/LBM_ax/_core.py` 只接收**一个** `dx`，两个方向都用它建格：

```
self.nr = int(Lx / dx) + 1     # _core.py:276
self.nz = round(Ly / dx)        # _config_loader.py:422
self.nx = self.nr ; self.ny = self.nz
```

本算例 `nr = int(0.008/2.5e-4)+1 = 33`、`nz = round(0.024/2.5e-4) = 96`，格心
`r_i = (i+0.5)·dx`（**轴在 0 号行的左面，是格面不是格心**）、`z_j = (j+0.5)·dx`。

⇒ **每个格在两个方向上的宽度都恰好是 `dx`：`dr = dz = 0.25 mm` 严格成立**，不需要
额外约束，`spaceControl.DX` 就是那条约束。

⚠ **两处口径陷阱**（本轮都踩过）：

* **径向实际跨度是 `nr·dx = 8.250 mm`，不是标称的 8 mm**，多出半格——因为轴是格面。
  画图取 `set_ylim(0, nr*dx)`，**不能**取 `geometry[0]`。
* 配置注释里的 `nr=33, nz=97` 是错的（`nz` 是 96）。`geometry` 的径向项与
  `nr` 之间是 `+1` 的关系，不是整除——**凡是假设 `L/DX` 整除的检查在这条路径上
  会假红**。

绘图侧因此强制 `aspect='equal'`：默认的 `aspect='auto'` 会把 8.25 × 24 mm 的炉管拉成
正方形，轴对称结果的结构全部失真。

---

## 3. 计算时间台账

外部秒表 `WALL_SECONDS = 2501.9`（41 min 42 s），进程 **exit 0**。

| 项 | 值 |
|---|---|
| 总墙钟（含 JIT、VTK、采样、checkpoint） | **2501.9 s** |
| runner 自报 `Total`（末条日志） | 2499.99 s |
| Taichi JIT 首次编译 | **129.45 s**（占 5.2 %） |
| 稳态步进速率（中位数） | **199.2 步/s** |
| **真实吞吐** | **0.631 MLUPS**（199.2 × 3168 / 1e6） |
| 稳态区间离散度 | 首/中/末 = 197.4 / 199.2 / 198.9 步/s（±0.8 %） |

复算：`python scripts/experiments/ax_pyro_timing_report.py --log <log> --sampling <dir>`。

### 3.1 附带发现：**runner 的 MLUPS 读数对轴对称格式高估 nz 倍**

`src/LBM/run/runner.py:451` 用 `lb.nx * lb.ny * lb.nz` 算格数，而 ax 把轴向长度同时
写进了 `ny` 和 `nz`（`_core.py` 的 `self.nz = nz; self.ny = self.nz`）。采样器 CSV
头把这件事原样印了出来：

```
#,"LBM simulation: axpyro_bench, dx=0.00025, dt=0.001, nx=33, ny=96, nz=96"
```

33×96 的轴对称网格被当成 33×96×96 = 304 128 格。⇒ 本算例 runner 报 **~60.6 MLUPS**，
真实值 **0.631**，**膨胀系数恰好 = nz = 96**。

**登记为仪器缺陷（未修）**：这是读数问题不是物理问题，2D/3D 的 `nx*ny*nz` 表达式本身
是对的。要修应改 ax 侧的形状暴露（让 `lb.nz = 1`）而不是改 runner 公式，否则会连带
动 2D/3D。**引用 ax 的 MLUPS 之前先除以 nz。**

---

## 4. 附带发现：ax 速度分量布局是 `(u_r, u_z, u_theta)`，不是笛卡尔序

第一版读数把 `u_z` 取成 `v[:, :, 2]`，画出来**整幅恒为零**——而 `v[:,:,2]` 是回旋分量，
轴对称求解器从不写它，于是图仍然是一张干净漂亮的蓝色图。**这是"读错轴还能出图"的
典型**，不报错、不告警、只是全零。

实测判定（不是按约定猜的）：

| 证据 | 读数 |
|---|---|
| 入口 `velocity: [0, 0.01] m/s` = 0.04 LU | 只有 **分量 1** 在入口块上读到 **0.04004 LU** |
| 整个入口面的径向速度 | 分量 0 ≈ −3e−4（纯数值噪声） |
| 回旋分量 | 分量 2 **恒等于 0**（轴对称无旋） |

⇒ `(u_r, u_z, u_theta) = v[..., 0], v[..., 1], v[..., 2]`。

**已修**：`scripts/experiments/plot_ax_flowfield_strip.py` 原先的 `uz = v[:, :, 2]`
改成 `v[:, :, 1]`，并把上面这段判据写进注释。
**新增防复发**：`plot_ax_pyro_fields.py::check_velocity_layout()` 每次跑都拿配置里的
入口速度去反查分量编号，对不上直接 `SystemExit`；t=0 的静止帧会显式 SKIP 而不是误判。

---

## 5. 场读数（`ckpt_ax_pyro_ramp60`，dr=dz 等比例）

`python scripts/experiments/plot_ax_pyro_fields.py --ckpt-dir ckpt_ax_pyro_ramp60 --config configs/ax_pyro_tga_ramp60.yaml --out-dir <dir> --frames 6`
⇒ `fields_grid.png`（8 场 × 6 时刻）、`flow_field.png`（末帧流线 + 两分量）、
`field_readout.txt`（每帧每场的 min/max/固相均值）。

| 场 | 读数 |
|---|---|
| `u_z` | 充分发展通道型剖面，轴心附近峰值 ~0.069 LU（入口 0.04 LU 的 1.7×）；**进入颗粒处下沉** = Darcy 阻力 |
| `u_r` | 颗粒上游面**向内**（红，z≈11 mm）、下游面**向外**（蓝，z≈13 mm），峰值 ±0.015 LU —— 这就是 N₂ 穿过多孔球床的 Darcy 过滤 |
| 流线 | 在 r≈2 mm 处绕过 + 穿过多孔区的双路分流，黑线为 PLIC 颗粒边界 |
| `T_gas` | 300 → 780 K，沿 r 向壁面单调升高；颗粒区被压低（Darcy + 固相吸热） |
| `T_solid` | 只存在于颗粒内；末帧轴心 770.1 K → 表面 776.7 K |
| `solid` | 体积分数全程恒 0.45（几何不演化，`porosityEvolution` 未开） |
| `wood` | 434.7 kg/m³ → 末帧肉眼全黑（残余 <1 %） |
| `tar` | 289 s 出现，368 s 达峰 0.0124·m0（0.15 kg/m³），482 s 已排空 |

**颗粒内温度梯度**：末帧径向 770.1 K（轴心）→ 770.5 K（r=2 mm），**ΔT ≈ 0.4 K**，
与配置注释给的 `Bi = h·R/k = 0.016 ≪ 1`（试样近等温）一致；轴向 −6.6 K（中心低、
后表面高），量级也只有径向的 16×。

---

## 6. 曲线读数（TGA 判据）

`python scripts/experiments/plot_ax_pyro_curves.py --sampling sampling_ax_pyro_ramp60 --config configs/ax_pyro_tga_ramp60.yaml --ckpt ckpt_ax_pyro_ramp60 --out-dir <dir>`
⇒ `curves.png`（4 面板）+ `curve_table.txt`。

归一化用 TGA 约定 `m0 = wood + moisture (t=0) = 1.5834e-5 kg = 15.83 mg`
（Zuk micro-TGA 目标 24 mg，同量级）。

| 时刻 | wood | inter | char | tar | syngas | Y_solid | Σ/m0 | TS_center |
|---|---|---|---|---|---|---|---|---|
| 0 s | 0.9200 | 0 | 0 | 0 | 0 | 1.0000 | 1.0000 | 300.0 K |
| 160 s | 0.9200 | 0 | 0 | ~0 | **0.00067** | 1.0000 | 0.9490 | 441.3 K |
| 320 s | 0.8028 | 0.0489 | 0.0001 | **0.0039** | ~0 | 0.8517 | 0.8556 | 607.8 K |
| 400 s | 0.0157 | 0.2312 | 0.0274 | 0.0027 | 0.0009 | 0.2743 | 0.2779 | 689.6 K |
| 480 s | 0 | 0.0018 | **0.1786** | 0 | 0.0002 | 0.1805 | 0.1806 | **770.3 K** |

四条可判读的结论：

1. **化学计量精确**。末段（440→480 s）`Δchar / Δ(−inter) = 0.6500`，对机理里的
   `γ = 0.65` 相对误差 < 0.1 % ⇒ 步 3 走的是配置写的那条路。
2. **一次分支比自洽**。累计 char 0.1786 ⇒ 累计中间体产出 0.2748·m0，木耗尽 0.92·m0
   ⇒ **wood→tar 占 70.1 %，wood→intermediate 占 29.9 %**。独立核对：反应窗口内
   `k1/k2 = (2.0e10/2.51e7)·exp(−31000/RT)` 在 570–700 K 给 1.15–3.88 ⇒
   `f_tar = k1/(k1+k2) ≈ 0.54–0.80`，实测 0.701 落在带内。
3. **四段都点火**。干燥峰（syngas 0.00067 @160 s，T≈440 K）→ wood 分解（tar 峰
   368 s）→ intermediate→char（末段）全部落在 480 s 窗口内，正是把速率提到
   60 K/min 想要的。
4. **质量账是"排出"不是"泄漏"**。Σ/m0 单调 1.000 → 0.181，末帧域内 0.1805 与
   char 0.1786 差 0.002（残余 tar+syngas）。差额经出口带出——这是 §1.1 第 2 条
   `openZScalarBC: true` 的**预期后果**，与归档腿 Σ=1.0018 的差异完全由该旋钮解释。

---

## 7. 已知限制 / 登记未做

1. **时间判据不可跨速率引用**（§1.1）。要复现归档的 10 K/min 锚点需 3.4 h 单跑，
   本轮未做。
2. **`TS_r6mm` 探针无意义**：它落在 r=6 mm > 颗粒半径 2 mm 的**气相**格，TS 在那里
   恒为初值 300 K。配置里保留它是为了暴露这一点；画图时已剔除。
3. **热解产气不进流场**（`pyroMassSource: false` 钉位，§1.1）。
4. **MLUPS 仪器缺陷未修**（§3.1）——改法已定位到 ax 形状暴露，未动手。
5. **未做网格/时步收敛**：本腿只有 3168 格、DT=1e-3 s 两点，没有加密腿，
   ΔT(表−心) 与产率的分辨率依赖度未量化。

---

## 8. 复算清单

```powershell
$env:PYTHONPATH='src'
.venv\Scripts\python.exe -m cli -c configs\ax_pyro_tga_ramp60.yaml --check-config
$env:OMP_NUM_THREADS='1'; $env:TI_CPU_MULTI_THREAD='0'
.venv\Scripts\python.exe -m cli -c configs\ax_pyro_tga_ramp60.yaml *> run.log
.venv\Scripts\python.exe scripts\experiments\ax_pyro_timing_report.py --log run.log --sampling sampling_ax_pyro_ramp60
.venv\Scripts\python.exe scripts\experiments\plot_ax_pyro_fields.py --ckpt-dir ckpt_ax_pyro_ramp60 --config configs\ax_pyro_tga_ramp60.yaml --out-dir viz --frames 6
.venv\Scripts\python.exe scripts\experiments\plot_ax_pyro_curves.py --sampling sampling_ax_pyro_ramp60 --config configs/ax_pyro_tga_ramp60.yaml --ckpt ckpt_ax_pyro_ramp60 --out-dir viz
```

新增/修改的文件：

| 文件 | 性质 |
|---|---|
| `configs/ax_pyro_tga_ramp60.yaml` | 新增算例 |
| `scripts/experiments/plot_ax_pyro_fields.py` | 新增仪器（场图 + 速度布局自检） |
| `scripts/experiments/plot_ax_pyro_curves.py` | 新增仪器（TGA 曲线） |
| `scripts/experiments/ax_pyro_timing_report.py` | 新增仪器（计算时间台账 + MLUPS 账目核对） |
| `scripts/experiments/plot_ax_flowfield_strip.py` | **改了 1 行**（`uz` 分量索引）+ 判据注释 |

道次：compileall 绿、ruff `--select F821` 绿、`_gbk_print_scan.py` 三文件 0 命中
（Windows 原生控制台是 GBK，判决台字面量必须可编码）。