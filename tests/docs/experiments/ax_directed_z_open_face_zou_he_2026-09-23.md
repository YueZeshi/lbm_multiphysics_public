# ax 定向 z 面开口的 Zou-He 缺失种群闭合（）

分支 `feat/ax-directed-z-bc`（基于 `develop@508d5816`）。病灶 3 =
`LBM_ax` 的**定向 z 面入口/出口 BC**（inlet / outlet / outlet_pressure）。
本轮把「入口到底交付了多少流量」做成可逐步核对的质量预算，据此推导并实装了
strict 格式的开口边界，替换历史「整列平衡态盖章」。

## 0 结论速览

生产夹具 `configs/ax_poi_comp.yaml`（nr=33 / nz=96 / DX=2.5e-4 / DT=1e-3 /
入口 u_z=0.04 LU / 出口 ρ=1 / AB+BGK），20000 步定态：

| 流格式 + z 面处理 | 入口面交付 F[1]/标称 | 中心线 u_z/u_in | ρ_max | 站位质量 M_tot |
|---|---|---|---|---|
| strict + 历史整列平衡态盖章（逃生舱） | **78.1 %** (0.004476) | 1.684× (0.06737) | 1.0409 | 13.181119 |
| **strict + Zou-He 缺失种群闭合（新默认）** | **99.5 %** (0.005699) | **2.025× (0.08101)** | 1.1191（入口壁角，见 §6） | 13.222703 |
| legacy 体积式 G=r·f（r-ratio 流送） | 97.2 % (0.005569)@2k | 1.449× | 1.0823 | 13.010080@2k |

测试夹具（`tests/axisym/strict/test_guo2009_directed_z_bc.py::_duct`，
nr=9 / nz=32 / dx=dt=1 / u_in=0.01 / ν=0.03），8000 步：

| | 首内列交付 | 发育段通量水平性 (j=6..29) | 中心线 |
|---|---|---|---|
| ZH 开口 | 0.9975 | **0.123 %** | **2.020×**（在轴线、贴出口列） |
| 盖章（逃生舱） | 0.8503 | 0.185 % | 1.691×（在 j=18，永不到 2×） |

**判据**：①入口交付 ≈ 标称（99.5 % / 0.9975），②均匀入口发育到中心线 2×
（圆管 Poiseuille 的不可压缩结果），③通量沿程水平（发育段 0.12 %），
④逃生舱 OFF 腿复现历史位级读数（不被新行为污染）。全部达成并写成回归。

## 1 病灶定位：逐步质量预算探针

`scripts/probe/ax_directed_z_mass_budget.py`（未跟踪，本轮新增）。在体积式存储
`G = r·f` / `H = r·g` 下按 G 单位做精确簿记（公共权重 2π·dx² 约去）：

```
站位质量  M_j = Σ_i Σ_k G_k(i,j) = Σ_i r_i ρ_ij
面通量    F[k] = Σ_i G^{e_z=+1}(i,k−1) − Σ_i G^{e_z=−1}(i,k)      (k=1..nz−1)
径向创造  C_j = Σ_i Σ_{k: e_kr≠0} G_k(i,j)·(r_dst − r_i)/r_i      (仅 legacy 非零)
预算      dM_j/dstep = F[j] − F[j+1] + C_j + (盖章源，仅 j=0 与 j=nz−1)
```

定态 ⇒ dM_j=0 ⇒ 内部面 F 必须水平；任何沿程 dF 只能来自 C_j 或盖章。三条读数：

1. **legacy 结构上不可用**：F 从 0.005665（j=1）衰减到 0.004105（j=72+），
   **−27.5 %**，且逐站 `bal_j = (F[j]−F[j+1]) − C_j` 在发育段收敛到 **1e-7**
   （Σ|C|_int = 1.421e-3 ≈ 1.56e-3 的落差）——落差**完全**由径向 r-ratio
   重标在每步销毁质量解释，不是 BC 的锅。legacy 的入口即便换了 NEE 外推
   （`40784991` 系的 Defect-3 修复）也救不回来。
2. **strict 守恒但入口缩水**：C_j ≡ 0（pure shift 逐链接望远镜守恒），
   但 F[1] 只有标称的 **78.1 %**，且出口列之后沿程不再变化（0.004476→0.004439）
   ⇒ 缺失的 22 % **就在入口面上**被销毁，不是沿程泄漏。机理 = 盖章把
   **整列 9 个种群**（含 5 个已从内部流送到达的）覆写成局部平衡态，
   与内部到达的动量矩不自洽，每步吃掉穿越入口面的净质量。
3. **plain（Zhou 2008）不适用**：其适用域契约是**轴向周期面**
   （AGENTS 决策节）。此前定向 z 面会落进 `_z_flow_bc_point` 的
   legacy NEE 分支，把带体积因子 r 的 `geq9_axial` 写进**纯 f** 存储
   （DX=2.5e-4 时种群缩水 4 个量级 → ρ 塌到 EPS）——量纲错配，非物理路径。
   本轮改为显式 `NotImplementedError`（不静默降级）。

## 2 推导：strict H=r·g 的 Zou-He 缺失种群重建

Zou & He (1997) 开口边界的要点：**只重建会从域外流进本域的那些种群**，
从内部到达的一律原样保留；三个未知数由三条**精确**矩约束定死，
再用平衡态一致的 (2/3, 1/6, 1/6) 分配闭合（法向与对角线性权重之比
w9[2]/w9[5] = 4）。于是开口面按构造是**质量与动量中性**的——盖章不是。

`E9 = [(0,0),(1,0),(0,1),(-1,0),(0,-1),(1,1),(-1,1),(-1,-1),(1,-1)]`
（分量 0 = r，1 = z）；入口 j=0 缺 q=2,5,6（e_z=+1），已知其对映 q=4,7,8；
出口 j=nz−1 镜像（缺 q=4,7,8，已知 q=2,5,6）。

全部约束对分布**齐次**，所以体积因子只把纯 f 代数量整体乘 r：
`ρ → rrho = r·ρ`（r 沿一个面为常数，故在所有矩比值中相消）。

**速度入口**（u 给定，ρ 由约束反解）：

```
rrho = [H0+H1+H3 + 2(H4+H7+H8)] / (1 − u0z)
H2 = H4 + (2/3)·rrho·u0z
H5 = H7 − (H1−H3)/2 + rrho·u0r/2 + rrho·u0z/6
H6 = H8 + (H1−H3)/2 − rrho·u0r/2 + rrho·u0z/6
⇒ ΣH = rrho,  Σ e_z H = rrho u0z,  Σ e_r H = rrho u0r      （三条全精确）
```

**压力出口**（ρ 给定 = `bc_rho`，u_z 解出，u_r 由零法向梯度从内侧带入），
记 A = H0+H1+H3，B = H2+H5+H6，C1 = rrho − A − 2B：

```
H4 = H2 + (2/3)C1 ;  H7 = H5 + C1/6 − D/2 ;  H8 = H6 + C1/6 + D/2
D  = rrho·u0r − (H1 − H3)
⇒ ΣH = rrho,  Σ e_z H = −C1 = rrho u0z,  Σ e_r H = rrho u0r
```

**对 handover 形式的勘误**：那里把 D 按对映差 (H1−H3) 直接拆分，
静默留下 `Σ e_r H = 2(H1−H3) + (H6−H5)`——出口行多出一个未计划的**径向动量源**。
上面的 D 定义把 Σe_r H 钉死为 rrho·u0r，才是闭合。

**strict 的重建种子**：`_macro_local` 把原始矩映成物理速度
`ur = (u0r + a/2 + 1/(6 r_lu))·r_lu/(r_lu + τ_paper/3)`（τ_paper = 3ν/ρ，
**不是**补偿后的 6ν/ρ）。因此盖章/重建的目标必须是逆像
`u0r = ur·(r_lu+τ/3)/r_lu − 1/(6 r_lu)`，`u0z = uz`（`a = ext_f = 0` 在本类算例的
定向 z 面成立）。这条逆映射早已存在于盖章里，本轮提取为
`strict_raw_velocity()` 供两条路径共用，避免种子反演在两处漂移。

代码位置：`src/LBM/LBM_ax/_flow.py` 的 `open_z_missing_pop_bc`（@ti.func）+
`_z_flow_bc_point` 内的 `ti.static` 门控（strict ∧ `_open_z_missing_pop_bc`
∧ 定向 inlet/outlet 类型 → 调用后 `return`）。编译期开关
`set_open_z_missing_pop_bc(bool)`（`_io.py`），默认 **True**；
OFF = 历史整列盖章，仅供复现修复前归档的 strict 定向面数字
（`park_micro_tga_ax` / `thick_particle_ax_pipe`）。
`apply_flow_BC` 只在 `_step_ab` 的 `_Z_DIRECTED` 分支被调用，闭合盒算例
永不触达此路径 ⇒ 已验收配置逐位不变。

## 3 实测

### 3.1 生产夹具（strict AB，20k 步）

```
step        M_tot      F[1]     F[nz]  max|bal|_int  Σ|C|_int  rho_max  uz_max
ZH 开（新） 13.222703 0.005699 0.005614   2.598e-05  0.000e+00   1.1191  0.08101
ZH 关（史） 13.181119 0.004476 0.025001   2.250e-04  1.850e-02   1.0409  0.06737
```

> ⚠️ 口径注：`ZH 关（史）` 行的 `Σ|C|_int = 1.850e-02` 来自**修复前**的探针日志
> （当时对 strict 也上报 C_j）。当前探针按 §1 的 pure-shift 结论对 strict/plain
> 恒报 0，故该行不可与 `ZH 开（新）` 行的 0.000e+00 对比读数——两行的 C_j 同为一个值。
> F[1] / M_tot / rho_max / uz_max 四列不受影响（同一份日志、同一口径）。

- 交付 78.1 % → **99.5 %**；中心线 1.684× → **2.025×**（@ (i,j)=(0,95)，轴线贴出口）。
- 入口列 ρ 均值 1.02725 → 出口 1.00000，与 `ρ·U_flux = const` 一致
  （U_flux 0.0400 → 0.04124）——是**可压缩性**，不是堆积。
- M_tot 自 12000 步起 7 位有效数字不动 ⇒ 完全定态。
- 沿程：F 从 0.005699(j=1) 到 0.005626(j=12) 后水平到 0.005619(j=94)，
  发育段 0.12 %；`Σ|C|_int` 精确 0（pure shift）。

### 3.2 两种通量口径的关系（防误读，重要）

同一时刻对同一样本同时算「宏观环积分」`A_j = Σ_i r_i ρ u_z` 与
「种群矩」`B_j = Σ_i Σ_k e_z H_k`：逐列**相等到 5 位**（1.03485 / 1.03382 / …），
确认 `ρ = ΣH/r`、`u_z = Σe_z H/(rρ)` 的单位链理解正确（A≡B 是恒等式，不是巧合）。
但**面通量 F = pos(j) − neg(j+1)** 与它们不同口径：对角链路（q=5..8）在跨过
z 面的**同时**跨环，故入口段（真实径向流所在处）两者差 ~3 %，发育段后收敛
（A 沿程 0.28 %、F 发育段 0.12 %）。⇒ 沿程「守恒性」的**判据口径**必须是
同一个；本轮验收与回归统一采用**宏观环积分**（测试里的
`_mass_flux_per_column`），F[1]/标称只用于**同一口径的修复前后对比**
（78.1 % → 99.5 %），两处都已在文字里注明，不可混用。

### 3.3 逃生舱与 legacy 位级核验

- `AX_ZBC_HISTORICAL_STAMP=1` 跑同一探针：M_tot 13.181119 / F[1] 0.004476 /
  rho_max 1.0409 / uz_max 0.06737 —— 与改动前日志**逐位一致**。
- legacy 腿（`flowFormat: legacy`，2000 步）：M_tot 13.010080 / F[1] 0.005569 /
  rho_max 1.0823 / uz_max 0.05794 —— 与改动前**逐位一致**（探针的 `ledger()`
  只改了 `plain` 环权重、两端面口径与 pure-shift 的 C_j 上报，legacy 数值通道不动）。
- 回归模块 `tests/axisym/strict/test_guo2009_directed_z_bc.py`：**6 passed**
  （原有 3 条 + 新增 3 条）。

## 4 测试门（新增）

| 测试 | 钉住什么 | 修复前会怎样 |
|---|---|---|
| `test_zh_open_face_mass_flux_budget` | 交付 >0.97、发育段水平 <0.5 %、中心线 ∈(1.9,2.15)× 且极值在轴线 | 交付 0.85 → 挂；中心线 1.69 → 挂 |
| `test_equilibrium_stamp_escape_hatch_throttles_inlet` | OFF 腿**必须**仍是 0.85 缩水 + 1.69× | 若有人把逃生舱"顺手修好"，此门挂 ⇒ 两口径不会同时漂移 |
| `test_plain_rejects_directed_z_bc` | plain + 定向 z 面 = `NotImplementedError("periodic axial faces only")` | 落进 legacy NEE 分支、r 缩放的 geq 写进纯 f 存储（ρ→EPS） |

跑法（默认 `addopts = -m 'not slow'` 会把整个模块 deselect）：

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TI_CPU_MULTI_THREAD=0 \
PYTHONPATH=src .venv/Scripts/python.exe -m pytest \
  tests/axisym/strict/test_guo2009_directed_z_bc.py -m slow -q
```

### 4.1 全量 `tests/axisym` 状态（`scripts/run_tests_serialized.py`，逐模块子进程）

| 批次 | 结果 | 红项 |
|---|---|---|
| `-m "not slow"` | PASS 30 / 无 slow 外样本 37 / FAIL 1 | `strict/test_guo2009_taichi_production`（跑批早于 §8 的修复；修复后复跑 **4 passed**） |
| `-m slow` | PASS 34 / 该标记下无测试 32 / FAIL 2 | ①`strict/test_guo2009_taichi_convergence::...second_order[0.75]`（AGENTS 已记载的既有红，夹具 = `[axis, wall, periodic, periodic]`，**不经过** `_Z_DIRECTED` 门）；②`test_ax_radiation_closure`（HEAD 干净树复现**逐位相同**的 1.0108223373770568，见 §6 第 5 条） |

⇒ 本轮改动**未引入任何新红**：②`test_ax_radiation_closure` 本轮在 `tmp/ab_head`
（`git archive HEAD src configs scripts tests`）隔离树上**实测复现**（同一 17 位读数，
见 §6 第 5 条）；①`...second_order[0.75]` 沿用 CONTRIBUTING.md「dx 力标定」节的
**既往** `git archive HEAD` 干净树 A/B 结论（本机既有、阶 1.45 < 1.85），
本轮未重做该 A/B，仅核实其夹具 `bc = [axis, wall, periodic, periodic]`
**不经过** `_Z_DIRECTED` 门 ⇒ 结构上不受本改动影响。

## 5 影响面（13 个 strict 配置，归档数字会变）

`grep -l "flowFormat: strict"` ∩ 「z 面类型 ∈ {inlet, outlet, outlet_pressure,
outlet_convective, pressure_inlet}」= **13 个配置**（清单
`_tmp/ax_strict_directed_configs.txt`）：`park_macro_ax_m3`、`park_micro_tga_ax`、
`thick_particle_ax_pipe` 及 `studies/` 的 10 个同族（grid 阶梯 ×3、kin ×2、
r2/r4mm、park6、zukic、biomass_bed_ax）。它们**全部**从「入口只交付 ~78 %」
变为「交付 ~99.5 %」⇒ 归档 te / char / TS 数字**不可复现**，需重跑；
要复现历史值用 `set_open_z_missing_pop_bc(False)`（或探针的环境变量
`AX_ZBC_HISTORICAL_STAMP=1`）。闭盒 / 周期轴向面的 ax 配置（`_Z_DIRECTED`
门不触发）**逐位不变**。

**健康核查（`scripts/audit_ax_cases.py --steps 4000`，走完整 runner 路径，ZH 默认开）**
——该脚本只 glob `configs/*.yaml`，故覆盖 13 个受影响配置里的 3 个顶层成员：

| 配置 | 判定 | 备注 |
|---|---|---|
| `park_macro_ax_m3.yaml` | **OK** | 148 s |
| `thick_particle_ax_pipe.yaml` | **OK** | 143 s |
| `park_micro_tga_ax.yaml` | DIVERGED @ step 500 | **HEAD 干净树同一读数**（§6 第 4 条），非本轮引入 |

`studies/` 的 10 个同族不在 glob 内（历史扫描腿），未单独复跑。

## 6 已知残留（未修，显式记账）

1. **入口壁角局部超密度**：ZH 入口与内核内 NEES 壁闭合**同时**盖章节点
   (i=nr−1, j=0) ⇒ ρ=1.1191（2k 步 1.1134 → 20k 步 1.1191，稳定收敛、通量不受影响）。
   小夹具（nr=9）ρ_max 只有 1.0112，故现有 `rho.max() < 1.05` 断言仍绿。
   正解候选：入口列壁邻格让 ZH 优先（或壁 NEES 在定向面退让一格），需专门验收。
2. **strict AA 仍拒绝定向 z 面**（`test_strict_aa_rejects_directed_z_bc`）：
   奇偶相位布局下 AB 盖章不可用，AB 的 ZH 重建同样需要布局感知版本 —— 未达验收，
   维持显式拒绝。
3. **`outlet_convective` / `pressure_inlet` 两类定向面未接入 ZH**：门控只覆盖
   inlet / inlet_flow / outlet / outlet_pressure；其余仍走历史盖章（行为不变）。
4. **gate ④（微 TGA 复跑 vs OF 锚点）被**既有**缺陷阻塞，无法执行**：
   `configs/park_micro_tga_ax.yaml`（strict + PLIC/strictGeometry，入口 u_z=0.04 +
   `outlet_pressure`）在 `scripts/audit_ax_cases.py --steps 4000` 下 **DIVERGED
   （step 500 非有限）**——同一命令在 **HEAD 干净隔离树**（`git archive HEAD src
   configs scripts tests | tar -x -C tmp/ab_head`）上给出**完全相同**的
   `DIVERGED non-finite at step 500`（wall 144 s）。⇒ 与本 BC **无关**，且早已记在
   `ax_thermal_defects_derivation.md`:19：
   「park_micro_tga_ax.yaml（PLIC）家族的真实缺陷只剩 **strict 流送 NaN（轴线种子病理）**；
   legacy+PLIC 可用且与二值等价」。同批变体 `_v1leg`（速度撞限幅 0.300、ρ→9.5e13）、
   `_v2clamp`/`_v3pvd`（ρ 漂到 1.838）也全部非 OK。
   **后果**：micro-TGA 的 strict 入口通量抬升 ~25 % 无法折算成 te/char 对比——
   **须先修 strict 轴线种子 NaN**（另案），再重跑对标 OF 同判据 te=369.7 s
   （`of_macro_tga_benchmark.md` §17）。
   诊断旁证：手工两腿探针（`_tmp/zbc_micro_tga_legs.py`，8000 步，ZH 开/逃生舱）**双腿
   同样 NaN**，且逃生舱腿 rho 行为与 ZH 腿不同（1.0 vs 塌到 EPS）——
   失败模式不同但**不是** ZH 引入的。
5. **同批 slow 套件红：`test_ax_radiation_closure`（HEAD 干净树**逐位相同**）**：
   ΣH 闭合比 1.0108223373770568（容差 0.005）在 HEAD 与工作树**完全一致到 17 位**
   ——该夹具（`park_macro_ax_m3_688_plic`）的 z 面被固相占满，`apply_flow_BC` 对
   `solid>0` 面格跳过盖章，故本轮 BC 改动在此路径上**零接触**；其 1.08 % 超出属
   已挂起的 strictGeometry 辐射注入超额专项（AGENTS 节）。

## 7 先例（未合并，只借鉴）

`gitee/feat/ax-strict-coupled:src/LBM/LBM_ax/_zhou.py::apply_zhou_z_bc` 已有
**plain-f** 的 ZH 入口（实测精确）与出口。本轮按其口径重写为 strict `H=r·g` 版本，
并**修正**其出口的径向动量闭式（§2 勘误条）。两分支未做 git 合并——
该分支是另一方向的历史线，只提取数学。

## 8 顺带修复：develop 既有红测试（与本轮 BC 无关）

全量 `tests/axisym`（`-m "not slow"`，串行）扫到
`strict/test_guo2009_taichi_production.py::test_guo2009_source_uses_current_g_and_paper_tau`
在 **HEAD 上即红**：`AttributeError: 'AxialFlowSolver' object has no attribute
'_source_from_ghat'`。该 `@ti.func` 随 Eq.39 源项变体在 `67883d6d`（模式动物园删减）
一并删除，测试未同步。处置 = 把该测试重定向到存活入口 `_source`，钉住它名字承诺的
不变式：源由**当前物理 g** 构造、τ 只以 `sf = tau_paper + 0.5` 进入几何 1/r 项
（两 τ 比值精确等于 `at_r` 比值）。修复后模块 **4 passed**。
