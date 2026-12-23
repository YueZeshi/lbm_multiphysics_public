# ax 步时预算：静态分析 + HEAD 实测（）

**码树** `226e0b84`（`feat/ax-idealgas-expansion-source`）· 本机 Windows x64 / 16 逻辑核 /
Taichi 1.7.4 / `arch=x64`（**本机无 CUDA，全文没有任何 GPU 读数**，GPU 部分标注为推算）·
被测算例 `configs/ax688_diag_surf_ofgas.yaml` = **41 × 600 = 24 600 格**，AB / BGK / f32，
`flow + porous + temperature + chemistry + radiation` 全开，`porosityEvolution` + `darcyUdf`，
3 非 FIX + 3 FIX 物种，`pyroMassSource` 开，`pyroVolumeProjection` 关，径向子步 m_max = 1。

仪器：
- `scripts/experiments/ax_perf_profile.py`（已有，三 mode：raw / staged / kernels）
- **`scripts/experiments/ax_step_task_census.py`（本次新增，纯 AST、零 JIT）**——静态任务/访存普查
- **`scripts/experiments/ax_host_unit_cost.py`（本次新增）**——宿主单位成本（`field[None]` / 一次调用 / 一条并行 task）
  读数 JSON：`ax_perf_head_kernels.json`、`ax_perf_head_staged.json`（仓根，未跟踪）

---

## 0. 结论一句话

HEAD 上 ax 一步 4.77 ms（5.15 MLUPS），其中**只有 46.6 % 是核内物理计算**：
**27.6 % 是 10 次 kernel 调用的宿主开销**（实测 ≈130 µs/次），**17 % 是 `step()` 的 Python
簿记 + 10 次 `ti.sync`**，另有 **7.6 % 花在一条纯拷贝核**（`swap_flow_and_scalar_G`）上。
带宽、原子、指针、串行内循环**都不是瓶颈**：工作集 9.08 MB 常驻 L3，物理核的有效带宽只有拷贝
天花板（42–44 GB/s）的一半，而**唯一跑满带宽的那条核（`swap_flow_and_scalar_G`）做的是可删除的搬运**。
可动的手术面 ≈ **1.2–1.6 ms/步（25–33 %）**，全部不需要改物理。

---

## 1. 步时总分布（kernels mode，Taichi 自带 per-task self time）

| 口径 | 读数 |
|---|---|
| raw 步时（150 步） | **4.773 ms**（median 4.676 / min 3.693） |
| MLUPS | **5.15** |
| kernel self time 合计 | **2.331 ms（46.6 %）** |
| 宿主 + launch | **2.675 ms（53.4 %）** |
| 设备操作数 | 14 个求解器 task + 12 次设备标量存取 = **26 次/步** |
| 每设备操作摊到的宿主+launch | **≈103 µs** |
| `ti.sync` | 10 次/步 = 0.163 ms（3.5 %） |
| `to_numpy` / `from_numpy` | **0 / 0 次**（device-only 刷新已落地，旧报告的 14 次确已归零） |
| ti fields / 场字节 / RSS | 171 个 / **9.08 MB（369 B/格）** / 303–318 MB |

### 1.1 逐 task（一个顶层循环 = 一个 task = 一次 launch）

| task | µs/步 | 触及格数 | ns/格 | 占核时 |
|---|---|---|---|---|
| `step_ab_scalar_sources` | **770.4** | 24 600 | 31.3 | **33.1 %** |
| `step_ab_macro_scalar`（含反应/换热/辐射） | **367.2** | 24 600 | 14.9 | 15.8 % |
| `ab_step_fluid`（内域循环） | 305.0 | 24 600 | 12.4 | 13.1 % |
| `swap_flow_and_scalar_G`（**纯拷贝 + 冗余清零，93 槽/格 = 9.15 MB/步 ≈ 90 % 带宽天花板**） | 231.0 | 24 600 | 9.4 | 9.9 % |
| `ab_macro_from_G` | 149.5 | 24 600 | 6.1 | 6.4 % |
| `pyro_inject_and_reset_scalar_G` | 118.0 | 24 600 | 4.8 | 5.1 % |
| `ab_step_fluid`（外壁环） | 74.2 | 24 600 | 3.0 | 3.2 % |
| `sync_scalar_g_at_boundary`（2 个 loop） | 71.2 + 59.1 | 24 600 | 2.9 / 2.4 | 5.6 % |
| `refresh_evolution_fields` | 59.7 | 24 600 | 2.4 | 2.6 % |
| `apply_scalar_BC`（2 个 loop） | 51.5 + 26.9 | 1 282 | 40.2 / 21.0 | 3.4 % |
| `apply_flow_BC` | 44.2 | **82** | **539** | 1.9 % |
| `ab_step_fluid`（串行尾） | 0.4 | — | — | 0.0 % |
| 12 个 `snode_reader/writer_*_serial` | 3.0 合计 | 1 | — | 0.1 % |

读法：**每格 ns** 一列把「算量」和「固定开销」分开了。全网格核在 12–31 ns/格；
`apply_flow_BC` 只碰 82 格却要 44 µs（539 ns/格，比全网格核贵 20 倍以上）——它是
**固定开销主导**，不是算量主导。同理 `apply_scalar_BC` 的两个 loop（60 与 27 µs）。

### 1.2 每次调用的「宿主开销」拆解（staged − self time）

staged mode 把每个 `@ti.kernel` 属性包一层 `perf_counter`，与 kernels mode 的 self time 相减，
即为**该次调用的 Python/launch 侧开销**：

| 调用 | staged 总（µs） | 核 self（µs） | **宿主/launch（µs）** |
|---|---|---|---|
| `scalar.step_ab_scalar_sources` | 853 | 770 | 83 |
| `flow.ab_step_fluid` | 507 | 379 | 128 |
| `scalar.step_ab_macro_scalar` | 501 | 367 | 134 |
| `lb.swap_flow_and_scalar_G` | 357 | 231 | 126 |
| `flow.ab_macro_from_G` | 307 | 150 | 158 |
| `scalar.sync_scalar_g_at_boundary` | 263 | 130 | 133 |
| `lb.pyro_inject_and_reset_scalar_G` | 248 | 118 | 130 |
| `scalar.apply_scalar_BC` | 207 | 78 | 129 |
| `lb.refresh_evolution_fields` | 205 | 60 | 145 |
| `flow.apply_flow_BC` | 183 | 44 | 139 |
| **合计** | **3 630** | **2 328** | **≈1 302（27.6 % 步时）** |

`step()` 自身（`_step_ab` 之外）另有 **0.541 ms**，`_step_ab` 编排另有 **0.268 ms**，
`lb._prepare_scalar_substeps` 单独 0.093 ms（其中 `_scalar_substep_counts` **0.077 ms**）。

### 1.3 宿主单位成本（`scripts/experiments/ax_host_unit_cost.py`，Taichi-only，3 遍取中位数）

| 操作 | 中位 | min | max |
|---|---|---|---|
| Python 侧读 `field[None]` | **15.8 µs** | 15.5 | 25.7 |
| Python 侧写 `field[None]` | **17.5 µs** | 16.4 | 28.8 |
| 调一次 kernel（1 个串行 task） | **44.6 µs** | 40.6 | 78.1 |
| 调一次 kernel + 一个并行网格 task（4×4） | 97.6 µs | 81.7 | 137.3 |
| 调一次 kernel + 一个并行网格 task（**41×600 = 24 600 格**） | 101.9 µs | 94.2 | 134.2 |
| Python lambda 空调用（地板） | 0.04 µs | 0.03 | 0.07 |

⇒ **每条并行 task ≈ 53 µs 固定 dispatch + 访存量/带宽**：
4×4 与 41×600 的差只有 **4.3 µs**，恰好等于 24 600 格 × 8 B ÷ 4.3 µs = **46 GB/s**（= 本机拷贝天花板，
即大网格那一档已经跑在带宽上，小网格那一档全是 dispatch）。

**用这个模型验一条真核**：`swap_flow_and_scalar_G` 预测 = 53 µs + 9.15 MB ÷ 44 GB/s = **261 µs**，
实测 **231 µs**（低 11 %）⇒ 模型对「搬运型核」成立；对物理核则要加 ALU 项（见 §3）。

**一处必须改掉的旧读数**：本轮第一版单位成本（读写 20.1/26.3 µs、调用 87.2 µs、并行 task +76 µs）
是**在一个 profiling 作业还在跑的时候测的**，整体偏高约 2×，**已作废**，以本表为准。
教训与仓内既有条目同族：**仪器自己带病**——单位成本这类微基准必须在机器空闲时跑，并且要看 spread。

**「toy 核地板」与「求解器实际调用成本」不是一回事**（本表 vs §1.2）：
toy 核一次调用只要 44.6 µs，而求解器里 10 次调用的宿主开销实测均值 ≈130 µs（staged − self），
差 ~3× —— 差在**参数/字段打包**上（`@ti.kernel` 的实参越多、越 template，绑定越贵）。
这本身就是一条可动的优化面：**给每个核减参数（少传字段、少 template）**。

---

## 2. 静态普查：结构面（`ax_step_task_census.py`）

AB 生产路径（`_evolution.py:497-630`）静态读数：

| 项 | 读数 |
|---|---|
| 每步 kernel **调用**（宿主侧调用点） | 10 |
| 每步设备 **task**（顶层并行循环 + 顶层串行区） | 静态 **12 并行 + 0 串行**；Taichi profiler 实测 **13 `range_for` + 1 `_serial` = 14**（差的 1 个是 `ab_step_fluid` 顶层常量赋值块 `_flow.py:888-891`：本普查按「不写字段即折叠」计 0，Taichi 仍为它发一个串行 task，实测 0.4 µs）|
| 静态 `ti.static` 条件 task | 2（`sync_scalar_g_at_boundary` 的两个 loop，本算例全编译进来） |
| 宿主设备标量存取/步 | **12 次**（其中 5 次在 chem 簿记，1 次 `t[None]`） |
| `ti.sync`/步 | **10** |
| `ti.atomic_*`（ax 全域） | **0** |
| sparse / pointer / `.parent()` | **0** |
| 运行时 `range()` 内层分量循环 | **0**（全部 `ti.static` 展开） |
| 宿主子迭代循环 | 2 处：`ab_pyro_projection_solve_apply`（`2·iters + 2…4` 次 launch，默认 iters=300）· `step_radial_substeps`（`2·(m_max−1)`，本算例 0） |
| 顶层 `range()` 循环是否并行 | **是**（IR 实测：`$13 = offloaded range_for(0, 6) grid_dim=0 block_dim=32`） |

顶层 `range()` 并行这一条是本轮**用 IR 实测钉住**的（`ti.loop_config(parallelize=…)` 的文档语义 +
`print_ir` 下 `offloaded range_for` 一个反例就够），所以 `_flow.py:892` 的外壁环循环**不是**
串行缺陷，不要照「serial tail」的字面去修。

---

## 3. 并行 / 访存：为什么它们不是当前的瓶颈

- **并行度**：全部在全网格 struct-for 或顶层 range-for 上，无嵌套串行分量循环；13 个并行 task
  在 24 600 格上每个仍能铺满 16 线程。代价在**task 数**上（每条并行 task 的线程池
  dispatch 实测 **≈53 µs**，见 §1.3），不在并行度上。
- **线程数**（raw，本机，HEAD，150 步）：4 线程 6.989 ms（3.52 MLUPS）· 8 线程 5.242 ms
  · **16 线程 4.773 ms（5.15 MLUPS）** · 32 线程 4.920 ms。
  ⚠ **`perf_optimization_roadmap` 的「生产尺寸用 4 线程」结论在 HEAD 上已反转**：
  那条是在 2 788 格上测的；本算例网格大 8.8 倍（24 600 格），16 线程比 4 线程快 **46 %**。
  引用线程结论必须同时写明网格尺寸。
- **带宽**：场驻留 9.08 MB（369 B/格），**常驻 L3**；整个工作集过一遍的强制流量 9.08 MB/步，
  而本机 numpy f32 拷贝天花板实测 **42–44 GB/s**（单线程）⇒ 强制流量只值 ~0.21 ms/步。
  按访存表估算，各物理核的有效带宽 ≈20–25 GB/s（**不到天花板一半** ⇒ 它们是延迟/ALU 受限，不是带宽受限）。
  唯一例外是 `swap_flow_and_scalar_G`：它搬 **93 槽/格**（
  `_evolution.py:181` 的 G_comp←G_buffer = 9R+9W；`:185-188` 的 TF/TS = 10R+20W；
  `:192-194` 的每物种 = 15R+30W）⇒ **372 B/格 = 9.15 MB/步**，用 231 µs ⇒ **39.6 GB/s ≈ 90 % 拷贝天花板**。
  也就是说：**这一步里唯一跑满内存带宽的核，做的全部是可删除的工作**（拷贝 + 冗余清零）。
  **结论：除 swap 外，为带宽做优化（分块/合并/压缩）没有可测空间。**
- **访存形态**：分量按字段拆开（D2Q9 9 个场、D2Q5 5 个、每物种 5 个），j 方向连续 ⇒
  合并访问；标量散射（`_ab_scalar_stream` 的 `H_dst[ni,nj] += H`）是**置换不是竞争**
  （每个目标槽只有一个写者），但写模式非连续——在本尺寸无实测代价。
- **两处「全网格遍历只为写边界」**：`sync_scalar_g_at_boundary` 两个 loop 各扫 24 600 格、
  只写 `i∈{0,nr-1} ∪ j∈{0,nz-1}` 的格 ⇒ 130 µs（2.8 %）买的是 O(nr+nz) 的工作。
  `apply_scalar_BC` 的轴向 loop 只有 `range(nr)=41` 次迭代（82 格 / 27 µs）⇒ 固定开销主导。
- **`ab_step_fluid` 的重复求值（静态读出，需看生成代码确认是否已被 CSE）**：
  `_porosity(i,j)`（读 `solid`）与 `_vs_theta(i,j)` 在 k 循环内各调用 9 次
  （`_flow.py:810`、`:812`），`_mu_lu(i,j)` 在 `:802`/`:804` 连调两次。
  参数相同时 LLVM 通常能 CSE，但循环体内有对 `G_buffer` 的写（`:848-885`）与
  `restrict` 语义相关 ⇒ **不作为已计量收益**，登记为「hoist 到循环外」的位级中性候选。

---

## 4. 优化空间（按「已计量收益 / 风险」排序）

> 每个估算都写明口径：**"实测分量之和"** = 由本轮实测数字直接相加；**"未测"** = 需独立会话验证。
> 仓规：动步进语句序列的改动必须走「独立会话 + 位级 A/B + 重归档」。

| # | 方案 | 估算收益 | 口径 | 风险 |
|---|---|---|---|---|
| **1** | **减少 kernel 调用数**：把 10 次调用融到 5–6 次（相邻的、字段集不相交的小核） | **0.4–0.5 ms（10 %）** | 实测分量（130 µs/调用） | 中：动步进语句序列 ⇒ 位级 A/B |
| **2** | **删掉 `swap_flow_and_scalar_G` 的全量拷贝**，改双缓冲奇偶分派 | **0.36 ms（7.6 %）** | 实测分量（231 核 + 126 宿主） | 中高：二套编译变体（`ti.static` 分派），f32 轨迹可能变 ⇒ 位级 A/B + 重归档 |
| **3** | **宿主设备标量存取搬到核内/宿主镜像**（12 次/步：`chem_subcycle_interval`、`_chem_active`、`t`、`_chem_step_counter`、`chemistry_field_delay`…） | **0.19 ms（4 %）** | 实测单位成本（15.8/17.5 µs × 12） | 低（值不变）；**这条同时是 GPU 路线的前置条件** |
| **4** | **合并小核的顶层 loop**（`apply_scalar_BC` 2→1、`sync_scalar_g_at_boundary` 2→1，`refresh_evolution_fields` 并入邻核） | **0.15–0.25 ms（3–5 %）** | 实测单位成本（53 µs/并行 task） | 中：语句序列变化 ⇒ 位级 A/B |
| **5** | **删掉 `*_G_comp` 的第二次零填充**：`swap_flow_and_scalar_G`（`:182-194`）已经把它们清零，下一步开头的 `pyro_inject_and_reset_scalar_G`（`:160-168`）**又清一次**（两次之间无写者） | 数十 µs（含在 118 µs 内） | 静态可证冗余，**数值上恒等** | 低；但首步需要（seed 后 `G_comp` 非零）⇒ 零填充要挪进 seeding 或用首步门 |
| **6** | **缓存 `_scalar_substep_counts()`**（纯 Python 每步重算常数 dict） | **0.077 ms（1.6 %）** | 实测分量 | 低（须给退役条件：粘性/扩散/DT 可变时失效） |
| **7** | **`sync_scalar_g_at_boundary` 改面循环**（现在是全网格两遍只为写边界） | ~0.1 ms（2 %） | 估算，未测 | 中：边界重播语义要逐面等价 |
| **8** | `refresh_evolution_fields` 节流（`evo_refresh_interval: N`） | 0.205 ms × (1−1/N) | 实测分量 | **物理决策**：改变转化场时间分辨率 ⇒ 需 OF 锚点重跑 |
| **9** | 线程数（部署项，非代码）：本算例 **16** 线程最优 | 16 vs 4 = **+46 %** | 实测 | 无 |

**1–3 落地后的预期**：4.77 → **≈3.2–3.5 ms/步**（MLUPS 5.15 → 7.0–7.7），
且**不改变任何守恒/边界算式**（1、4 是语句重排，3、6 是宿主侧）。逐条落地时按仓规逐条位级 A/B。

### 4.1 一处「潜伏悬崖」：arm `pyroVolumeProjection` = 每步 +600 次 launch

`ab_pyro_projection_solve_apply` 是**宿主 Python 循环**：`for _ in range(iters)` 每次发
`jacobi` + `swap` 两颗核（`_flow.py:1516-1526`），`iters` 默认 **300**（`_core.py:341`，
loader `_config_loader.py:1792` 也默认 300）⇒ **602–604 次 launch/步**，按本轮实测的
≈100 µs/设备操作计 ⇒ **≈60 ms/步（约 12 倍步时）**；再叠加 600 遍 Jacobi 的访存（≈0.7 GB/步）。

事实面：**仓库里 33 个提到该键的 config 全部写 `false`**，`set_pyro_projection` 的 docstring
也写明「默认=关，要开必须先做位级 A/B」。所以这不是当前任何生产腿的成本，
但**默认 300 次迭代没有任何预算门**：一个 `basic.pyroVolumeProjection: true` 就能让一条
600 s 算例从小时级变成天级。建议（低成本）：把 iters 默认降到实测收敛所需值，
或在 loader 里对 iters > 某阈值要求显式预算键。

---

## 5. GPU 面（**推算，不是读数**——本机无 CUDA）

可推算的只有结构，不是时间：

1. **网格 24 600 格 = 96 个 256 线程 block**。单 task 的算术量：全网格核 ≈24 600 × 30–130 op
   ≈0.7–3.2 MFLOP，在一块 10–15 TFLOP/s 的卡上是 **0.1–0.3 µs 的算量**，
   而一次 CUDA launch 是**µs 级**⇒ 每个 task 都是纯 launch/延迟主导。
2. **宿主那一半不会因为换后端而消失**：本轮的 1.30 ms 调用开销 + 0.81 ms Python 簿记
   （含 0.163 ms 的 10 次 `ti.sync`）是**宿主侧**的，GPU 上一分不少；另外 **12 次 `field[None]`
   在 GPU 上每次都是一次 launch + 同步**（CPU 上只是 15.8/17.5 µs 的 snode 访问），
   **10 次 `ti.sync` 会把一步切成 ~24 个串行段**，流水线永远填不满。
3. **粗算**：GPU 步时 ≈ 宿主侧 2.1–2.7 ms + 核内 0.1–0.3 ms ≈ **2.2–3.0 ms**，
   对 CPU 的 4.77 ms 是 **1.6–2.2×**；但这是**上限估计**，且**必须在真卡上实测**才能引用。
   想要 GPU 拿到数量级收益，先做 §4 的 **1（减调用）与 3（灭宿主设备标量）**，
   让一步只剩 4–6 次 launch、0 次宿主设备读——那时 ax 才可能从「launch-bound」翻成「compute-bound」。
4. **不要为 GPU 做访存优化**：工作集 9 MB 常驻 L3，本机实测有效带宽不到天花板一半；
   合并访问已经成立（j 连续）。GPU 侧同样应先把 launch 数打下来。

---

## 6. 复现

```powershell
$env:PYTHONPATH='src'
# 静态普查（零 JIT，毫秒级，改代码后可随时重算结构量）
.venv/Scripts/python.exe scripts/experiments/ax_step_task_census.py            # 全核清单
.venv/Scripts/python.exe scripts/experiments/ax_step_task_census.py --step-path # 逐步预算
.venv/Scripts/python.exe scripts/experiments/ax_step_task_census.py --kernel ab_step_fluid --fields
# 宿主单位成本（必须机器空闲时跑；3 遍取中位数并看 spread）
.venv/Scripts/python.exe scripts/experiments/ax_host_unit_cost.py --threads 16 --reps 6000 --passes 3
# 三个 mode 分进程（互不污染），raw 的 --threads 换成 4/8/16/32 即线程扫描
.venv/Scripts/python.exe scripts/experiments/ax_perf_profile.py --config configs/ax688_diag_surf_ofgas.yaml --mode raw     --steps 150 --warmup 20 --threads 16
.venv/Scripts/python.exe scripts/experiments/ax_perf_profile.py --config configs/ax688_diag_surf_ofgas.yaml --mode staged  --steps 150 --warmup 20 --out ax_perf_head_staged.json
.venv/Scripts/python.exe scripts/experiments/ax_perf_profile.py --config configs/ax688_diag_surf_ofgas.yaml --mode kernels --steps 150 --warmup 20 --out ax_perf_head_kernels.json
```

## 7. 口径警告（引用前必读）

1. 本文所有时间读数绑 **`226e0b84` + 本机**；换机器/换网格必须重测。步时三种 mode 互差
   ±6 %（raw 4.773 / staged 4.718 / kernels 5.006）——**MLUPS 只引 raw**，
   分布只引 kernels/staged。
2. §1.3 的单位成本是**独立微基准**（4×4 与 41×600 的 toy 核、Taichi-only），用来**解释**步时构成，
   不是求解器上的直接读数：toy 核一次调用 44.6 µs，而求解器实测均值 ≈130 µs（差在字段/template 打包）。
   引用时必须带这两个条件。**必须空闲时跑、必须看 spread**——本轮第一版就是被并发作业抬高了 2×。
3. §4 的收益是**分量相加**（每条都由本轮实测的分量构成），不是端到端 A/B；落地后必须重测。
4. §5 全部是**代码面推算**，本机 `nvcuda.dll` 缺失，**没有任何 GPU 实测**。
5. 「每格 ns」一列用 24 600 格作分母；只碰边界的核另外用其真实触及格数（已在表中注明）。
6. 无 CUDA 时可用的**唯一** GPU 侧判据是结构量（launch 数、宿主往返数、每 task 的算量），
   不是时间；结构量在 §2 与 §5，可随代码改动机械重算（`ax_step_task_census.py`）。
