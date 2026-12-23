# LBM2D GPU 优化机会分析（2026-12-04）

> 现行入口：已落地旋钮、测量协议、门禁与 GPU 平台迭代路线见
> [`docs/dev/gpu-optimization-iteration-guide.md`](../../../docs/dev/gpu-optimization-iteration-guide.md)。
> 本文是带日期的历史快照：§1–§7 是最初分析，§8–§17 记录随后落地的代码与证据；下面这段「尚未改代码」
> 是当时状态，不回写（R72）。

> 状态（历史）：**分析报告，尚未改代码**。用户请求（m00002）：「考虑 GPU 的算法 / 通信 / 内存合并 /
> 共享内存 / block 占用率 / 单线程多元素 / 向量化内存访问 / warp tiling 等常用优化方案，
> 看看基于 Taichi 的 LBM 有没有优化的点。优先在 lbm2d 上做，然后再拓展。」
>
> 口径（R59 / R63）：本机 **无 NVIDIA GPU**（`nvidia-smi` 不存在，Taichi 解析到 `Arch.x64`），
> 本文只读代码、不写任何 GPU 帧率 / 加速比 / 显存数字。任何收益必须用户在真实 GPU 上现场实测；
> 历史文档中被撤下的「10–15×」「8743 vs 452 MLUPS」类机器相关倍数不得复活
> （`docs/audit/core_docs_case_decoupling_2026-11-01.md`）。
> 分析绑 develop 分支当前工作树；读到的版本 Taichi 1.7.4（llvm 15.0.1），Python 3.12，Windows。

## 1 现状速写（LBM2D 热路径）

| 项 | 实测事实 | 来源 |
|---|---|---|
| 分布函数布局 | `f_comp[9]` = **9 个独立标量 field**（SoA），AB 另加 `F_comp[9]` 双缓冲；AOS 镜像 `f`/`F` 只在导出时 `sync_f_mirrors` 同步 | `src/LBM/LBM2D/_core.py:656-699`、`src/LBM/LBM2D/_flow.py:542-553` |
| 格点遍历 | `for i in ti.grouped(self._sparse_iter)`；dense 时 `_snode` 为 `ti.root.dense(ti.ij,(nx,ny))`（**由 Taichi 自动分块**），sparse 时 `pointer(nbx,nby).dense(blk,blk)`，`_sparse_blk=4`（每块 16 线程） | `src/LBM/common/_snode.py:43-57`、`_core.py:576-577` |
| AB 步 | `ab_step_fluid_bgk/mrt` 读 f_comp、碰撞、push 到 `F_comp[k][ip]` → `ab_macro_flow` 读 F_comp、算 ρ/u、**把 F_comp 拷回 f_comp** → BC → 标量后处理 | `_flow.py:333-427,449-540,555-592` |
| AA / ET 步 | 单数组原地 pull（`_fp_read_aa` / `_fp_read_et`）+ 原地 push（`#L0..L1`）；ET 成对 swap，省约一半流量；单缓冲 AA 的 NEE 半步延迟是 L01 的已知精度债 | `_flow.py:664-796,1000-1091`、CONTRIBUTING.md L01 |
| SLBM | 不存分布函数，只存 `rho`/`v`/`u_slbm`；`w_pull=min(5.98ν,0.95)`；`_slbm_sync_u` 是独立 kernel；ν_lu≲0.16 | `_flow.py:1228-1696` |
| 精度 | 默认 fp32（`use_f64_mrt=False`）；MRT 有 opt-in f64 路径 | `_core.py:750`、`_collision.py:300-363` |
| 步末同步 | `step()` 末尾 `ti.sync()` **每步一次**；runner 的循环里调用 `lb.step()` | `_evolution.py:193-223`、`src/LBM/run/runner.py:506,606,716` |
| 后端 | `basic.arch` 默认 `cpu`；`ti.init(arch=ti.gpu, offline_cache=ON, advanced_optimization=ON)`；无卡时 `ti.gpu` 可能解析到 vulkan（loader 会警告） | `src/LBM/config/_config_loader.py:220-254` |
| 已用优化 | `@ti.static` 分派碰撞模型/流送/BC（R11）；`ti.static(field)` 逐方向展开 9 个 field；`force()` 的可选通道靠 `ti.static` 编译期裁剪；已有 A/B/ET/SLBM 四条算法档 | `_flow.py:116-136,333-540`、`_collision.py` |

关键判断：**人们通常先想到的几条（SoA 改 AoS、atomic 共享内存、手写 warp shuffle）在本仓库
不是 free win**——SoA 对「所有线程同时读第 k 个方向」本来就是合并友好的；Taichi 1.7.4 不暴露
稳定的 shared-memory 生命周期管理；`ti.grouped` 的 lane↔x 映射没有契约保证。

### 1.1 CPU 现场读数（P0-a 探针已落地，仅 CPU 基线）

新增 `scripts/bench/lbm_step_perf_probe.py`（拒绝 GPU→CPU 静默回落、热闸、预热两臂、
JSON 留证）。同机同网格 128×64 / 30 步 / 8 步预热 / 3 次重复的 CPU 中位数（R67 预热两臂）：

| 流送 | MLUPS 中位数 | 区间 | 证据 |
|---|---|---|---|
| AB（双缓冲） | 0.27 | 0.26 – 1.16 | `tests/docs/experiments/lbm2d_step_perf_ab_128x64_2026-12-04.json` |
| AA（单缓冲） | 0.75 | 0.44 – 2.49 | `tests/docs/experiments/lbm2d_step_perf_aa_128x64_2026-12-04.json` |
| ET（原地 twist） | 1.96 | 1.03 – 2.69 | `tests/docs/experiments/lbm2d_step_perf_et_128x64_2026-12-04.json` |

口径限制（必须随读数引用）：本机 `Arch.x64`、**无 GPU**，三次重复区间跨度达 4×，说明
CPU 基线噪声大（机器有并发负载，`thermal.summary` 报 CPU load 46 %）。这些数字**只是
CPU 相对次序**（ET > AA > AB，与 2.3 的「AB 多一次 F→f 拷贝」方向一致），**不得**
当作 GPU 加速比、不得外推到显卡。真正判决要用同一脚本在真实 GPU 上 `--arch cuda`
现场取得，并写清显卡/温度/commit。

## 2 逐技术对照（用户清单 → 本仓库的实际机会）

### 2.1 算法层（收益最大，已有两条现成档）

- **SLBM**：本仓库最激进的算法优化，把 9 组分布函数砍成 3 个量。已在 2D 落地；
  但只覆盖 BGK、ν_lu≲0.16。真正的机会是 **扩展 SLBM 到 MRT / 放宽稳定性 / 迁到 3D**，
  而不是重写它。
- **ET**：单缓冲原地、约省一半带宽（结论来自 `docs/archive/dev-investigations/et-mrt-uncommitted-audit.md` §3.4，
  但原文性能数字已撤下，只留定性结论）。它适合「算力相对过剩、带宽受限」的 GPU。
- **AB**：带宽最贵（读 9 + 写 9 + 二次 9→9 拷贝 ≈ 36 次 field 访问/格/步），但数值最稳
  （MRT/BC 组合最全）。优化重点应放在**去掉那次 F→f 拷贝**（见 2.3）。
- **不要做**：把物理步拆成多 kernel 以「并行」——违反 R10；任何诊断不得改 kernel 语句序列（R34）。

### 2.2 通信（host↔device 与 kernel launch）

- **`ti.sync()` 每步一次**（`_evolution.py:223`）：这是当前最直接的 launch/同步开销来源，
  小网格上尤其明显（CONTRIBUTING.md `docs/design/ax_development_retrospective.md` 记载某小网格
  68 % 步时是 launch 开销）。**不能直接删**——CONTRIBUTING.md L12 明确 B 路径的 `ti.sync()` 是
  有意保留；`step()` 里温度/化学路径还会读设备标量 `t`（约 40 µs/次），runner 还可能逐步采样。
  可做的是**加 opt-in 开关**（默认保持现状），仅在同一批步全在设备侧、无逐步 host 读写时跳过。
- **每步多 kernel**：AB 有流体步 + 标量源步 + 固相 stream + macro 恢复 + BC + 标量 macro 等
  （`_evolution.py:255-311`）。这些之间有全局屏障（碰撞写邻格后才能恢复宏量），**不能盲目融合**；
  但 `sync_f_mirrors`、`_reset_inlet_density` 这类纯导出/小操作可以合并或按需触发。
- **`t_phys` host 读**：已按温度/化学/UpdateBCfunc 条件化（`_evolution.py:205`），纯流动步不读。无需改。

### 2.3 内存合并与带宽

- **SoA 保持**：`f_comp[k][i]` 在 2D dense leaf 里 x 最快，连续 i 的线程访问同一 field 的连续地址，
  合并良好；push 到 `F_comp[k][ip]` 时轴向方向是整行偏移、对角方向是行偏移，仍合并。
  **不要改成 AoS `ti.Vector.field(9)`**——那会让「每个线程取 9 个方向」变成 9 份跨线程错位访问。
- **AB 的 F→f 拷贝**（`_flow.py:568-569`）：每格多读 9 + 写 9，是 AB 相对 AA/ET 多出的那一半流量。
  真正的解法是 **双缓冲 ping-pong**：把 field 开成 `(2,9,nx,ny)`、步长末翻转设备侧 buffer 索引，
  读写都走 `buf`/`1-buf`，彻底删掉拷贝。代价是全部 kernel 的 field 引用都要改（现在大量用
  `ti.static(self.LBM.f_comp[k])` 展开 field 列表，运行时无法动态索引 Python 的 field list），
  **属于高收益 + 高改动风险的 P2**，必须先做位级 A/B。
- **晶格常量是 GPU 全局 field**：`e9`/`w9`/`e5`/`w5` 是 `ti.field`/`ti.Vector.field`，在
  `ab_step_fluid_bgk` 里 `e9[k].dot(u)`、`w9[k]` 每格每方向都读（`_flow.py:369-390`），
  虽然只有 9 个元素、会被 L1 缓存，但仍是全局 load。常量化的算术不变，但**实际改动面很大**：
  `git grep` 在 `src/LBM/LBM2D/` 命中数百处，且这些 field 通过 `ti.template()` 参数贯穿
  `_collision.py`、`_bchandler.py`、`_bchandler_scalar.py`、`_step_sources.py`、`_evolution.py`、
  `_scalarField.py`、`_thermal.py` 等模块的函数签名。改成 Python tuple 常量需同步改全部签名，
  故定为 **P2（高改动风险），不是 quick win**。注意 `e9` 是 i32、代码里有
  `ti.cast(lbm.e9[q], ti.f32)`（如 `_flow.py:1292`），常量化时保持同样的 cast 语义。
- **2D 速度用 3 分量 field**：`v`、`u_slbm`、`e9`、`ext_f` 都是 `ti.Vector.field(3)`，z 恒为 0，
  这些 field 的流量浪费约 1/3。改成 2 分量需动所有读 `v[i][0/1]` 的 kernel，且 R13 要求
  2D/3D/ax 同一角色一起评估——**P1/P2，不是 quick win**。

### 2.4 共享内存 / block 占用率

- Taichi 1.7.4 不提供稳定的共享内存显式管理；但 `ti.simt`（warp/subgroup 操作）在本环境的
  Taichi 里**存在**，可做 shuffle。问题：`ti.grouped` 不保证 lane↔x 对齐，9 点 stencil 用 shuffle
  换取邻格值的「lane 复用」没有正确性契约保证。**列为 P2 调研项**，不能直接改数值路径。
- **block 占用率**：默认的 dense SNode（`ti.root.dense(ti.ij,(nx,ny))`）由 Taichi 决定分块；
  sparse 路径的 `_sparse_blk=4`（4×4 = 16 线程/块）可调，但改成 8/16 会触发
  `_SPARSE_BAD_POINTER_COUNTS=(3,6,7)` 守卫（`src/LBM/common/_snode.py:17`）且改变稀疏激活粒度。
  **已落地的旋钮是 kernel 启动配置**：Taichi 1.7.4 的 `ti.loop_config(block_dim=N)` 在 kernel
  内部、紧挨 parallel for 处设置 CUDA 每块线程数（CPU 后端忽略）。见 §8。

### 2.5 单线程多元素 / 向量化访问

- Taichi 的 `ti.grouped` 把一次迭代绑定到一个格点，手写「一线程算 2/4 个格」需要显式 tile 循环，
  会把 R10 的单 kernel 契约复杂化。收益（摊薄常量加载、提高算术强度）在未实测前不能假定。
  **P2 调研**。
- 「向量化访问」在本仓库的正确形态是 SoA + `ti.static` 展开（已有），不是改 field 类型。

### 2.6 warp tiling

- 同上：需要 lane 与 x 对齐的硬保证，Taichi 的 struct-for 映射不提供。**P2 调研**，
  先用一个独立 microbenchmark（不碰求解器）验证 `ti.simt` 行为，再决定是否进入数值路径。

## 3 优先级与落地顺序（先 LBM2D）

| 优先级 | 动作 | 风险 | 验证方式 | 预期（不写具体倍数） |
|---|---|---|---|---|
| P0-a ✅ 已落地 | `scripts/bench/lbm_step_perf_probe.py`：arch 解析（拒绝静默回落）+ 整步 MLUPS + 热闸（R92）+ 预热两臂（R67）+ JSON 留证；CPU 基线见 §1.1 | 低 | 脚本自身在 CPU 跑出可解析读数；ruff / doc-links / 模块头门全绿 | 已给出可否证的 CPU 基线；GPU 基线待用户现场跑 |
| P0-b | 把 AB 的 F→f 拷贝做成一个可关闭的 opt-in 探针（先只测量拷贝占比，不改数值路径） | 低 | 探针计时 + 位级 A/B | 量化 2.3 里那 18 次访问/格的真实占比 |
| P1-a ✅ 已落地 | kernel 启动 `block_dim` opt-in 旋钮（环境变量，默认 0 = Taichi 自适应），见 §8 | 低 | CPU 位级 A/B 门（两臂 hashes 相同 + 梯度活性）| 让真实 GPU 现场可扫 64/128/256 的占用率 |
| P1-a' | sparse `_sparse_blk` 做成 opt-in 配置（默认 4），A/B 4/8/16 | 中 | sparse 守卫 + 稀疏/稠密一致性门 | 提高稀疏块占用率 |
| P1-b | 2D 速度 field 3→2 分量 | 中高 | R13 三格式角色矩阵核对 + 位级 A/B | 减少约 1/3 速度场流量 |
| P1-c | 可选跳过步末 `ti.sync()`（默认保持现状） | 中 | 明确危险场景文档 + 逐步采样/checkpoint 门 | 减少同步开销 |
| P2-a | AB ping-pong 双缓冲，删 F→f 拷贝 | 高 | 位级 A/B + 全部 AB 门 + slow 道 | AB 流量明显下降 |
| P2-b | SLBM 扩 MRT / 迁 3D-ax；ET 的 BC 精度修复 | 高 | 对应格式 slow 门 | 算法层面降带宽 |
| P2-c | warp shuffle / 单线程多元素 microbenchmark | 调研 | 独立探针，不碰数值路径 | 只在证明映射可靠后进入路径 |

## 4 扩展到 3D / ax（R13 同一角色一起看）

- **3D**：`_flow.py` 同构的 SoA 9/19 方向场、`ab_macro_flow` 同构的 F→f 拷贝、
  `e9/w9` 同构的 GPU field；但 3D 无 SLBM（只有 2D 与 ax 有）。晶格常量化与 AB ping-pong
  可直接平移；3→2 分量不适用（3D 本来就 3 分量）。
- **ax**：`src/LBM/LBM_ax/_flow.py` 存 `G=r·f`（strict Guo 2009），有 `_slbm.py`；
  其速度/分布布局与 2D 不同，晶格常量化思路适用，ping-pong 需按 G 的布局单独设计。
- R13：任何一条修改若只落一处，必须在分析里写明「为什么只改一处」，并在
  `scripts/experiments/extract_kernel_formulas.py census|shapes` 的角色×格式矩阵里核对。

## 5 验证纪律（写进每个提交的验收项）

1. 本机只能做 **CPU 位级 A/B**（隔离树 `git archive <ref> src`，R69）与数值门；不得把 CPU 读数
   写成 GPU 结论（R59）。
2. GPU 读数须由用户在真实 GPU 上现场跑基准脚本取得，报告写清 arch、显卡、温度（R92）、
   网格、道次、commit、收集/通过数。
3. 改内核必须跑：`make lint`、`make test-fast`、对应 `tests/flow` 门、相关 slow 门、
   三格式一致性（`extract_kernel_formulas.py shapes`），以及 R12 的门
   `tests/misc/test_no_shadowed_definitions.py`。
4. 诊断不得进入 kernel（R34）；基准脚本不得改变求解器语句序列。

## 6 明确不做

- 不把 SoA 改成 AoS；不用 atomic 建共享内存 stencil；不在未证明 lane 映射前用 warp shuffle。
- 不删 `ti.sync()` 默认行为（CONTRIBUTING.md L12）；不拆物理步为多 kernel（R10）。
- 不复活被撤下的机器相关性能倍数；不在无 GPU 的机器上写 GPU 加速比。

## 7 引用的源码位置（相对仓根）

- `src/LBM/LBM2D/_flow.py:333-427,449-540,555-592,664-796,1000-1091,1228-1696`
- `src/LBM/LBM2D/_core.py:576-577,656-699,750`
- `src/LBM/LBM2D/_collision.py:300-363`
- `src/LBM/LBM2D/_evolution.py:193-223,255-311`
- `src/LBM/common/_snode.py:14-17,43-57`
- `src/LBM/config/_config_loader.py:220-254`
- `src/LBM/run/runner.py:506,606,716`
- `scripts/bench/taichi_launch_cost.py`

## 8 已落地：GPU 线程块大小 opt-in 旋钮（LBM2D 优先）

- **实现**：`src/LBM/util/gpu_block_config.py` 从环境变量 `LBM_GPU_BLOCK_DIM` 读整数
  （默认 0 = Taichi 自适应；非 0 必须落在 [1,1024]，否则响亮 ValueError，R16）。
  `src/LBM/LBM2D/_flow.py` 的 `ab_step_fluid_bgk` / `ab_step_fluid_mrt` / `ab_macro_flow` /
  `_slbm_step_bgk` / `_slbm_step_mrt` 与 `src/LBM/LBM2D/_evolution.py` 的四个
  `aa_step_*` / `et_step_*` kernel 在 parallel for 前加
  `if ti.static(GPU_BLOCK_DIM > 0): ti.loop_config(block_dim=GPU_BLOCK_DIM)`。
  默认 0 时该分支编译期消失，**算术与语句序列不变**（R34），CPU/GPU 默认行为零变化。
- **为什么只落 2D**：用户明确「优先在 lbm2d 上做，然后再拓展」（m00002）。这是启动配置、
  不涉及物理公式，`extract_kernel_formulas.py census|shapes` 的角色×格式矩阵不受影响；
  3D/ax 的同构 kernel 将在同一旋钮下平移，届时按 R13 一起核对（可视为 R13 允许的
  「显式登记为什么只改一处」）。
- **门**：`scripts/experiments/lbm2d_block_dim_bitwise_ab.py`（R69/R70）——两个独立进程分别
  跑 `LBM_GPU_BLOCK_DIM=0/64`，对 `rho`/`v`/`f_comp[0..8]` 共 11 个场做 SHA-256 逐位比对，
  并断言两臂峰值速度非零且全有限（防「两臂都没跑」的空命题）。
  实测 `verdict=PASS commit=eace7aca3 hashes=fcdc97a9038e…（两臂相同）peaks≈0.0304`，
  证据 `tests/docs/experiments/lbm2d_block_dim_bitwise_ab_20261204.json`。
- **GPU 收益未测**：本机 `Arch.x64` 无 GPU，`block_dim` 只影响 CUDA 启动。真实收益须用
  `lbm_step_perf_probe.py --arch cuda` 在显卡上扫 0/64/128/256 现场取得；不得从 CPU 读数外推。
- **新文件**：`src/LBM/util/gpu_block_config.py`、`scripts/experiments/lbm2d_block_dim_bitwise_ab.py`、
  上述证据 JSON；ruff / 语法 / 模块头 / doc-links 四门全绿。

## 9 验证读数与 3D/ax 平移状态（2026-12-04）

- **针对性测试（已跑完并留证）**：`tests/flow/test_lbm2d_et.py -m slow`（5 passed / 148.60 s，
  覆盖被改的 AA/ET 步 kernel）与 `tests/flow/test_lbm2d_conservation_gates.py -m 'not slow or slow'`
  （4 passed / 317.06 s，覆盖 AB/AA 质量动量能量守恒）。证据
  `tests/docs/experiments/lbm2d_block_dim_test_evidence_2026-12-04.json`（commit 58e43e94d）。
- **未完成的验证**：`make test-fast` 与 `make test-slow` 全量在本轮因多进程并发负载跑过 30 min
  未完而被取消，**不是红灯**，不得写成「全量绿」；下一轮在独占机器上补跑。
- **3D/ax 平移暂缓**：`src/LBM/LBM3D/_evolution.py` 与
  `tests/flow/test_lbm3d_pyrolysis_front_gates.py` 在本轮有他人未提交改动（`git status` 可见），
  且 3D 的 `ab_step_fluid` 把 parallel for 藏在 `@ti.func _ab_fluid_collide_stream` 里，
  `ti.loop_config` 的落点与格式专属位级门都需要单独设计；为避免与并发改动混在一起，本轮不改
  3D/ax 代码。旋钮与门的函数形态已就绪，平移时按 R13 同核对、按同一 A/B 模板补格式专属门。

## 10 3D/ax 平移（已落地，2026-12-04 晚）

- **ax**：`src/LBM/LBM_ax/_flow.py` 的 `ab_step_fluid`（主 AB 碰撞流送）与
  `src/LBM/LBM_ax/_evolution.py` 的 `swap_flow_and_scalar_G`（AB 的 G→g 拷贝）各加
  `ti.static` + `ti.loop_config(block_dim=GPU_BLOCK_DIM)`。
- **3D**：`src/LBM/LBM3D/_slbm.py` 的 `_snap_macro_pre_kernel` 与 `_step_bgk_kernel`
  （SLBM 无分布格式的两条主 kernel）同样加旋钮。**只落 SLBM 两核**：`src/LBM/LBM3D/_evolution.py`
  仍有他人未提交改动，且 AB/AA 的 parallel for 藏在 `@ti.func` 里，落点需单独设计，本轮不碰；
  这是 R13 允许的显式登记（只改一处并写明原因）。
- **格式专属位级门（均 PASS，R69/R70）**：
  - `scripts/experiments/lbm_ax_block_dim_bitwise_ab.py`：16×16、6 步、定向 z 入口驱动
    （`set_v_BC_value(2,[0,0.01,0])`；仅种子 `v` 在 ax 是死臂——每步从 G 恢复 v，读数 9.5e-8
    被 R70 拦下），比对 `rho`/`v`/`G_comp`，峰值 0.0028446。
    证据 `tests/docs/experiments/lbm_ax_block_dim_bitwise_ab_20261204.json`。
  - `scripts/experiments/lbm3d_block_dim_bitwise_ab.py`：12³、6 步、种子 3D 速度梯度，
    比对 `rho`/`v`/`slbm._rho_pre`/`slbm._v_pre`，峰值 0.0135586。
    证据 `tests/docs/experiments/lbm3d_slbm_block_dim_bitwise_ab_20261204.json`。
- 三格式门同模板：两臂 SHA-256 完全相同；在最终提交 `775923f28` 上重跑均
  `verdict=PASS`（2D `fcdc97a9038e…` / ax `e39aceb6bba8…` / 3D `71e042fb7e60…`）。
  CPU 后端只证明**算术不变**，不是 GPU 加速证据。
- 静态门绿：`check_syntax.py`、ruff（5 个改动/新文件）、
  `module_role_inventory.py --check`、`check_doc_links.py`、
  `extract_kernel_formulas.py shapes`。
- 数值门：`tests/axisym/test_ax_format_hygiene.py` 43 passed（126.41 s）、
  3D `test_bc_model_compiles_and_steps[NEE]` 1 passed（20.25 s），证据
  `tests/docs/experiments/block_dim_port_test_evidence_2026-12-04.json`（commit 64d090faa）。
  全量 `make test-fast`/`make test-slow` 仍未跑完，不写成绿。

## 11 真实 GPU 现场实测口径（2026-12-04，协议已落地，待有显卡机器执行）

- `scripts/bench/lbm_block_dim_sweep.py` 是**单次现场测量**的编排器：每个
  `LBM_GPU_BLOCK_DIM` 一个独立子进程臂（旋钮在 import 时读取，不可进程内切换），
  逐臂调 `scripts/bench/lbm_step_perf_probe.py --arch cuda`，汇总原始 MLUPS 中位数与
  温度/后端 provenance；若解析后端不是 CUDA/GPU，判定 `CPU_ONLY_NOT_GPU_EVIDENCE`，
  绝不把 CPU 读数写成 GPU 加速（R59）。
- 现场命令（在独占显卡、驱动就绪的机器上，按 R92 先过温度闸）：
  `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 TI_CPU_MULTI_THREAD=0 .venv/Scripts/python.exe -X utf8 scripts/bench/lbm_block_dim_sweep.py --arch cuda --nx 256 --ny 64 --streaming ab --steps 200 --warmup 50 --repeats 3 --block-dims 0,32,64,128,256 --out tests/docs/experiments/lbm2d_block_dim_gpu_sweep_<日期>.json`
- 报告须写清：显卡型号/驱动、Taichi 版本、arch 解析值、温度（每臂）、
  网格/commit/格式/预热与重复数、每臂 MLUPS median[min..max]；
  判据用中位数并看区间重叠，不看单次峰值。温度 WARN/BLOCK 即停，冷却后分段补测。
- 本机的 CPU 冒烟（`--arch cpu --nx 32 --ny 16 --steps 5 --warmup 2 --repeats 1
  --block-dims 0,64`）仅验证编排器能跑通：`verdict=CPU_ONLY_NOT_GPU_EVIDENCE arms=2/2`
  （MLUPS 0.21 / 0.12，thermal=WARN），**不构成任何 GPU 结论**。
- 静态门绿：ruff / 语法 / doc-links 对新脚本全过。
- 本轮补充：`lbm_block_dim_sweep.py` 增加 `--sync-interval`（透传
  `LBM_STEP_SYNC_INTERVAL`），因此同一编排器可分别跑「每步同步 / 不同步」两组现场读数。

## 12 每步同步节奏旋钮（2026-12-04，LBM2D 已落地）

- 新 `src/LBM/util/sync_policy.py`：`LBM_STEP_SYNC_INTERVAL` 默认 1（保持历史的每步
  `ti.sync()`，L12 不作废），N>1 每 N 步同步一次，0 = 完全不同步（调用方读场前自行同步）；
  超出 0..100000 响亮失败（R16）。`StepSyncTicker` 只影响主机等待节奏，不改算术。
- `src/LBM/LBM2D/_evolution.py:step()` 把无条件的 `ti.sync()` 换成
  `if StepSyncTicker.due(STEP_SYNC_INTERVAL): ti.sync()`。温度/化学本就在步首读 device
  标量（隐式同步），因此该旋钮主要作用于纯流动长跑；3D/ax 未动，按 R13 显式登记。
- **位级门**：`scripts/experiments/lbm2d_step_sync_bitwise_ab.py` 两臂
  `LBM_STEP_SYNC_INTERVAL=1/0`，64×32、12 步，逐位比对 11 个场；
  `verdict=PASS commit=c27c1655e hashes=fcdc97a9038e…（两臂相同）peaks≈0.0304`。
  证据 `tests/docs/experiments/lbm2d_step_sync_bitwise_ab_20261204.json`。
- **GPU 现场口径**：同一 sweep 跑两遍
  `--sync-interval 1` 与 `--sync-interval 0`，其余参数一致（256×64、200 步、50 预热、
  3 重复），报告写清 arch/温度/显卡/commit；只比较中位数与区间重叠，禁止从 CPU 外推。
  CPU 后端只证明算术不变。
- **风险边界**：不同步时步与步之间不要有未同步的主机侧场读取；runner 的 `to_numpy`、
  VTK 写出等路径自身会同步。默认 1 保持原行为，现场若出现异常立刻回退默认值。
- **数值验证**：`LBM_STEP_SYNC_INTERVAL=0` 下
  `tests/flow/test_lbm2d_conservation_gates.py -m 'not slow or slow'` → 4 passed
  （34.84 s，3 条既存 D_lu 地板告警）。证据
  `tests/docs/experiments/lbm2d_sync0_gate_evidence_2026-12-04.json`（commit d86f97a25）。

## 13 ax SLBM 去掉重复设备栅障（2026-12-04）

- `src/LBM/LBM_ax/_evolution.py::_step_slbm` 在 SLBM 步后已有 `ti.sync()`，若温度/化学
  激活，标量源步后又同步一次；紧随其后的第三次 `ti.sync()` 与两者背靠背、中间无 kernel
  也无主机侧读场，只是每步多一次全设备栅障。已删除，注释写明理由（R34：不改 kernel 语句，
  只改主机端重复栅障）。
- **门**：ax 位级 A/B 门在 `282502bc5` 重跑 `verdict=PASS`，两臂
  `rho/v/G_comp` 哈希仍为 `e39aceb6bba8…`（与改前完全相同），峰值 0.0028446；
  证据 `tests/docs/experiments/lbm_ax_block_dim_bitwise_ab_20261204.json` 已重绑。
- **数值门**：`tests/axisym/test_ax_format_hygiene.py -m 'not slow or slow'` →
  43 passed（183.06 s，commit 282502bc5）。证据
  `tests/docs/experiments/lbm_ax_sync_removal_test_evidence_2026-12-04.json`。
- CPU 后端只证明算术与场不变；GPU 上省下的栅障耗时须按 §11 协议现场测，不外推。

## 14 3D AB/AA block_dim 旋钮（2026-12-04）

- 用户要求「先 LBM2D 再拓展」，此前 3D 只覆盖了 `_slbm.py`。本轮把
  `LBM_GPU_BLOCK_DIM` 接到 `src/LBM/LBM3D/_evolution.py` 的 6 个并行循环入口：
  `aa_step_flow`、`aa_step_scalar`、`_ab_fluid_collide_stream`、`step_ab_solid_stream`、
  `_ab_macro_flow_sparse`、`slbm_scalar_collide_stream`。全部沿用
  `if ti.static(GPU_BLOCK_DIM > 0): ti.loop_config(block_dim=GPU_BLOCK_DIM)`，
  默认 0 时编译期消失，算术与 R13 的角色×格式公式矩阵不变。
- 注意：本轮工作树上另有其他会话的未提交改动（`src/LBM/LBM3D/_evolution.py`
  中一行 `uv = u_local.dot(u_local)`、`tests/flow/test_lbm3d_pyrolysis_front_gates.py`
  -7 行）。提交时先把那一行从暂存区剥离，提交后原样恢复，未提交状态保持原样；
  位级门在 `git worktree add --detach d9e08491c` 的隔离树上重跑并绑定该 commit，
  避免把别人的改动算进本优化。
- `scripts/experiments/lbm3d_block_dim_bitwise_ab.py` 扩展 `--streaming {slbm,ab,aa}`：
  SLBM 比 4 场、AB 比 `rho/v/f_comp[19]/F_comp[19]` 共 40 场、AA 比 21 场；
  AB/AA 在第二遍前对 `f_comp[0]` 注入密度梯度（只播种 `v` 会在第一步被宏量恢复抹掉 →
  NO TEETH），活性判据为 `peak_u≥1e-4 或 rho_dev≥1e-3` 且全有限。
- **门**（隔离树，commit `d9e08491c`，`n=12`、6 步）：
  SLBM `71e042fb7e60…`、AB `e5c049085b27…`、AA `764bab0f8c65…`，三格式两臂
  逐位相同、`verdict=PASS`。证据 `tests/docs/experiments/lbm3d_{slbm,ab,aa}_block_dim_bitwise_ab_20261204.json`。
- **编译冒烟**：`LBM_GPU_BLOCK_DIM=64` 下 AB/AA/SLBM 三格式各跑 1 步均 OK（CPU 后端）。
- **编译冒烟证据**：`LBM_GPU_BLOCK_DIM=64` 下 3D NEE BC 单测 1 passed（128.88 s）；
  `tests/docs/experiments/lbm3d_block_dim64_smoke_2026-12-04.json`。
- **整条快道的负面教训**：裸 `pytest -q -m 'not slow'` 跑到一半以 0xC0000005
  （Taichi kernel launch access violation，CONTRIBUTING.md R60 已记录）崩溃，退出码
  `-1073741819`，日志末尾出现一个 `F` 但未得到测试判决；不是绿也不是红，
  不得引用。改用 `scripts/run_tests_serialized.py -m 'not slow' -j 1` 重跑到
  58/552 个模块（约 45 min，`_tmp/fast_serialized.log`）后主动取消：它在 3D
  block_dim 提交之前启动、测的是旧树，且按此速度无法在本轮收口；因此**没有整条
  快道的绿/红判决**。已改测针对性门：三格式位级 A/B、守恒门、格式门、BC 冒烟，
  详见 §8–§14。
- **限制**：GPU 上的收益仍须按 §11 协议现场测；本机无 GPU，任何加速数字不得外推。
  三种格式统一默认 0，现场可对不同格式分别扫 block_dim。

## 15 3D step-sync 间隔旋钮（2026-12-05）

- `src/LBM/LBM3D/_evolution.py::step()` 尾部唯一的 `ti.sync()` 改为
  `if StepSyncTicker.due(STEP_SYNC_INTERVAL): ti.sync()`，沿用 LBM2D 的
  `src/LBM/util/sync_policy.py`（默认 1 = 历史每步同步，0 = 不同步，N>1 每 N 步）。
  只改主机端等待节奏，不动 kernel 语句或启动顺序（R34）；ax 的重复栅障已在 §13 处理。
- 同一文件里其他会话的未提交改动（一行 `uv = u_local.dot(u_local)`）先从暂存区剥离，
  提交 `a97cc1a89 perf(lbm3d): opt-in step sync interval with bitwise A/B gate` 后原样恢复；
  `git diff` 复核仍只有那一行，未误提交。
- `scripts/experiments/lbm3d_step_sync_bitwise_ab.py`：两臂
  `LBM_STEP_SYNC_INTERVAL=1/0`，`--streaming slbm/ab/aa`，逐位比对 rho/v/分布函数
  （SLBM 4 场、AB 40 场、AA 21 场），R70 活性判据同 §14。
- **门**（隔离树 commit `a97cc1a89`，n=10、5 步）：SLBM `b73d5b3f85fa…`、
  AB `1ce4a9c0bfcc…`、AA `f28a228cbe16…`，三格式两臂逐位相同、`verdict=PASS`。
  证据 `tests/docs/experiments/lbm3d_{slbm,ab,aa}_step_sync_bitwise_ab_20261205.json`。
  ruff / syntax / doc-links 全绿。
- **数值门**：`LBM_STEP_SYNC_INTERVAL=0` 下
  `tests/flow/test_lbm3d_conservation_gates.py -m 'not slow or slow'` →
  12 passed（1230.69 s，commit a97cc1a89）。证据
  `tests/docs/experiments/lbm3d_sync0_conservation_2026-12-05.json`。
- **现场口径**：`lbm_block_dim_sweep.py --sync-interval 1` 与 `0` 两次 sweep 也适用于
  3D（旋钮只依赖环境变量）；GPU 上的收益仍须用户现场测，本机不外推。

## 16 现场测量工具覆盖三格式（2026-12-05）

- `scripts/bench/lbm_step_perf_probe.py` 增加 `--format {2d,3d,ax}` / `--nz` /
  `--seed-gradient`。3D 用 `LBM3DSolver(X=nx·dx,Y=ny·dx,Z=nz·dx,dx=dt=1e-3)`；
  ax 用 `LBM2DAxialSolver(Lx=nx·dx,Ly=ny·dx,nz=ny,...)` 并按位级门的 R70 教训设置
  `BC_FLOW` 驱动（否则 ax 的 v 每步由 G 恢复，空场计时无意义）。ET 只 2D 有。
- 计时之后的 `to_numpy()` 记录 `liveness.peak_u/rho_dev/finite`（R67：同步点不污染墙钟）。
  JSON 增加 `format` / `seed_gradient` / `liveness` / `grid.nz`；默认 `--format 2d`、
  不播种，历史 2D 读数的口径不变。
- `scripts/bench/lbm_block_dim_sweep.py` 透传 `--format/--nz/--seed-gradient`，
  报告里写明 format/grid/seed_gradient，verdict 仍只在解析到真实的
  CUDA/GPU/Vulkan 后端时才为 `GPU_ONSITE_EVIDENCE`。
- **CPU 冒烟**（16³、3 步、1 预热、1 重复、播种、block_dim 0/64）：三格式探针
  peak_u 分别为 0.0280 / 0.0298 / 0.0100、全 finite；三格式 sweep 均
  `verdict=CPU_ONLY_NOT_GPU_EVIDENCE arms=2/2`。ruff / syntax / 模块头门全绿。
- **用户现场命令**（有 GPU 的机器，每格式各跑一次；R92 先看热闸）：
  ```
  .venv/Scripts/python.exe -X utf8 scripts/bench/lbm_block_dim_sweep.py --format 2d --arch cuda --nx 256 --ny 64 --streaming ab --seed-gradient --block-dims 0,32,64,128,256 --sync-interval 1 --out tests/docs/experiments/lbm2d_gpu_block_dim_sweep.json
  .venv/Scripts/python.exe -X utf8 scripts/bench/lbm_block_dim_sweep.py --format 3d --arch cuda --nx 48 --ny 48 --nz 48 --streaming ab --seed-gradient --block-dims 0,32,64,128 --out tests/docs/experiments/lbm3d_gpu_block_dim_sweep.json
  .venv/Scripts/python.exe -X utf8 scripts/bench/lbm_block_dim_sweep.py --format ax --arch cuda --nx 48 --ny 48 --streaming ab --seed-gradient --block-dims 0,32,64,128 --out tests/docs/experiments/lbm_ax_gpu_block_dim_sweep.json
  ```
  再以 `--sync-interval 0` 重复同一组命令，比较中位数与区间是否重叠；任何结论必须
  连同 JSON 里的 arch/温度/显存/机器/commit 一起引用，禁止从本机 CPU 外推。

## 17 交付前门禁总账（2026-12-05，commit 9aaa836c6）

- 已落地优化与门（每个都同时有 CPU 位级 A/B 与定向数值门）：

| 优化 | 格式 | 位级门（两臂同哈希） | 数值门 |
|---|---|---|---|
| `LBM_GPU_BLOCK_DIM` opt-in | 2D/ax/3D SLBM/AB/AA | 9 份 `*_bitwise_ab_*.json` 全部 PASS，统一绑定 `9aaa836c6` | ET 5 passed、2D 守恒 4 passed、ax 格式 43 passed、3D NEE smoke 1 passed |
| `LBM_STEP_SYNC_INTERVAL` opt-in | 2D/3D SLBM/AB/AA | 4 份 step-sync 位级门 PASS，绑定 `9aaa836c6` | `sync=0` 下 2D 守恒 4 passed、3D 守恒 12 passed |
| ax SLBM 重复设备栅障删除 | ax | ax 位级门哈希 `e39aceb6bba8…` 改前改后相同 | ax 格式 43 passed（183.06 s） |
| 现场测量工具（探针+sweep） | 2D/3D/ax | 不适用（只读计时，不改内核） | 三格式 CPU 冒烟 peak_u 全非零且 finite |

- 门禁脚本 `scripts/experiments/gpu_optimization_gate_audit.py`：按固定清单核对 9 份位级证据
  （PASS / 同哈希 / 有界 commit / R70 活性）与 6 份数值证据（exit 0、正的 passed 计数）。
  实测 `verdict=PASS files=15 bitwise=9 numeric=6`；变异测试（把一份 verdict 改成 FAIL）
  exit 1、`--expect-numeric 7` 报 `NO TEETH` exit 1，门有牙（R62）。
- 全部 9 份位级证据在隔离树 `9aaa836c6` 上重跑并重绑，提交前后 `git diff` 复核：另一会话
  的未提交改动（`src/LBM/LBM3D/_evolution.py` +1 行、`tests/flow/test_lbm3d_pyrolysis_front_gates.py` -7）
  从未被暂存或覆盖。`block_dim_port_test_evidence_2026-12-04.json` 中「3D AB/AA 未平移」
  是当日历史状态，已加 `errata_2026_12_05` 指向 commit `d9e08491c` 与 §14。
- **未收口项**：本机无 GPU，§16 的三格式现场 sweep 尚未执行；完整测试套件无整体判决
  （串行套件在陈旧树上跑到 58/552 被取消，裸 pytest 0xC0000005）。GPU 收益只能由用户在
  真实显卡上按 §16 命令回填 JSON 后确认，任何 CPU 读数都不是加速比证据（R59）。
