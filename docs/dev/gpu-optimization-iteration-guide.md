# GPU 优化迭代指南

> 本文件是**现行做法**：已落地的优化旋钮、现场测量协议、门禁与后续 GPU 平台的迭代路线。
> 历史分析、逐项证据与一次性读数是带日期的报告，见
> [../tests/docs/experiments/lbm2d_gpu_optimization_analysis_2026-12-04.md](../tests/docs/experiments/lbm2d_gpu_optimization_analysis_2026-12-04.md)
> 与 [../tests/docs/experiments/lbm_cpu_optimization_notes_2026-12-05.md](../tests/docs/experiments/lbm_cpu_optimization_notes_2026-12-05.md)；
> 本文件只给做法，不重述历史叙事（R72）。

## 1 范围与底线

- 目标：把 LBM2D → 3D / ax 的性能迭代变成**可复现的旋钮 + 工具 + 门**，不把一次性读数固化成结论。
- **本机没有 NVIDIA GPU**。所有已入库的性能 JSON 都是 `arch=Arch.x64` 的 CPU 读数，
  只能证明工具跑通、算术未变，**不能**据此宣称 GPU 加速比（R59）。
- 代码与位级证据绑定 commit `3e6c95332`（远程 `origin/develop` 已并入，合并点 `a8d39bd6b`）；
  本指南的后续文档提交不改内核与工具。改动内核后必须重跑 §5 的门并重绑 commit。
- 所有旋钮默认保持**历史行为**（`0` = Taichi 自适应 / 每步同步），不静默改默认值（R16/R55）。

## 2 已落地的旋钮（易用性）

两个旋钮都是**环境变量，进程启动时读取一次**，必须在 Python 启动前设置；合法范围外响亮报错。

| 旋钮 | 模块 | 取值 | 作用 |
|---|---|---|---|
| `LBM_GPU_BLOCK_DIM` | `src/LBM/util/gpu_block_config.py` | `0`（默认，Taichi 自适应）或 `1..1024` | 在 2D/ax/3D 主循环前 `ti.loop_config(block_dim=N)`；CPU 上 Taichi 会忽略该参数 |
| `LBM_STEP_SYNC_INTERVAL` | `src/LBM/util/sync_policy.py` | `1`（默认，每步同步）、`2..100000`（每 N 步）、`0`（不同步，仅限能保证外部同步的场景） | 控制 2D/3D `step()` 里的 `ti.sync()` 频率；每求解器独立计数 |

- 2D 接线：`src/LBM/LBM2D/_core.py` 持有 `self._step_sync_ticker`，`src/LBM/LBM2D/_evolution.py` 的 `step()` 调用 `self._step_sync_ticker.due(STEP_SYNC_INTERVAL)`。
  3D 同构（`src/LBM/LBM3D/_core.py` / `src/LBM/LBM3D/_evolution.py`）。
  **不要**把 ticker 退回模块级全局变量：多求解器交替步进会互相挪动同步节奏
  （已由 `scripts/experiments/lbm_step_sync_per_solver_gate.py` 钉住，commit `3e6c95332`）。
- ax 没有该旋钮：ax 在步进编排里本就少一次尾部设备栅障，见
  [../tests/docs/experiments/lbm2d_gpu_optimization_analysis_2026-12-04.md](../tests/docs/experiments/lbm2d_gpu_optimization_analysis_2026-12-04.md) §13。
- 温度/化学算例在步首读设备标量，本身已是一次隐式同步；`sync_interval>1` 主要面向纯流动长腿。
- 内核里的 `@ti.func` 全部保持内联进单个 `@ti.kernel`（R10/R12）；旋钮只改启动配置，不改算术。

PowerShell 示例（不要用 `uv run`，见 CONTRIBUTING.md §2）：

```powershell
$env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'; $env:VECLIB_MAXIMUM_THREADS='1'
$env:LBM_GPU_BLOCK_DIM='64'; $env:LBM_STEP_SYNC_INTERVAL='4'
& '.\.venv\Scripts\python.exe' -X utf8 -m lbm -c configs/my_case.yaml
```

## 3 现场测量工具（高效性）

| 工具 | 用途 |
|---|---|
| `scripts/bench/lbm_step_perf_probe.py` | 单臂性能探针；`--format {2d,3d,ax}`、`--arch`、`--nx/--ny/--nz`、`--streaming {ab,aa,et,slbm}`、`--seed-gradient`、`--steps`、`--warmup`、`--repeats`、`--out` |
| `scripts/bench/lbm_block_dim_sweep.py` | 多臂 sweep；每臂独立子进程（旋钮在 import 时读），参数同上，另有 `--block-dims`（默认 `0,32,64,128,256`）、`--sync-interval`、`--arm-timeout` |
| `scripts/experiments/gpu_optimization_gate_audit.py` | 汇总核对 9 份位级门 + 6 份数值门，自带 `NO TEETH` 与变异测试 |

探针会：拒绝静默 GPU→CPU 回退、先过热闸（R92）、预热后再计时、写 JSON（含后端/热状态/读数区间），
并在 `--seed-gradient` 时检查速度梯度活性（R70）。`thermal=WARN` 不阻断，但读数要带上温度与机器信息。

## 4 GPU 平台迭代协议（后续照此执行）

在**有显卡且过温度闸**的机器上，按下面顺序做，每步都落盘 JSON，不口头报数：

1. **默认基线**（三格式各一次）：
   ```powershell
   & '.\.venv\Scripts\python.exe' -X utf8 scripts/bench/lbm_block_dim_sweep.py --format 2d --arch cuda --nx 256 --ny 64 --streaming ab --seed-gradient --steps 200 --warmup 50 --repeats 3 --block-dims 0 --out tests/docs/experiments/gpu_baseline_2d_<机器>_<日期>.json
   ```
   把 `2d` 换成 `3d`（加 `--nz`）或 `ax` 即为另外两格式。
2. **block_dim sweep**：`--block-dims 0,32,64,128,256`，其余不变；只接受
   `verdict=GPU_ONSITE_EVIDENCE`（后端必须解析成 cuda/gpu/vulkan）。`CPU_ONLY_NOT_GPU_EVIDENCE` 归档但不作结论。
3. **固定胜出 block_dim 后扫同步节奏**：分别 `--sync-interval 1,4,0`；`0` 只用于能证明有外部同步的编排，
   不作为新默认值。与温度/化学耦合的算例要另起一组，不能与纯流动混报。
4. **流送格式对照**：同一机器、同一网格，对 `ab`/`aa`/`et`/`slbm` 各跑一组。
   已知算术代价：AB 每步额外一次 F→f 拷贝；AA/ET 单缓冲、约一半访存；SLBM 不存分布函数（细节见报告 §2）。
   AA 的 NEE 壁面时序偏差见 CONTRIBUTING.md L01，精度敏感判据不要只看 MLUPS。
5. **回归**：任何被改格式跑 §5 的位级门 + 相关数值门；同一改动在 2D/3D/ax 的相同角色都要覆盖或在报告里显式登记只改一处的原因（R13）。

读数写法：后端（含驱动/卡名）、网格、格式、步数/预热/重复数、`mlups_median/min/max`、温度与 commit 一起写进报告；
跨机或多进程要声明串行化（R07/R92）。**禁止**把 CPU 数字乘系数外推成 GPU 数字。

### 4.1 已完成的现场读数（2026-12-05，RTX 4060 Laptop 8 GB / 驱动 591.86 / Taichi 1.7.4）

| 项 | 网格 | 读数 | 证据 |
|---|---|---|---|
| 2D AB block_dim sweep | 1024×512 | 0/64/128/256 → 282.4/310.5/264.8/316.0 MLUPS | `gpu_onsite_2d_1024x512_ab_block_dim_sweep_2026-12-05.json` |
| 2D AB block_dim sweep（2026-12-07 复测） | 1024×512 | 0/256/512/1024 → **385.1/399.0/438.1/446.6** MLUPS | `gpu_block_dim_sweep_2d_ab_1024x512_2026-12-07.json` |
| 2D AB 逐核 block_dim（2026-12-07） | 1024×512 | collide+stream：0→0.832、256→0.781、512→0.650、**1024→0.635 ms**；macro：**0→0.363**、1024→0.413 ms | `gpu_kernel_profile_2d_ab_blockdim_{0,256,512,1024}_2026-12-07.json` |
| 2D AB + ping-pong（`LBM_AB_PINGPONG=1`, block_dim 1024） | 1024×512 | 440.9 → **533.8 MLUPS（1.21×）** | `2d_step_perf_20261207_210957.json` |
| 2D AB 内核剖析 | 1024×512 | 1.595 ms/step；`ab_step_fluid_bgk` 49.8 %、`ab_macro_flow` 24.4 %、**`sync_macro_from_f` 20.1 %** | `gpu_onsite_2d_1024x512_ab_kernel_profile_2026-12-05.json` |
| `sync_macro_from_f` 面扫 A/B（2D AB） | 1024×512 | 284.73 → 337.44 MLUPS，**1.185×**（复跑 1.197×） | `gpu_onsite_2d_sync_macro_boundary_ab_2026-12-05.json` |
| `sync_macro_from_f` 面扫 A/B（3D AB） | 128×64×64 | 65.55 → 72.75 MLUPS，**1.110×** | `gpu_onsite_3d_sync_macro_boundary_ab_2026-12-05.json` |
| AA / ET / SLBM block_dim（0 vs 256） | 1024×512 | AA **366.3 → 377.2**（+3.0 %）；ET 307.3 → 307.7（≈0）；SLBM **440.9 → 406.6**（−7.8 %） | `gpu_onsite_2d_1024x512_{aa,et,slbm}_block_dim_sweep_2026-12-05.json` |
| 步末同步节奏（2D AB，dim 256） | 1024×512 | `=1` 333.4 vs `=4` 332.7 MLUPS ⇒ **≈0**（同步不是瓶颈，别追） | `gpu_onsite_2d_1024x512_ab_sync_{1,4}_2026-12-05.json` |
| 步末同步节奏（3D AB / ax AB） | 3D 128×64×64 / ax 512×128 | 3D 73.88 vs 74.01（+0.2 %）；ax 44.37 vs 45.79（+3.2 %，臂内跨 8 MLUPS 属噪声）⇒ 三格式都没有同步收益 | `gpu_onsite_{3d_128x64x64,ax_512x128}_ab_sync_{1,4}_2026-12-05.json` |
| 3D AA / SLBM block_dim（0 vs 256） | 128×64×64 | AA **301.4 → 212.4**（−29.5 %）；SLBM 292.0 → 293.1（≈0） | `gpu_onsite_3d_128x64x64_{aa,slbm}_block_dim_sweep_2026-12-05.json` |
| ax AB block_dim（0 vs 256） | 256×64 | 9.63 → 9.25 MLUPS（−4 %）⇒ 保持 0 | `gpu_onsite_ax_256x64_ab_block_dim_sweep_2026-12-05.json` |
| ax AB 基线 | 512×128 | 31.1 MLUPS（≈2.1 ms/step），每格比 2D AB 慢约 10× | `gpu_onsite_ax_512x128_ab_baseline_2026-12-05.json` |

**选值建议（本机实测，按格式分别设）**：2D AB / 2D AA / 2D ET / 3D AB 用 `LBM_GPU_BLOCK_DIM=1024`（2026-12-07 复测：2D AB 1024 比 auto 快 16 %，2D AA/ET 约 +14 %，3D AB +20 %）；
**2D SLBM、3D AA、3D SLBM、ax AB 保持 0**（1024 在 3D SLBM 上 −50 %、3D AA −19 %、2D SLBM −16 %、ax ≈0）。
**未设**环境变量时按 kernel 取实测默认（`src/LBM/util/gpu_block_config.py::auto_block_dim`，2026-12-08 扩展到四种）：
2D AB 的 collide+stream 核、2D AA/ET 主循环、3D AB 的两个顶层循环都默认 1024；
2D AB 的 macro 核仍用 Taichi 自适应（它在 1024 下更慢）。显式设 `LBM_GPU_BLOCK_DIM`（含 `0`）完全覆盖该默认。
默认只在纯流编译下启用（`not (temperature or chemistry)`）：热/化学变体寄存器更多，1024 线程会溢出。
每种默认的整步 A/B 与逐核读数见 §4.14。
`LBM_STEP_SYNC_INTERVAL` 对 2D/3D/ax 三格式都无收益，别改默认。
**ax 结论（已查清）**：512×128 今天量到 31.1 / 44.37 / 44.48 MLUPS 三个值，差异跟着 CPU 负载走
（快道跑时 31.1，空载时 44.4）；内核剖析只占 0.843 ms/step 而墙钟 1.47–2.10 ms ⇒ **瓶颈在 host 侧**
（每步约 10 次 launch + `t[None]` 读写 + Python 分支），另有 `swap_flow_and_scalar_G` 的 9 分量
全网格拷贝占内核 25 %。下一步见 §6.1 第 3 条。

A/B 工具 `scripts/experiments/sync_macro_boundary_gpu_ab.py`（`--format 2d|3d`）：文本替换回旧实现跑 before、
按 sha256 还原后跑 after，两臂各自编译；`speedup_x` 由脚本算，不手填。日志
`docs/devlog/2026-12/2026-12-05.md`（16:10 条）。


## 5 复跑门禁

```powershell
& '.\.venv\Scripts\python.exe' -X utf8 scripts/experiments/gpu_optimization_gate_audit.py
& '.\.venv\Scripts\python.exe' -X utf8 scripts/experiments/lbm_step_sync_per_solver_gate.py   # 需先设 LBM_STEP_SYNC_INTERVAL=2
```

- 位级门（两臂 env 不同，`sha256(rho,v,f_comp/G_comp/…)` 必须相等，并带活性检查）：
  `scripts/experiments/lbm2d_block_dim_bitwise_ab.py`、`lbm_ax_block_dim_bitwise_ab.py`、
  `lbm3d_block_dim_bitwise_ab.py`（`--streaming slbm|ab|aa`）、`lbm2d_step_sync_bitwise_ab.py`、
  `lbm3d_step_sync_bitwise_ab.py`（`--streaming slbm|ab|aa`）。
- 数值门：报告 §17 的 6 份 JSON（ET、2D 守恒、ax 格式、3D NEE、sync=0 守恒等）；
  审计脚本对 `exit_code != 0` 或 `passed == 0` 判红。
- 静态门：`make lint`、`scripts/check_syntax.py`、`scripts/experiments/module_role_inventory.py --check`、
  `scripts/check_doc_links.py`、`scripts/experiments/extract_kernel_formulas.py shapes`。
  合并另按 CONTRIBUTING.md §9.2：merge-base / merge-tree / compileall / F821 增量归零 / 公式 compare / 对方新增门重跑。

## 6 批判性结论与未收口项

- **已修缺陷**：`StepSyncTicker` 原为类级全局计数，多求解器交替步进会互相挪动同步节奏；改为实例级并加门（commit `3e6c95332`）。
- **不作结论的读数**：本机 CPU 线程数实验顺序随预热/机器负载翻转，噪声支配；不要把 `TI_CPU_MAX_NUM_THREADS=1` 或某个线程数写成默认。
  `TI_CPU_MULTI_THREAD=0` 在 Taichi 1.7.4 没有实现，不能当开关。`bit_vectorize` 只对 quant array 有效（见 CPU 优化笔记）。
- **明确不做**：把 SoA `f_comp[9]` 改成 AoS（会破坏合并访问）；默认开 f64 / 稀疏网格；默认关每步同步；
  把 `ti.sync()` 当无用代码直接删（CONTRIBUTING.md L12 记录其必要性）。
- **未收口（2026-12-07 更新）**：2D/3D AB 面扫 A/B（§4.1，2D 1.19×、3D 1.11×）、四格式 block_dim、
  2D/3D/ax 的 `LBM_STEP_SYNC_INTERVAL` 读数（§4.1 表 + §4.3，三格式都无收益）、ax 基线/剖析均已在真机补上。
  现场累计加速比**三格式已齐套**（§4.12 readout，`gpu_speedup_readout_2026-12-07.json`）：
  2D AB 1.2429×、3D AB 1.1169×、ax AB 1.2176×，三者均为 baseline(288dc502d)→当前 HEAD 的同 harness 干净 A/B、
  带各自 identity-tree 控制臂、`RESOLVED`（ax 的 control 0.9490× 噪声 5.1% 已用最吵控制臂作全局地板）。
  单项 swap-fold（§4.10）等仍见 readout。
  判决状态：快道常驻集的 verdict 读 `tests/docs/experiments/session_kernel_gates_consolidated_2026-12-06.json`
  的 `verdict` / `tree` 字段（R72：不在此硬编码模块数）；
  慢道 axisym `-m slow` 已跑完，19 个红模块经 flag 钉位 A/B 逐项归因为存量（非本会话改动，devlog 2026-12-07），
  但**全量单条「全绿」判决仍未取得**（慢道红未清）。历史：串行 runner 曾在陈旧树被超时取消、裸 pytest 曾遇
  0xC0000005；快道全量结果见 devlog 2026-12-05 当日末条。
- 合并 `origin/develop` 后 F821 有 11 条历史存量错误，已证在 merge-base 同样存在（非本支增量），不在本次范围。

### 6.1 下一轮候选（按 2026-12-05 本机实测排序，均未开工）

1. **AB 的宏量遍（2D 24 % / 3D 45 %）——乒乓已做，默认值待定**：它每格做 9（2D）/19（3D）次读 + 同样多次
   写（`f_comp` 镜像）+ 2 次写。`LBM_AB_PINGPONG=1` 现已在 2D/3D 都可用（3D 2026-12-08 接入，含 NEE 边界核参数化，§4.15）：
   **全周期 3D 200 步逐位等价**，NEE 壁面数 ulp 不放大。在现行按 kernel 的默认值下实测
   2D 1.141×（周期）/1.158×（NEE）、3D 1.241×（周期）/1.206×（NEE）。
   默认仍关：周期子集可安全默认开，NEE 族需要接受数值带，`test_closed_optimization_directions.py` 目前钉住「默认关」。
   **已实测否掉的替代**：`_sparse_iter` 换稠密迭代（2D −2.0 %、3D −0.8 %）；Python 换绑列表做 ping-pong
   （Taichi 不重编译）；拿「融合臂」当 copy 臂做 MRT A/B（codegen 不同，1 ulp 会被误判为语义差，见 §4.9）。
2. **2D SLBM 的 `_slbm_sync_u`（25.5 %）——已做（提交 `dd9d87b85`）**：把 u 的全网格同步折进
   `_slbm_apply_scalar_bc` 核开头（BC 面写之前），删独立 kernel 与两处调用，省一次 launch。
   位级相同（48×24 驱动腔 30 步 `rho`/`v`/`u_slbm` 三场）；门 `test_slbm_sync_folded.py` 有牙。
   GPU 收益已实测 1.012×（WITHIN_NOISE，`tests/docs/experiments/merge_gpu_ab_slbm_fold_gpu_2026-12-07.json`，
   §4.12 readout）——保留价值同样是少一次 launch + 位级等价，不是可引用加速。3D SLBM 的 u 同步在
   `src/LBM/LBM3D/_slbm.py` 是另一条路径（无此独立核），R13 无需跟进。
3. **ax 的两块 host/拷贝开销**：`swap_flow_and_scalar_G` 占内核 25 %（9 分量 `G_buffer→G_comp`
   全网格拷贝，`src/LBM/LBM_ax/_evolution.py:107-131`），且每步 host 侧 0.6–1.3 ms（≈10 次 launch
   + `t[None]` 读写 + Python 分支）。前者要 `G_comp`/`G_buffer` 换角色（双缓冲），后者要按 R10 的方向
   融合 ax 每步的 kernel；两者都是独立设计，别顺手改。
4. **不要做**：把 `block_dim=256` 用到 3D AA（实测 −29.5 %）或 2D SLBM（−7.8 %）；删 `ti.sync()`
   （实测只值 1.058×，AGENTS L12 明确保留）；把 `_sparse_iter` 换成稠密迭代（实测更慢）；Python 换绑缓冲做 ping-pong（Taichi 列表在编译期被捕获，
   换绑不重编译、写入仍落旧表；列表不能作 `ti.template()` 实参）。

### 6.2 streaming 模式选择（2026-12-05 现场矩阵）

同一探针同机同臂，2D CUDA（`tests/docs/experiments/gpu_onsite_2d_streaming_mode_matrix_2026-12-05.json`）：

| 格式 | 256×64 | vs AB | 1024×512 | vs AB |
|---|---|---|---|---|
| AB | 16.4 MLUPS | 1.00× | 337.4 | 1.00× |
| AA | 13.1 | 0.80× | 377.2 | 1.12× |
| ET | 13.8 | 0.84× | 307.7 | 0.91× |
| SLBM | 11.3 | 0.69× | 440.9 | 1.31× |

- **默认保持 AB**：`configs/` 里 382/423 带 inlet，而 AA 的单缓冲时序在非周期 Zou/He 面上仍是
  NaN/ρ 棋盘（现场 `--runxfail` 复跑 4 failed、通量偏差 269 %；见 AGENTS L01/L10）；ET 只在 2D、
  SLBM 只在 2D 且换的是"无分布函数"的算法，判据不能照搬 AB。
- **AA 的适用面**：闭合/周期域可用且形状更好（2D 壁面 Poiseuille `R²` 0.9936 vs AB 0.9897），
  按算例 `streaming: aa` opt-in；带进出口的算例不要选。
- **小网格为什么换算法不快**：256×64 AB 的内核合计 0.155 ms/step，墙钟 ~1.0 ms/step；裸测
  Taichi 1.7.4 + CUDA 的内核启动 84–91 µs、host 0-D 读 150 µs、host 0-D 写+sync 676 µs ⇒ 小网格
  是 host/launch 支配。要提速先削每步 kernel 数与 0-D 访问，而不是换 streaming 格式。
## 7 源码与证据索引

| 主题 | 路径 |
|---|---|
| 旋钮定义 | `src/LBM/util/gpu_block_config.py`、`src/LBM/util/sync_policy.py` |
| 循环接线 | `src/LBM/LBM2D/_flow.py`、`src/LBM/LBM2D/_evolution.py`、`src/LBM/LBM_ax/_flow.py`、`src/LBM/LBM_ax/_evolution.py`、`src/LBM/LBM3D/_evolution.py`、`src/LBM/LBM3D/_slbm.py` |
| 测量工具 | `scripts/bench/lbm_step_perf_probe.py`、`scripts/bench/lbm_block_dim_sweep.py` |
| 门禁 | `scripts/experiments/gpu_optimization_gate_audit.py`、`scripts/experiments/lbm_step_sync_per_solver_gate.py`、§5 各 `*_bitwise_ab.py` |
| 历史分析 | `tests/docs/experiments/lbm2d_gpu_optimization_analysis_2026-12-04.md`（§1–§17）、`tests/docs/experiments/lbm_cpu_optimization_notes_2026-12-05.md` |
| 位级/数值证据 | `tests/docs/experiments/*block_dim_bitwise_ab_*.json`、`tests/docs/experiments/*step_sync_bitwise_ab_*.json`、`tests/docs/experiments/*test_evidence_*.json`（审计脚本只核对，不另写文件） |

## 4.2 当前内核占比（2D AB，1024×512，2026-12-06 现场）

`scripts/bench/lbm_kernel_profile.py --format 2d --arch cuda --nx 1024 --ny 512 --streaming ab
--steps 100 --warmup 20`（`instrumented_ms/step = 1.153`，`thermal=PASS`，证据
`tests/docs/experiments/gpu_onsite_2d_1024x512_ab_kernel_profile_2026-12-06b.json`）：

| 内核 | 占比 | ms/step |
|---|---|---|
| `ab_step_fluid_bgk`（碰撞 + 流送） | 68.77 % | 0.793 |
| `ab_macro_flow_kernel`（宏量 + F→f 拷贝） | 31.23 % | 0.360 |

BC 与 `sync_macro_from_f` 已不在榜单上（面扫化之前 `sync_macro_from_f` 占 20.13 % / 0.321 ms，
后来又并进 NEE 边界内核，见 §4.5）。
**含义**：2D AB 现在只剩两条大内核；再要提速只能动宏量趟（那 0.36 ms 里含一趟整场 F→f 拷贝）或碰撞，
而「去掉拷贝」等价于乒乓——这条线已试完并结案，见 §4.9（周期域逐位、壁面族不可位级、实测 1.075×）。

## 4.3 步内同步节奏（`LBM_STEP_SYNC_INTERVAL`）

| 格式 / 网格 | 1（默认） | 4 | 结论 |
|---|---|---|---|
| 2D AB 1024×512 | 333.43 MLUPS | 332.69 | 无差别，可按需试 |
| 3D AB 128×64×64 | **73.71** | **55.31** | **跳过同步慢 25 %，保持默认 1** |

3D 的步末 `ti.sync()` 不是「等设备」，它把主机端队列压平；减少同步会让队列拉长、每次 flush 更贵。
证据：`tests/docs/experiments/gpu_onsite_3d_128x64x64_ab_sync_{1,4}_2026-12-06.json`、
`gpu_onsite_2d_1024x512_ab_sync_{1,4}_2026-12-05.json`。

## 4.4 剩余杠杆（本轮已封死的路线不要再试）

**已封死（有实测/逐位证据，别重开）**
1. **AB 的 F→f 拷贝不能靠乒乓消除**：宏量趟读的是「本步流送之后」的值，跳过拷贝必须让 BC 同时拿到
   `(f_prev, f_cur)`，而 NEE 二阶外推读的正是上一步 BC 写下的方向值——三源排除（噪声、代码生成、
   `wall_rho_relax`）后第 1 步仍分叉。
   **2026-12-06 更正**：那次分叉是**代码生成假象**，不是语义缺陷。把宏量趟拆成
   `_ab_macro_sum_kernel`（只求和）+ `_ab_copy_back_kernel`（只拷贝）后，两臂跑**同一个**求和内核，
   周期域 40×20 AB/BGK 20 步 **11 个场全部逐位相同**
   （`tests/docs/experiments/ab_pingpong_equivalence_periodic_2026-12-06.json`，复现
   `scripts/experiments/ab_pingpong_equivalence_probe.py`）。开关 `LBM_AB_PINGPONG=1`，默认关时仍走
   融合内核（与改动前逐字一致）。`a1c44dbcf` 的 `(f_prev, f_cur)` 签名保留。
   **2026-12-07 复测**：block_dim=1024 下 ping-pong 440.9 → **533.8 MLUPS（1.21×）**，比 2026-12-06
   在 auto block_dim 下的 1.075× 更大。**仍未收口**：NEE 壁面族——墙格在 `F_comp` 里从未被写，拷贝模式把陈旧值搬进 `f_comp`，乒乓臂没有
   这次搬运；**2026-12-06 已定性**：1 步就差（此时两缓冲墙格还是同一初始值、无历史可搬）⇒
   是 BC 内核按交替缓冲重新实例化的 codegen（末位 1 ulp），不是搬运口径；壁面族不可位级，
   只能走数值带，详见 §4.9 与 `ab_pingpong_equivalence_nee_wall_2026-12-06.json`。
   `tests/misc/test_closed_optimization_directions.py` 钉住默认仍为关。
   **2026-12-07 另测**：push 核的 `if 墙: 流送 else: 反弹` **双 store 对**在 1024×512 上值 0.33 ms/step
   （0.794→0.433 当它换成单 store）。已试并判负的精确改法：逐格 `clean` 分支（0.581，且依赖 codegen
   运气）、`fq` 缓冲 + 双 store 循环（0.593，56 寄存器）、`@ti.func` 共享算术的双循环（0.841，87 寄存器）、
   谓词化流送 + 罕见反弹补循环（0.884）。共同原因：任一精确改法都多带约 20 个寄存器，占用率从 12 块
   掉到 5–9 块，收益被吃掉。唯一快的是「无条件写流送目标 + 条件写反弹」（0.433），它会把 `f_q` 写进
   墙格；墙格 `f` 是否被读尚未证明，不能当出货改法。
2. **`sync_macro_from_f` 不能删**：REGULARIZED/BOUZIDI 的面格宏量只由它写；只有周期 NEE 是 ulp 级。
   删的前置条件写在第 21 轮审计（两族 BC 自写面格宏量 + 入口复位换落点）。
3. **3D 别关步内同步**：`LBM_STEP_SYNC_INTERVAL=4` 实测慢 25 %（§4.3）。
4. **ax 删 `ti.sync()` 只值 1.058×**，且 AGENTS L12 明写 B 路径有意保留。

**还没做、且看起来值得做**
- **ax 的 launch 次数**：每步 ~10 个小内核 + 17 处 sync，剖析显示内核只占 0.84 ms 而墙钟 1.47–2.10 ms，
  host 侧 0.6–1.3 ms。方向是把标量源/宏量回收的多个小内核合成更少的 kernel（不是删 sync）。
  **2026-12-07 收口**：`swap_flow_and_scalar_G` 折进宏量（swap-fold）已 DEFAULT ON、实测 1.138×（§4.10）；
  `ab_step_fluid` 两次顶层 struct-for 合并（loop-merge）CPU 逐位 + CUDA launch 3→1 成立，但决定性墙钟 A/B
  判 `NO_RESOLVABLE_WALLCLOCK_GAIN`（§4.12）——不落地。ax host-bound 的主因仍未消除，剩余的标量源内核
  合并属新设计、本阶段不开。
- **2D AB 的带宽缺口**：源码普查（`ab_traffic_census.py`）得 144 B/格/步分布场 + 60 B aux = 204 B；
  现场 389.92 MLUPS ⇒ **79.5 GB/s = 实测 copy 216.2 GB/s 的 37 %**（3D AB 39.9 GB/s = 18.5 %）。
  早先「~50 GB/s / 只吃 1/4」是手估，已被这份可复现普查取代；峰值/算力/算术强度与原因汇总见
  `tests/docs/experiments/gpu_bandwidth_analysis_2026-12-06.md`。要再上一个台阶需让碰撞与流送共享
  寄存器里的邻居值（每方向读一次写一次，融合下限 2D 72 B ≈ 2×），这与 R10 分核边界冲突，属新内核族设计。
- **2D SLBM 与 2D AA 的 host 侧**：镜像化后小网格仍受 launch 支配（256×64 时内核只占 ~15 %）。

**读数纪律**：任何新读数先看 `nvidia-smi --query-compute-apps`；有外来进程就跳过，不要把有争用的数写进表。

**当前树 2D AB 剖析 = 已达两核下限（2026-12-07，别再重查）**：GPU 干净窗口下重跑
`lbm_kernel_profile.py`（1024×512、AB、60 步、warmup 15），整步只剩 **2 个计算内核**：
`ab_step_fluid_bgk`（collide+stream）67.83 %、`ab_macro_flow_kernel`（宏量+F→f 拷贝）30.75 %，
加一个 1×1 串行 `snode_writer`（1.42 % / 0.017 ms）——那是 `src/LBM/LBM2D/_evolution.py:220`
每步的 `t[None]` 时钟发布（异步写、非设备读/同步；惰性化曾破坏时钟契约，已裁定保留）。
两个计算核是 AB 的理论两遍全场扫，没有可折的 launch；fused-pull / AoS / ping-pong 三条
「降访存」路线已分别判不可融合 / 判负 / 1.075×，均结案。证据
`tests/docs/experiments/gpu_onsite_2d_1024x512_ab_kernel_profile_current_2026-12-07.json`。
占比只作相对权重（profiler 有 CUDA-event 开销），干净墙钟看 step-perf 探针，不用这里的 instrumented ms/step。

### ax 的 launch 盘点（历史盘点；swap-fold 已落地、loop-merge 已判负，见下）

`src/LBM/LBM_ax/` 现有 **59 个 `@ti.kernel`**；AB 一步的常规链是 `ab_step_fluid` → `ab_macro_from_G`
→ `apply_flow_BC` → `swap_flow_and_scalar_G`（+ 标量/辐射/投影的若干小内核）。业界意义上的「大网格加速」
在这里不是第一矛盾——512×128 上剖析显示内核合计 0.843 ms、墙钟 1.47–2.10 ms，**host 侧 0.6–1.3 ms**。

- 单看内核占比最大的单项是 **`swap_flow_and_scalar_G`（25.05 %）**：它把 9 个分量从 `G_buffer` 拷进
  `G_comp`（`src/LBM/LBM_ax/_evolution.py:107-131`），纯数据搬移。**2026-12-07 已消掉**：swap-fold 把这个
  rollover 折进 `ab_macro_from_G`、DEFAULT ON、实测 1.138×（§4.10）；population 逐位相同、只有 f64 readout
  ≤1 ulp（600 步不放大）。note：原设想「乒乓 + BC 的 `(f_prev, f_cur)` 语义」在 2D 已被判负（§4.4 第 1 条），
  ax 走的是「折进宏量核、非乒乓」的另一条路。
- 因此 ax 的优先项是**减少每步内核数**（把 `apply_flow_BC` 之类小内核合进主步），不是再拆内核。
- **当前树复剖（2026-12-07）**：kernels-only 合计降到 0.188 ms/step，但同干净窗口墙钟仍 0.915 ms/step
  （71.63 MLUPS）⇒ **~0.73 ms/step 是 host 编排 + launch**，镜像化后 ax 依旧 host-bound（旧文「0.6–1.3 ms host」
  量级成立）。最大单项曾是 `swap_flow_and_scalar_G`（18.05 %，**现已 DEFAULT ON**，A/B 实测该 fold 1.138×，§4.10）；
  `ab_step_fluid` 编译成 3 个 launch，1×1 串行 `snode_writer`（8.23 %）是 `t[None]` 发布（惰性化曾破契约，保留）。
  证据 `tests/docs/experiments/gpu_onsite_ax_512x128_ab_kernel_profile_current_2026-12-07.json`。
  翻 swap 默认值或合 launch 仍需受控 A/B + 逐位/门覆盖，不是裸改（R34/R59）。
  **为何不能做成「零观测变化」的 fold**：曾设想把 G_buffer→G_comp 拷贝挪进 `ab_macro_from_G` 的第二个 struct-for（宏量循环保持逐字不变→readout 逐位相同，仍省一次 launch）。但 Taichi 1.7.4 把每个顶层 struct-for 编译成独立 kernel（CPU/CUDA 实测两循环=两次 launch、单循环=一次），故第二循环方案不省 launch；省 launch 的写法只能把拷贝塞进宏量循环内，必改 fp-contraction → ≤1 ulp readout 差是**内禀**的、不是代码重排可消。证据 `tests/docs/experiments/taichi_structfor_launch_count_2026-12-07.json`。

  **已评并判负（2026-12-07，不再重开）：合并 `ab_step_fluid` 的两次顶层 struct-for**（下方源码核对仍保留作档案）。
  `src/LBM/LBM_ax/_flow.py:767-948` 的 `ab_step_fluid` 含两个顶层循环（`:770` 全场 `for i,j in rho` 的主
  collide-stream + `:843` `for j in range(nz)` 的 halfway 外壁 Eq.48-50 收尾），按上面的 struct-for 事实它们就是
  剖析里的两个 `range_for` launch。源码核对写入槽**不重叠**：主循环在 `i_w=nr-1` 行因 `ni<nr` 守卫不写外径向，
  只经内向 `k∈{3,7,6}` 写 `G_buffer[i_w-1,*]` 与反弹写 `G_buffer[i_w,*][opp]`；外壁循环写
  `G_buffer[i_w,j][3/7/6]`（`e_r=[0,+1,0,-1,0,+1,-1,-1,+1]`，`k=1/5/8` 外向、`3/7/6` 内向），且两者只读
  旧 `G_comp`（本 kernel 只写 `G_buffer`）⇒ 合并为单循环 + `if i==i_w` 外壁分支在写入层面无 race、逐位可期。
  代价是给热循环每个格加一次运行时分支、并把外壁那 ~110 行收尾编进同一 kernel（寄存器压力↑），
  与省下的一次 launch 孰优无法静态判定（已实测，见下）。**结论（2026-12-07，已判负、不落地）**：CPU 六场
  逐位 + solid active leg 成立，CUDA launch 3→1（总 9→7）属实，但决定性墙钟 A/B（全空闲 host、带同树控制臂）
  得 `NO_RESOLVABLE_WALLCLOCK_GAIN`——真效应 0.0042 落在噪声带内（§4.12）。证据
  `ax_loopmerge_wallclock_decisive_verdict_2026-12-07.json` + `ax_loopmerge_bitwise_2026-12-07.json`；
  门 `test_loopmerge_decisive_verdict.py` / `test_ax_loopmerge_solid_wall.py`（均变异验证）。零内核改动。

   **纯流 pyro no-op launch（同样判负，别再试）**：`_step_ab` 的 `pyro_inject_and_reset_scalar_G`
   因 `_pyro_mass_source_strict` 默认 True 在纯流（`drho≡0`，无温度/化学/投影）每步仍启动一次
   （0.015 ms/step）。把该默认翻 False 静态编译掉整块：CPU 六场
   （`G_comp/G_buffer/rho/v/v_raw/drho`）逐位相同（`ax_pyro_noop_bitwise_2026-12-07.json`），
   但决定性墙钟 A/B 的真效应 1.111× 小于 同树控制臂的 1.155× 偏置（15.5% 二臂热机/DVFS 漂移）
   ⇒ `NO_RESOLVABLE_WALLCLOCK_GAIN`（`ax_pyro_noop_verdict_2026-12-07.json`，
   门 `test_ax_pyro_noop_verdict.py` 变异验证）。再次印证：在这台 host-bound 的 ax 路径上，
   删单个 launch 清不掉噪声带；ax 的 1.138× 只来自 swap-fold（另一个 fold）。零内核改动。

- **边界标量同步改扫周界（2026-12-08，已落地）**：`sync_scalar_g_at_boundary` 原先对 `nr×nz` 全网格扫
  温度循环与每个物种循环，但所有写入都只发生在周界（`i∈{0,nr-1}` 或 `j∈{0,nz-1}`）；物种循环还会对内部格
  先求和 5 个 `g_comp` 成 `phi_own`。现在内部格在读数前 `continue`。两棵源码树的 CPU A/B
  （`thermal only` + `openz+chem burning`，`ax_bitwise_ab.py --compare`）全部数组 `max|delta|=0`（bitwise）。
  热算例没有 step-perf 探针，墙钟收益未测。

### 2D AB 的第四条 launch：已核实不可省（别再试）

单次 launch 实测约 **100 µs**（`scripts/experiments/launch_overhead_probe.py`，CPU 后端；CUDA 实测 193 µs，§4.6）。
2D AB 原本每步 4 次 launch：`ab_step_fluid` / `ab_macro_flow` / BC 内核 / `sync_macro_from_f`，在 1024×512 的
1.33 ms/step 里约占 27 %。**2026-12-06 更新**：NEE 分支已把第 4 次并进 BC 内核（§4.5），现为 **3 次**；
REGULARIZED/BOUZIDI 分支仍是 4 次（它们的 sync 尚未参数化）。

曾以为 NEE 的 `apply_NEE_flow_face_AB` 只算不写、把面格 rho/v 写回就能去掉第四次 launch。**读源码后否定**：
该函数**已经**写 rho/v（`src/LBM/LBM2D/_bchandler.py:526-540` 一带，呈 `rho[i,j,k] = rho_BC[face]` /
`rho_bc_profile` / `rho[ni,nj,k]` 三种支路）。`sync_macro_from_f` 之所以仍必要，是因为它用**BC 写完之后
的 9 个分布**重新求和得到 rho/v，与 BC 盖章的平衡态解析值不是同一个量——第 21 轮的删 sync 审计给出量级：
inlet NEE `max|Δrho| 2.3e-2`。

⇒ 去掉第四次 launch 等于改面格宏量口径，不是重构；它与「删 sync」是同一条被封死的路（AGENTS L12 以外，
另有第 21 轮审计）。§4.5 能省掉的那一次之所以合法，是因为它**没删 sync 的算术**，只是把同一段面循环挪进
BC 内核（逐位等价）。NEE 分支 3 次 launch 是当前数据结构的**下界**。

#### 候选（未动，需先证）：标量 G 的双重清零

`swap_flow_and_scalar_G` 每步结尾把 `TF_G_comp` / `TS_G_comp` / `sp_G_comp` 清零
（`_evolution.py:122-131`），而下一步开头的 `reset_and_step_ab_scalar_sources`
（`_step_sources.py:605-615`）**又**清零一次，然后才 scatter。若「每步恰好一次 reset、且上一步必以
swap 收尾」成立，开头那次是冗余的，可省一次 launch（≈100 µs）＋一次场扫。

**必须先在代码里钉死的三件事**（否则会静默丢焓）：
1. 三个调用点（`_evolution.py:662/788/858`）都紧跟 `_prepare_scalar_substeps()`，要确认子步是在**同一个**
   scatter 内核内部循环（因此每步只需开头清一次），而不是在 Python 层反复调 `reset_and_step_ab_scalar_sources`；
2. `step_ab_scalar_sources` 的散写是**推向邻居**的（`_step_sources.py:606-613` 已注明「同一循环里清零会
   抹掉已推入的分布」），所以「只删开头那一次」与「不删但合并进 scatter」是两件事，后者被同一段注释否掉；
3. checkpoint 恢复后 `G_comp` 是否仍为零——若不保证，需要在恢复处补一次 reset 而不是依赖 flag。

判据：ax 热/化学算例 20 步 `rho/T` 全量 hash 与当前树逐位相同（CPU 后端即可）＋ `tests/axisym` 里
`test_ax_fused_scalar_body_shape.py`、`test_ax_chemistry_subcycle.py` 两条门；GPU 计时后补。

**已核对（2026-12-06）**：
- 子步不是 Python 层重复 scatter：`_prepare_scalar_substeps`（`_io.py:1780-1798`）只把计数写进设备，
  子步由 `step_radial_substeps`（`_io.py:1800-1817`）以「flux_pass + book_pass」独立事务补齐，
  在融合 booking（= 子步 0）**之后**跑；`reset_and_step_ab_scalar_sources` 每步只被调一次
  （`_evolution.py:662/788/858` 三处各属一个 step 方法）⇒ 前提 ① 成立。
- 前提 ③ **不成立**：`_ckpt_load_flow`（`_io.py:3273-3287`）用 `_ckpt_restore_stacked(ckpt, "G_", self.G_comp, 9)`
  恢复流场分布，`_ckpt_load_temperature` / `_ckpt_load_chemistry`（`:3296`/`:3335`）恢复 `*_G_comp`，
  ⇒ 恢复后缓冲**非零**。因此落地时必须在该处把「干净」标记置 False（不能依赖构造时的初值）。
- 落地形态（若做）：类属性 `_scalar_g_clean = True`；`reset_and_step_ab_scalar_sources` 里
  `if not self._scalar_g_clean: self.reset_scalar_G()`，随后置 False；`pyro_inject_and_reset_scalar_G` 与
  `swap_flow_and_scalar_G` 的调用点置 True；`_ckpt_load_flow` 末尾置 False。

**结论（已试，2026-12-06 已回退）**：按上述形态落地后 `tests/axisym/test_ax_fused_scalar_body_shape.py`
的 `test_clear_and_scatter_are_never_in_the_same_launch` **变红**——该门守的是「清零与散写永不同 launch」的
无条件两步结构，换成 flag 记账后安全性取决于每一处置位，漏一处就是静默丢焓（注释实测约 1/6 能量汇）。
为省一次 launch 重构安全门的性价比不成立 ⇒ **不做**，除非连该门一起改（并补一条 `Sum(H)` 守恒腿）。

## 4.5 NEE 边界自带宏量同步（2026-12-06，已落地）

2D `apply_boundary_model` 的 NEE 分支原本先发一个 NEE 边界内核、再发一个 `sync_macro_from_f`
内核（只刷 4 个面平面的 `rho/v`）。既然那条 sync 只碰面格、而 NEE 边界内核本来就在面格上写 `f_cur`，
就把它的面循环抽成 `@ti.func _sync_macro_faces(f_cur)`（`src/LBM/LBM2D/_flow.py`），
在 `boundary_condition_nee` / `_nee_aa` / `_nee_et` 末尾各调一次（`src/LBM/LBM2D/_boundary.py`），
每步**省一次 kernel launch**（本机 CUDA 单次 ≈193 µs，§4.6）。

- **等价性**：64×32 上下移动盖、NEE 壁、40 步，与改动前逐位相同（11 个场，`git stash` 双树对照）。
- **门**：快道 `test_lbm2d_wall_bc_regression` / `test_sync_macro_boundary_only` /
  `test_no_shadowed_definitions` → PASS 3；慢道 `test_s20_aa_nee_corners.py`（491 s）→ PASS 1。
  另由 AST 结构门 `tests/flow/test_nee_sync_in_kernel.py` 钉住「NEE 分支不再单独发 sync kernel」，
  且 REGULARIZED/BOUZIDI 分支仍发（活性腿，种回测试 1 failed / 2 passed，R62）。
- **收益已实测（0.991×，WITHIN_NOISE）**：提交 `29237b229`。第一次 A/B（`merge_gpu_ab.py`）读成 0.966×
  且两臂 thermal PASS，但**读数作废**：step-perf 探针的 2D 路径没设 BC，solver 默认全周期，根本没进 NEE 分支
  ⇒ 没踩到被测代码（证据 `tests/docs/experiments/launch_merge_gpu_ab_2d_ab_2026-12-06.json` 的 verdict =
  `INVALID_MEASUREMENT_DESIGN`）。探针加 `--bc nee-box`（`init_simulation()` 前 set BC）后重跑，干净读数
  `tests/docs/experiments/launch_merge_nee_sync_gpu_ab_2d_1024x512_v7_2026-12-07.json` = 0.991×，两臂
  `GPU_ONSITE_EVIDENCE`、路径 `ARMS_DISTINGUABLE`（见 §4.12 readout 与 §6.1）：效应在噪声带内 ⇒
  **保留价值是少一次 launch + 位级等价，不是加速比，不得引用为 speedup**。
  **教训**：计时 A/B 与位级 A/B 一样要有「被测路径真的执行了」的活性证据——两臂都 PASS ≠ 测到了优化。
- **不扩到 REGULARIZED/BOUZIDI**：那两支的 `boundary_condition_regularized` / `boundary_condition_bouzidi`
  是 AB 专用的无参 `@ti.func`，要把 `f_cur` 传进去得连带改 `_apply_boundary_*` 包装，而 `git grep` 全仓
  `configs/` 里这两种 BC **零命中**（默认 NEE 已覆盖）。省的那一次 launch 没有现实工作负载受益，
  不做（R13 只改确有收益的一处）。

## 4.6 单次 launch 的现场代价（2026-12-06）

`scripts/experiments/launch_overhead_probe.py`（同一 1M 扫描，1 次 launch vs 拆 16 次，`--repeats 20`）：

| 后端 | `per_launch_us` |
|---|---|
| CPU | ≈100 |
| **CUDA** | **193.4**（`one_launch_us` 170.1 / `sixteen_launches_us` 3071.4） |

这把「小网格被 host 钉死」量化了：ax AB 256×64（16384 格）现场 **8.00 MLUPS ⇒ 2.05 ms/step**，而每个
CUDA launch ≈0.19 ms，`_step_ab` 一步 5–8 个内核 ⇒ 光是 launch 就占 ms 量级；2D AB 256×64 现场
28.96 MLUPS（0.64 ms/step，4 个内核）同向。**推论**：小/中网格的优化杠杆是「减少每步内核数」，
不是「把内核写快」；但删 `ti.sync()` 只拿到 1.058×（§4.4），说明固件层的 launch 队列已经部分重叠，
剩的是同步点之间的串行段——要再进一步只能合并内核体。

## 4.7 小网格到底卡在哪：94 % 是 host（2026-12-06）

同一棵树、同一窗口的两份读数（2D AB，`--streaming ab`）：

| 网格 | 墙钟 MLUPS | ms/step | 内核 instrumented ms/step | 内核占比 |
|---|---|---|---|---|
| 256×64（16 384 格） | 28.96 | **0.642** | **0.036** | **5.6 %** |
| 1024×512（524 288 格） | 388.97 | 1.330 | 1.153 | 86.7 % |

256×64 的内核明细只有三条：`ab_step_fluid_bgk` 0.019 ms（52.4 %）、`ab_macro_flow_kernel`
0.013 ms（35.8 %）、`snode_writer_10…serial` 0.004 ms（11.9 %，即每步的时钟发布写）。

⇒ **小网格的 0.60 ms/步全是 host**：4 次 launch（单次 ≈0.15–0.19 ms，§4.6）＋ Python 编排。
**判据**：10^4–10^5 格量级不要在内核里找性能（改内核最多动 5 %）；要提速只能减内核数，
而 AB 的 4 个内核被数据依赖钉死（碰撞 → 宏量 → BC → 面宏量同步，§4.4 已证后两个不可省）。
10^5 格以上才进入内核主导区（86.7 %），此时优化内核与访存才有意义。

## 4.8 步末同步不是小网格的负担（2026-12-06，含一次测量作废）

`lbm_step_perf_probe.py` 原先在计时循环结束处**不 drain**（注释写「step() 末尾自带 ti.sync()」，
只对默认 `LBM_STEP_SYNC_INTERVAL=1` 成立）。于是把间隔调大/调零时，最后几步的 launch 还在飞就停了表，
读数被**高估**。已在计时窗内补 `ti.sync()`（间隔为 1 时是空操作）。

drain 之后、同一窗口背靠背（2D AB 256×64，200 步/50 预热/3 重复）：

| `LBM_STEP_SYNC_INTERVAL` | MLUPS | ms/step |
|---|---|---|
| 1（默认） | **28.06** | **0.584** |
| 4 | 20.02 | 0.818 |
| 0 | 21.79 | 0.752 |

⇒ 小网格上**跳过每步同步更慢**（1.4×），与 3D AB（73.71 → 55.31）同向。改判：§4.7 的
「0.55 ms/步是 launch 串行」不成立——那是 **host 侧提交**（Python + Taichi 每次 launch 约 0.14 ms）的
墙钟，设备侧只占 6 %；而同步点本身不贵，去掉反而让队列堆积变慢。作废的读数：`sync=0/4` 未 drain 时
的 29.44/20.01（前者被高估 35 %），已从证据清单移除，只留 `*_sync_drained_*` 三份。

### §4.9 AB ping-pong: the one-step boundary and how to measure it

The macro sum and the write-back used to share a kernel, so their combined
presence changed LLVM's re-association of the rho/v sums and the two arms
differed by ~1 ulp even on a periodic box. Since 2026-12-06 the experiment
switch `LBM_AB_PINGPONG=1` routes both arms through the same `_ab_macro_sum_kernel`
(write-back lives in a separate `_ab_copy_back_kernel` for the copy arm only).
A periodic 40x20 box is then bitwise identical through 20 steps for both
BGK and MRT (compare `LBM_AB_PINGPONG=1` against `LBM_AB_PINGPONG=1
LBM_AB_PINGPONG_COPY=1`: an arm taken with the switch unset runs the fused
kernel and differs by 1 ulp for codegen reasons alone, which is NOT a
ping-pong finding)
(`tests/docs/experiments/ab_pingpong_equivalence_periodic_2026-12-06.json`).
A 64x32 NEE moving-lid channel is NOT: the boundary kernel writes into the
alternating buffer, so its instantiation differs and one ulp appears already
at step 1 (`ab_pingpong_equivalence_nee_wall_2026-12-06.json`). Until a BC gate
accepts a numerical band, this switch cannot satisfy a bitwise A/B; the
shipped path (switch unset) is untouched.

`scripts/experiments/ab_pingpong_gpu_ab.py` runs the fused default and the
opt-in ping-pong arm through the same step-perf probe and writes the ratio.
Always check `nvidia-smi --query-compute-apps` first (R92): a foreign CUDA
context does not invalidate the ratio only if both arms are sampled in the
same window, but it does invalidate the absolute MLUPS.

On-site readings (RTX 4060, 2D AB 1024x512, 200 steps / 50 warmup / 3 repeats,
`tests/docs/experiments/ab_pingpong_gpu_ab_2d_1024x512*_2026-12-06.json`):

| window | fused default | ping-pong | ratio | thermal |
|---|---|---|---|---|
| GPU busy (foreign context, 385 MiB) | 254.32 MLUPS | 326.46 | 1.284x | WARN (discard) |
| GPU idle | 393.52 MLUPS | 422.88 | **1.075x** | PASS |

The contended row is not a reading (R92/R59): a foreign CUDA context
interleaves with the two arms. The clean row is the number to quote: **+7.5 %**,
far below the 1.38x two-kernel prototype ceiling because the solver step also
pays the BC and sync kernels, which ping-pong does not touch.

## 4.10 ax swap-fold (DEFAULT ON since 2026-12-07)

`LBM_AX_SWAP_FOLD` folds the pure-flow `G_buffer -> G_comp` rollover into
`ab_macro_from_G` and skips the standalone swap flow copy. It is **ON by
default** (R85 behavior change, 2026-12-07); set `LBM_AX_SWAP_FOLD=0` to restore
the pre-change two-kernel path. Population (`G_comp`/`G_buffer`/`drho`) is
bitwise-identical to the separate swap; the f64 `rho`/`v` readout shifts <=1 ulp
via fp-contraction and was verified not to amplify over 600 steps
(`ax_swap_fold_longrun_ab_2026-12-07.json`). The pre-change path proof is
`ax_swap_fold_default_bitwise_2026-12-06.json`.

Clean GPU reading (`ax_swap_fold_gpu_ab_2d_512x128_clean_2026-12-07.json`,
`GPU_ONSITE_EVIDENCE`, 512x128 AB, 200/50/3, seed gradient, both arms
foreign=[]/thermal PASS): baseline 71.38 -> folded 81.22 MLUPS = **1.138x**.
This is the only launch/copy fold with a clear positive result (NEE+sync 0.991x,
SLBM u-fold 1.012x) — it removes one full-grid 9-component copy that the ax
kernel profile measured at ~25% of kernel time.

To re-measure, set the flag explicitly on BOTH arms (default is ON, so an unset
baseline would fold too and collapse the A/B):

```
python scripts/experiments/ax_swap_fold_gpu_ab.py \
  --arch cuda --nx 512 --ny 128 --streaming ab \
  --steps 200 --warmup 50 --repeats 3 --seed-gradient \
  --settle-seconds 60 --watch-poll 2 \
  --out tests/docs/experiments/ax_swap_fold_gpu_ab_recheck.json
```

Same tree, import-time flag only (`=0` baseline / `=1` folded); both arms wait
for a sustained idle GPU and are watched for foreign CUDA PIDs. The ax probe
fixture is pure flow (`isThermal/isChemical=False`), where the fold guard is
live, so the two arms exercise a real code difference. A WARN/contended/
foreign-PID arm yields `CONTENDED_OR_INVALID`, never `GPU_ONSITE_EVIDENCE`.
The verdict, flag wiring and the explicit-`0` baseline are gated by
`tests/misc/test_ax_swap_fold_gpu_ab.py` and `tests/axisym/test_ax_swap_fold_wiring.py`
(mutation-proven).

## 4.11 Fusing AB's two population passes (2026-12-06, negative finding)

`scripts/bench/ab_fused_pull_prototype.py` + evidence
`tests/docs/experiments/ab_fused_pull_ceiling_2026-12-06.json` show a single
pull kernel (72 B/cell vs 144 B) is **not** equivalent to the shipped AB on a
gradient field: collide-then-stream (source pre-stream moments) differs from
stream-then-collide (gathered post-stream moments) by O(1e-1). A uniform seed
hides this to 1-2 ulp (R70 no-teeth trap). A faithful fusion needs each
neighbour's full moments (9x9 reads), worse than two passes. No shipped kernel
changed; this is a ceiling audit, not a speedup claim (devlog anchor
`e-2026-12-06-ab-fused-pull-ceiling`).

## 4.12 Every wall-clock A/B needs a noise-floor control (2026-12-07)

All harness dials (thermal, `GpuWatch` foreign PID, post-arm idle, liveness)
watch the GPU. **None watches host-CPU contention**, which is exactly what
corrupts a host-bound wall-clock ratio (ax: ~0.73 ms host of a ~0.915 ms step).
Measured on this host: an identity-tree control (before=after, zero code change)
gave speedup 0.9259 — a 7.4% swing — while two real loop-merge runs gave 1.0668
and 1.0064. Crediting either would be cherry-picking.

Rule: a wall-clock speedup is `RESOLVED` only if every real run sits on the same
side of 1.0 **and** the smallest real effect exceeds `k=1.5` times the largest
identity-tree control's `|speedup − 1|`. `scripts/experiments/ab_significance.py::assess()`
encodes this (stdlib only, no GPU); its verdict must be attached to the evidence
and gated by `tests/misc/test_ab_significance.py`. Without a control leg, a
host-bound A/B verdict is `INCONCLUSIVE_HOST_CONTENTION`, never a speedup claim.
The ax loop-merge wall-clock A/B is the worked example:
`tests/docs/experiments/ax_loopmerge_wallclock_inconclusive_2026-12-07.json`
(devlog anchor `e-2026-12-07-ab-significance-control`). The decisive reading was later taken on
a fully idle host: control 0.9718× (2.8% noise), real 0.9958×, `assess` = UNRESOLVED
(effect 0.0042 ≪ required 0.0423), verdict `NO_RESOLVABLE_WALLCLOCK_GAIN` — the
opt-in flag was NOT landed. The 3→1 launch drop is a kernel-profile fact, not a
wall-clock result (devlog anchor `e-2026-12-07-loopmerge-wallclock-inconclusive`).

**Trust ≠ effect size.** The consolidated readout
`scripts/experiments/gpu_speedup_readout.py` keeps these two questions separate:
a reading is `TRUSTED` only when its measurement dials pass (harness verdict,
finite positive speedup, distinguishable A/B trees) — that says nothing about
how big the effect is. Every `TRUSTED` item now also carries a `significance`
field computed against the identity-tree control's noise floor
(`tests/docs/experiments/ax_loopmerge_wallclock_decisive_2026-12-07.json`,
|0.9718 − 1| = 0.0282, k=1.5): `RESOLVED` effects may be quoted as speedups,
`WITHIN_NOISE` ones may not. On the current tree the readout reads
`overall=ALL_TRUSTED` but `overall_significance=MIXED` — the large effects
(ax swap-fold 1.138×, cumulative 2D 1.2429×, cumulative 3D 1.117×, cumulative ax
1.218×, all bound to HEAD with same-harness controls) are `RESOLVED`,
while `nee_sync_merge` (0.991) and `slbm_sync_fold` (1.012) are `WITHIN_NOISE`:
valid measurements of ~1% effects, not creditable speedups. They were landed as
structural "one fewer launch" changes with no speedup claim. Gated by
`tests/misc/test_gpu_speedup_readout.py`; devlog anchor
`e-2026-12-07-readout-significance`.

`TRUSTED` + `RESOLVED` is still historical unless the reading's tree is current.
`scripts/experiments/cumulative_reading_freshness.py` checks each cumulative
`after_ref` is an ancestor of HEAD and no *format-relevant* kernel changed since;
verdict `FRESH` / `STALE_KERNEL_TREE` (an ax-only edit does not invalidate a 2D or
3D reading). Gated by `tests/misc/test_cumulative_reading_freshness.py`; devlog
anchor `e-2026-12-07-cumulative-reading-freshness`.

## 4.13 kernel 形状的实测带宽上限（2026-12-07）

`scripts/bench/ab_stream_bandwidth_probe.py` 把 AB 数据路径拆成独立 kernel 在同一 GPU 上量，
两缓冲**乒乓轮换**（否则只读源会留在 L2 里，读数虚高——1024×512 时会读到超过理论峰值）。
4096×1024（工作集 302 MB，远大于 L2）、RTX 4060 Laptop、Taichi 1.7.4：

| 臂 | 内容 | GB/s（按 72–156 B/格计） |
|---|---|---|
| copy1 | 1 读 + 1 写 | **273.8** |
| copy9 | 9 读 + 9 写 | 216.6 |
| macro | 9 读 + rho/v 写 | 187.1 |
| push | 碰撞 + 流送（无掩码） | 180.7 |
| push_mask | push + 逐方向墙/固体读 | 166.5 |
| two_pass | push + macro + 拷贝（出货形状） | 167.9 |
| pingpong | push + macro（不拷贝） | 189.5 |

含义：这个访问形状的实际上限约 **180–190 GB/s**，不是 copy 的 216 或理论 256。

**当前距离上限（2026-12-08，按 §4.14 的默认值重算；B/cell 与 FLOP/cell 来自 `ab_traffic_census` / `ab_flop_census`）**：

| 格式 | 读数 | B/cell | 实测带宽 | 占 180–190 GB/s | FLOP/cell | 实测 GFLOP/s | 占 6649 GFLOP/s FMA 峰值 |
|---|---|---|---|---|---|---|---|
| 2D AB | 507.58 MLUPS | 204 | **103.5 GB/s** | 54–57 % | 340 | 172.6 | 2.6 % |
| 3D AB | 161.52 | 364（融合后普查） | **58.8 GB/s** | 31–33 %（借 2D 形状的上限作参照，3D 上限未单独测） | 838 | 135.4 | 2.0 % |

3D 行用融合后的普查口径（364 B/cell，`ab3d_traffic_census_fused_2026-12-08.json`）与宏量局部累加后的读数
（161.52 MLUPS）。2026-12-08 的两项 3D 结构优化（碰撞结果直接进流送、宏量在寄存器里累加，§4.15）
合计把 3D AB 从 92.94 推到 161.52 MLUPS，带宽 48.0 → **58.8 GB/s**。

算术强度只有 1.6–1.7 FLOP/B，而要摸到 FMA 峰值需要约 36 FLOP/B ⇒ **这个算法本质是访存受限，
「接近 FLOP 峰值」不可达**；可追的极限是上面那条带宽上限（再往下是 host/launch 与占用率）。
2D 的 79.5 GB/s（42 %）是 2026-12-06 的旧读数，已被新的 block_dim 默认值推到 103.5 GB/s。
剩余缺口主要在 kernel 自身（见 §4.4 第 1 条的双 store 记录）与占用率，不在算法流量。
证据 `tests/docs/experiments/ab_stream_bw_probe_large_2026-12-07.json`（上限）、
`ab_traffic_census_2026-12-06.json`、`ab3d_traffic_census_2026-12-06.json`、
`ab_flop_census_2026-12-07.json`、`ab3d_flop_census_2026-12-07.json`；
1024×512（部分驻留 L2）的对照读数见 `ab_stream_bw_probe_2026-12-07.json`。

## 4.14 按 kernel 的 block_dim 默认值（2026-12-08，已接线）

`auto_block_dim(kind)` 只在 `LBM_GPU_BLOCK_DIM` **未设**时生效；显式值（含 `0`）完全覆盖。
默认只在纯流编译下启用（热/化学变体寄存器更多）。每个 kind 的正负读数：

| kind | 格式/流送 | 网格 | auto | 旧（显式 0） | 比值 | 逐核读数 |
|---|---|---|---|---|---|---|
| `2d_ab_flow` | 2D AB | 1024×512 | 507.58 MLUPS | 398.94 | 1.272× | collide+stream 0.832→0.635 ms；macro 保持 auto（0.363→0.413 变慢） |
| `2d_aa_main` | 2D AA | 1024×512 | 613.45 | 538.72 | 1.139× | `aa_step_bgk` 主循环 2.346→1.718 ms |
| `2d_et_main` | 2D ET | 1024×512 | 495.19 | 445.61 | 1.111× | `et_step_bgk` 主循环 0.796→0.638 ms |
| `3d_ab_flow` | 3D AB | 128×64×64 | 92.94 | 75.62 | 1.229× | 两个顶层循环 3.654→2.796、3.081→2.820 ms |

**保持 auto（1024 实测更差，别再设）**：2D SLBM（701→590）、3D AA（356→287）、3D SLBM（525→265）、ax AB（74.7→74.4）。
补充扫描（2026-12-08，填掉最后的未测点）：2D AA/ET 在 768 → 428.0 / 265.0（对比 1024 的 588.5 / 482.5）；
3D AA/SLBM 在 512 → 267.9 / 244.8（对比 auto 的 356 / 525）⇒ 全部更差，现有默认不变。
2D AB 的 macro 核也保持 auto（与 flow 核偏好相反，这是逐核设值的理由）。

**大网格复核（2026-12-08，同一旋钮扫 0/512/1024）**：2D AB 2048×1024 → 434.2/445.5/**506.6** MLUPS（1.167×）；
3D AB 256×128×128 → 61.3/66.6/**83.3** MLUPS（**1.358×**）。3D 在小网格上 1.229×、大网格上 1.358× ⇒
默认值在更大工作集上收益更大，不是小网格假象。证据 `gpu_block_dim_sweep_{2d_ab_2048x1024,3d_ab_256x128x128}_2026-12-08.json`、
3D 细扫 `gpu_block_dim_sweep_3d_ab_fine_2026-12-08.json`（256/512/768/1024 → 79.4/88.9/83.5/92.6，1024 最高）。

证据：整步 A/B `ab_blockdim_default_{2d_aa,2d_et,3d_ab}_{old,new}_2026-12-08.json`；
逐核 `gpu_kernel_profile_{2d_aa,2d_et,3d_ab}_blockdim_{0,1024}_2026-12-08.json`；
位级门 `lbm2d_block_dim_bitwise_ab_{ab,aa,et}_2026-12-08.json`、`lbm3d_block_dim_bitwise_ab_ab_2026-12-08.json` 全 PASS。
2D 位级门新增 `--streaming {ab,aa,et}`：AA/ET 每步从分布函数恢复 v，只播种 v 会被抹掉（R70 会读到空洞的「相同」），
故非 AB 臂改为给两个偏轴分布加线性扰动；两臂 peak_u ≈ 8.7e-3。

## 4.15 3D AB 碰撞结果直接进流送（2026-12-08）

`_ab_fluid_point` 原先把每个碰撞后的分布写回 `f_comp`，紧接着 `_ab_fluid_streaming` 再从 `f_comp` 读回来
（每格每步 19 次 store + 19 次 load）。现在碰撞结果以寄存器值直接传给 `_ab_stream_fluid_pop(..., f_pop)`；
`f_comp` 在「碰撞→流送」窗口内没有别的读者（AB 的边界核都操作 `F_comp`，宏量趟随后把 `F→f` 拷回），语义不变。

- **不是逐位（已量化）**：第 1 步哈希相同；第 2 步起少数分量差约 1 ulp（LLVM 对未落盘的表达式做 FMA 缩并，
  显式 cast 到 f32 也消不掉）；1000 步后各场的和最多差约 1 ulp、峰值速度约 4 ulp，无放大趋势。
  与已出货的「`sync_macro_from_f` 只扫边界面」同一类（该处文档明写 not bit-identical、≤1 ulp）。
- **GPU 实测**（RTX 4060 Laptop，128×64×64，AB，200/50/3，热闸 PASS）：92.94 → **108.87 / 108.76 MLUPS**
  （两次独立重复）= **1.171× / 1.170×**。
- **融合后的 block_dim 复扫**（128×64×64）：0/512/768/1024 → 95.5/110.3/108.1/**111.7** MLUPS（1.169×），
  1024 仍最高。
- **融合后的逐核占比**（同一网格，默认值）：`ab_step_fluid` 两个循环 1.831 + **2.924 ms**（61 %）+
  时钟发布 0.020；碰撞+流送循环从融合前的 3.654 ms 降到 1.831 ms，**宏量+F→f 拷贝成了最大单项**。
- 证据：`3d_ab_fused_stream_step_perf{,_repro}_2026-12-08.json`、`gpu_block_dim_sweep_3d_ab_fused_2026-12-08.json`、
  `gpu_kernel_profile_3d_ab_fused_2026-12-08.json`；
  位级探针 `ab_fused_stream_bitwise_{1,2,5,20,200,1000}step_2026-12-08.json`（`scripts/experiments/ab_fused_stream_bitwise.py`，
  两棵源码树逐场 SHA-256 + R70 活性腿）。
- **乒乓（opt-in，2026-12-08 扩到 3D）**：`LBM_AB_PINGPONG=1` + 纯流时，AB 步交替 `f_comp`/`F_comp`，
  宏量趟不再拷回。**全周期**：3D 128×64×64 实测 108.87 → **135.09 MLUPS（1.241×）**，规范场（rho/v/`f_comp`）
  20 步与 200 步 CPU A/B 都**逐位相同**（同 SHA-256）。2D 1024×512 在现行默认下 4 次交错运行：
  拷贝 484.8 / 503.9、乒乓 **587.2 / 588.5** ⇒ **1.211× / 1.168×**，控制臂 1.039× / 1.002×，
  `assess` = **RESOLVED**（required 5.9 %）。2D 的逐次读数有约 4 % 波动，507.58 是早先一次偏高的拷贝读数。
  **NEE 壁面盒**（x 周期、y/z 墙；NEE 核改为编辑规范缓冲）：宏量寄存器化后同一窗口背面-背
  3D 154.83 → **181.78（1.174×）**、2D 482.36 → **558.43（1.158×）**，但**不逐位**：
  3D 20 步峰值速度相对差 ~9e-7、200 步 ~7e-7，rho_dev 在 200 步内不变（数 ulp，不放大）。
  导出/checkpoint 前先 `ab_normalize()`（2D 此前只定义了它却没人调用，本轮补上）。
  **默认必须关，而且不只是数值带问题**：乒乓模式下 `f_comp` 只在偶数奇偶是规范缓冲，奇数步之后
  任何按名字读 `f_comp` 的代码（测试、用户脚本、导出）都会读到旧值；除非整个求解器改成按奇偶访问，
  乒乓只能是 opt-in。**显著性**（4 次交错运行，带 identity-tree 控制臂）：real 1.1775× / 1.1739×，
  control 0.9921× / 0.9890× ⇒ `ab_significance.assess` = **RESOLVED**（required 1.6 %，最小真实效应 17.4 %）。
  证据
  `3d_ab_pingpong_step_perf_2026-12-08.json`、`3d_ab_nee_box_step_perf_{copy,pingpong}_2026-12-08.json`、
  `3d_pp_sig_{copy_a,pp_a,copy_b,pp_b}_2026-12-08.json`、
  `2d_ab_pingpong_default_step_perf_2026-12-08.json`、`2d_ab_nee_box_{copy,pingpong}_step_perf_2026-12-08.json`。
- **宏量在寄存器里累加（2026-12-08）**：3D 宏量趟原先直接 `self.v[i] +=` / `self.rho[i] +=`，
  19 次展开迭代各是一次全局读改写（LLVM 无法跨 `f_next` 的 store 前推，缺 noalias 证明）。
  改为局部累加、每场只写一次（与 2D 同构）。实测 108.87 → **161.52 MLUPS（1.484×）**；
  乒乓臂 135.09 → **191.83**；大网格 256×128×128 83.28 → **130.39（1.566×）**。
  修后逐核（128×64×64）：宏量 2.924 → **1.338 ms（41.5 %）**，碰撞+流送 1.866 ms（57.9 %）
  ⇒ 现在的最大单项换回了碰撞+流送。**不逐位**：寄存器链在 fast-math 下可重结合，而内存依赖链不可，
  故差数 ulp（20 步峰值速度相对差 ~7.5e-7），与已出货的 `sync_macro_from_f` 面扫化同类。
  证据 `3d_ab_macro_local_acc_step_perf_2026-12-08.json`、`3d_ab_macro_local_acc_pingpong_step_perf_2026-12-08.json`、
  `ab_macro_local_acc_20step.json`。
  **同型扫描（AST，找 `self.<field>[i] +=` 落在 `ti.static(range(N))` 内）**：全仓只剩 7 处，
  没有第二个 19 方向实例——接口热流 4 方向（2D/3D/ax 各两处 dS）与物种 7 方向（3D 标量宏量两处）。
  它们的循环长度只有 4/7，且都在热/化学路径上，收益远小于流场那次；暂不动（再动是又一次 few-ulp 默认路径差）。
- 大网格尚未复测；若项目要求严格逐位，回退只需还原三个 helper。
