# GPU 带宽与算力核算：上限、实际值与瓶颈归因（2026-12-06）

> 证据报告，回答用户问题：估算本机 GPU 的最大带宽/算力与实际带宽/算力，并分析原因。
> 所有数字来自本目录内已入库的 JSON；本报告只做汇编与归因，不引入新读数、不重述跨树历史 MLUPS（AGENTS G1/R72）。
> 硬件：RTX 4060 Laptop GPU，驱动 591.86，Taichi 1.7.4；现场探测脚本 `scripts/bench/gpu_roofline.py`。
> 换机器或换树必须现场重测，本报告数字不可跨机搬运。

> **勘误 / 补强（2026-12-07，锚 `e-2026-12-07-flop-census`）**：§3.1 的「每格约 250 FLOP」是手估。
> 现已由只读 AST 普查 `scripts/experiments/ab_flop_census.py` 取代为**源码下界**：BGK 碰撞 331 +
> 宏量 9 = **340 FLOP/格/步**（MRT 208+9=217），证据 `ab_flop_census_2026-12-07.json`（带 NO TEETH
> 与循环展开变异门 `tests/misc/test_ab_flop_census.py`）。按本报告 §2 的 389.92 MLUPS 得
> **132.6 GFLOP/s = 实测 FMA 峰（6649.4）的 1.99 %**——比手估的 1.3 % 略高，但结论方向不变：
> 算力远不是瓶颈（带宽侧已达 37 %），优化方向仍必须是省访存。此锚只指向新证据，§3.1 正文保持原样（R72）。
>
> **勘误 / 补强（2026-12-07，锚 `e-2026-12-07-ab3d-flop-census`）**：同节「3D AB 更低」的手估同样
> 反了——3D 是 19 方向，源码下界 `ab3d_flop_census.py` 得碰撞 819 + 宏量 19 =
> **838 FLOP/格/步**（约为 2D 340 的 2.5×），证据 `ab3d_flop_census_2026-12-07.json`（带
> 19→1 循环展开变异门 `tests/misc/test_ab3d_flop_census.py`）。按 3D AB 现场 77.41 MLUPS 得
> **64.87 GFLOP/s = 实测 FMA 峰的 0.98 %**——比 2D 的 1.99 % 还低，结论方向更强：3D 比 2D
> 更彻底地受限于访存而非算力。此锚只指向新证据，§3.1 正文保持原样（R72）。

## 1. 上限（硬件实测，非规格纸面）

来源：`gpu_roofline_2026-12-05.json`。

| 指标 | 规格 | 现场实测 | 达峰比例 |
|---|---|---|---|
| 显存带宽 | 256 GB/s（128 bit × 16 Gbps） | copy **216.2 GB/s**，fill 218.4 GB/s | 84.4 % |
| FP32 算力 | 19.08 TFLOPS（3072 核 @ 3105 MHz） | FMA 8 链 **6649.4 GFLOP/s** | 34.9 % |

- copy = 1 读 + 1 写；fill = 纯写；FMA = 寄存器内 8 链，测的是纯算术吞吐。
- **关键比值：机器平衡点 = 6649 / 216 ≈ 30.8 FLOP/B**。算术强度低于它即内存受限，高于它即算力受限。

## 2. 实际（当前树现场读数）

现场读数取自干净空闲窗口（thermal PASS、0 % util、129 MB）的 step-perf 探针，树为各优化提交后的当前树：

| 格式/网格 | MLUPS | ms/step | 来源 |
|---|---|---|---|
| 2D AB 1024×512（524288 格） | 389.92 | 1.33 | `gpu_onsite_2d_1024x512_ab_clock_mirror_2026-12-05.json` |
| 3D AB 128×64×64（524288 格） | 77.41 | 6.79 | `gpu_onsite_3d_128x64x64_ab_clock_mirror_2026-12-05.json` |

**2D AB 流量→带宽**（`ab_traffic_census_2026-12-06.json`，population 字节数经 AST 从 `src/LBM/LBM2D/_flow.py` 逐核核对）：

- 分布场：每格每步 9 方向各 1 读 1 写 × 4 B × 2 趟（collide+stream / F→f 宏量）= **144 B**；
  aux（rho/v/wall_mask/solid/drho 等）上界 60 B ⇒ **204 B/格/步**。
- 389.92 MLUPS × 204 B ⇒ **79.5 GB/s = 实测 copy 的 36.8 %**；只算分布场 56.1 GB/s = 26 %。

**3D AB 流量→带宽**（`ab3d_traffic_census_2026-12-06.json`）：

- 3 趟 population（原地 collide 写 f_comp → f→F_comp 流送 → F_comp→f_comp 宏量）× 19 方向 × (读+写) × 4 B = **456 B**，aux 60 ⇒ **516 B/格/步**。
- 77.41 MLUPS × 516 B ⇒ **39.9 GB/s = 实测 copy 的 18.5 %**。

## 3. 归因：为什么只吃到 1/4 到 1/5 的带宽

### 3.1 算术强度极低 ⇒ 稳稳在内存受限一侧

2D AB 每格约 250 FLOP：按含 aux 的 204 B 算是 1.2 FLOP/B，只按分布场 144 B 算也才 1.7 FLOP/B，3D AB 更低——都远低于机器平衡点 30.8 FLOP/B。
所以**优化方向必须是省访存，不是省算术**：FMA 只跑到 34.9 % 不是瓶颈，把它拉满也无助于端到端。

### 3.2 同一格分布场被整场扫两遍/三遍

- 2D AB：collide+stream 一趟读 9 写 9 到 F_comp，宏量趟再读 9 写 9 回 f_comp（F→f 拷贝）。
- 3D AB：三趟，每趟全网格 19 方向。
- `format_pass_census_2026-12-06.json` 给出当前树的遍数结构：2D AB=2、AA=1、ET=1、SLBM=0（无 population 场，
  但在 9 方向循环内拉 rho/u_slbm 邻居——**0 遍 ≠ 0 流量**，见 `format_macro_bytes_2026-12-06.json`：
  SLBM 宏量访存下界 244 B，反而高于 AB 的 52 B）。

### 3.3 融合上限只有 2× / 3×，不是早先说的 3–4×

pull 式单核内，每个方向仍须**读一次邻居、写一次自己**，所以每格每步 population 下限是 9×2×4 = 72 B（2D）、
19×2×4 = 152 B（3D）。相对当前 144 / 456 B 恰好是 **2×（2D）/ 3×（3D）**。
早先 devlog 写「融合省 3–4× / 36 B」是错的，已在 `ab_traffic_census_2026-12-06.json` 与 CHANGELOG 更正。
融合本身要求把 collide、stream、宏量并进**一个** kernel 并让邻居值留在寄存器——与 AGENTS R10（当前 2D 8 核 /
3D 6 核的分核边界）冲突，属**新内核族设计**，不是现有旋钮能调出来的，本轮不做。

### 3.4 host 侧开销与小网格

逐步剖析（256×64 AB，读数见 devlog 2026-12-05）：step() 1156 µs 里内核实算仅 ~155 µs，其余 ~1000 µs 是 launch × 4（~90 µs/次）
与 Python 胶水；每步 0-D 字段读/写（时钟、奇偶、化学计数器）各 ~120 µs 且**与网格无关**。
这些已通过 host 镜像（时钟/奇偶/化学门/延迟 gate）与 NEE+sync、SLBM sync 的 launch 合并逐项消除，
逐位/门证据见 `session_kernel_gates_consolidated_2026-12-06.json` 及各 `*_mirror_*.json`。
小网格（256×64，15–25 MLUPS）被 launch 钉死，旋钮（block_dim、step sync interval）几乎无效，与现场读数一致。

## 4. 结论与已封死方向

- **瓶颈定性**：访存受限，吃到 26 %（分布场）/ 37 %（含 aux）的可用带宽；算力不是瓶颈。
- **可达到的上限**：把 population 从 2/3 趟融成 1 趟，最多 2× / 3×，需新内核族（R10 边界内不可达）。
- **已封死**（各有读数/门，勿重试）：乒乓跳过 F→f 拷贝（NEE 壁面 1 ulp 不可位级、实测仅 1.075×）、
  删 `sync_macro_from_f`（REG/BOUZIDI 唯一宏量来源）、3D/ax 关步末同步、ax 删 `ti.sync()`（1.058×，L12 有意保留）、
  ax 条件清零标量 G（安全门阻止）、去掉第 4 次 launch（race）。
- **仍待 GPU 空窗的读数**：NEE+sync 合并、SLBM sync 折叠、AoS/SoA 布局的实测加速比。
  现场 ramp400to1000 长跑占用设备期间，任何读数按 R59 判无效（`CONTENDED_OR_INVALID`）。

## 5. 复现方式

```pwsh
# 上限：硬件 roofline（需独占 GPU）
.\.venv\Scripts\python.exe scripts/bench/gpu_roofline.py --out tests/docs/experiments/gpu_roofline_<date>.json
# 流量普查：纯 stdlib AST，无需 GPU，带 NO TEETH 门
# --mlups 取同格式/网格的现场读数值，--roofline 取实测 copy_gbs 的 roofline JSON
.\.venv\Scripts\python.exe scripts/experiments/ab_traffic_census.py --format 2d --mlups 389.92 --roofline tests/docs/experiments/gpu_roofline_2026-12-05.json --out <out.json>
.\.venv\Scripts\python.exe scripts/experiments/ab_traffic_census.py --format 3d --mlups 77.41 --roofline tests/docs/experiments/gpu_roofline_2026-12-05.json --out <out.json>
.\.venv\Scripts\python.exe scripts/experiments/format_pass_census.py --out <out.json>
.\.venv\Scripts\python.exe scripts/experiments/format_macro_bytes.py --out <out.json>
# 现场 MLUPS：step-perf 探针，必须 GPU 空闲窗口
.\.venv\Scripts\python.exe scripts/bench/lbm_step_perf_probe.py --format 2d --arch cuda --nx 1024 --ny 512 --streaming ab --seed-gradient --steps 100 --warmup 30 --repeats 2 --out <out.json>
```
