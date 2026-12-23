# DEM Taichi 显式 arch 与最大颗粒数实测 — 验收设计 v1

Role: 本文件是画布第 4 节点「验证设计」的交付物，消费方为下游「验证开发成果」与「判断验收」节点。
它只定义**判据、顺序、口径与 verdict 模板**，不替编写代码实现，不替下游跑门或写结论。
Callers: 下游按 §7 顺序执行、把实测数字填入 §8 模板；Lead 据此判定 A–E 的交付状态。

纪律（CONTRIBUTING.md）：R59「通过」= 道次 + 收集/通过数 + commit/树名，SKIP ≠ 绿；
R62 门必须有牙（自证读到了文件/分母/基线，0 文件即 NO TEETH 非 0 退出）；
R63 门槛写来源并先证可达；R68 证据落 `tests/docs/experiments/` 或 `scripts/experiments/`；
R07 8 个线程变量串行化；R92 温度/负载闸；R72 历史读数不回写正文。

## 0. 现场事实（设计时刻，历史读数，下游必须重探）

- 树：`develop @ 35779c276`，2026-12-02。`.venv/Scripts/python.exe scripts/detect_arch.py`
  输出 `nvidia-smi: not present` / `recommend: cpu`，exit 1 → **本机 GPU 不可用**。
- 同次在临时 `.py` 中实测 `ti.init(arch=ti.cuda)`：Taichi 1.7.4 打印
  `Arch=[<Arch.cuda: 3>] is not supported, falling back to CPU`，
  `str(ti.lang.impl.current_cfg().arch) = "Arch.x64"`、`cuda=False`，**init 不抛异常**（静默回落，
  这正是 G2 要挡的情形）。既有同机证据见
  `tests/docs/experiments/dem_verify_dev_2026-12-01/verification_summary.md:3,20`；探测写法见
  `scripts/experiments/dem_coupling_perf_probe_2026-12-01.py:61-84`（检查解析后的 arch 是否含
  `cuda`，不是只看 init 是否抛异常）。
- 本设计因此以 **GPU 不可用分支为主线**，同时保留 GPU 可用分支的完整判据；下游在最终树上必须
  重新执行 §2 G0 并把读数绑最终 commit，不得直接引用本节读数。

## 1. 交付物存在性清单

| 交付物 | 期望路径（实现若改名，须在报告里登记实际路径） | 存在性验收 |
|---|---|---|
| 显式 arch 选择 | 至少一条：`demModel.arch`/`basic.arch` 严格键（`src/DEM/_config.py` + 需要的 loader），或 `DEMSystem(..., arch=...)` API 参数（`src/DEM/_core.py`） | `grep` 能定位键/参数；`load_config`/构造能取到值；默认仍是 `ti.init(arch=ti.cpu)` |
| GPU 可执行内核路径 | `src/DEM/_core.py` / `src/DEM/_contact.py` / `src/DEM/_neighbor.py` | 满足 §2 G3：一次物理步仍只有 1 个 `@ti.kernel`，GPU 路径不得保留 `ti.loop_config(serialize=True)`；cell list 若改并行须有正确性门 |
| 现场探测脚本 | 复用 `scripts/detect_arch.py` 或新增 `scripts/experiments/dem_gpu_backend_probe_2026-12-02.py` | 输出请求的 arch、实际解析的 arch、nvidia-smi 读数；GPU 不可用时明确 SKIP，exit 语义写进报告 |
| 容量阶梯脚本 | `scripts/experiments/dem_gpu_capacity_probe_2026-12-02.py`（可复用 `dem_perf_probe_2d_2026-12-01.py` 的计时口径） | 可 `git checkout` 后复跑；参数 `--arch cpu|cuda`、`--ndim 2|3`；原始读数落 JSON |
| 门 | 新增或扩展 `tests/dem/test_dem_*arch*.py` / `tests/misc/test_dem_arch*.py` / `scripts/experiments/*arch*gate*.py` | §2 G1–G5 每条都有静态与动态腿，且有牙守卫 |
| 证据 | `tests/docs/experiments/dem_gpu_backend_verification_<日期>.{md,json}`（下游定名后回填） | 含 commit、机器、arch 解析结果、每档原始读数、NaN/热闸字段、verdict |
| 文档 | `docs/design/dem-module.md`、`docs/design/multiphysics-capability-matrix.md`、`CHANGELOG.md [Unreleased]`、`docs/devlog/2026-12/2026-12-02.md`（追加）、`docs/INDEX.md`（仅当新增 `docs/` 文件时） | 中文；CHANGELOG 写「旧行为→新行为+理由+退役条件」（R85）；devlog 索引用 `python scripts/maintenance/split_legacy_devlog.py --index-only` 刷新 |
| 提交 | `develop` 上一个 commit，仅 `git add` 本次显式路径 | `git show --stat`、`git log --oneline -3`、`git ls-remote`/`git rev-parse origin/develop` 对齐 |

**红线**：
1. `src/DEM/_core.py` 基线恰好 **500 行**、`src/DEM/_config.py` **496 行**（`develop @ 35779c276`），
   R18 上限 500 行 ⇒ 新增 arch 逻辑必须拆到新模块或挪出，不得直接加行越界；下游须实测新树行数。
2. 默认行为零回归：无显式 arch 时 `ensure_taichi()` 仍 `ti.init(arch=ti.cpu)`、已有 runtime 不动；
   原位级数值/门行为不变；`DEMSystem.__init__` 既有参数名与默认值不变（R37–R47）。
3. 既有演示产物不得改写：`configs/dem_flow_coupled_2d.yaml`、
   `docs/figures/dem_flow_coupled_2d.gif`、`tests/docs/experiments/dem_flow_coupled_gif_2026-12-02.json`
   （`git diff --exit-code -- <三路径>` 必须为空）。
4. 工作树有大量预存脏文件，只 `git add` 本任务显式路径；不碰 GIF/红线产物。

## 2. 逐条判据

记下游选定实现中的 arch 值为 `A_req`（`cpu|cuda|gpu|vulkan` 之一，词表与
`src/LBM/config/_config_loader.py:260-261` / `src/cli.py:97` 一致），实际解析值为 `A_real`
（`str(ti.lang.impl.current_cfg().arch)`）。

### G0 — 现场 GPU 探测（先于所有容量读数）

| 项 | 判据 |
|---|---|
| 静态 | 探测脚本必须同时查 `nvidia-smi`（型号/显存/驱动）与真实 Taichi 内核试跑（`scripts/detect_arch.py` 的临时 `.py` 方法），不能用「驱动在」代替「内核能跑」 |
| 动态 | 输出机器可读字段：`nvidia_smi`、`ti_arch_requested`、`ti_arch_resolved`、`gpu_available`、`reason`；GPU 不可用时 `gpu_available=false` 且理由含 `not present` 或 `fell back to Arch.x64` |
| 无牙守卫 | 若脚本在 GPU 不可用时仍输出任何 `ms_per_frame` 的 GPU 行，或 `gpu_available=true`，G0 FAIL（伪造读数红线） |
| 命令 | `.venv/Scripts/python.exe scripts/detect_arch.py`（当前 exit 1）与（若新增）probe 脚本 `--probe-only`；读数写入证据 JSON |

### G1 — arch 严格键 / API 参数与登记（R16/R49/R55）

| 项 | 判据 |
|---|---|
| 静态 | 若走 config 键：`A_req` 的键名同时出现在 `src/DEM/_config.py` 的 `_TOP_KEYS`、`DemConfig` 字段、`configs/dem_flow_coupled_2d.yaml` 之外的至少一份文档说明；若走 API 参数：出现在 `DEMSystem.__init__` 签名与 `docs/design/dem-module.md` |
| 动态-合法 | `A_req=cpu` 构造/加载成功且 `A_real` 含 `x64`/`cpu`；显式写默认值不得改变在位数值 |
| 动态-非法 | 未知键（如 `archX`）、未知枚举（如 `Arch.CUDA` 字符串或 `turing`）、不支持组合必须 raise，文案点名键+合法值+指路（R16）；不得猜默认值 |
| 动态-默认 | 不传 arch 时 `ti.init(arch=ti.cpu)` 路径与改动前一致；已有 runtime（如测试夹具先 `ti.init(arch=ti.cpu, cpu_max_num_threads=1, default_fp=ti.f32)`）构造 DEM 时不重复 init、不切后端 |
| 无牙守卫 | 同一份配置删掉 arch 键后必须仍能加载（默认腿活着）；把合法键改成未知键必须 FAIL；两条同时成立才算门有牙 |
| 命令 | `pytest tests/dem/test_dem_config.py tests/dem/test_dem_config_cases.py -q` + 新增 arch 门（默认道）

### G2 — 拒绝静默回落（R16 核心）

| 项 | 判据 |
|---|---|
| 动态 | 请求 `cuda` 但 `A_real` 不含 `cuda`（本机实测为 `Arch.x64`）时，代码必须响亮 raise/返回阻塞，文案点名 `requested=cuda, resolved=Arch.x64` 与「GPU 不可用」；**不得**继续用 CPU 跑物理并声称 GPU 路径已测 |
| 对照 | 同一脚本请求 `cpu` 必须正常跑完 ≥1 步（证明失败是后端拒绝而非通用异常） |
| 无牙守卫 | 若实现只检查 `hasattr(ti, "cuda")` 或只看 `ti.init` 是否抛异常，此门必须 FAIL（本机两者都可能「看起来成功」） |
| 命令 | 新增 arch 门subprocess腿；复用 `dem_coupling_perf_probe_2026-12-01.py:66-70` 的判定写法 |

### G3 — 不破坏既有架构红线（R10/R12/R13/R15/R17/R18/R37–R47/R07）

| 项 | 判据 |
|---|---|
| R10 | 每个物理步仍只有 1 个 `@ti.kernel`；`ti.loop_config(serialize=True)` 仅在 CPU 路径保留，GPU 路径不得整段串行；`@ti.func` 全内联 |
| R12/R18 | 编排入口名与 `_kernel` 尾巴不变；`src/DEM/*.py` 每文件 ≤500 行；不存在同名定义遮蔽（`tests/misc/test_no_shadowed_definitions.py`） |
| R13 | 2D/3D 同角色同算术；若改到 LBM loader 的 `basic.arch`，三格式（2D/3D/ax）配置加载路径都要核对；DEM 本身无 ax 格式，不得虚构 ax 腿 |
| R15/R17 | DEM 模块 `Role:`/`Callers:` 头仍活着且标识符存在；Taichi 模块不得有 `from __future__ import annotations` |
| R07 | 所有阶梯脚本与门进程显式设置 6 个线程变量（`TI_CPU_MULTI_THREAD=0` 等，共 8 个命名见 `tests/conftest.py`），不并发跑腿 |
| 无牙守卫 | AST 扫描脚本必须报告扫描文件数（期望 `src/DEM/*.py` 10 个，实际数写入证据）；0 文件 / 0 kernel ⇒ NO TEETH exit 1；把 `serialize=True` 手工插回 GPU 路径 ⇒ 门必须 FAIL |
| 命令 | `make lint`、`make annotations`、`python scripts/experiments/module_role_inventory.py --check`、`python scripts/experiments/module_role_header_audit.py`、`python scripts/experiments/extract_kernel_formulas.py shapes`、`pytest tests/misc/test_no_shadowed_definitions.py -q` |

### G4 — 默认 CPU 数值不回归

| 项 | 判据 |
|---|---|
| 静态 | 既有门源码/阈值无删除无放宽（R86：旧契约翻极性而非删腿）；`git diff -- tests/dem/_gates.py tests/dem/_metrics.py` 若改了判据必须在报告中逐条说明 |
| 动态 | 默认道 `make test-fast`（= `pytest -m "not slow"`）绿，记录收集数/通过数；`DEM_GATES=1` 相关 DEM 门绿（至少 freefall / packing / coupling / one-way / checkpoint / s-pipe parser 腿） |
| 位级/数值 | 既有 23 门 / 180 数值 metric 与 `tests/docs/experiments/dem_validation_benchmarks_2026-12-01_run3.json` 逐值一致（相对容差 1e-12）或与本树新基线绑定并说明差异原因；不得只跑 parser 腿就说「物理绿」 |
| 无牙守卫 | 报告必须写明分母（门数、metric 数）；若 metric 数为 0 或全部 NEW ⇒ NO TEETH 非 0 |
| 命令 | `pytest tests/dem/ -q`（默认道）、`DEM_GATES=1 pytest tests/dem/ -q`、`DEM_GATES=1 .venv/Scripts/python.exe tests/dem/run_benchmarks.py --isolate ...` |

### G5 — GPU 路径就绪性（本机只能判 SKIP，不能判 PASS）

| 项 | 判据 |
|---|---|
| 静态 | GPU 代码路径可编译/可语法检查（在 CPU 树上 compileall 过）；新增门能在 GPU 机上用同一份脚本跑 |
| 动态（本机） | G0 判无 GPU ⇒ G5 记为 **SKIP（未实测）**，理由「本机 GPU 不可用」；任何 `PASS` 字样都必须附真实 GPU 读数，否则 FAIL |
| 动态（GPU 机） | `A_req=cuda` 且 `A_real=Arch.cuda`；同一简单算例（sparse N=1k + contacting N=1k）GPU 与 CPU 位置/速度全程有限；质心/末态相对差 ≤1e-4（接触顺序不同允许偏差，必须报原始量，不得声称逐位相同） |
| 无牙守卫 | 若 GPU 门在 GPU 机上跑出与 CPU 完全相同且无浮点噪声的读数，须查是否实际仍在 CPU backend（A_real 字段自证） |
| 命令 | `DEM_GATES=1 ... --arch cuda`（GPU 机）；本机只跑 `--arch cpu` 与 `--probe-only` |

### G6 — 容量阶梯（§3 协议）与「最多颗粒」口径

| 项 | 判据 |
|---|---|
| 完备 | 必须报告两个独立数字：①**稳定步进上限**（≥120 连续帧 finite、无 OOM/崩溃/超时）；②**可交互帧率上限**（中位数 ≤33.3 ms/frame，30 fps；另列 ≤16.7 ms/frame，60 fps）；GPU 档只有在 G5 PASS 时才给 GPU 数字 |
| 边界 | 两者都写成「最后通过档 / 首档失败档」的括号区间，不得外推到未测档；失败原因写 OOM / timeout / NaN / 温度 BLOCK / stall |
| 无牙守卫 | 每档记录 active 与 capacity（kernel 按 capacity 循环，二者不等时不得混报）、substeps、NaN 标志；缺任一字段该档作废 |
| 本机 | GPU 不可用 ⇒ 只给 CPU 对照阶梯，明确标注「**本机 GPU 不可用，无法实测上限**」，CPU 数字不得改写为 GPU 上限 |

### G7 — NaN / 有界 / 热闸

| 项 | 判据 |
|---|---|
| 有限性 | 每档 `dem.pos`/`dem.vel`/力缓冲全程 `np.isfinite`；质心在 domain 内；`nan=false` |
| 热闸 | 每档前按 R92 读 `src/LBM/run/thermal_guard.py`（GPU ≥83 °C 或 CPU ≥90 °C ⇒ BLOCK；≥75/80 °C 或 GPU busy ⇒ WARN）；读不到传感器只 WARN 并记 `temperature_unknown`，不写「凉快」；不并发跑腿 |
| 无牙守卫 | 阶梯脚本的 JSON 每档必须有 `thermal_verdict`、`gpu_temp_c`（无 GPU 写 null）、`cpu_temp_c`；全 null 且无 WARN 说明 ⇒ 门 FAIL |

## 3. 容量阶梯协议（两分支共用计数口径）

**参数口径**：2D 圆盘 / 3D 球，`radius=2.5e-4 m`、`density=2500`、`dt=1e-5`、`substeps=auto`（记录
`_substeps()`）、`WARMUP=20`、`TIMED=100`、每档 5 pass 取 `ms_per_frame` 中位数，`time.perf_counter`
只包 `system.step(TIMED)`（JIT 编译在 warmup 中排除），与
`scripts/experiments/dem_perf_probe_2d_2026-12-01.py:47-70` 同口径。
布局两腿：`spacing_factor=4`（sparse，测纯容量开销）与 `1.0`（contacting，测接触开销）；
2D 域边长 `side·spacing + 2r`（`side=ceil(sqrt(N))`），3D 用立方根等效；`capacity=active=N`
（不得沿用旧探针 capacity=1024 的固定容量去报最大颗粒数）。

**阶梯**：`N = 2^10, 2^12, 2^14, 2^16, 2^18, 2^20`（1k/4k/16k/65k/262k/1.05M）；每档预算上限
10 分钟；`ms_per_frame > 1000` 或热闸 BLOCK 或 NaN/OOM 即停该分支并记首档失败原因。

| 分支 | 执行条件 | 额外记录 | 输出口径 |
|---|---|---|---|
| GPU | G0 `gpu_available=true` 且 G5 PASS | `nvidia-smi --query-gpu=memory.used,temperature.gpu,utilization.gpu` 每档前后各一次；显存峰值、温度峰值、VRAM OOM 报错原文 | GPU 稳定步进上限 + GPU 30/60 fps 上限，均带括号区间 |
| CPU（本机） | G0 `gpu_available=false` | 内存占用（psutil）、CPU 温度/负载、R92 verdict | CPU 对照阶梯，**明确不是 GPU 上限**；GPU 数字写「无法实测」 |

**GPU 就绪后可复现命令**（本机不得执行后写成 GPU 结果）：
```
.venv/Scripts/python.exe scripts/experiments/dem_gpu_backend_probe_2026-12-02.py --probe-only
DEM_GATES=1 .venv/Scripts/python.exe scripts/experiments/dem_gpu_capacity_probe_2026-12-02.py --arch cuda --ndim 2 --out tests/docs/experiments/dem_gpu_capacity_<日期>.json
```
脚本必须把 `--arch` 与 `ti_arch_resolved` 都写进 JSON，并在 `gpu_available=false` 时对所有 GPU 档写
`status="SKIP"`、`state="unavailable"`、`reason="GPU unavailable on this machine"`（参照
`tests/docs/experiments/dem_coupling_perf_probe_2026-12-01.md` 的 GPU 行写法）。

**JSON 最低字段**：`commit`、`date`、`machine`（OS/Python/Taichi 版本）、`nvidia_smi`、
`ti_arch_requested`、`ti_arch_resolved`、`gpu_available`、`reason`、`rows[]`；每 row：
`n`、`active_particles`、`capacity`、`ndim`、`layout`、`spacing_over_diameter`、`substeps`、
`ms_per_frame`（5 pass 原值数组+中位数）、`finite`、`nan`、`vram_mb`、`gpu_temp_c`、
`cpu_temp_c`、`thermal_verdict`、`status`、`stop_reason`。
MD 由脚本从同一 JSON 生成（R68：表可复算、每行可否证）。

## 4. A–E 验收映射与诚实性判定

| 用户条款 | 对应判据 | 判定门槛 |
|---|---|---|
| A 代码 | G1/G2/G3/G4 | 默认 CPU 位级/门不回归；显式 arch 响亮失败非法值；R10/R12/R18/R15/R17/R07 全绿；行数 ≤500 |
| B 验证 | G0/G5/G6/G7 | GPU 可用 → 两口径上限均有真实读数；GPU 不可用 → 不伪造、CPU 对照 + 可复现脚本/门，整体写「部分交付/阻塞」 |
| C 门 | G1–G6 全部有牙守卫 + `make lint` + 默认道 + `DEM_GATES=1` | 未跑 slow/sweep/全量不得写绿（R59）；读数绑 commit 落 `tests/docs/experiments/` |
| D 文档与提交 | §1 文档行 | 中文、索引刷新、只 add 显式路径、develop push 后 HEAD=`origin/develop` |
| E 汇报 | §8 模板 | 中文：GPU 是否可用、代码改动、最多颗粒或原因、已验/未验、commit + 文件链接 |

**不允许的写法**（出现即判 FAIL）：「GPU 上限 ≈ CPU 上限 × 系数」的外推；把 `--probe-only` 或只写脚本
当成实测完成；把 SKIP 计入 PASS；把默认道绿写成 slow 绿；无 commit/无机器/无分母的读数。

## 5. 门槛来源速查

| 门槛 | 来源 |
|---|---|
| arch 词表 `cpu|cuda|gpu|vulkan` | `src/LBM/config/_config_loader.py:260-261`、`src/cli.py:97` |
| 静默回落判据 `cuda in A_real` | `scripts/experiments/dem_coupling_perf_probe_2026-12-01.py:66-70` |
| 1 个 `@ti.kernel` / 无 GPU 串行 | R10 + `src/DEM/_core.py:406-472`（`ti.loop_config(serialize=True)` 在 418 行） |
| 500 行上限 | R18 + 本树 `_core.py`=500、`_config.py`=496（实测） |
| 30/60 fps 33.3/16.7 ms | 帧预算定义（1/30、1/60 s）；须由实测表自证可达（R63） |
| 温度阈值 75/80/83/90 °C、busy 20 % | R92 + `src/LBM/run/thermal_guard.py:11-15` |
| CPU 位级 1e-12 | `tests/docs/experiments/dem_round5_verify_2026-12-01.md` 既有 180 metric 口径 |
| 计时口径 WARMUP/TIMED/5 pass | `scripts/experiments/dem_perf_probe_2d_2026-12-01.py:33-34,47-70` 与耦合探针 `dem_coupling_perf_probe_2026-12-01.py` |

## 6. 下游执行顺序

1. 重跑 G0（绑最终 commit）→ 2. `make lint` + `make annotations` + R15/R12 静态门 →
3. G1/G2 新门（默认道 + 负控）→ 4. `make test-fast` 记收集/通过数 →
5. `DEM_GATES=1` 相关 DEM 门 + `run_benchmarks.py --isolate` → 6. G3 AST / 行数 / 三格式核对 →
7. G5（本机 SKIP；GPU 机才跑 cuda 档）→ 8. G6 阶梯（按 G0 分支）+ G7 热闸 →
9. 生成 JSON+MD 证据并核 commit → 10. 文档/CHANGELOG/devlog 追加 → 11. 只 add 显式路径、提交、
   push、核对 `HEAD == origin/develop` → 12. 填 §8 verdict 交「判断验收」。
不得跑 slow/sweep/全量后把它们写成默认道绿；如跑了必须单独标注道次与数字（R59）。

## 7. 交付状态判定

- **完整交付**：A 全过 + G0 true + G5/G6 有真实 GPU 双口径上限 + C/D/E 全过。
- **部分交付/阻塞（本机预期）**：A 过 + G0 false + CPU 对照与 GPU 就绪脚本/门齐备 +
  明确写「本机 GPU 不可用，无法实测上限」+ 未验项逐条列出。缺 GPU 双口径数字**不是**完整交付。
- **FAIL**：任何伪造 GPU 读数、静默回落未报错、默认 CPU 门/数值回归、门无牙、证据未绑 commit、
  越过 500 行、改动既有 GIF/红线产物、提交夹带无关脏文件。

## 8. Verdict 模板（下游填写，缺一不可）

```
结论: 完整交付 / 部分交付(阻塞) / FAIL   (commit <sha>, develop; HEAD==origin/develop: 是/否)
道次: make test-fast 收集 N/通过 M; DEM_GATES=1 收集 N/通过 M; 是否跑 slow/sweep/全量: <是/否(标注)>
GPU 重探: nvidia_smi=<...>; ti_arch_requested=<...>; ti_arch_resolved=<...>; gpu_available=<...>; 日期=<...>
代码改动: arch 入口=<实际路径+键/参数名>; 默认=<...>; 非法值=<...>; 新增文件=<...>; 最大行数=<...>
门读数: G1=<...>; G2=<...>; G3(AST/行数/R15/R12)=<...>; G4(180 metric/门数)=<...>; G5=<PASS/SKIP+理由>
容量: GPU 稳定步进上限=<N 或 无法实测>; GPU 30fps 上限=<...>; GPU 60fps 上限=<...>;
      CPU 对照 sparse/contacting=<N:ms/frame,...>; 首档失败原因=<...>; 边界区间=<(last pass, first fail)>
NaN/热: finite=<...>; nan=<...>; vram_mb=<...>; gpu_temp_c=<...>; cpu_temp_c=<...>; thermal_verdict=<...>
证据: JSON=<路径>; MD=<路径>; 生成命令=<...>; commit 绑定=<是/否>
文档: dem-module=<...>; capability-matrix=<...>; CHANGELOG=<...>; devlog e-2026-12-02-06=<...>; 索引=<...>
防回归: 三件既有产物 git diff 为空=<是/否>; 门判据无删除/放宽=<是/否>
未验/阻塞: 本机 GPU 不可用，无法实测上限=<是/否>; 其他=<...>
```
