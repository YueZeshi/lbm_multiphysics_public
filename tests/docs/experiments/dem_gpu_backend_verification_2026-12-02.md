# DEM Taichi 后端选择验证证据（2026-12-02）

角色: 验证开发成果（agent-96）; 消费方: 判断验收 / Lead。
Callers: `tests/docs/experiments/dem_gpu_backend_acceptance_design_2026-12-02.md`（判据来源）; 上游【编写代码】与【验证设计】交付物。

- 树: `develop @ 35779c276`（未提交的工作树改动）; 日期 2026-12-02; Windows，Python 3.12.12，Taichi 1.7.4（llvm 15.0.1, win），16 CPU。
- R07 环境: 全部 Taichi 腿显式 `OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=NUMEXPR_NUM_THREADS=VECLIB_MAXIMUM_THREADS=1`、`TI_CPU_MULTI_THREAD=0`，串行执行。
- 总判定: **部分交付 / 阻塞（B）**。A（代码 + CPU 门）已交付；B（GPU 实测）因本机无 GPU 阻塞，全部门 SKIP；C（CPU 对照容量）已交付，GPU 上限未测且不得伪造。SKIP ≠ PASS。

## G0–G7 判决

| 门 | 判定 | 读数（本轮现场 2026-12-02） |
|---|---|---|
| G0 现场重探 | **PASS** | 18:58 重探（不引用设计节点 18:37 读数）：`nvidia_smi=null`、`ti_arch_requested=cuda`、`ti_arch_resolved=Arch.x64`、`gpu_available=false`、`reason="nvidia-smi not present; no NVIDIA GPU"`；真实 CUDA kernel 试跑 stdout 报 resolved=Arch.x64，stderr `nvcuda.dll lib not found` + `falling back to CPU`（静默回落实证）。`scripts/detect_arch.py` exit 1。新脚本 `scripts/experiments/dem_gpu_backend_probe_2026-12-02.py --probe-only` exit 1（GPU unavailable），无 `ms_per_frame` 字段。证据 `dem_gpu_backend_probe_2026-12-02.json`。 |
| G1 arch 键/API | **PASS** | `pytest tests/dem/test_dem_arch.py tests/dem/test_dem_config.py -q` = 19 passed。严格闭集 `cpu|cuda|gpu|vulkan`；非法值 `Arch.CUDA`/`turing`/`archX`/`7` 均 raise 且点名全部合法值；三处接线（`_dem_loader.py`、`__main__.py`、`DEMSystem(..., arch=None)`）由 `basic.arch` 单一真源，无 `demModel.arch`。 |
| G2 拒绝静默回落 | **PASS（本机 CPU 证据）** | `test_silent_cuda_fallback_blocked_on_cpu_host` 与 `test_subprocess_cuda_request_blocked_on_cpu_host` 通过：cuda 请求在 x64 解析下 raise，文案含 `cuda/x64/GPU/unavailable`；cpu 请求被接受并 `step(1)` 通过（`ti.cfg.arch` 读解析结果，非 `ti.init` 返回值）。 |
| G3 静态门 | **部分交付** | `make lint` exit 0；`make annotations` exit 0（1828 文件/145 taichi）；`module_role_inventory.py --check` exit 0（61 模块）；`extract_kernel_formulas.py shapes` exit 0；`test_no_shadowed_definitions.py` 2 passed；新增 `scripts/experiments/dem_arch_ast_gate.py --json` = PASS（files_scanned=11、kernels=2、serialize 点 `_contact.py:69` cell-list exempt + `_core.py:415` CPU-gated，`--self-test` 篡改后正确 FAIL ⇒ 有牙）。`_core.py` 497 行、`_config.py` 496 行（R18 OK）。**未达成**：`module_role_header_audit.py` exit 1（6 GHOST 全在 `LBM3D/_pressure.py`、`LBM3D/_solid_fv.py`、`LBM_ax/_solid_fv_ax.py`，与 DEM 无关的预存脏文件）；全默认道与 23 门套件本轮未跑。 |
| G4 默认 CPU 不回归 | **部分交付** | `pytest tests/dem -q` = **66 passed / 28 skipped / 4 deselected**（默认道，绑 35779c276）。`DEM_GATES=1 pytest tests/dem -q` 启动后 20 分钟未收口，按预算 `job_kill`（无判决，不写绿）；避免 R07 并发后才跑容量腿。全默认道 / 180 指标位级 A/B 本轮未执行。红线三件 `git diff --exit-code`（`configs/dem_flow_coupled_2d.yaml`、`docs/figures/dem_flow_coupled_2d.gif`、`tests/docs/experiments/dem_flow_coupled_gif_2026-12-02.json`）= exit 0（未改动）。 |
| G5 GPU 就绪 | **SKIP** | G0 已证无 GPU：`scripts/experiments/dem_gpu_capacity_probe_2026-12-02.py --arch cuda` 输出 SKIP 行（status=SKIP/state=unavailable/reason="GPU unavailable on this machine"），JSON `dem_gpu_capacity_2026-12-02_cuda_skip.json`，**无任何 GPU `ms_per_frame`**。SKIP 不是 PASS。 |
| G6 容量阶梯 | **部分交付（CPU 对照完成，GPU SKIP）** | 见下表；两种上限分开报告，写最后通过/首档失败区间；GPU 上限本机无法实测。 |
| G7 NaN / 热闸 | **部分交付** | CPU 阶梯所有行 `finite=true`、`nan=false`；每档记录 `thermal_verdict="WARN(GPU temperature could not be read: not proven cool; nvidia-smi not found)"`（R92：传感器读不到只 WARN，不假装凉快），`gpu_temp_c/cpu_temp_c=null`。NaN 注入守卫门本轮未单独执行。 |

## G6 CPU 对照阶梯（2D，WARMUP=20 / TIMED=100 / 5 pass 中位数；capacity=active=N；非 GPU 上限）

| 布局 | N=2^10 | 2^12 | 2^14 | 2^16 | 2^18 | 全部 finite |
|---|---|---|---|---|---|---|
| sparse（4d） | 1.206 | 1.401 | 3.853 | 14.402 | 62.745 | true |
| contacting（1d） | 1.477 | 2.136 | 6.880 | 27.269 | 108.499 | true |

单位 ms/frame（中位数）。证据：`dem_gpu_capacity_2026-12-02_cpu.json`（2^10–2^14）、`dem_gpu_capacity_2026-12-02_cpu_high.json`（2^16–2^18）。

- 稳定步进上限（≥120 finite 帧）：最后通过档 = 2^18（两布局）；首档失败 = **未测**（2^20 因预算未跑），**不得据此宣称上限**。
- 30 fps 上限（≤33.3 ms）：sparse 最后通过 2^16 / 首档失败 2^18；contacting 最后通过 2^16 / 首档失败 2^18。
- 60 fps 上限（≤16.7 ms）：sparse 最后通过 2^16（14.40）/ 首档失败 2^18（62.74）；contacting 最后通过 2^14（6.88）/ 首档失败 2^16（27.27）。
- 上述均为 **CPU 对照**，不是 GPU 容量；GPU 30/60 fps 上限须在 GPU 机上按 G5 PASS 后重跑 `--arch cuda`。

## 本轮新增产物（全部未提交）
- `scripts/experiments/dem_gpu_backend_probe_2026-12-02.py`（G0 机器可读探测）
- `scripts/experiments/dem_gpu_capacity_probe_2026-12-02.py`（G6 阶梯，CPU 实跑 + GPU SKIP）
- `scripts/experiments/dem_arch_ast_gate.py`（G3 AST 门 + 篡改自测）
- `tests/docs/experiments/dem_gpu_backend_probe_2026-12-02.json`
- `tests/docs/experiments/dem_gpu_capacity_2026-12-02_cpu.json`
- `tests/docs/experiments/dem_gpu_capacity_2026-12-02_cpu_high.json`
- `tests/docs/experiments/dem_gpu_capacity_2026-12-02_cuda_skip.json`
- `tests/docs/experiments/dem_arch_ast_gate_2026-12-02.json`

## 阻塞与缺失（交下游「判断验收」）
1. 本机无 NVIDIA GPU（`nvidia-smi` 不存在，`ti.cuda` 静默回落 `Arch.x64`）⇒ G5 SKIP、GPU 容量/帧率/显存/温度上限无法实测；禁止用 CPU 读数冒充，禁止写 GPU ✅。
2. `DEM_GATES=1` 门道 20 分钟未收口已取消（无判决）；全默认道、180 指标位级 A/B、23 门套件未跑 ⇒ G3/G4 仅部分交付，不得写全绿。
3. `module_role_header_audit.py` 6 GHOST 为预存、与 DEM 无关（上表文件名），但门 exit 1 属实；如验收要求仓库级全绿需另行处理。
4. 提交由 Lead 统一决定；`git add` 仅显式列出本轮产物路径与上游改动路径，避开工作树预存脏文件（含 `LBM_ax/_chemical.py`、`LBM3D/_slbm.py` 等）。
