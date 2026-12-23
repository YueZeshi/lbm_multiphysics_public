# DEM 物理分离性能探针：LBM-only vs LBM+DEM（2026-12-01）

**树**：`develop` @ `a72171634`（工作树含本轮物理分离改动，R72 行号绑此 commit）。
**机器**：Windows 11 (10.0.26200)，Python 3.12.12，Taichi 1.7.4，CPU 16 逻辑核（本机有并行任务，计时窗口有抖动，故每臂取 5 次独立窗口的中位数并附全部窗口值）。
**脚本**：`scripts/experiments/dem_coupling_perf_probe_2026-12-01.py`（可复跑；读数机器生成，
落 `tests/docs/experiments/dem_coupling_perf_probe_2026-12-01.json`）。

## 结论

- **同一份共享配置** `configs/dem_freefall_2d.yaml`（`demModel` schema 未改）上，
  40×60 格（dx=2e-4，dt=1e-5）、4 颗粒、two-way 耦合：CPU 上 LBM-only 中位数
  **2.657 ms/frame**（5 窗口 2.43/3.16/2.57/2.72/2.66），LBM+DEM **8.935 ms/frame**
  （5 窗口 6.80/10.32/8.93/9.05/5.86），耦合倍数 **3.363×**（+6.278 ms/frame）。
  这是纯 DEM CPU 探针（`dem_perf_probe_2d_2026-12-01.json`）之后第一份**耦合前后总时间倍数**读数。
  本机有并行负载，窗口间抖动明显（单窗口倍数曾落在 2.0×–4.4×），故以中位数为准，
  具体每窗口值全量落 JSON 供否证；该倍数不是跨平台/跨机常数（R72）。
- **GPU 本机不可测**：`ti.init(arch=ti.cuda)` 静默回退 `Arch.x64`（无 NVIDIA 驱动，仅 Intel Iris Xe
  集显）。GPU 两臂记为 `state=unavailable` + 原样回退原因，**不作为测量值引用**（G1/R72）。
  在有 CUDA 的机器上复跑脚本会自动补测 GPU 两臂并写入同一 JSON。

## 口径（可被脚本否证）

- 两臂各自独立子进程（R60，避免两求解器同进程 JIT 冲突）；每臂 warmup 20 帧，随后 5 个
  独立计时窗口、每窗 100 帧 `perf_counter`，取中位数（R67 预热；抖动 mitigation）。
- 耦合臂经真实入口 `LBM.config._dem_loader.load_dem_model` 构造 two-way `LbmCoupler`
  （`coupling.mode` 仅在内存中 off→two-way，不改 YAML 文件）；每帧 `lb.step()` + `system.step(1)`。
- 对照臂把 `lb.dem=None` / `lb._has_dem=False`，force hook 编译路径跳过 DEM，只步进流体。
  两臂同网格、同 dx/dt、同 warmup/timed，唯一差别是是否挂 DEM。
- 行内 `meta.nx/ny/dx/dt/particles` 均为脚本实测读数；脚本在 `state=failed` 时记原始 stderr，
  不以失败行充当读数。GPU 探测单独子进程，以 `current_cfg().arch` 文本判定真 CUDA，
  防止 Taichi 的静默 CPU 回退被误记为 GPU 可用。

## 读数

| arch | arm | ms/frame（中位数） | state |
|---|---|---|---|
| cpu | lbm-only | 2.657 | measured |
| cpu | lbm-dem | 8.935 | measured |
| cpu | ratio (dem/lbm) | 3.363× | measured |
| cuda | lbm-only / lbm-dem | — | unavailable（ti.cuda→Arch.x64 回退） |

## 未覆盖 / 交下游

- GPU 实测：本机无 CUDA，需在有 NVIDIA 的机器复跑脚本补 GPU 两臂。
- 倍数含 JIT 预热后稳定态的 DEM 步开销（capacity=8 的 kernel 循环成本）；未拆
  DEM-only / coupler-only 细分，也未扫粒子数网格（纯 DEM 扫描见 2026-12-01 纯 DEM 探针）。
