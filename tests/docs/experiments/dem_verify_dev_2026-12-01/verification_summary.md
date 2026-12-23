# DEM 验证节点证据汇总（2026-12-01）

- 树：`develop` @ `a72171634`（DEM 迁移为未提交工作树改动）；Windows-11 10.0.26200，Python 3.12.12，Taichi 1.7.4，16 CPU，无 NVIDIA GPU（`nvidia-smi` 不存在、`detect_arch.py` exit 1）。
- 环境：全部 Taichi 腿显式设 `OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=NUMEXPR_NUM_THREADS=VECLIB_MAXIMUM_THREADS=1`、`TI_CPU_MULTI_THREAD=0`，串行执行（R07/R92）。

## 通过项

| 项 | 命令 | 结果 | 日志 |
|---|---|---|---|
| lint | `make lint` | exit 0（syntax 0 error；doc-links 111 files/2361 tokens、OK、70 存量 missing；ruff 通过） | `lint.log` |
| 注解/语法/职责/解耦/选测 | `make annotations`；`python -m compileall -q src tests scripts`；`module_role_inventory.py --check`；`tests/dem/decoupling.py`；`select_tests.py --tier daily` | 全部 exit 0（59 模块全带 Role/Callers；decoupling files_read=4/viol=0） | `static_gates.log` |
| tests/dem 快道 | `python -m pytest tests/dem -q --tb=short` | exit 0，34 passed / 20 skipped / 4 deselected，12.83s | `dem_fast.log` |
| tests/dem 门道 | `DEM_GATES=1 python -m pytest tests/dem -q --tb=short` | exit 0，54 passed / 4 deselected，122.13s | `dem_gates.log` |
| 23 门（两轮） | `python -m tests.dem.run_benchmarks --isolate --gate-timeout 300` | 两轮均 exit 0，coverage 23/23、0 FAIL、0 SKIP；两轮读数逐位相同（IDENTICAL） | `benchmarks.json`, `benchmarks_run2.json`, `benchmarks_run.log`, `benchmarks_run2_run.log`, `dem_determinism.log` |
| 纯 DEM CLI 同 YAML | `python -m DEM -c configs/dem_freefall_2d.yaml --steps 1000` | exit 0，4 particles / 1000 frames / t=0.01 s / mass=0.00389914 kg；解析 dt=1e-5、seed=20261130、mode=off；无第二份 YAML | `dem_cli.log` |
| LBM 配置校验 | `.venv\Scripts\lbm.cmd -c configs/dem_freefall_2d.yaml -k` | exit 0，0 error / 1 warning（demModel 启用，预期） | `lbm_config_check.log` |
| 解析后端 | `pure_dem_arch_probe.py` | requested=cpu，resolved_before/after=Arch.x64，4 particles ⇒ 纯 DEM CLI 必落 CPU | `pure_dem_arch.log`, `pure_dem_arch_probe.py` |
| 门侧门 | `test_no_shadowed_definitions.py` + `test_select_tests_map.py` | exit 0，16 passed | `extra_gates.log` |
| 纯 DEM CPU 探针 | `dem_perf_probe_2d_2026-12-01.py` | exit 0；sparse N=1/120/400/1024 = 1.570/0.939/1.107/1.273 ms/frame；contacting = 0.875/0.954/1.087/2.058 | `perf_pure_dem.log`, `tests/docs/experiments/dem_perf_probe_2d_2026-12-01.json` |
| 耦合 CPU 探针 | `dem_coupling_perf_probe_2026-12-01.py` | exit 0；LBM-only median 1.703484 ms/frame（5 passes 1.713736/1.965607/1.696208/1.532744/1.703484）；LBM+DEM median 3.337994（3.582788/2.823398/3.243425/3.337994/3.448052）；ratio 1.959510×，delta +1.634510；GPU unavailable（`ti.init(arch=cuda)` → Arch.x64） | `perf_coupling.log`, `tests/docs/experiments/dem_coupling_perf_probe_2026-12-01.json` |

## 受限/非回归项（精确错误）

- `scripts/experiments/scan_static_if_shadowing.py`（无参）exit 1：`src\LBM\LBM_ax\_chemical.py:196 reaction_rate_analytical: M_first = ti.static(...) in a static block at line 260 (block opens at 259); M_first bound in an outer frame and read at lines [273, 286]`。`git diff HEAD -- src/LBM/LBM_ax/_chemical.py` 为空 ⇒ 存量候选，与 DEM 迁移无关。`--self-check` exit 2：`FAIL: git show 45aa86d7^:src/LBM/LBM_ax/_flow.py -> fatal: invalid object name '45aa86d7'`（`git cat-file -t 45aa86d7` 亦 fatal；仓库非 shallow 但缺该历史对象）⇒ 环境历史不完整，自检无法执行。见 `extra_gates.log`、`scan_shadow_selfcheck.log`。
- 裸 `lbm` 命令解析到系统 `D:\Programs\python\python3\Scripts\lbm.exe`，`-k` 报 `ModuleNotFoundError: No module named 'src'`（PATH 污染）；仓库内 `.venv\Scripts\lbm.cmd` 同命令 exit 0。验收须用 venv 入口。
- `make test-fast` 目标内使用 `.venv/Scripts/python.exe`（正斜杠）在 cmd.exe 下报 `'.venv' is not recognized as an internal or external command`；等价命令 `.venv\Scripts\python.exe -m pytest tests/ -q --tb=short -m "not slow"` 运行 51 分钟仍未结束、按本节点预算中止（不属本节点指定范围；`tests/dem` 两条道已完整跑完）。
- 编写代码节点早前单次耦合读数 2.657 / 8.935 ms/frame = 3.363×；本轮多窗口中位数为 1.703 / 3.338 ms/frame = 1.960×。两者均为 CPU、同树同配置，差异来自主机负载；倍数为机器相关读数，非跨平台常数（R72）。GPU 两臂本机均不可测，未冒充测量值。
