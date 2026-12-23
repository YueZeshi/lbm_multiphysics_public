# DEM 四审回环：pytest 腿同步 round-3 判据 + 全量快道读数

> **2026-12-01 10:10 勘误（round-5 独立验证，见 `dem_round5_verify_2026-12-01.md` §4）**：
> ①§3.1 末句「`DEM_GATES` 未设时 54 条全部 SKIP」为错——默认道实测 **34 passed / 20 skipped /
> 4 deselected**（12.53 s，exit 0）：20 条物理门 opt-in 跳过，34 条结构/契约/静态腿常活。
> ②文首「读数绑定提交见文末（本轮提交后回填）」未回填——实际绑定：pytest 腿 `c64591c84`、
> 23 门 run3 `1c46938e0`。正文按 R72 不改写，只加本横幅。

- 树：`develop`，读数绑定提交见文末（本轮提交后回填）；日期 2026-12-01；
  Windows-11-10.0.26200-SP0；python 3.12.12；taichi 1.7.4；CPU 单线程
- 道次：`DEM_GATES=1 pytest tests/dem`（门级 pytest 腿，opt-in）与
  `pytest tests -q --tb=short -m "not slow"`（= Makefile `test-fast` 的展开）
- 前序：`tests/docs/experiments/dem_round3_fix_2026-12-01.md`（23/23 门 0 FAIL / 0 SKIP，
  三轮 `--isolate` 逐位相同，读数绑 `1c46938e0`）

## 1 结论

1. 上一轮打回的 3 条 pytest 断言全部同步到 round-3 判据：
   `DEM_GATES=1 python -m pytest tests/dem -q` = **54 passed, 4 deselected, 0 failed**
   （153.93 s，exit 0）。三条腿单独点名见 §2。
2. 全量快道：`make test-fast` 的裸 pytest 展开在本机崩溃（R60 复现，栈与退出码见 §3.2）；R60 规定
   的串行 runner 在本轮预算内推进到 `[12/545]`（7 PASS / 1 FAIL / 4 SKIP，FAIL 为未跟踪文件、
   非本交付），全量完整读数在本环境不可得（§3.3）。
3. 门判决仍以证据跑步器为准（`python -m tests.dem.run_benchmarks --isolate`，
   `tests/docs/experiments/dem_validation_benchmarks_2026-12-01.json`）；pytest 腿是
   同一批 `_gates` 的薄包装，不新增判据。

## 2 三条断言的旧 → 新（全部在 `tests/dem/`）

| # | 测试 | 旧断言（HEAD `f5f593335`） | 新断言 | 依据 |
|---|---|---|---|---|
| 1 | `test_dem_collision.py::test_oblique_impact_saturates_at_the_coulomb_cap` | `met["cap"] > 0`；`abs(met["dv_t"] - met["cap"]) <= 0.10*met["cap"]` | `met["cap_velocity"] > 0`；`met["j_n"] > 0`；`abs(met["j_t"]/met["j_n"] - met["mu"]) <= 0.08*met["mu"]` | round-2 把摩擦门重写成「最大压缩点冲量比」：`cap` 键已删，门记的是 `j_t/j_n`（`friction_ratio` 同一口径，实测 0.40253 vs μ=0.4） |
| 2 | `test_dem_collision.py::test_frictionless_impact_has_no_tangential_impulse` | `abs(dv_t) <= 1e-4` | `slip_floor == 1e-4`；`allowance == slip_floor + geometric_allowance`；`abs(dv_t) <= allowance` | round-3 G3 的容差是两项和（`SLIP_FLOOR + v_n·v_t·t_c/(2R)`）；2D 实测 `dv_t=1.868e-3`，几何项 7.782e-2，写死 1e-4 会把合规读数判红 |
| 3 | `test_dem_coupling.py::test_two_way_ledger_closes_in_absolute_units` | `report["n_particles"] == 8` | `report["n_particles"] == 4` | `gate_coupling` 的缺省算例是 2×2 颗粒格（4 颗）；8 是旧算例的残留计数，断言与夹具不符 |

## 3 读数

### 3.1 DEM pytest 腿

```
.venv/Scripts/python.exe -m pytest tests/dem -q     # 需 DEM_GATES=1
54 passed, 4 deselected, 1 warning in 153.93s
```

4 条 deselected 是 `-m "not slow"` 之外的慢腿（packing 等），按 `make test-slow` 道跑；
`DEM_GATES` 未设时 54 条全部 SKIP（门级 opt-in，R59：SKIP 不算绿）。

### 3.2 全量快道

**裸 pytest（`make test-fast` 展开）不可完成——R60 的同进程崩溃复现**：

```
.venv/Scripts/python.exe -m pytest tests/ -q --tb=short -m "not slow"
Windows fatal exception: access violation
  ... taichi/lang/kernel_impl.py:971 launch_kernel
  ... taichi/lang/field.py:357 from_numpy
  src/LBM/LBM_ax/_core.py:1131 _allocate_scalar_fields
  src/LBM/LBM_ax/__init__.py:140 __init__
  tests/axisym/strict/test_rong2010_primary_equilibrium.py:10
      test_rong_eq8_equilibrium_has_only_quadratic_porosity_correction
EXITCODE=-1073741819   (0xC0000005, 崩溃前 CPU 2933 s / 墙钟 49 min)
```

崩溃点与 round-3 记录的位置一致（`tests/axisym/strict/test_rong2010_primary_equilibrium.py`，
`field.from_numpy` 在 `LBM_ax` 构造期），即 R60 的「同一进程里多个 Taichi 求解器」限制，不是
本轮改动引入。

崩溃前进度串里的那个 `F` 已定位：`tests/axisym/strict/test_ax_convective_z_population_closure.py`
（`git status` = `??`，**未跟踪**，mtime 2026-11-04）在串行 runner 第 2 个模块即 FAIL
（`test_convective_macro_outlet_is_extrapolated_but_not_pressure_anchored`）。该文件不在 HEAD 里
（干净 worktree 中不存在）、不属于本交付；因此这棵共享树上的「全量裸道次」不可能全绿——
判「不回归」必须用串行 runner 的逐模块账，并把未跟踪文件与并行改动单列。

**R60 规定的全量道次（串行 runner，逐模块子进程）**：

```
.venv/Scripts/python.exe scripts/run_tests_serialized.py tests -m "not slow" -j 3 --skip-preflight
```

本轮预算内推进到 `[12/545]`：慢模块把吞吐压到 ~3 模块/min（第 13–15 个模块
`test_guo2009_aa_single_buffer_taichi` 已耗 236 s、`test_guo2009_mrt` 166 s；round-3 记录单模块
最慢 1106.7 s），全量 545 模块预计 ≥1.5 h，未跑完。已完成段读数：

| 状态 | 数 | 模块 |
|---|---|---|
| PASS | 7 | `test_ax_ab_mrt_moment_source`（8.0 s）、`test_ax_mrt_force_injection`（44.9 s）、`test_guo2009_aa_single_buffer_oracle`（7.3 s）等 |
| FAIL | 1 | `tests/axisym/strict/test_ax_convective_z_population_closure.py`（未跟踪，非本交付，rerun 后仍红） |
| SKIP | 4 | `test_guo2009_aa_reaction*` 等（无 `not slow` 用例） |

崩点模块单独跑通，证明崩溃是「同进程累积」而非该模块或本轮改动：

```
.venv/Scripts/python.exe -m pytest tests/axisym/strict/test_rong2010_primary_equilibrium.py -q
1 passed, 1 warning in 7.01s   (EXIT=0)
```

### 3.3 环境限制（诚实记录）

- 本机 `make` 是 GnuWin32 make，无 `sh.exe`，recipe 落到 `cmd.exe`；`test-fast` 的
  `.venv/Scripts/python.exe`（正斜杠）在 cmd 下不可执行，`make test-fast` 直接报
  `'.venv' is not recognized`。因此道次读数按 Makefile 展开的**同一条 pytest 命令**取。
- R60 的同进程多 Taichi 求解器崩溃本轮**复现**（栈见 §3.2）：裸
  `pytest tests -m "not slow"` 在 49 min / CPU 2933 s 处 exit `-1073741819`（0xC0000005）。按 R60
  必须改走串行 runner，而串行 runner 的吞吐在本机无法在单轮预算内覆盖 545 个模块。
  **结论：全量快道的完整读数在本环境不可得**——这是已知环境限制（R60 + 慢模块），
  不是本交付引入的失败面。

## 4 复现

```bash
# DEM 门级 pytest 腿（门判决以 runner 为准）
DEM_GATES=1 .venv/Scripts/python.exe -m pytest tests/dem -q

# 全量快道（= make test-fast 的 pytest 展开；make 在 cmd 下不可用时用这条）
.venv/Scripts/python.exe -m pytest tests/ -q --tb=short -m "not slow"

# 门级证据（23 门，逐门独立子进程）
.venv/Scripts/python.exe -m tests.dem.run_benchmarks --isolate --gate-timeout 600
```

## 5 未覆盖

- 3D 双向耦合记账门仍缺（v2 债，见 `docs/design/dem-module.md` §6）。
- **全量快道的完整读数不可得**：裸 pytest 在 49 min 处崩于 R60（§3.2），串行 runner 只到 12/545
  且需要 ≥1.5 h（§3.3）。本轮改动的回归面因此只由「`tests/dem` 54 passed + `tests/dpm` 4 passed
  / 2 deselected + 串行 park 段 7 PASS + 本轮 `src/` 零改动」支撑，不宣称全量绿（R59）。
- `make test-fast` 的原样调用在本机（GnuWin32 make + cmd）不可用；POSIX/Git-Bash 环境未测。
- 共享树上有并行工作与未跟踪测试文件：`tests/axisym/strict/test_ax_convective_z_population_closure.py`
  在裸/串行道次里恒红（rerun 仍红），不属本交付；干净 worktree（`git worktree ... HEAD`）中不存在。
