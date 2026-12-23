# DEM round-3：五处判据偏离闭环 + 23 门两轮逐位复跑
> 路径迁移说明（2026-12-01）：本文为历史读数，文中 `src/LBM/DEM` / `python -m LBM.DEM` 为迁移前路径；现行路径为 `src/DEM` / `python -m DEM`（正文按 R72 不回写）。

- 树：`develop` @ **`1c46938e0`**（读数提交；提交后本文件与 `tests/dem/_gates.py` 两条注释、
  `docs/design/dem-module.md` 三处文本另行提交），工作树 `dirty=True`（他人并行文件，非本交付）
- 日期：2026-12-01；Windows-11-10.0.26200-SP0；python 3.12.12；taichi 1.7.4；CPU 单线程
- 道次：证据跑步器 `--isolate`（每门独立子进程，不计入 pytest 快道；快道见 §7）
- canonical 读数：`tests/docs/experiments/dem_validation_benchmarks_2026-12-01.{md,json}`（run 1）
  与 `..._run2.{md,json}`（run 2）；比较日志 `_tmp/dem_determinism_round3.log`

## 1 结论

1. **上一轮复核打回的 5 处偏离全部闭环**（§2）：`demModel.timeStep.substeps` 有了消费者并带
   稳定性地板校验；G5 补上注册判据 `max_overlap_rel ≤ 0.02`；G5 settled 改为只要求 `μ>0` 档；
   G3 `μ=0` 容差写成「仪器地板 + 几何允许量」两项；canonical 证据自带覆盖度自证。
2. **23 门 0 FAIL / 0 SKIP**，`coverage: 23/23 gates (complete)`（§3）。run 1 与 run 2 用
   `scripts/experiments/dem_gate_determinism_compare.py` 比较：门序列、每门 status、每项
   `(name,value,target,tol,kind,ok)`、全部 `metrics` → **differences 0，VERDICT: IDENTICAL（exit 0）**。
   写读数之后的注释/文档编辑完成后，又在**最终树**上跑 run 3
   （`dem_validation_benchmarks_2026-12-01_run3.{md,json}`，`2026-12-01T07:51:30`），与 canonical
   run 1 再比 → **同样 IDENTICAL**，故下面读数对最终树成立。
3. **未抬容差**：`μ=0` 容差从「几何项」变成「几何项 + 常数」，2D 实测 1.868e-3 距允许量 7.792e-2
   有 41× 余量、3D 4.580e-4 距 2.109e-3 有 4.6×；packing 的 2 % 上界相对实测 2D 2.386e-3（8.4×）、
   3D 2.598e-4（77×）。
4. **`dirty=True` 的归因**：两轮读数都在提交 `1c46938e0` 之后启动，读数时点 DEM 代码路径
   （`src/LBM/DEM`、`src/LBM/config/_dem_loader.py`、`tests/dem`、`configs/dem_freefall_2d.yaml`）
   相对该提交干净；`dirty` 全部来自并行工作流的 `src/LBM/util/*`、`configs/ax_qz_*`、
   `scripts/experiments/ax_*` 等非本交付文件。写读数之后的编辑只落在
   `tests/dem/_gates.py` 的注释（`git diff` 非注释行为 0）与 `docs/design/dem-module.md`
   的文本，不动任何 check；为把这些读数绑到最终树，§3 另附第三次全量复跑（run 3，同
   `--isolate`），并与 canonical JSON 做同脚本逐位比较。
5. **回归道次**（§7）：`pytest tests/dpm` = 4 passed / 2 deselected；改动面快道选集（`tests/dem`
   + `tests/dpm` + config/no-shadowed 门，串行 runner）= 19 PASS / 2 SKIP（无测试）/ 0 FAIL；
   `make lint` 三件套 + `make annotations` + `module_role_inventory.py --check` 全 0。**全量
   `make test-fast` 未取得**（裸 pytest 触发 R60 access violation、串行全量 545 模块超预算），
   见 §7 的诚实记录——这是本轮残余风险，不作为结论。

## 2 五处偏离的处置

| # | 上一轮的偏离 | 本轮处置 | 落点（符号） | 读数 |
|---|---|---|---|---|
| 1 | `demModel.timeStep.substeps` 是死键：`_config.py` 解析、`DempModel` 存值，`DEMSystem._substeps()` 恒按 `ceil(dt/(0.05·T_c))` 自算 | 键接进 `DEMSystem`：`auto`/`0` = 稳定性地板；正数只许**更细**，低于地板 `ValueError` 点名键与地板值；loader 透传 | `src/LBM/DEM/_core.py::DEMSystem.__init__(substeps=0)` / `_substeps()`；`src/LBM/config/_dem_loader.py::load_dem_model`；`tests/dem/test_dem_substeps.py`（新） | 3D packing：`T_c=5.679e-5 s`、`dt=1e-5` ⇒ 地板 **4**；算例注释由「85 us / 6 substeps」改为「56.8 us / 4」 |
| 2 | G5 只有孔隙率腿，注册判据 `max_overlap_rel ≤ 0.02` 在实现里不存在（`packing_metrics` 无重叠量） | 新增 `_metrics.max_pair_overlap`（逐对最坏 `(r_i+r_j-\|x_i-x_j\|)/(r_i+r_j)`、绝对重叠、接触对数）并并入 `packing_metrics`；`gate_packing` 增 `Check("max_overlap_rel", …, 0.02, kind="bound")` | `tests/dem/_metrics.py::max_pair_overlap`；`tests/dem/_gates.py::gate_packing` | 2D **2.386e-3**（最坏对，`max_pair_overlap=1.752e-6 m`）；3D **2.598e-4**（`1.841e-7 m`） |
| 3 | G5 settled 判据「每档」与实现「`len(runs)-1`=2/3」不一致，且 `μ=0` 按构造爬流永不静止 | 判据写成「**每档 `μ>0` 必须 settled 连续 3 次采样**」：`settled_friction_legs = 2/2`（`kind="min"`，分母 `len(friction_runs)`）；无 `μ>0` 腿直接 `ValueError`（这条门不接受纯无摩擦扫描） | `tests/dem/_gates.py::gate_packing`；`docs/design/dem-module.md` §4 G5 | 两维均 `settled_friction_legs=2/2`；`μ=0` 腿 `ratio` 2D 0.203 / 3D 0.0498（`settled=false`，只判孔隙率） |
| 4 | G3 `μ=0` 容差文档写 `|Δv_t| ≤ 1e-4`，实现用几何允许量（2D 7.8e-2）——文档字面会把 2D 判红 | 容差定义为两项之和 `SLIP_FLOOR + v_n·v_t·t_c/(2R)`，`SLIP_FLOOR=1e-4 m/s` 注释为 f32 速度快照地板；两项都进 metrics（`slip_floor`/`geometric_allowance`/`allowance`） | `tests/dem/_gates.py`（`SLIP_FLOOR`、`gate_coulomb_frictionless`）；`docs/design/dem-module.md` §4 G3 | 2D `dv_t=1.868e-3` ≤ `allowance=7.792e-2`；3D `4.580e-4` ≤ `2.109e-3` |
| 5 | canonical 证据只覆盖 10/23 门、无同名 JSON、无覆盖度自证 | 跑步器输出头部加 `coverage`/`summary` 两行，JSON 加 `coverage={covered,planned,complete}`；`--out`/`--json` 默认同名同日期；`_plan(apply_only=True)` 只跑入选门、`apply_only=False` 给出计划总数 | `tests/dem/run_benchmarks.py::_plan/_render/main` | 本次 `coverage: 23/23 gates (complete)`；两个 JSON 的 `coverage.complete=true` |

## 3 canonical 23 门（run 1，`1c46938e0`）

`gate|ndim|status|关键读数`（完整逐 check 表见 `dem_validation_benchmarks_2026-12-01.md`）

| gate | ndim | status | 关键读数 |
|---|---|---|---|
| harness | 0 | PASS | 12 项自检（oracle/metric/static）全过 |
| freefall | 2 | PASS | `pos_err_over_drop`/`vel_err_over_speed` ≤ 1e-4（f32 地板） |
| null-coupler | 2 | PASS | 解析轨迹一致，无 LBM 依赖 |
| restitution | 2 | PASS | `e_measured=0.899950`，`energy_ratio=0.90495` |
| restitution | 2 | PASS | `e_measured=0.498937`，`energy_ratio=0.624469` |
| coulomb | 2 | PASS | `normal_impulse=0.248250`，`friction_ratio=0.40253`，`slip_vs_cap=0.099928` |
| coulomb-mu0 | 2 | PASS | `slip_abs=1.868e-3` ≤ `allowance=7.792e-2` |
| wall | 2 | PASS | `rel_penetration=-0` |
| checkpoint | 2 | PASS | `pos_roundtrip=0`，`vel_roundtrip=0` |
| coupling | 2 | PASS | `booked_residual=5.737e-11`，`ledger_residual=8.569e-4` |
| coupling-control | 2 | PASS | 关断双向后无记账 |
| one-way | 2 | PASS | 流体→颗粒单向，颗粒不反作用 |
| freefall | 3 | PASS | 同 G1 |
| null-coupler | 3 | PASS | 同 2D |
| restitution | 3 | PASS | `e_measured=0.899945`，`contact_window=8.037e-6 s` |
| restitution | 3 | PASS | `e_measured=0.503686`，`energy_ratio=0.626850` |
| coulomb | 3 | PASS | `normal_impulse=0.253570`，`friction_ratio=0.397798` |
| coulomb-mu0 | 3 | PASS | `slip_abs=4.580e-4` ≤ `allowance=2.109e-3` |
| wall | 3 | PASS | `rel_penetration=-0` |
| checkpoint | 3 | PASS | 往返 0 误差 |
| decoupling | 0 | PASS | `files_read=4`、`violations=0`、`bridge_refs=0` |
| packing | 2 | PASS | 见 §4 |
| packing | 3 | PASS | 见 §4 |

## 4 关键读数明细

### 4.1 G5 packing（`_gates.gate_packing`）

| 维度 | n | `mus` | `settled` | `settled_friction_legs` | `epsilon` | `max_overlap_rel` | `eps_high_minus_low` | `diff_1` |
|---|---|---|---|---|---|---|---|---|
| 2D | 120 | 0 / 0.25 / 0.5 | F/T/T | **2/2** | 0.26169 / 0.442709 / 0.442713 | **2.386e-3** / 1.146e-3 / 1.177e-3 | 0.181022 | 3.510e-6 |
| 3D | 400 | 0 / 0.25 / 0.5 | F/T/T | **2/2** | 0.514992 / 0.799655 / 0.799655 | **2.598e-4** / 2.217e-5 / 2.217e-5 | 0.284663 | 5.048e-8 |

`μ=0` 腿的 `v_rms/√(g·2R_min)`：2D 0.203（12000 步到步数上限）、3D 0.0498（14000 步；单次采样
在 5e-2 界内，但从未连续 3 次，故 `settled=false`，按判据只判孔隙率）。床顶：2D 6.842 mm vs
9.064 mm（μ≥0.25）；3D 2.0005 mm vs 4.843 mm —— 与「摩擦↑→孔隙率↑」一致。

### 4.2 G3 `μ=0` 容差两项

| 维度 | `dv_t` | `slip_floor` | `geometric_allowance` | `allowance` | 余量 |
|---|---|---|---|---|---|
| 2D | 1.868e-3 | 1e-4 | 7.782e-2 | 7.792e-2 | 41.7× |
| 3D | 4.580e-4 | 1e-4 | 2.009e-3 | 2.109e-3 | 4.6× |

## 5 复现

```bash
# canonical 全量（默认写 tests/docs/experiments/dem_validation_benchmarks_<日期>.{md,json}）
.venv/Scripts/python.exe -m tests.dem.run_benchmarks --isolate --gate-timeout 600

# 第二轮（写 *_run2），然后逐位比较
.venv/Scripts/python.exe -m tests.dem.run_benchmarks --isolate --gate-timeout 600 \
    --out tests/docs/experiments/dem_validation_benchmarks_2026-12-01_run2.md \
    --json tests/docs/experiments/dem_validation_benchmarks_2026-12-01_run2.json
.venv/Scripts/python.exe scripts/experiments/dem_gate_determinism_compare.py \
    tests/docs/experiments/dem_validation_benchmarks_2026-12-01.json \
    tests/docs/experiments/dem_validation_benchmarks_2026-12-01_run2.json
# -> gates: 23 / VERDICT: IDENTICAL (exit 0)

# 纯 DEM 单文件（不需要流场）
.venv/Scripts/python.exe -m tests.dem.run_benchmarks --single packing --ndim 3
```

## 6 未覆盖 / 已知限制（本轮未动）

- **3D 双向耦合记账门仍缺**：`coupling`/`coupling-control`/`one-way` 只有 2D 腿（f32 `momentum_src`
  在 3D 的力槽地板更低，门要重定容差）；属于 v2 债，写进 `dem-module.md` §6。
- **滚动摩擦无门**：v1 壁面是位置投影，构造不出纯滚动衰减的干净工况；解析式只在 `_oracle` 备着。
- **packing 只有 2 个 case**（2D 120 球、3D 400 球），没有 3D 大床/多档 `k_n` 扫掠。
- **GPU 未测**：全部门在 CPU 上；f64 在 CUDA 上的原子加与带宽代价未量。
- `tests/dem` 的 pytest 腿是 opt-in（`DEM_GATES=1`），快道默认跳过——门判决以 runner 为准（§3）。

## 7 回归道次（本提交树）

全部读数都在 `develop` 树上、代码与提交 `1c46938e0` 相同（`_gates.py` 仅注释差异）时取得：

## 7 回归读数（树 `develop`，代码同 `1c46938e0`）

| 项 | 命令 | 读数 |
|---|---|---|
| 语法 | `python scripts/check_syntax.py` | `Syntax OK — 0 error(s)` |
| 文档链接 | `python scripts/check_doc_links.py` | `scanned 110 files, 2316 path tokens, 943 unique` / `OK: all tokens resolve or are known; 70 known missing` |
| 风格 | `ruff check src tests --quiet` | exit 0（无输出） |
| 注解门 | `python scripts/no_future_annotations.py` | `OK: 1797 files scanned (143 with taichi), 14 baseline-exempt` |
| 模块职责头 | `python scripts/experiments/module_role_inventory.py --check` | `A2 header gate OK: 50 modules all carry Role: + Callers:.` |
| DPM 回归 | `pytest tests/dpm -q` | **4 passed, 2 deselected**, 43.71 s（exit 0） |
| 改动面快道选集 | `python scripts/run_tests_serialized.py tests/dem tests/dpm tests/core/test_config_validator.py tests/core/test_config_loader.py tests/core/test_basic_key_registration.py tests/core/test_empty_solid_zone.py tests/misc/test_config_corpus_helper.py tests/misc/test_no_shadowed_definitions.py -m "not slow" -j 3` | **PASS 19 / SKIP 2 / FAIL 0（21 模块），250 s，exit 0**。两个 SKIP 是 `tests/dem/test_dem_packing.py`（门需 `DEM_GATES=1`）与 `tests/dpm/test_dpm2d_coupling.py`（标 `slow`，本道 deselect）——均为「无测试」而非通过（R59） |

**全量快道的环境限制（诚实记录）**：裸 `pytest tests -q -m "not slow"`（= Makefile `test-fast`）
在本机触发 access violation（`exit -1073741819`，栈在 `taichi` `field.from_numpy` →
`src/LBM/LBM_ax/_core.py::_allocate_scalar_fields` ←
`tests/axisym/strict/test_rong2010_primary_equilibrium.py:10`），即 R60 记录的「同进程多 Taichi
求解器」崩溃模式，与 DEM 无关；改走串行 runner 时全量是 **545 个模块**，其中
`tests/axisym/strict/test_guo2009_aa_single_buffer_restart.py` 单模块 **1106.7 s**，`tests/core`
288 模块子集 18 min 只走到 25/288 — 完整快道读数超出单次预算，**本轮未取得**。因此本节只声明
上表覆盖面；「全量 `make test-fast` 绿」**不作为本轮的结论**（残余风险，见 §6 与本节末段）。
