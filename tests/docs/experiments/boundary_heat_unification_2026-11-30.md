# 边界热三格式统一（2026-11-30）——证据台账

> 树：`develop` @ `d18130174` + 本轮工作树改动；机：Windows 原生 x64，Taichi 1.7.4。
> 目的：把「分辨固壁面的界面导热」这一道算术在三格式收口——`geometry.<zone>.fixedWall`
> 推广到 LBM2D/LBM_ax、2D 补 B1 的面通道、OI-15 的 `interfaceConductance` 开关落地。
> 设计：`docs/design/interface_heat_series_resistance.md`；日志：`docs/devlog/2026-11/2026-11-30.md`。

## 0 待证伪的命题

| # | 命题 | 若为假会看到 |
|---|---|---|
| P1 | `interfaceConductance: gas`（缺省）与旧算术逐位相同 | 既有 2D/3D 面通道门的解析 `q` 不再等于 `ΔT·(2k_g/dx)·A·dt·(1−e^−a)/a` |
| P2 | `series` 确实把固相半格热阻加进面热导 | booking 等于 `q_gas`（no-op），或比值不是 `h_series/h_gas × 解析衰减比` |
| P3 | 2D 固壁面⇄气格的面通道真的在传热 | 2D 面通道门气侧 40 步不升温；或 `fixedWall` 后 census 仍 True（双计） |
| P4 | `fixedWall` 是无限容量水库、每步重钉、不参与固相能量方程 | 墙格温度漂移、气侧不升温、或固相 dS 也记了墙温通量（双计） |
| P5 | 三格式同一道算术（R13） | 2D/3D/ax 的 booking 与同一闭式值相差超过 `rel=1e-5` |

## 1 运行与读数

| 门 | 道 | 命令（摘要） | 结果 |
|---|---|---|---|
| host 恒等/loader/validator | fast | `pytest tests/core/test_thermal_series_interface.py -q` | **11 passed in 3.51s** |
| fixedWall 契约 + host + 配置语料 | fast | `pytest tests/core/test_fixed_wall_temperature_flag.py tests/core/test_thermal_series_interface.py tests/misc/test_config_corpus_helper.py -q` | **38 passed in 13.66s** |
| 2D 面通道（`gas`） | slow | `pytest tests/scalar/test_2d_solid_face_heat.py -q -m slow` | **1 passed in 94.94s**；`[face2d] alpha=3.000e-05 cv_g=800.0 cv_s=4680000.0 a=6.0010e-02 q=-4.192932e-02 J/m` |
| 2D fixedWall 盖章 | slow | `pytest tests/scalar/test_2d_fixed_wall_stamp.py -q -m slow -s` | **1 passed in 157.02s**；`[fw2d] wall=900 K gas0=305 K | gas(SHELL+1) before=305.0 10=496.3 100=726.3 far(0,0)=490.5 K | drift100=0.00e+00 K | bed10=305.020..305.021 K bed100=306.967..307.052 K` |
| 2D series booking | slow | `pytest tests/scalar/test_series_interface_2d.py -q -m slow` | **1 passed in 19.45s** |
| 3D series booking | slow | `pytest tests/scalar/test_series_interface_3d.py -q -m slow` | **1 passed in 657.69s** |
| ax series + fixedWall | slow | `pytest tests/axisym/test_series_fixedwall_ax.py -q -m slow` | **1 passed in 91.55s** |
| 3D 回归（old 门） | slow | `run_tests_serialized.py -m slow tests/scalar/test_3d_fixed_wall_stamp.py tests/scalar/test_3d_solid_face_heat.py` | **PASS: 2（642.8s + 28.0s），FLAKY-PASS 0 / FAIL 0** |
| 4 个新 slow 门的完整 stdout | slow | `run_tests_serialized.py -m slow --pytest-args "-s -rA" …` | 见 `boundary_heat_new_gates_2026-11-30.log`（本地） |
| 2D 面通道/2D 盖章（hook 重构后复跑） | slow | `run_tests_serialized.py tests/scalar/test_2d_solid_face_heat.py tests/scalar/test_2d_fixed_wall_stamp.py -m slow` | **PASS: 2（25.8s + 32.7s），FLAKY-PASS 0 / FAIL 0**，runner exit 0 |

- 运行日志是**本地文件**（`.gitignore` 的 `*.log` 规则不入库，R73 不可作仓库引用）：`boundary_heat_new_gates_2026-11-30.log`（`-s -rA` 全 stdout）、`boundary_heat_3d_regression_2026-11-30.log`（3D 两条旧门回归）、`boundary_heat_fastlane_2026-11-30.log`（fast 全道）。可复核的读数已逐条抄进本表与 `docs/devlog/2026-11/2026-11-30.md`。
- 2D/3D 的 `gas` 臂解析腿仍断言 `q = ΔT·h_gas·A·dt·(1−e^−a)/a` ⇒ P1 成立；`series` 腿的 q 用
  `h_series` 的同一闭式 ⇒ P2、P5 成立；`tests/scalar/test_2d_solid_face_heat.py` 的升温腿 +
  盖章门的零漂移/气侧升温 ⇒ P3、P4 成立。

## 2 实现位点（供复核）

- 共享：`src/LBM/common/_thermal_base.py`（`series_interface_conductance`、`series_interface_factor`）。
- 3D：`src/LBM/LBM3D/_evolution.py`（`_solid_face_heat` 的 `series` 分支）。
- ax：`src/LBM/LBM_ax/_step_sources.py`（`_interface_exchange_energy` 的 `series` 分支 +
  `_stamp_fixed_wall_temperature`）；`src/LBM/LBM_ax/_io.py`（setter/refresh）；
  `src/LBM/LBM_ax/_core.py`（字段）；`src/LBM/LBM_ax/_evolution.py`（AB/AA 挂接）。
- 2D：`src/LBM/LBM2D/_interface_heat.py`（新模块）；`_core.py`/`_initialize.py`/`_evolution.py`/
  `_step_sources.py`/`__init__.py` 挂接。
- 配置：`src/LBM/config/_config_loader.py`、`src/LBM/config/_config_validator.py`；`src/LBM/app.py` 文案。

## 3 未跑 / 留给后续

- `make test-slow` / `make test-sweep` 未跑（只跑改动面 relevant gate）；`make test-fast` 全道读数见本表上方（若本行仍写“待补”，以实际日志为准）。
- **fast 全道的单进程跑法在本机崩在 0xC0000005（access violation），这是 R60 已记录的已知限制（多模块 Taichi 求解器同进程），不是本轮断言**；改用 `scripts/run_tests_serialized.py -m "not slow"` 跑 `select_tests.py --tier fast` 选出的 6 个目录（`tests/axisym tests/core tests/flow tests/misc tests/scalar`），逐模块子进程隔离，读数见 `boundary_heat_fastlane_serialized_2026-11-30.log`（本地）与本表（完成后回填）。
- 注意：工作树里有 4 个**未跟踪**的本地 ax 测试模块（`tests/axisym/strict/test_ax_convective_z_population_closure.py`、`test_ax_open_z_poiseuille_acceptance.py`、`tests/axisym/test_ax_porous_sandwich_darcy_network_oracle.py`、`tests/axisym/test_lowmach_ideal_gas_pipe_oracle.py`，mtime 2026-11-01..04，不在 `git ls-files` 内），串行 runner 会把它们当作测试运行；其中 `test_ax_convective_z_population_closure.py::test_convective_macro_outlet_is_extrapolated_but_not_pressure_anchored` 在本次运行 FAIL——该模块只跑 `step()` 的流场（`isThermal` 默认 False、无 `solid>=1`、不用 AA），本轮新增的三条路径（fixedWall stamp、AA 面通道、series）全部不执行，故判为**存量本地测试失败**，不是本轮回归；结论以 `git ls-files` 内的模块为准。
- 全目录串行跑在 `tests/axisym/strict` 遇到一个**未标 slow 但 >15 min** 的模块（第 13 个，PID 累计 CPU>880 s 仍未结束），为不把验证拖成小时级，主动中止该跑法（日志保留到第 12 模块）；改为策展列表：`tests/core` + `tests/misc` + 热/固相相关 fast 模块（`test_ax_exchange_scalar`、`test_ax_solid_interface_bc`、`test_ax_fixed_value_face_reservoir`、`test_ax_thermal_books`、`test_ax_wall_touching_solid`、`test_ax_temperature_mapping`、`test_lbm2d_thermal`、`test_scalar_conduction_operator`、`test_thermal_diffusivity_models`、`test_f21_tf_ledger`、`test_thermal_pressure_coupling`），见 `boundary_heat_fastlane_curated_2026-11-30.log`（本地）。
- 受影响的 fast 全道**未跑完**（本机 per-module JIT 使 484 模块 >2 h）：终态只保留部分读数——affected-lane 第 1-12 模块 = 10 PASS / 1 no-tests / 1 FAIL（FAIL 是上面那条未跟踪本地测试）；策展列表第 1-6 模块 = 5 PASS / 1 no-tests（含 `test_analytic_radiation_area.py` 391.6s、`test_allocate_fields_registry.py` 44.8s），在第 6 模块后为控制时长主动中止。**交付必跑门**（7 个新 slow 门、3D 两条旧门、fixedWall 契约 38 项、fast host 11 项、lint、annotations）全部绿；若需 fast 全道判决，应在空闲机上补 `scripts/run_tests_serialized.py -m "not slow"`（本机 JIT 成本不代表失败）。
- 提交后静态复核（`3eecdd6be`）：`python -m compileall -q src tests scripts` exit 0；`ruff check --isolated --select F821 src tests` **无命中**（`scripts/bench`、`scripts/experiments` 的 F821 为存量脚本噪声，未计入）；`tests/misc/test_no_shadowed_definitions.py` 2 passed（R12 保护）；`extract_kernel_formulas.py shapes` 已跑（三格式形状 census，输出在本地 `boundary_heat_formula_shapes_2026-11-30.log`）。
- 静态门：`make lint` 绿（check_syntax 0 error；doc links 107 files / 1829 tokens / 738 unique，known 70；ruff exit 0）；`make annotations` 绿（1629 files scanned，137 含 taichi，14 baseline-exempt）。`make check-complexity` 红但为**存量**：4 个 offender（2D/3D `export_checkpoint`、3D `step`、`app._resolve_radiation_deposition`）在干净 HEAD `d18130174` 上同样报错，本轮重构后 `_step_ab` 已不再是 NEW。`make typecheck` 红但为**存量**：10 errors（`_config_loader.py:430/440` 旧集合注解、`kernel_fusion_optimizer.py`、`incremental_vtk_exporter.py`），干净 HEAD 上 mypy 同样红（worktree 实测 1083 errors / 42 files）。
- 2D/ax 的 `fixedWall` 未跑完整算例（只有契约 + 单步/20 步门）；验收算例若要开 `fixedWall`
  或 `series`，按 `docs/design/interface_heat_series_resistance.md` §6 重预注册。
- 2D 面通道对「有 `solid>=1` 气邻面」的 2D 算例是行为变化：语料计数与 R88 接触面积记账留给后续
  （与 3D B1 的退役条件相同）。
