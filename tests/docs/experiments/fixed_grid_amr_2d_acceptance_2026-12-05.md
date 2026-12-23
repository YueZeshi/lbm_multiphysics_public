# 固定网格二维 AMR 首版验收读数（2026-12-05）

树：`develop` @ `288dc502d`（工作区另有他人未提交的 3D 热解门与实验产物，未触碰）。
环境：Windows 原生 / `.venv`（Python 3.12.12、Taichi 1.7.4），
`ti.init(arch=ti.cpu, cpu_max_num_threads=1, debug=False)`；所有长跑显式单线程环境变量。

## 实现范围

- `src/LBM/amr/_fixed_2d.py`：`FixedAMR2D` + `RefinementRegion`；静态两级（不建动态 regridding），
  D2Q9 / AB 流 / BGK（MRT 可选），`r ∈ {2,3,4}`，halo ≥ 1，多个互不重叠矩形加密区。
- 完全不修改既有碰撞/流送 kernel（遵守 R10/R13：三格式同一角色同一道算术）。

## 界面代数与质量漂移排错（一次性读数，已结案）

- 均匀流 `X=0.04,Y=0.02,dx=dt=0.001`，patch `i∈[10,20), j∈[4,12)`，`r=2`，周期 BC，ν=1e-3，u=(0.02,0.005)：
  - m0 = 8.0e-4；60 步后质量相对漂移 < 1e-6，x 动量相对漂移 < 1e-5，rho 逐格有限。
- 曾出现每步 ×0.58 的细层质量衰减：`_coarse_to_fine_halo` 只覆盖 halo 的 `f_comp`，
  却把 active 格的 `rho` 留成 0，BGK 碰撞把质量打没。修复为 halo 写入后对**所有**
  细格从当前 `f_comp` 重算 `rho/v`（`rho=Σ_q f`，`u=Σ_q e_q f/rho`）。
- 曾把被覆盖粗格设 `wall_mask=1`：均匀流 x 动量 20 步掉 31.6%，80 步 NaN。
  修复为粗层全域 active，粗步前把细层 `r×r` 子格 DDF 均值注入被覆盖粗格（并同步 rho/v）。
- 细子步插值用 `α=(m+1)/r`（原 `m/r` 少半步）。

## 门禁读数

- `make lint`：Syntax OK（0 error）；`check_doc_links` scanned 114 files / 2505 path tokens /
  1009 unique / 70 known missing（全解析或已知）；`ruff check src/ tests/ --quiet` 通过。
- `make annotations`：OK，1867 files scanned（150 with taichi），14 baseline-exempt。
- `.venv/Scripts/python.exe -m pytest tests/amr/test_fixed_amr_2d.py -q`：9 passed / 1 warning，161.24 s。
  覆盖：区域/r/重叠/越界校验；均匀流 60 步；局域高斯扰动 40 步（逐格有限+质量 ≤2e-4）；
  初始化 seed 一致性；逐格限制算子；`r=4`、双 patch、MRT 各 30 步；
  `set_equilibrium` 两 level 解析一致性 + 非有限输入响亮拒绝（2026-12-06 追加）。
- `make check-complexity`：FAIL，但失败项是他人本轮新增的 5 个函数
  （`src/LBM/LBM2D/_io_output.py::export_checkpoint`、`src/LBM/LBM3D/_evolution.py::step`、
  `src/LBM/LBM3D/_io_output.py::export_checkpoint`、`src/LBM/app.py::_resolve_radiation_deposition`、
  `src/LBM/run/runner.py::SimulationRunner._run_verify`），本次 AMR 改动 0 个新函数越线；未修改这些文件。
- 裸 `pytest tests/ -q -m 'not slow'` 在 2% 处触发 Taichi `access violation`（崩在
  `tests/axisym/strict/test_rong2010_primary_equilibrium.py` → `LBM_ax/_core.py:1131`），
  按 R60 属已知环境缺陷，判决不作数。
- `python scripts/run_tests_serialized.py tests/amr tests/core -m 'not slow' --top 20`：
  188 模块中 PASS 164 / SKIP 11（无测试）/ FAIL 13，总 8639 s。
  `tests/amr/test_fixed_amr_2d.py` 88.1 s **PASS**。13 个失败模块全部在 `tests/core/`，
  与 AMR 无关；抽样复核（`test_config_json_codec` / `test_convention_spread` /
  `test_criterion_options` / `test_gas_state_reference_temperature` /
  `test_no_raw_fourth_power` / `test_species_diffusion_config`）的失败来自本轮他人
  未提交的 config 校验改动（新增 `'module.temperature: false'` 报错）与普查计数漂移，
  9 failed / 126 passed，与本改动零交集，未触碰这些文件。

## 可视化算例（2026-12-06）

脚本：`scripts/experiments/amr_2d_visual_demo.py`（新增公共 API `FixedAMR2D.set_equilibrium`
以在同一连续场函数上初始化两级，避免手写 private 状态）。
算例：40×20 粗格 + 两块 r=2 加密区（halo=1），周期 BC，ν=1e-5 m²/s，u₀=0.03，
中心 (9,10) 粗格索引处幅值 0.02、σ=2 粗格的高斯密度脉冲，48 粗步 / 96 细子步。
读数：`m0=8.00501083e-04`，`m_final/m0=0.999983216`，全部快照逐格有限。
输出（本目录 `fixed_grid_amr_2d_demo_2026-12-06/`）：
`grid_layout.png`（粗/细网格、halo 环、时间步）、
`density_evolution.png`（t=0/0.012/0.024/0.036/0.048 s 的粗层合成场 + 细 patch 0 放大）、
`speed_final.png`（末态 |u|）、`readings.json`。
这是界面行为的定性演示，**不是**已标定的声学/对流 benchmark。

## 已知限制

单层加密、无 regridding/负载平衡；细层无热/化学/多孔/IBM/辐射；
halo 为 Dirichlet DDF 覆盖、无 NEQ 外推；无强剪切/旋涡标定；未接入 config/CLI。
详见 `docs/design/fixed_grid_amr_2d.md`。
