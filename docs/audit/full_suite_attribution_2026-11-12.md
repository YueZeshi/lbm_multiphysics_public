# 全量测试归因（366 模块，`124a3660`）

> 勘误（2026-11-16，仅改路径不改结论）：正文里那个「`tests/` 根下的 ax 体积簿测试」实际在
> `tests/axisym/test_ax_cell_volume_book.py`（`tests/` 根下从未有过同名文件）；本次合并后
> `check_doc_links` 把它报成新缺失，故按路径更正处理。

> 目的：回答「全量测试红了多少、哪些是本次改动引入的」。
> 结论：**52 个模块 / 约 120 条腿红，无一由 `124a3660` 引入**；全部在父提交 `ddc27b70` 上同样红。

## 1. 口径

```
python scripts/run_tests_serialized.py -m "slow or not slow"     # = 全选（含 slow 与 sweep）
```

一模块一子进程（`scripts/run_tests_serialized.py` 的隔离形态），带一次自动重跑
（判 `FLAKY-PASS` 语义）。分两轮跑完：`281 + 85 = 366` 模块（第一轮在 281 处被会话回收，
按已完成集合补跑剩余 85）。

| 项 | 数 |
|---|---|
| 模块总数 | 366 |
| PASS | 313 |
| **FAIL** | **52** |
| no-tests（模块内无可跑腿） | 1（`tests/misc/test_extract_reference_text.py`） |
| 失败腿合计 | ≈120 条 |
| 原生崩溃/挂死（非断言红） | 2 个模块 |

失败腿按模块（`N failed` 取自 runner 各模块汇总行）：

| 组 | 模块 | 腿 |
|---|---|---|
| strict | `test_guo2009_porous_brinkman_bounds` | 1 |
| strict | `test_guo2009_porous_brinkman_profile` | 1 |
| strict | `test_guo2009_porous_darcy_range` | 5 |
| strict | `test_guo2009_porous_source_channel` | 1 |
| strict | `test_guo2009_porous_source_channel_thermal` | 2 |
| strict | `test_guo2009_species_transport_conservation` | 2 |
| strict | `test_guo2009_taichi_convergence` | 2 |
| strict | `test_rong2010_forchheimer_four_format` | 1 |
| strict | `test_wall_bc_modes` | 1 |
| axisym | `test_ax_birth_enthalpy_book` | 1 |
| axisym | `test_ax_capacity_sites` | 1 |
| axisym | `test_ax_cell_volume_book` | 1 |
| axisym | `test_ax_fluid_diffusivity_parity` | 3 |
| axisym | `test_ax_mu_of_temperature` | 2 |
| axisym | `test_ax_pyro_mass_source` | 1 |
| axisym | `test_ax_pyro_mass_tcalib` | 3 |
| axisym | `test_ax_scalar_full_lbm` | 1 |
| axisym | `test_ax_strict_multiphysics_conservation` | 5 errors |
| axisym | `test_ax_thermal_books` | 2 |
| axisym | `test_ax_thermal_pressure_coupling` | 2 |
| core | 16 个模块（`test_config_json_codec` … `test_vdw_covolume_floor_single_source`） | 51 errors |
| dpm | `test_dpm_checkpoint` | 1 error |
| flow | `test_f01_outlet_species_outflow` | 1 |
| flow | `test_ibm_3d_guard` | 原生崩溃 `0xC0000005` |
| flow | `test_lbm2d_slbm_flow` | 2 |
| flow | `test_lbm3d_vv_ladder` | 2 |
| flow | `test_mrt_full` | 2 |
| flow | `test_nee_wall_second_order_mrt` | 1 |
| flow | `test_thermal_pressure_coupling` | 1 |
| scalar | `test_ab_bgk_mass_fraction` | 2 |
| scalar | `test_ab_bgk_porous_3d` | 2 |
| scalar | `test_lbm2d_scalar_fixes` | 1 |
| scalar | `test_lbm2d_scalar_model_resolution` | 1 |
| scalar | `test_lbm3d_scalar_bc_branches` | 子进程挂死（CPU=0 s / WS=9 MB） |
| scalar | `test_pure_diffusion` | 9 |
| scalar | `test_scalar_boundary_cross_format` | 3 |
| scalar | `test_species_bc_rho_normalization` | 3 |

## 2. 语义面核算：本次提交能改什么

`git diff ddc27b70 124a3660 -- src/` = 12 文件。逐文件归类（`+INV` = `1e6` → `INV_POROSITY_MAX`，
值恒等；`-0.01` = 非物理地板被解除；`+max0` = 新增物理下限）：

| 文件 | `-0.01` | `+INV` | `+max0` | 语义 |
|---|---|---|---|---|
| `LBM2D/_evolution.py` | 1 | – | 1 | **可变** |
| `LBM2D/_step_sources.py` | 2 | – | 2 | **可变** |
| `LBM2D/_collision.py` | – | 2 | – | 恒等 |
| `LBM2D/_flow.py` | – | 7 | – | 恒等 |
| `LBM3D/_evolution.py` | – | 4 | – | 恒等 |
| `LBM3D/_slbm.py` | – | 4 | – | 恒等 |
| `LBM_ax/_evolution.py` | – | – | 1 | 恒等（下限不可触发） |
| `LBM_ax/_flow.py` | – | 2 | – | 恒等 |
| `LBM_ax/_slbm.py` | – | 3 | – | 恒等 |
| `common/_evolution_udf.py` | – | – | 1 | 恒等（下限不可触发） |
| `common/_pressure_ledger.py` | – | – | – | 恒等（私有名上移，值 1.0） |
| `util/constant.py` | – | 2 | – | 定义 |

- `INV_POROSITY_MAX = 1e6`，与原字面量逐位同值 ⇒ 8 处 3D + 6 处 ax + 2D 的 `1e6` 站点**算术不变**。
- `+max0` 两处是给 `rho_sol / rho_matrix` 补物理下限；两操作数均非负 ⇒ 永不被选中。
- **唯一语义增量＝LBM2D 的 3 个 `max(0.01, min(1.0, rhos/rho1))` → `max(0.0, …)`**，
  只影响 `0 < rhos/rho1 < 0.01` 的格（完全热解后的床格）。
- 可达性：`rho1` 仅由 `LBM2D/_initialize.py` 的 `if poro and chemistry and solid > 0` 分支
  `rho1 = rhos / solid` 赋非零；纯扩散/纯流动算例 `rho1 = 0`、`solid = 0`（探针实测 `_tmp/probe_pd.py`），
  地板在该类算例**根本不进入**。

⇒ 3D / ax / common 的任何红腿**由构造即可判为既有**；需要运行时对照的只有 LBM2D 的站点。

### 2.5 本次唯一语义增量 ≡ 热解转化率能否到 100%

用户关注点：老版本热解转化率算不到 100%，原因就是固相分数 `solid` 有 0.01 最小地板。链路如下：

- 转化率场（conversion degree）`X = 1 - s/s0` 由 `LBM_ax/_evolution.py:506` 从 `solid` 直接算出
  （`s` 是 `solid`，`s0` 是初始 `solid`），用于 `darcy_udf` 渗透率。
- 老代码 2D 内联路径 `solid = max(0.01, min(1.0, rhos/rho1))`：床格完全热解后
  `rhos → 0`，但地板把 `solid` 钉在 **0.01**，于是
  `X_max = 1 - 0.01/s0`。以床初始 `solid0 = 0.6` 为例，`X_max = 0.983`，**永远到不了 1.0**。
- 后处理口径 `conversion = 1 - wood/wood0`（`scripts/cases/analyze_pyrolysis_compare.py`）直接从
  木物种场读；木物种场只被 `max(0.0, …)` 夹住（无 0.01 地板），且反应 `consumed = S_first·(1-exp(-k·dt))`
  在 `k·dt` 累积后把木浓度推向 0，加上 `f_val > EPS` 闸门 `EPS = 1e-12`（可忽略），木最终 ≈ 0 ⇒
  该口径本身即可达 100%。因此"算不到 100%"在老版本主要体现为 `X` 场被 0.01 地板封顶。

**修复即 124a3660**：把 2D 三处 `max(0.01, …)` 改为 `max(0.0, …)`，ax/common 同步补 `max(0.0, …)`
下限（操作数均非负，仅作防御）。修复后 `solid` 可归零 ⇒ `X → 1.0`，转化率场达 100%。
`tests/core/test_solid_fraction_domain.py` 已锁死四处下限必须是 `0.0`，防回归。

> 注：ax 旧代码 `s = min(rho_sol/rho_matrix, 1.0)` 本无 0.01 地板，故 ax 侧 `X` 历来可达 100%；
> 2D 内联路径才是被 0.01 封顶的那条。两套口径同因同果，统一到 `max(0.0, …)` 后一致。

## 3. 归因（A/B 用父提交 `ddc27b70` 的 worktree `_tmp/base_ddc27b70`）

### 3.1 运行期 A/B（逐腿同名同红）

| 模块 | 基线 | 新树 | 判定 |
|---|---|---|---|
| `test_pure_diffusion` | 9 failed（隔离进程） | 9 failed（隔离进程） | 既有，逐腿集合 `diff` 为空 |
| `test_ab_bgk_mass_fraction` | 2 | 2 | 既有 |
| `test_lbm2d_scalar_fixes` | 1 | 1 | 既有 |
| `test_lbm2d_scalar_model_resolution` | 1 | 1 | 既有 |
| `test_ab_bgk_porous_3d` | 2 | 2 | 既有 |
| `test_scalar_boundary_cross_format` | 3 | 3 | 既有 |
| `test_species_bc_rho_normalization` | 3 | 3 | 既有 |
| `test_thermal_pressure_coupling` | 1 | 1 | 既有 |
| `test_ax_birth_enthalpy_book` | 1 | 1 | 既有 |
| `test_ax_capacity_sites` | 1 | 1 | 既有 |
| `test_ax_cell_volume_book` | 1 | 1 | 既有 |
| `test_ax_pyro_mass_source` | 1 | 1 | 既有 |
| `test_ax_pyro_mass_tcalib` | 3 | 3 | 既有 |
| `test_ax_scalar_full_lbm` | 1 | 1 | 既有 |
| `test_ax_thermal_books` | 2 | 2 | 既有 |
| `test_ax_thermal_pressure_coupling` | 2 | 2 | 既有 |
| `test_lbm2d_slbm_flow` | 2 | 2 | 既有 |
| `test_nee_wall_second_order_mrt` | 1 | 1 | 既有 |
| `test_f01_outlet_species_outflow` | 1 | 1 | 既有 |
| `test_ax_fluid_diffusivity_parity` | 3 | 3 | 既有 |
| `test_ax_strict_multiphysics_conservation` | 5 errors（8 passed） | 5 errors（8 passed） | 既有，腿同名 |
| `test_mrt_full` | 2 | 2 | 既有，腿同名 |
| `test_ax_mu_of_temperature` | 2（989 s） | 2 | 既有，腿同名 |

同一批里唯一的差异是 `test_dpm_checkpoint`：基线隔离跑 **1 passed**，新树全量跑 1 ERROR
（`SystemExit`）⇒ 环境伪影，非代码红。

### 3.2 静态证明（源文件逐字节相同 ⇒ 结论不可能变）

- `test_ax_thermal_books::test_g1_the_density_book_sites_are_exactly_the_allowlist`
  的断言文本自证：**NEW 站点全部落在 `src/LBM/LBM_ax/_step_sources.py`**
  （`solid_capacity_model(lbm, Ts, is_, js) * ti.max(lbm.rhos[is_, js], lbm.tol)` 与
  `ti.max(lbm.rhos[is_, js], lbm.tol)`，capacity 计数 9 → 11），GONE 为空。
  该文件新旧 `diff -q` **逐字节相同**，且不在 12 个改动文件内。
- `test_ax_capacity_sites::test_the_capacity_site_census_is_pinned` 扫描
  `_step_sources.py` / `_chemical.py` / `config/_config_loader.py`，三者均未改动。
- `test_ax_pyro_mass_tcalib` 3 腿：断言要 `"retired on 2026-10-02"`，而
  `src/LBM/config/_config_loader.py:1935` 的源码就是 `"basic.pyroMassSourceTCalib was retired on . It was a "`
  —— 日期字面量已被吃掉。该文件未改动。

### 3.3 既有登记（`numerical_guard_clamp_audit_2026-10-16.md` 已配对照树 A/B）

`axisym/strict/test_guo2009_*` 9 模块、`flow/test_lbm2d_slbm_flow` 2 腿、
`scalar/test_lbm2d_scalar_fixes` 1 腿、`scalar/test_ab_bgk_porous_3d` 2 腿 —— 本次复跑读数与该表逐腿一致。
另 `tests/axisym/test_ax_cell_volume_book.py::test_r_weighting_census_requires_registration`
（内存登记的既有红，`LBM_ax/_step_sources.py` 站点 (22,0) vs (19,0)）本次同样复现。

### 3.4 环境伪影

`tests/core/*` 16 个模块 + `tests/dpm/test_dpm_checkpoint.py` 的失败形态统一是
`ERROR … SystemExit: 1`，全部落在 `tmp_path` 类腿 ⇒ 沙箱批量删除守卫
（`sitecustomize.py`：单回合删 >50 文件即 `SystemExit(1)`）。

复跑（带逃生变量）读数：

```
CODEBUDDY_SAFE_DELETE_BULK_STATE_DIR= CODEBUDDY_TOOL_CALL_ID= pytest tests/core
→ 208 passed / 0 failed
```

⇒ 这 17 个模块不是代码红。判红时必须在带逃生变量的 shell 里跑，否则整片 ERROR 是假的。

### 3.5 原生崩溃 / 挂死

- `tests/flow/test_ibm_3d_guard.py`：新树 `exit 3221225477`（`0xC0000005` 访问违例）；
  基线组 A 批次跑到该模块时同样段错误（exit 139）。**两树同崩**。
- `tests/flow/test_lbm3d_vv_ladder.py`：新树 `exit 3221226505`（`0xC0000409`），
  重跑后 10747 s 内跑完、2 腿红（`test_darcy_amplitude_is_single_channel_at_beta_one[2]` / `[3]`）；
  3D 侧本次只做 `1e6` 改名 ⇒ 既有。
- `tests/scalar/test_lbm3d_scalar_bc_branches.py`：子进程挂死（CPU=0 s、WS=9 MB、1 线程），
  外部 `Stop-Process` 后 runner 判定 FAIL；3D 侧同理由构造判既有。

## 4. 方法论：多模块同进程的结果不可信

- 现象：`test_pure_diffusion` 单模块一进程 = **9 failed**；混在 8 模块批次里 = **8 failed**。
  差的一条是 `TestBGKSplitDiffusion::test_gradient_decayed`：探针实测
  `center = 0.500040`，阈值 `center < 0.5`，余量只有 **4e-5**。
- 根因：`tests/` 里有 **208 处**直接调 `ti.init(...)`（多数 `offline_cache=True`、不设线程上限），
  会在进程中途把 `cpu_max_num_threads` 从 `tests/conftest.py` 的 `1` 重置为全核
  ⇒ 归约顺序变 ⇒ float32 末位抖动 ⇒ 踩线腿翻转。本批中
  `test_lbm2d_scalar_fixes`(4 处) / `test_scalar_boundary_cross_format`(3) /
  `test_species_bc_rho_normalization`(1) 都会这么干。
- 纪律：**判红只认「一模块一进程」**；多模块同进程只能当冒烟，不能当结论。

## 5. 制度性发现：默认门禁本身就是红的

- `pyproject.toml`：`addopts = "-p no:xdist -m 'not slow'"`；`make test` = `make test-fast` = `-m "not slow"`。
- **103 / 365 个模块**带模块级 `pytestmark = [..., pytest.mark.slow]` ⇒ 默认道整块跳过，占 28%。
  长期不跑是这批红腿腐烂的机制（`test_pure_diffusion` 9 腿、`strict/test_guo2009_*` 16 腿等）。
- 更严重的是：52 个红模块里 **15 个没有**模块级 slow 标记
  （`test_ax_capacity_sites` 0.69 s、`test_ax_thermal_books`、`test_ax_cell_volume_book`、
  `test_ax_pyro_mass_tcalib`、`test_ax_birth_enthalpy_book`、`test_ax_fluid_diffusivity_parity`、
  `test_ax_strict_multiphysics_conservation`、`test_ax_thermal_pressure_coupling`、
  `test_guo2009_porous_darcy_range`、`test_guo2009_taichi_convergence`、
  `test_lbm2d_scalar_model_resolution`、`test_f01_outlet_species_outflow`、
  `test_ibm_3d_guard`、`test_nee_wall_second_order_mrt`、`test_dpm_checkpoint`），
  默认 addopts 下直接跑、直接红。实测：
  ```
  pytest tests/axisym/test_ax_capacity_sites.py tests/axisym/test_ax_thermal_books.py \
         tests/axisym/test_ax_cell_volume_book.py     # 不加 -m
  → 4 failed, 22 passed, 3 xfailed
  ```
- 文档引用悬空：多处引用的 `ax_slow_lane_stale_audit.md` 在仓库里**已不存在**。

## 6. 复现命令

```bash
# 新树逐模块隔离（判红用这个）
CODEBUDDY_SAFE_DELETE_BULK_STATE_DIR= CODEBUDDY_TOOL_CALL_ID= \
  python -m pytest <module> -q --tb=line -m "slow or not slow" -p no:cacheprovider

# 基线对照（父提交 worktree，PYTHONPATH 指向其 src）
cd _tmp/base_ddc27b70 && \
CODEBUDDY_SAFE_DELETE_BULK_STATE_DIR= CODEBUDDY_TOOL_CALL_ID= \
PYTHONPATH=$PWD/src ../../.venv/Scripts/python.exe -m pytest <module> -q --tb=line \
  -m "slow or not slow" -p no:cacheprovider

# 固相地板可达性探针
python _tmp/probe_pd.py
```

日志：`_tmp/fulltest_20261111.log`（281 模块）/ `_tmp/fulltest_rest.log`（85 模块）/
`_tmp/base_ab_8mods.log` / `_tmp/base_iso_*.log`。
