# DEM 模块独立验证回环（2026-12-01，验证步）
> 路径迁移说明（2026-12-01）：本文为历史读数，文中 `src/LBM/DEM` / `python -m LBM.DEM` 为迁移前路径；现行路径为 `src/DEM` / `python -m DEM`（正文按 R72 不回写）。

**范围**：对 `develop` @ `c64591c84`（DEM v1 收口 + round-4 pytest 同步）做独立复跑，不修改
`src/`、`tests/dem/`、文档正文；本文件是验证方（agent-33）的读数台账。

**树状态**：`c64591c84`，`git status --porcelain -- src/LBM/DEM tests/dem` 为空；
`git diff --name-only 1c46938e0..HEAD -- src` 为空（本轮 `src/` 零改动）。
共享工作树另有 124 条未提交改动（并行工作），不属于本交付。

## 1 结论

| 面 | 命令 | 读数 | 判决 |
|---|---|---|---|
| DEM 全套（门级 opt-in） | `DEM_GATES=1 pytest tests/dem -q` | 54 passed / 4 deselected / 117.25 s，exit 0 | PASS |
| 默认道（无 `DEM_GATES`） | `pytest tests/dem -q -rs` | 34 passed / 20 skipped / 4 deselected / 13.23 s，exit 0 | PASS（见 §4 D1） |
| 23 门证据跑 | `python -m tests.dem.run_benchmarks --isolate` | coverage 23/23，0 FAIL，0 SKIP，exit 0 | PASS |
| 确定性 | 与 `dem_validation_benchmarks_2026-12-01_run3.json` 逐值比对 | 23 门 / 180 个数值 metric / 0 差异（rel_tol 1e-12） | PASS |
| 邻域不回归 | `pytest tests/dpm -q` | 4 passed / 2 deselected / 11.38 s，exit 0 | PASS |
| 静态 | `ruff check src tests` / `check_syntax.py` / `check_doc_links.py` / `no_future_annotations.py` | 全 exit 0（doc-links 110 files / 70 known；annotations 1797 files / 143 taichi） | PASS |
| CLI 2D | `python -m LBM.DEM -c configs/dem_freefall_2d.yaml --steps 100` | 4 particles / 100 frames / t=0.001 s / mass 0.00389914 kg，exit 0 | PASS |
| CLI 3D | `python -m LBM.DEM -c tests/dem/cases/dem_3d_packing.yaml --steps 200` | 400 particles / 200 frames / t=0.002 s / mass 0.000156753 kg，exit 0 | PASS |
| 严格配置 | 注入 `demModel.unknownKnob` | exit 1，`ValueError: demModel has unknown key(s) ['unknownKnob']; supported keys: [...]`（`src/LBM/DEM/_config.py:178`，经 `:78`） | PASS |

**对上游两份报告的裁定**：【编写代码】的读数可复现，判决 PASS；【验证设计】报告中的
「`__main__.py` 缺失」「`_core.py:552/560/566/567` F821」「CLI 腿不可跑」在当前树已失效
（`__main__.py` 由 `1c46938e0` 提供，`_core.py` 现 482 行，`ruff` 全绿），其阻塞结论不再成立。

## 2 23 门逐门读数（`--isolate`，全部 PASS）

harness 13/13；freefall 2D/3D `position_err` 1.9e-13 / 9.07e-13；null-coupler 2D/3D 0；
restitution 2D e=0.9 `e_meas` 0.89995、e=0.5 0.498937；restitution 3D e=0.9 0.899945
`contact_window` 8.03719e-06（=目标），e=0.5 0.503686；coulomb 2D `friction_ratio` 0.402528，
3D `normal_impulse` 0.25357 / `friction_ratio` 0.397798；coulomb-mu0 2D `slip_abs` 1.86849e-3，
3D 4.5801e-4 / `normal_impulse` 0.253297；wall 2D/3D `rel_penetration` 0；checkpoint 2D/3D
`roundtrip` 0；coupling 2D `ledger_residual` 8.56932e-4、`booked_residual` 5.73727e-11；
coupling-control `seeded_flow` 1.91999e-6、`momentum_drift` 0；one-way `drift` 5.70435e-6；
decoupling `files_read` 4 / `violations` 0 / `bridge_refs` 0；packing 2D 120 颗粒
`settled_friction_legs` 2/2、`max_overlap_rel` 2.38644e-3、`eps_high_minus_low` 0.181022、
`diff_1` 3.5101e-6；packing 3D 400 颗粒 2/2、2.59849e-4、0.284663、5.04801e-8。

与 round-3（`1c46938e0`，`run3.json`）逐值相同，说明本轮只动了 pytest 判据、未触动物理读数。

## 3 未验证 / 残余风险

1. **全量快道未复跑**：裸 `pytest tests/ -m "not slow"` 在本机 R60 崩溃（round-4 记录
   `exit -1073741819`，49 min，栈在 `src/LBM/LBM_ax/_core.py:1131` 的 `from_numpy`），复跑
   成本 ~49 min 且只复现已知结论；本轮 `src/` 零改动 + `tests/dem` 54/54 + `tests/dpm` 4/4
   构成不回归证据，不宣称全量绿。
2. **4 条 slow 腿未跑**（`-m slow`，含 `tests/dem/test_dem_config_cases.py:141` 的 2D/3D CLI
   端到端）：CLI 路径已由 §1 的 100/200 帧冒烟覆盖，端到端长跑未跑。
3. **3D 双向耦合记账门仍缺**（设计文档 §6 的 v2 债）；物理门默认 opt-in（`DEM_GATES`），
   默认道只有结构/契约类 34 条在跑。

## 4 文档缺陷（建议实现方修正，本步未改）

- **D1**：`dem_round4_pytest_sync_2026-12-01.md` §3.1 写「`DEM_GATES` 未设时 54 条全部 SKIP」，
  实测 34 passed / 20 skipped。
- **D2**：同文件第 3 行写「读数绑定提交见文末（本轮提交后回填）」，文末无 commit 回填；
  实际绑定为 `c64591c84`（pytest）与 `1c46938e0`（23 门 run3）。

## 5 复跑命令

```bash
DEM_GATES=1 .venv/Scripts/python.exe -m pytest tests/dem -q
.venv/Scripts/python.exe -m tests.dem.run_benchmarks --isolate --gate-timeout 600
.venv/Scripts/python.exe -m pytest tests/dpm -q
.venv/Scripts/python.exe -m ruff check src tests
.venv/Scripts/python.exe -m LBM.DEM -c configs/dem_freefall_2d.yaml --steps 100
```

机器：Windows 原生，`.venv` Python 3.12.12，Taichi 1.7.4（llvm 15.0.1）；读数日期 2026-12-01。
