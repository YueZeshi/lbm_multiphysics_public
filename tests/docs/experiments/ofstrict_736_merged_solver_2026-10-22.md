# 求解器更新 + 热解仿真：合并 origin/develop 后在 OF-strict 736 K Park3 腿上跑满 800 s（）

**问题**（用户指令）：「更新到最新的求解器 然后进行热解仿真」。

**树**：`D:\YZS\lbm_multiphysics`（Windows，本机），分支 `develop`。
- 更新前：`dcd0561c`（本地 `develop`，与远端**内容分叉**）
- 更新后：`9b0b247a` = merge of `origin/develop` `9a0e7538` into `dcd0561c`
- 仿真树 = `9b0b247a` + 本轮未提交改动（与求解器行为无关，见 §2）

**道次**：`make lint`（语法 + doc-links + ruff）；定向门见 §4。
**复现命令**见 §6。每条读数都由脚本生成（R68）。

---

## 1 求解器更新（§9.2 合并门）

### 1.1 分叉性质（R80）

`develop`（本地）与 `origin/develop` **有**共同祖先 —— `dd839d39`（ 01:37），
但两侧各有自己的提交：本地领先 11 条，远端领先 17 条。**纯落后不成立 ⇒ 必须合并，不能快进。**

- 本地领先 11 条（`origin/develop..dcd0561c`）：`dcd0561c` OF-v2606 数据集、`ab8dba1e` audit 清理、
  `1384df92` 替换 ofax 数据、`f76fde0a` 合并点，以及 `9597d82c`…`b5300816` 的 src 重构一组。
- 远端领先 17 条（`dd839d39..origin/develop`）：`9a0e7538` docs 索引、`7db32048`/`b4c69a1a` R13 依据与
  新格式审计、`6fb1df7b`/`ad859720` β 扫描脚本与 T 扫描腿、`94d3dcbf`/`9e2368ed` 推送前复核、
  `2ba9d092`/`186ff3c2` darcy-high 告警门与密度簿换算门、`31a02eaf`/`d25f4a9e`/`4616de4a`/`da90aab4`
  736 K OF 对齐腿 NaN 根因与取证、`c893a625`/`467d53a0`/`aed51a38`/`e844cda6`。

**注意（R79）**：`origin/develop` 曾在/21 被 `git filter-repo` 重写并用 `--force-with-lease`
强推过（见 `docs/devlog//.md` 第 4 条）。因此**不能从旧链强推**；本轮采用「把远端
合并进本地」的方向，两侧内容并集保留。

### 1.2 做了哪些门（R81）

| 门 | 命令 | 读数 |
|---|---|---|
| ① 语法 | `python -m compileall -q src tests scripts` | **0 error**（exit 0） |
| ② F821 全仓 | `ruff check --isolated --select F821 src tests scripts` | 11 处，**全部存量**：`scripts/bench/baseline_benchmark_performance.py`（7）、`scripts/bench/bmeasure_baseline.py`（2）、`scripts/experiments/optimize_point_sampling.py`（2）。合并前后**同一组、同一行** ⇒ **本支增量为 0**（R81 ②） |
| ③ 常驻门 | `pytest tests/misc/test_no_shadowed_definitions.py tests/misc/test_merge_orphan_call_scan.py` | **4 passed, 1 skipped** |
| ④ 语义碰撞 | `extract_kernel_formulas.py compare HEAD^1 HEAD` | **SAME roles A=0 B=0**（合并两侧的角色×格式矩阵无差别）；`census` 自证有牙（12 个角色非空，行数 5…336） |
| ⑤ 不丢对方记载 | `git diff --name-status origin/develop HEAD -- CONTRIBUTING.md docs/ internal_reports/` | **0 条删除**；差异全部是本地新增（`docs/design/src-restructure-.md`、`docs/audit/tools/*` 等 75 个文件 / +19036 行） |

**冲突**：唯一一处 `docs/INDEX.md`（Audit Reports 表）。按**并集**解 —— 保留本地的
`porousGasificationFoam_upstream_v2606_validation.md` +
`porousGasificationFoam_v2606_six_temperature.md` 两行，同时保留远端的
`../internal_reports/format_audit.md` 一行。全树 `<<<<<<<`/`>>>>>>>` 计数 **0**。

**R82 复核**：`compileall` 过；合并后两侧「两键都在」逐行核对（INDEX 表三行共存即为证据）。

### 1.3 更新前后一致性的诚实说明

本轮**没有**跑位级 A/B（R69）。因此**不能**断言「合并对求解器行为零影响」。可断言的是：
合并树在 OF-strict 736 K 腿上的读数落在归档 post-fix 腿的 **0.3 % 以内**（§3.2），而那只腿与归档腿
之间**同时**换了两个东西（树 + `referencePressure` 101325→100000），所以那 0.3 % **不能**单独归因给
合并。干净的合并 A/B（同一条 `oflatt` 配置、两侧树各跑一次）登记为**欠账**（§5）。

---

## 2 跑的那条腿

`benchmarks/park3_ax/ofstrict/ax_T736_park3_ofstrict.yaml`
（**未跟踪**，本轮新建于 06:38；= `tscan_oflatt/ax_T736_park3_oflatt.yaml`
的同参数副本，只把 `gasState.referencePressure` 从 101325 改成 OF case dict 真值 100000，
并同步重拟合 `k_eff` 多项式；重拟合自检见该文件头 §30-35）。

关键设置（加载器实测打印，不是抄文件）：`units: si`、`axisym: true`、`dimension: 2`、
`collision: bgk`、`streaming: ab`、`arch: cpu`、`DX=1e-3`、`DT=5e-3`、`endTime=800`、
`gasState.referencePressure=100000`、`darcy 2.5e6`、`pyroMassSourceEnthalpy: true`、
`scalarStreamMode 20`、`pyroVolumeProjection` 缺席 ⇒ **OFF**。

网格实测：**nr=54 × nz=300 = 15900 格**（`preflight` PASS：fields 0.00 GB + JIT 0.60 GB，
可用 5.51/15.72 GB）。

**硬件**：Intel i7-10700（8 核 / 16 线程），**无 GPU**（`nvidia-smi: not present`，`detect_arch.py`
推荐 `cpu`）⇒ 用 `--arch cpu` 覆盖 yaml 里的 `arch: cpu`（本来也是 cpu）。
`runs/` 被 gitignore ⇒ 输出只在本地，清 clone 里没有。

---

## 3 读数

### 3.1 跑满 + 无 NaN

```
LBM finished.
__LBM_PROGRESS__ {"step": 160000, "t": 800.005, "total": 160000, "mlups": 650.47,
                  "vmax": 0.0915917307138443, "tmax": 747.132830619812}
```

- **160000/160000 步，t = 800.005 s**，`endTime=800` ⇒ 跑满。
- 全日志 `nan` 命中 **0 次**；`vmax` 0.0916（稳定，无 blow-up）；`tmax` 747.13 K（**低于壁温 736 K
  之上仅 11 K**，远未失稳）。
- 墙钟：`Total:1314.93s`（≈ 21.9 min），稳态 MLUPS ≈ **650**（第一窗口 20000 步另计，64.21 s 首步
  JIT 编译）。

**热解确实发生了**（采样末值，t = 800 s）：

| 量 | 末尾值 |
|---|---|
| `wood_S`（wood 全局积分） | 9.92e-18（**耗尽**） |
| `intermediate_S` | 2.82e-17（耗尽） |
| `char_S` | 1.1806491530e-03（残留炭） |
| `tar_S` | 0.0 |
| `syngas_S` | 4.53e-17 |
| `tar_outlet` 累积通量 | 6.4800008055e-03 |
| `syngas_outlet` 累积通量 | 1.2571026661e-03 |

`wood_S` 从 1.97e-03（t=100 s）单调衰减到 9.92e-18（t≈665 s 起贴地板），**没有回涨、没有 NaN**。

### 3.2 指标表（脚本生成）

```
.venv\Scripts\python.exe scripts\experiments\ofstrict_736_readings.py ^
    runs\benchmarks\park3_ax\ofstrict\T736_park3_ofstrict
```

| 指标 | 合并树本腿 | 归档 post-fix 腿 | OF ax 736 |
|---|---|---|---|
| `te`（y_solid=0.50）[s] | **209.1437** | 208.59 | 221.1 |
| `X_end` [%] | **78.1586** | 78.18 | 78.72 |
| `char_frac_end` [-] | **0.218414** | 0.2182 | 0.212768 |
| `Tc_peak` [K] | **736.2489** | 736.25 | 958.9 |
| `Ts_peak` [K] | **734.3001** | 734.30 | 738.8 |

- `m0 = 5.4055554792e-03 kg`；`n_samples = 161` = 0…800 s @ 5 s **满采样**。
- **vs 归档 post-fix 腿**：`te` +0.27 %、`X_end` **−0.03 %**、`char` +0.10 %、`Tc_peak` −0.00 %、
  `Ts_peak` +0.00 %。
- **vs OF ax 736**：`te` −5.41 %、`X_end` **−0.71 %**、`char` +2.65 %、`Tc_peak` **−23.22 %**、
  `Ts_peak` **−0.61 %**。

**`Tc_peak` 的 −23 % 不是本轮的回归**，是 已登记的**同一件事**：本格式在 ε=0.4 处格点气体
热容仍按格子密度记账（容量高估 5.39×，见 `docs/design/ax_pressure_evolution.md` §12.4），而 OF 的中心
峰值取决于取数口径（同一 OF 算例有两份读数相差 165 K）。判别力在**转化账**（`te`/`X_end`/`char`/
`Ts_peak` 全在 6 % 内），不在峰值温度。归档报告
`tests/docs/experiments/ax_park3_of_aligned_736_cold_start.md` §6/§7 已作同一判定。

---

## 4 门与道次（R59 写法）

| 道次 | 命令 | 读数 |
|---|---|---|
| 静态 | `make lint` | Syntax OK **0 error**；doc-links 189 文件 / 1441 token / **69 known missing** / OK；ruff 干净 |
| ax 压力与热解门 | `pytest tests/axisym/test_ax_pressure_evolution.py tests/axisym/test_ax_darcy_high_pressure_evolution.py tests/axisym/test_ax_pyro_mass_source.py tests/misc/test_validation_helpers.py -q` | **28 passed, 25 deselected**（214.29 s） |
| 合并常驻门 | `pytest tests/misc/test_no_shadowed_definitions.py tests/misc/test_merge_orphan_call_scan.py -q` | **4 passed, 1 skipped** |
| preflight | `python scripts/preflight.py --config <本腿>` | **PASS**（exit 0） |

**未跑**：slow 道与 sweep 道（本轮改动面是「合并 + 跑一条算例」，不是内核/BC/热化学改动）。
按 R59，本报告**不声称 slow 道绿**。

### 4.1 顺带修红的一处门（上游引入，非本合并引入）

`tests/misc/test_vtk_interval_cadence.py::test_no_accidental_over_long_interval_remains`
在本合并树上判红。**归因（R65）**：用隔离 worktree 在**纯 `origin/develop`（9a0e7538）**上重跑，
**同样红**（`1 failed, 3 passed`）⇒ 不是合并造成的；该配置与测试文件在合并两侧**逐字相同**
（`git rev-parse` 两侧 blob 同 hash）。

- 根因：`configs/park_macro_ax_m3_T736_asphere_dry_ofgeom_h300_kt_ngs_dt15.yaml`
  （`1c8ed725` 引入， 01:37）写 `outputControl.vtk.interval: 800.0` 而
  `timeControl.endTime: 600.0` ⇒ `interval > run` ⇒ 除 step-0 外**永不落场**（`tests/misc/` 门文案：
  「§25.7 的病疮复活」）。
- 修法：`interval: 800.0` → **`600.0`**（= 该腿自己的 `endTime`）。这与它的 4 条兄弟腿约定一致
  （`_ngs` / `_ngs_dh` / `_ngs_dh_nb` / `_ngs_nb` 四条都是 `interval == endTime == 800`），
  且不改该腿的物理（只影响 VTK 写盘节奏）。
- 修后读数：`test_vtk_interval_cadence.py` + `test_config_corpus_helper.py` +
  `test_ax_fixture_operating_point.py` = **18 passed**（41.23 s）。


---

## 5 后续 / 欠账（本条不结案）

1. **干净的合并 A/B 未跑**（R69/R65）：同一条 `ax_T736_park3_oflatt.yaml`（P0=101325）在
   `9b0b247a` 与归档树 `31a02eaf` 上各跑一次，才能把 §1.3 那句「0.3 % 以内」拆成「合并贡献」与
   「P0 贡献」。本轮**没有**做，§3.2 的对齐读数因此**不得**当作位级一致声明。
2. **`Tc_peak` −23 % 的容量口径**是 `docs/design/ax_pressure_evolution.md` §12.4 的既有欠账，
   本轮未动。要闭合需要按真实气相密度记气体热容（会改所有 ax 热腿的读数）。
3. **另一会话的未提交改动仍在工作树里**（`src/LBM/LBM2D/_core.py`、`LBM3D/_core.py`、
   `LBM3D/_io.py`、`LBM3D/_io_output.py`、`config/_species_diffusion.py`、`transport/porous_scalar.py`、
   `util/validation.py`、`tests/misc/test_validation_helpers.py`，内容是把重复校验收成共享原语
   `require_zero_net_reaction` / `require_porous_diffusion_basis`）。**本轮没有提交它们**（不是本轮的
   改动，且 R84 要求显式路径 `git add`）；§3 的读数是在**带着**这些改动的工作树上取的。
4. **`benchmarks/park3_ax/ofstrict/` 与 `scripts/experiments/fit_ofstrict_k_eff.py`、
   `scripts/experiments/ofstrict_736_readings.py` 未跟踪**。前两者是 P0 变体腿与其拟合脚本（本轮沿用，
   未改）；后者是**本轮新建**的读数脚本（§3.2 用它生成）。

---

## 6 复现

```powershell
# 0) 更新求解器
git fetch origin --prune
git merge origin/develop            # 冲突只在 docs/INDEX.md，按并集解
python -m compileall -q src tests scripts
.venv\Scripts\python.exe -m ruff check --isolated --select F821 src tests scripts

# 1) 预检 + 跑热解（CPU，串行环境变量按 R07）
$env:OMP_NUM_THREADS=1; $env:MKL_NUM_THREADS=1; $env:OPENBLAS_NUM_THREADS=1
$env:NUMEXPR_NUM_THREADS=1; $env:VECLIB_MAXIMUM_THREADS=1; $env:TI_CPU_MULTI_THREAD=0
.venv\Scripts\python.exe scripts\preflight.py --config benchmarks\park3_ax\ofstrict\ax_T736_park3_ofstrict.yaml
.venv\Scripts\python.exe src\cli.py --config benchmarks\park3_ax\ofstrict\ax_T736_park3_ofstrict.yaml --arch cpu -v 1

# 2) 读数表（§3.2）
.venv\Scripts\python.exe scripts\experiments\ofstrict_736_readings.py ^
    runs\benchmarks\park3_ax\ofstrict\T736_park3_ofstrict
```

**输入**：`benchmarks/park3_ax/ofstrict/ax_T736_park3_ofstrict.yaml`（仓内，未跟踪）
+ `data/reference/park_macro_tga_of_v2606/`（OF 参考，已跟踪）。
**输出**：`runs/benchmarks/park3_ax/ofstrict/`（**gitignored**，本地）。
