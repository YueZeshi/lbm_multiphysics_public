# 静态分析与审计（，develop）

分支：`develop` @ 775f395c（= `gitee/develop`，本轮起点）。
方法：**纯静态** —— 仓库文档化门禁逐字执行（`make lint` / `make typecheck` /
`make check-complexity` 的底层命令）+ 扩展 ruff 规则 + 三条项目专属红线探针
（`scripts/experiments/static_audit_probes.py`），只做了一次 10 行的 Taichi
语义实验，**没有跑任何物理验收腿**（§7 列明未验证面）。

命令一律用 `.venv/Scripts/python.exe`（不用 `uv run`，见 CONTRIBUTING.md）。

## 0. 分支同步记录

| 事实 | 值 |
|---|---|
| 工作树（编辑前） | 干净，`git status --short` = 0 行 |
| 起点 `HEAD`（`feat/ax-porous-eigenmode`） | `775f395c` |
| `gitee/develop` | `775f395c`（与 HEAD 同一提交 ⇒ 研究分支内容已在 develop 上） |
| 本地 `develop`（同步前） | `4ba2ba45`，落后 207 提交、超前 0 ⇒ 纯快进 |
| 同步动作 | `git fetch gitee develop:develop` → `4ba2ba45..775f395c`，随后 `git checkout develop` |
| 未处理 | `gitee/feat/ax-porous-eigenmode` 落后 HEAD 2 提交（未推）；`github` 远端无 develop 分支 |

本轮全部改动落在 `develop`（用户指定）。

## 1. 门禁结果（修前 → 修后）

| 门禁 | 命令 | 修前 | 修后 |
|---|---|---|---|
| 语法 | `python scripts/check_syntax.py` | `Syntax OK — 0 error(s)` (exit 0) | 不变 ✓ |
| Lint | `python -m ruff check src/ tests/` | **30 errors**（13 F401、12 I001、4 F841、1 W291）| **All checks passed** ✓ |
| 类型 | `python -m mypy src/LBM/config src/LBM/run src/LBM/util src/LBM/GEO src/LBM/common/_protocols.py` | **3 errors / exit 1** | **Success: no issues found in 28 source files** ✓ |
| 复杂度 | `python scripts/ci/check_complexity.py` | **FAIL：13 个 CC≥30** | **仍 FAIL：同样 13 个**（本轮未修，见 §2）|
| 快速测试道 | `pytest tests/core/test_strict_geometry_surface_area.py tests/misc/test_case_factory.py tests/misc/test_cli_runtime_overrides.py tests/misc/test_preflight.py` | — | **55 passed / 1 deselected** ✓ |
| 新增契约门 | `pytest tests/misc/test_progress_payload.py` | 无此文件 | **3 passed** ✓（§3.5）|
| 改动面导入 | `importlib.import_module` × 9 个被改模块 | — | 全部 `ok` ✓ |

`make lint` 与 `make typecheck` 在 develop 尖端上是**红的**（`make ci` 不含这两道，
所以此前没有拦住）。`make lint` 的 `ruff --quiet` 只吞输出不吞退出码。

## 2. 复杂度门：baseline 已清空，13 个热内核越线（登记，未修）

`scripts/ci/complexity_baseline.txt` 现在只剩 3 行注释（0 条目）——最后一条触碰它的
提交是 `881aa236`「R12 fully closed (CC>=30 4->0)」。此后 ax 侧（mode-20 逐链接记账、
ZH 开口面、子循环）与 3D 标量侧各自把大内核写胖，门因此**恒红**：

```
CC=62  LBM_ax/_flow.py::AxialFlowSolver._ab_scalar_stream
CC=50  common/_reaction_base.py::Reactions.update_dS
CC=49  LBM3D/_evolution.py::LBM3DEvolution.macro_scalar_dense
CC=39  transport/porous_scalar.py::PrescribedPorousScalarD2Q5.__init__
CC=39  LBM_ax/_flow.py::AxialFlowSolver.ab_step_fluid
CC=38  config/_config_loader.py::load_axis_closures
CC=37  LBM_ax/_flow.py::AxialFlowSolver.apply_scalar_BC
CC=36  run/runner.py::SimulationRunner._run_production
CC=32  LBM_ax/_chemical.py::ReactionsAxial.update_dS
CC=32  LBM3D/_evolution.py::LBM3DEvolution._css_solid_point
CC=32  GEO/_strict_geometry.py::run_strict_geometry
CC=31  LBM_ax/_flow.py::AxialFlowSolver.sync_scalar_g_at_boundary
CC=30  LBM3D/_collision.py::mrt_collide_D3Q19
```

判断：这不是一轮静态审计能修的。前 11 项里 5 项是 Taichi 融合步进内核，
本仓库有硬约束「生产内核零接触是硬约束——语句序列变化经 LLVM 重排会移动全场 ulp」
（AGENTS：`wall_pair_probe` 条目、§30 合并复验）。拆它们需要物理验收腿，不是重构票。
**需要用户裁决的是门的口径**：要么按 R12 先例逐个拆（每项配归档数字 A/B），
要么把「融合内核白名单」写进 baseline 并让门重新可用——当前状态下门是**噪音**，
按 §27 的守恒门口径它属于「不可满足的门」。

## 3. 本轮已落地的修复（行为等价，逐条验证）

### 3.1 Lint（25 条自动 + 5 条手工）
- `LBM_ax/_flow.py`：删 5 个死导入（`OMEGA_BGK_MAX`、`FLUID_STATE_EQUATION`、
  `PORO_MODEL`、`geq9_axial`、`geq9_axial_ic`）——legacy 删除与 darcy-high/vdw 拦截后
  留下的尾巴；`LBM_ax/_collision.py`：删 `mrt_collide_D2Q9` 死导入（`_slbm.py` 从
  `LBM2D._collision` 直接取，不经此处）。
- `LBM2D/_core.py`、`LBM3D/_core.py`、`app.py`、`config/_config_loader.py`、
  `run/runner.py` + 9 个测试文件：I001 导入排序（25 条 safe fix）。
  验证 = 9 个被改模块逐个 `importlib.import_module` 通过 + §1 快速测试道 55 passed。

### 3.2 mypy（3 条，类型检查门恢复绿色）
- `run/runner.py:522-527`：`if getattr(self, "_ss_du", None) is not None: float(self._ss_du)`
  → 先取局部再判空。**语义不变**；原写法 mypy 无法收窄（守卫在 `getattr` 结果上，
  不在 `self._ss_du` 上）。
- `GEO/_strict_geometry.py:39`：两个 `getattr` 拆成具名布尔/整数并加注释
  （「未知 `n_open_edges` 必须读成有开口边」=  fail-closed 语义**显式化**）。

### 3.3 ruff 扩展规则（B 类，2 处）
- `GEO/stl_reader.py::voxel_stl`：`translate=[0,0,0]` / `rotate=[0,0,0]` 可变默认参数
  → `None`。函数体里**已有** `if translate is None: translate = [0,0,0]`（132-135 行），
  所以两个默认值分支早已重复；改后行为逐项相同，docstring 补 `default [0, 0, 0]`。
- `GEO/_volume_fraction.py:239` B023（闭包读循环变量 `coeff`）**核实为无害**：
  `_partial` 定义于 238、唯一使用点 256 在同一 `for i` 迭代内，不逃逸 ⇒ 惰性绑定不可见。
- `LBM_ax/_chemical.py:79` B904、8 处 B905（`zip` 无 `strict=`）：登记未改——
  `_flow.py` 的三处 zip 在步进内核里，加 `strict=True` 会改语句序列。

### 3.4 测试面完整性（4 处 F841，全部读上下文后分别处置）
- `tests/axisym/test_ax_format_hygiene.py::test_checkpoint_rejects_cross_format_population_semantics`
  ——**名不副实**：原方法只断言「写端 tag 映射 == 1」，标题承诺的**拒绝路径从未被执行**
  （它构造了一个 `ckpt` 字典然后丢掉，注释写明「直连私有 helper 过度拟合」）。
  本轮改为跑真门：喂 `flow_format=2`（plain 归档）给 strict 求解器 ⇒ 必须 `ValueError`，
  并按仓库规矩补同族**接受腿**（`flow_format=1` 正常装载）。
  验证：`pytest tests/axisym/test_ax_format_hygiene.py -k checkpoint_rejects -m slow` → **1 passed**。
  （这正是 AGENTS「raise 腿必须配同族的 accept 腿」那条纪律的又一次显形。）
- `tests/axisym/test_ax_solid_k_species.py:369` 死赋值 `flow = lb.flow` → 删。
- `tests/core/test_f08_exchange_stability.py:68` `dt_eff = DT` 装饰性赋值 → 改为纯注释。
- `tests/dpm/test_dpm2d_coupling.py:141` `dp_mom` **保留但显式挂账**：该测试声称两相
  动量耦合，实际两条断言全是符号判据（`src_sum < 0`、`vx < v_rel0`），幅值比较被注释
  「比较 RATIO 而非绝对单位」挡掉了。另有一处**读不懂的符号**：注释说 `src_sum` 是
  「fed to fluid」的动量，而断言要求它 < 0——粒子减速（`dp_mom < 0`）时孔隙气应当
  获得 **+x** 动量，两个说法不能同时成立。DPM 的 LU 换算在 `dpm_force` 里，
  本轮**没有猜**：改 `noqa: F841` + 指回本报告，登记为待 DPM 作者裁定的开放项。

### 3.5 新增：console 进度载荷契约门（`tests/misc/test_progress_payload.py`，3 项）
`_emit_progress` 整块包在 `try/except Exception → logger.debug` 里（设计如此：控制台
缺陷不得打断求解），所以**端到端跑case 抓不到它坏掉**。§3.2 改的正是这段，此前
全仓没有任何测试覆盖该载荷。新增三项纯 Python 门：稳态增量存在且数值正确 /
首次收敛检查前（`_ss_du=None`）**键必须缺席**而不是抛 / `steadyState` 关闭时整块缺席。
`pytest tests/misc/test_progress_payload.py` → **3 passed**。
诚实标注：这是**契约门不是回归门**——改前的写法（守卫在 `getattr` 结果上、
`float(self._ss_du)`）同样通过它，mypy 报的是收窄失效而非行为错。它的价值是给这段
只有 DEBUG 级失败路径的代码第一次放上永久判据。

## 4. 项目红线一：ax 物性属性桥（probe = `bridge`）
12 条命中，按路径分层后**只有 2 条在 ax 可达面上**：`_shared_io.py:728/857` 的
`self.TF._D_phys` / `self.TS._D_phys`。其余 10 条在 `LBM2D/`、`LBM3D/` 自己的
`ScalarField` 上（那里 `TF` 不是代理，不属本红线）。

两条 `_D_phys` **实测无害**：仓库内没有任何 ax 代码读 `_D_phys`（grep 的消费者全在
`LBM2D/_scalarField.py`、`LBM3D/_scalarField.py`、`_thermal_base.py`），且
`_shared_io` 里写它们的两个 setter 在 ax 上被覆盖——运行时 MRO 直读：

```
set_fluid_thermal_diff   -> AxialInput.set_fluid_thermal_diff
set_solid_thermal_diff   -> AxialInput.set_solid_thermal_diff
set_fluid_Trange         -> AxialInput.set_fluid_Trange
set_solid_Trange         -> AxialInput.set_solid_Trange
set_fluid_conductivity   -> SharedIOMixin.set_fluid_conductivity   （写桥接名 cond，OK）
set_fluid_capacity       -> SharedIOMixin.set_fluid_capacity       （写桥接名 cm，OK）
```

⇒ 结论：**当前 develop 上「setter 写入名必须逐字登记」这条线是守住的**，
但守它的不是登记表而是**ax 侧的 setter 覆盖**。这是真实耦合点：谁哪天删掉
`AxialInput.set_fluid_thermal_diff`（让 ax 复用共享实现），`_D_phys` 会静默落地失败。
建议后续把 `_D_phys` 补进 `_MODEL_ATTRS` 或把探针 `--strict` 化（见 §8）。

## 5. 项目红线二：Taichi 坑表逐条（probe = `kernels`，569 个 `@ti.kernel/@ti.func`）

| 规则 | 命中 | 裁决 |
|---|---|---|
| K1 `is/is not None` in kernel | 1 | `LBM3D/_core.py:502` 在 `setup_mrt_rates_D3Q19` 内——该 `@ti.func` **零调用者**（全仓只有一处注释提到它，活的 3D 播种是 `_evolution.py:54 setup_mrt_rates`）⇒ 死代码，见 §6 |
| K2 非 static if 内裸 `return` | 0 | — |
| K3 `@ti.func` 内裸 `len` | 0 | `ti.static(range(len(...)))` 形态正确排除 |
| K4 `x = ti.static(...)` 吞值（§17.4 机理） | **0** | 合并树复扫无回归 |
| K5 `ti.static(flag)` 与运行时条件混合 | 7 | 见下方实测裁决 |
| K6 `(1-x)+1e-12` 防护 | 0 | 三处同名文本都已是**解释性注释**，`ti.max` 修复未回退 |

K5 的 7 处中 3 处是 `if ti.static(self.radiation) and self.solid[i] > 0:`
（`LBM3D/_evolution.py:709/900/1829`），4 处是
`ti.static(not sparse_grid) or (wall_mask[i] < 1 and solid[i] < 1)`
（`LBM2D/_initialize.py:337/412`、`LBM3D/_initialize.py:208`、`LBM_ax/_core.py:924`）。

**新证据（本轮实测，10 行 Taichi 程序）**：`ti.static(False) and <运行时条件>` 的
块体**不会被执行**（`out=[0.0,0.0,0.0,0.0]`；`flag=True` 时 `[1,1,1,1]`）。
⇒ 坑表第一行的口径需要收紧：「不消除块体」= **仍参与编译**（所以引用编译期不存在的
字段会像 H8 那样**编译炸**），**不是**「条件失效 ⇒ 无辐射时打出幻影辐射源」。
这 4 处 3D 辐射混合式因此**当前语义正确**，只留编译期脆弱性；把它们改成
`if ti.static(...)` 嵌套运行时 if 会动融合内核语句序列 ⇒ 按 §2 同一理由本轮不改。

## 6. 项目红线三：死代码（probe = `deadcode`，K7 = 29 条候选）

K7 判据 = 名字在 `src/tests/scripts/examples/frontend/cpp` 的 .py 里**只出现一次**
（即只有定义处）。候选≠判决（`getattr` 派发、外部脚本、文档示例都不在扫描面内）。
其中 6 条本轮额外用 ripgrep 在**全 py 面**复核为「唯一命中 = 定义处」：
`app.py::run_case_aot`、`LBM2D/_io.py::set_scalar_trt`（AGENTS 记载它做过 TRT 实验，
但实验探针未入库）、`LBM_ax/_chemical.py::arrehnius`、`LBM_ax/_collision.py::geq9_axial_ic`、
`LBM_ax/_flow.py::aa_step_gather_canonical`（AGENTS 已注明「gather 死代码」）、
`GEO/stl_reader.py::_planar_perimeter`。

**判决修正（候选≠判决，本轮自己咬到自己一次）**：上面 `arrehnius` 一条**初判错误**。
读函数体与仓库历史后确认它是**有意的向后兼容别名**——它自己的 docstring 写着
`Legacy direct Arrhenius rate constant (for backward compat)`，且
`docs/archive/PLAN_roadmap.md` / `CODE_SCAN_REPORT.md` 记载 P1‴ 轮次
「旧名全部保留为类级弃用别名」。`tests/core/test_pascalcase_aliases.py:51` 钉的是共享
`Reaction` 上的 PascalCase `Arrehnius` **不得存在**，与小写 `arrehnius` 不是同一个名字。
⇒ 该函数**保留**，不删；§8 第 4 条相应改成只删 `setup_mrt_rates_D3Q19`。

**一处文档漂移（值得单独记）**：AGENTS 的 legacy 删除条目写
「`geq9_axial(_ic)` 保留（strict 逃生舱 stamp + wall/periodic 面用）」。
本轮删掉 `_flow.py` 的死导入后再查：`geq9_axial` 与 `geq9_axial_ic` 在**任何 .py 里
都不再有引用**，唯一残留是 `LBM_ax/_evolution.py:309` 的一句中文注释。
即「保留」现在只剩函数定义本身。函数**未删**（它是文档承诺的逃生舱，删不删属用户裁量），
但那句话的「在用」这半已经过期。

## 7. 未验证面（本轮明确没做）

- **没有跑 ax 侧 slow 道 / 守恒门 / 物理验收**：首版只跑了 §1 的纯 Python 道 + 1 条
  JIT-light 的 hygiene 腿；后续轮次补跑了一条 3D 慢道（`tests/flow/test_mrt_full.py`，
  见 §9 表）。按 AGENTS §27 的口径，这里**不能**被读成「ax/3D 测试通过」——ax 的
  守恒/量纲/精度门（131 项 slow）本轮一项都没跑。
- **没有跑 `scripts/audit_ax_cases.py`**（137 config 有界性审计）。
- **没有跑扩展 ruff 的全量分诊**：B905/B028/RET/SIM/ARG 计数只作趋势，不逐条判。
  复现本轮全部探针输出：
  `python scripts/experiments/static_audit_probes.py all --limit 400`；
  扩展规则计数：`python -m ruff check src/LBM --select F,E,W,B,A,ARG,PIE,RET,SIM,PERF --statistics`。
- 复杂度门（§2）与 DPM 符号问题（§3.4）留红/留问，未静默改绿。

## 8. 建议后续动作（按性价比）

1. 裁决复杂度门口径（§2）：拆 or 白名单化。当前它每次都红 ⇒ 等价于没有门。**待用户裁决。**
2. ✅ 已做（§9）：ax 属性桥红线升级为永久门
   `tests/core/test_ax_property_bridge_registration.py`（纯 Python，4 passed）。
3. DPM 两相动量：先写清 `momentum_src` 的符号约定，再把 §3.4 的幅值判据补成真断言。
   **待用户/作者裁决**（注释说 `src_sum` 是「fed to fluid」却要求 < 0，与粒子减速的
   动量守恒方向不能同时成立）。
4. ✅ 部分完成：`setup_mrt_rates_D3Q19` 已删（零调用者 + 连带修掉 `_io.py` 的失真注释）；
   `arrehnius` 经复核是**有意保留的向后兼容别名，不删**（§6 判决修正）；
   `geq9_axial(_ic)` 需与 AGENTS 那条「保留」说法一起裁决。
5. ✅ 已做：AGENTS 坑表第一行按 §5 实测改写（编译期保留 ≠ 运行期执行），并登记
   K4/K5 两支扫描器的分工。

## 9. 后续落地（同日第二轮，提交 `934ffd16` 之后）

| 动作 | 证据 |
|---|---|
| 删 `LBM3D/_core.py::setup_mrt_rates_D3Q19`（37 行，全仓零调用者，含唯一 K1）；`s_mrt_D3Q19` 的真实播种是构造函数 `_core.py:387+` 与 `init_kernel` `_initialize.py:82+` 的内联 `np.full(19, S_MAGIC)` + `from_numpy` | `git diff --numstat` = `0 added / 37 deleted`（行尾未churn）；ast 重解析通过 |
| 修 `_io.py` 失真注释「set by the constructor's setup_mrt_rates_D3Q19」→ 指向真实播种点 | `2/1` 行，CRLF 保持 |
| 新门 `tests/core/test_ax_property_bridge_registration.py`：共享层每一处 `TF/TS.<name> =` 写入必须**要么在 `_MODEL_ATTRS` 登记、要么被 `AxialInput` 覆盖**（MRO 判定） | 4 passed；扫描面 = 5 个共享层、**38 处写入**，当前违规 0 |
| 该门的**活性自检**（拔掉全部 ax 覆盖会怎样） | 违规立刻变 4 处：`set_fluid_Trange → .v_ref`、`→ .v_scale`、`set_fluid_thermal_diff → ._D_phys`、`set_solid_thermal_diff → ._D_phys` ⇒ 红线现在**完全靠 4 个 setter 覆盖存活**，登记表里一个都没有；`v_ref/v_scale` 尤其要紧（ax 内核真的读 `TF_v_ref/TF_v_scale`），这是 §4 首版没量到的第二对耦合点 |
| K4 交叉验证：另一台机器的 `scan_static_if_shadowing.py`（真作用域判定，353 行）独立跑 | 51 文件、**no candidates** ⇒ 与本探针的 K4=0 一致；已在 AGENTS 坑表把权威判据指向它 |
| AGENTS 坑表首行改写 + 7 处 K5 混合式登记 | 文本改动，无代码影响 |

未跑的道次仍按 §7 口径。删除的安全性论证是**结构性的**：`@ti.func` 只在被调用时才
生成代码，而全仓（含 docs/frontend/cpp）除一处注释外**零调用者**，因此不存在任何
受影响的 traced kernel；配套跑了 ast 重解析、9 个模块 import smoke、纯 Python 测试道。

3D MRT 的实测复核腿（`tests/flow/test_mrt_full.py`，正面覆盖 `s_mrt_D3Q19` 播种与
MRT 步进）改前改后各跑一次，**判据集合完全相同**：

| 腿 | 结果 | 耗时 |
|---|---|---|
| 基线（删除**前**的树启动） | 9 passed / 3 deselected | 1427.41 s（冷 JIT） |
| 复核（已提交树 `a479940d`） | 9 passed / 3 deselected | 85.26 s（离线缓存热） |

⇒ 删除未改变任何 3D MRT 行为，与结构性论证一致；顺带量到同一模块冷/热 JIT 差 **17 倍**
（这条对"跑批前先 `make precache`"的既有记载是一个佐证）。

## 10. 悬案落地（，refactor/ax-dead-code）

§8.4 的两项裁决 + §6 的 `aa_step_gather_canonical` 已在同一分支执行，全部以
「零引用 + 位等价」（`thick_particle_ax_dt5e4` 500 步 15 场 sha256 逐位全同）
落地；`geq9_axial(_ic)` 的 AGENTS「保留」说法经复核确已过期（strict 种子走
`strict_raw_velocity`），连同 `_has_ibm` 全链（`enable_ibm` 在 ax 不存在、
旗标无写入者、IBManager 构造即被 None 覆盖）一并物理删除。`arrehnius` 维持
§6 判决保留。细节与 Trange 响亮化文案碰撞的收口见 AGENTS「LBM_ax 死代码清理
（）」节。
