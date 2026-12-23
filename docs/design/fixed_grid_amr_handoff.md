# 固定网格 AMR 实现交接：踩坑、代码逻辑与能力边界

> 活文档（非 dated 快照）。给后续智能体/开发者用：接手 AMR 前先读本文，再读
> `docs/design/fixed_grid_amr_2d.md`（设计/代数）与各 evidence 报告（证据）。
> 本文行号绑定 `develop` @ `3b08081bb`；引用旧读数时按 R72 标树/道次/机器。

## 1 一句话结论

固定网格静态块结构 AMR 已实现为**独立求解器 + 显式界面耦合**：不修改任何既有
碰撞/流送 kernel（R10/R13），支持 2D D2Q9、3D D3Q19、轴对称 ax 的 AB 双缓冲，
r=2/3/4、halo≥1、多块/多级嵌套。**当前不比均匀细网格更准，生产精度场景仍应
用 uniform fine**；缓存式设备端交换是性能基础设施，不是精度修复。

## 2 文件地图与职责

| 文件（`3b08081bb`） | 职责 |
|---|---|
| `src/LBM/amr/_fixed_2d.py` | `FixedAMR2D`（两级）、`RefinementRegion(i0,i1,j0,j1,children=())`；2D 专属 `InterfaceExchange` 路径；`set_equilibrium`/`set_uniform_flow` 入口 |
| `src/LBM/amr/_nested_2d.py` | `NestedAMR2D`：任意深度静态嵌套，`_Level` 树，深度优先调度 |
| `src/LBM/amr/_gpu_exchange.py` | 2D 缓存式设备端交换 `InterfaceExchange`：i32 映射常驻 + 设备快照 + `sync_ab()` |
| `src/LBM/amr/_layout_exchange.py` | 格式无关 `LayoutExchange`：2D/3D/ax scalar + vector 两套 kernel；per-cell scale 处理 `G=r·f` |
| `src/LBM/amr/_fixed_3d.py` | `FixedAMR3D` + `Region3D(i0,i1,j0,j1,k0,k1)`；D3Q19 AB/BGK/MRT |
| `src/LBM/amr/_fixed_ax.py` | `FixedAMRAxial` + `AxialRegion(i0,i1,j0,j1)`；严格 Guo 2009，`G=r_cell·f` |
| `src/LBM/amr/__init__.py` | 公共导出 |
| `tests/amr/test_fixed_amr_2d.py` | 两级 2D 门（9 项） |
| `tests/amr/test_nested_amr_2d.py` | 嵌套 2D 门（7 项） |
| `tests/amr/test_fixed_3d_ax.py` | 3D + ax 门（7 项） |

**不要碰既有求解器 kernel**：所有新逻辑都在 `src/LBM/amr/`；`scripts/experiments/amr_*.py`
为基准/可视化脚本。

## 3 统一调度（代码逻辑）

一个粗步：

1. `restrict()`：每个被覆盖粗格，取 `r²`（2D/ax）或 `r³`（3D）细子格 DDF 的均值，
   写回父 DDF 与该父格 `rho/v`。父格保持 active（不设 wall_mask），避免固壁反弹。
2. `store_pre()`：把父 DDF 快照到设备端 `(9,nx,ny[,nz])` 场。
3. 父 `solver.step()`；`store_post()`。
4. `for m in range(r)`：`alpha=(m+1)/r`，`overlay(alpha)` 用
   `f_int=(1−alpha)f(t)+alpha f(t+dt)` 写子层 halo DDF 并重算**所有**子格 `rho/v`；
   `sync_ab()` 让 `f_comp→F_comp`（ax `G_comp→G_buffer`）保持 AB 相位；子 `step()`。
5. 3D/ax 在步末再 `restrict()+sync_parent_ab()`，保证 `mass()` 在步边界可比。

嵌套版把同样流程递归到每个父/子对，深度优先前序；`_advance(level)` 只用自己的
step 前/后快照驱动子级，绝不把祖先 DDF 数组传下去（shape 不匹配）。

**口径要点**：
- `alpha=(m+1)/r`（早期 `m/r` 少半步，已修）。
- halo 只覆盖最外一圈 ghost cell；内层 ghost 由细层自己演化。
- `set_equilibrium(field_fn)` 的 `gi/gj` 是粗格索引坐标：粗格中心是整数 `i`，
  细格中心 `i0+(k+0.5)/r−0.5`；ax 细层 `r_field=(i0*r+a−halo+0.5)*dx/r`。
- 质量账本必须按维度缩放：2D `dx²`，3D `dx³`，ax 环体积 `2πr·dx²`；
  细层 rho 和要除 `r²/r³`（ax 已含在环权重里）。

## 4 踩坑清单（症状 → 根因 → 修法）

按发现顺序整理；每条对应 evidence 文件，先看症状再定位，不要重复踩。

| # | 症状 | 根因 | 修法/门 |
|---|---|---|---|
| 1 | 细层质量每步 ×0.58 | halo 写入只改 `f_comp`，active 格 `rho` 留 0，碰撞核把质量打没 | overlay 后对**所有**细格重算 `rho/v`（`tests/docs/experiments/fixed_grid_amr_2d_acceptance_2026-12-05.md`） |
| 2 | 均匀流 x 动量 20 步掉 31.6%，80 步 NaN | 把被覆盖粗格设 `wall_mask=1`，界面变固壁反弹 | 粗层全域 active，粗步前注入细子格均值（同上） |
| 3 | 向量化 host 交换 1387→76 ms 后仍被质疑 | 旧树/新树 editable install 指回同一份代码；对照腿没真的跑旧实现 | 隔离树 `git archive` + `ROOT/src` sys.path 钉位（`amr_coupling_vectorization_ab_2026-12-06.md`） |
| 4 | 假阳性 `SAME roles A=0 B=0` | PowerShell 管道把 `git archive` 的 tar 二进制损坏 | `git archive -o file.tar`，再 `tar -xf` |
| 5 | Python 双循环 interface 45/176 ms/粗步 | 每步 to_numpy/from_numpy 往返 | 缓存 i32 映射到 Taichi field，kernel 内做 restrict/overlay（`amr_gpu_exchange_ab_2026-12-06.md`） |
| 6 | 假 1.3× GPU 加速 | 短窗口/JIT 噪声；Vulkan 本机抖动 7–26 ms/粗步 | 100 步长配对分布重叠 ⇒ 如实写"无可靠加速"；需 CUDA 真机 A/B |
| 7 | 形状实验里 5 个小块拼曲线误差最高（3.66e-4） | 界面总长度上升 | 一条带用一块对齐细长矩形；不要拼很多小块（`amr_patch_shape_study_2026-12-06.md`） |
| 8 | restrict 映射后段粗格读错、22.8% 质量丢失 | 把父格索引当子格索引；预展开 r² 子格又写错顺序 | 独立 `_pi/_pj` 与 `_ri/_rj`，每粗格一条、r 步长在 kernel 内遍历（`amr_gpu_exchange_ab_2026-12-06.md`） |
| 9 | 3D access violation（无 Python traceback） | parent 快照按 child shape 分配，OOB；release 模式静默 | `ti.init(debug=True)` 指出 `_copy_f_3d` 索引 `(0,18,0,0)`；按 parent shape 分配 |
| 10 | ax Vector.field 组件写入崩 | Taichi 1.7.4/Windows 写 `ti.Vector.field(9)` 组件经 tuple 模板崩溃 | 标量 staging 场 + `from_numpy(np.moveaxis(...))`（`amr_multi_format_2026-12-06.md`） |
| 11 | ax r 口径错 | 细层 `r_field` 多了 `(r−1)/2` 偏移 | 用 `(i0*r+a−halo+0.5)*dx/r`（R29 cell-centred） |
| 12 | 3D 高斯漂移 5.4e-3，误判 AB 失配 | `mass()` 漏乘 1/r³（细格 rho 和按粗格 dx³ 计） | 除 `r**3` 后 1.16e-4；`sync_ab` 保留为相位卫生（`amr_multi_format_2026-12-06.md`） |
| 13 | ax patch 边界 rho ±2% 跳变 | ax 内核径向面硬编码 axis/wall，无径向周期；`G=r·f` 跨 r 搬运不守恒 | 内部 patch 径向周期不支持，门 canary 1e-3；生产需覆盖完整径向或先修求解器面 BC |
| 14 | 裸 `pytest tests/amr` 第 19 项 access violation | Taichi 多 solver 同进程（R60） | 用 `scripts/run_tests_serialized.py tests/amr -m 'not slow'`，裸跑不作判决 |
| 15 | `from __future__ import annotations` 后 kernel 报 `Invalid type annotation ... ti.template()` | 注解变字符串，Taichi 读不到（R17） | Taichi 模块禁 future annotations；`make annotations` 门 |

**通用教训**：`debug=True` 是定位 OOB 的关键；release 模式越界读写会产出"看起来合理"
的数，必须先让门读到正确分母再引用读数（R62/R63）。

## 5 能力矩阵与实现结论

| 能力 | 现状（3b08081bb） | 门/证据 |
|---|---|---|
| 2D D2Q9 AB BGK/MRT；两级/嵌套；r=2/3/4；多矩形 patch | 可用 | `tests/amr/test_fixed_amr_2d.py`、`test_nested_amr_2d.py` |
| 多级固定嵌套（`children` 递归） | 可用，三级实测 r=2/3 | `test_nested_amr_2d.py` |
| 3D D3Q19 AB BGK/MRT；r=2/3/4；固定 patch | 可用（均匀流守恒，高斯有限） | `test_fixed_3d_ax.py` |
| ax 严格 Guo 2009 `G=r·f`；cell-centred `r_field` | 可用但内部 patch 径向面有限制 | `test_fixed_3d_ax.py` |
| AA / SLBM / 热化学 IBM 细层 | **不支持**：AA 相位不能跨层同步；SLBM 有 u_slbm/drho 额外状态；细层只有流场 | — |
| 动态 regridding / 负载平衡 / NEQ 外推 | **未实现** | `fixed_grid_amr_2d.md` 已知限制 |
| config/CLI 接线 | **未接**，目前以 Python API 调用 | — |

**精度结论**（`amr_accuracy_cost_2026-12-06/report.md`）：uniform r1 L2=7.722e-4；
两级 AMR patch L2=1.303e-3（比 uniform r2 的 1.057e-4 差 12×）；三级更差；
总墙钟 7.22/10.01 ms > uniform r2 3.35 ms。**结论：AMR 当前没有精度收益，
界面仍用粗格 DDF 直接覆盖 halo，缺 NEQ 外推/通量匹配**。

**性能结论**（`amr_gpu_exchange_ab_2026-12-06.md`）：interface 时间 45.52/175.87 ms
→ 4.65/3.85 ms；设备端 kernel 本身约 1.5 ms/粗步；CPU 后端持平，GPU/Vulkan
本机抖动大、无可靠加速；需要 CUDA 真机 A/B 才能下结论。不要复述"1.3×加速"。

## 6 门禁与怎么跑

- 语法/链接/风格：`make lint`（`check_syntax.py` + `check_doc_links.py` + `ruff check src tests`）。
- Taichi future annotations：`make annotations`（不在 lint 中）。
- AMR 全套（**必须串行**，R60）：`.venv/Scripts/python.exe scripts/run_tests_serialized.py tests/amr -m 'not slow' --top 20`；
  结果按 R59 记：道次 + 模块 PASS/FAIL 数 + commit。裸 `pytest tests/amr` 会因 Taichi 多 solver
  崩溃（R60），崩溃本身不是判决。
- 长跑环境变量按 R07 显式单线程；读数落 `tests/docs/experiments/`，不要留在 `_tmp/`。

## 7 后续智能体入口（按任务）

| 想做的事 | 从哪开始 | 必读 |
|---|---|---|
| 新增一个格式（如 3D 其它碰撞） | `src/LBM/amr/_layout_exchange.py` 的 scalar kernel + 新 driver 仿 `_fixed_3d.py` | 本文 §3/§4(8-12)、R13 |
| 实现 NEQ 外推/守恒界面 | `_layout_exchange.py::_overlay_2d/_overlay_3d`、`_gpu_exchange.py::_overlay` | 精度报告与踩坑 #1/#8/#12 |
| 接 config/CLI | `src/LBM/config/_config_loader.py`（R49：schema、`_BASIC_KEYS`、文档同改） | `fixed_grid_amr_2d.md` 未接 |
| 动网格/regridding | 目前无基础设施；需重建树+映射缓存失效方案 | 本文 §5 未实现 |
| 复现精度/成本 | `scripts/experiments/amr_accuracy_cost_bench.py` | 本报告 §5 与对应 evidence |
| 修 ax 径向面 | 先查 `src/LBM/LBM_ax/_flow.py` 的 `_axis_bc_mode`/wall stamp，再动 AMR | 踩坑 #13 |

## 8 证据索引（都按日期归档，不在 docs/INDEX.md 单列）

- `tests/docs/experiments/fixed_grid_amr_2d_acceptance_2026-12-05.md`：首版验收、×0.58/31.6% 排错。
- `tests/docs/experiments/amr_patch_shape_study_2026-12-06.md`：五布局形状对比。
- `tests/docs/experiments/amr_coupling_vectorization_ab_2026-12-06.md`：host 向量化 A/B 与隔离树坑。
- `tests/docs/experiments/amr_accuracy_cost_2026-12-06/report.md`：精度/成本/A-B 总表。
- `tests/docs/experiments/amr_gpu_exchange_ab_2026-12-06.md`：缓存设备交换 A/B 与映射 bug。
- `tests/docs/experiments/nested_grid_amr_2d_2026-12-06.md`：三级嵌套可视化。
- `tests/docs/experiments/amr_multi_format_2026-12-06.md`：3D/ax 适配、Vector.field 与质量口径修复。
