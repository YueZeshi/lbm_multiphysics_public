# ax（LBM_ax strict Guo2009）性能剖析：MLUPS / 逐函数 / 逐 kernel / 主机-设备交换 / 内存带宽

日期 · 分支 `fix/ax-thermochem-clamp-port` · 仪器 `scripts/experiments/ax_perf_profile.py`
原始读数 `_tmp/perf/*.json`（每腿一个 JSON，含逐函数/逐 kernel/场清单）

---

## 0. 仪器与环境（含「本机能测 / 本机不能测」的边界）

**机器**：Windows x64，16 逻辑核，Taichi 1.7.4，`arch=Arch.x64`（CPU），f32。
**GPU：本机无法测量** —— `ti.init(arch=ti.cuda)` 报 `nvcuda.dll lib not found`，
自适应回退到 x64（无 NVIDIA 驱动）。因此本文里**没有任何 GPU 实测数字**；
第 4 节给的是「CPU 上实测的往返次数/字节」+「代码面清点」，GPU 侧是标注清楚的
推算，不是读数。引用本报告时不得把推算当读数。

**基准尺**：同进程 `numpy` f32 `copyto` best-of-7 = **16.5…19.3 GB/s**（单线程；
4/16 线程线程池版本 15.4…17.8 GB/s，没有提升 ⇒ 这台机器的内存带宽天花板就在 ~17 GB/s）。
后面所有「有效带宽」都按 17.7 GB/s 作分母。

**被测算例**：`configs/ax688_diag_surf_ofgas.yaml`（仓库真实算例）
strict Guo2009 / AB / BGK / f32，`temperature + chemistry + porous_media + radiation` 全开，
3 个非 FIX 物种（tar/syngas/char…）+ 3 个 FIX 物种，`porosityEvolution: true` +
`darcyUdf` ⇒ 逐步走 `refresh_evolution_fields`。生产网格 **41×68 = 2788 格**。
辅助腿：`configs/ax_poi_force.yaml`（纯 D2Q9 流体，33×96）。

**三个测量 mode（分开进程跑，互不污染）**：

| mode | 钩子 | 口径 |
|---|---|---|
| `raw` | 无 | 唯一可信的 MLUPS 口径（kernel profiler 显式关闭：它在 launch-bound 的 ax 上是 ~0.5% 量级的系统偏差） |
| `staged` | 每个 kernel + 宿主编排方法包 `perf_counter_ns`；`ti.sync` / `Field.to_numpy/from_numpy` 计数计时 | 逐函数耗时（含 launch 与 Python 开销）、同步次数、往返次数/字节/耗时、场字节数 + RSS |
| `kernels` | `ti.init(kernel_profiler=True)` | Taichi 运行时自报 per-kernel **self time**；`step − Σkernel` = 宿主+launch 开销 |

踩过的坑（写死以免下次重犯）：
- `@ti.kernel` 方法在 `@ti.data_oriented` 类里是 `_BoundedDifferentiableMethod`，
  **继承自 object**，`isinstance(x, taichi.Kernel)` 为 False；且它不是 descriptor，
  直接调用类字典里的原始对象会撞 `assert not hasattr(clsobj, '_data_oriented')`。
  正确姿势只有一条：包 `getattr(obj, name)` 的返回值。
- `print_kernel_profiler_info` 在 1.7.4 只接受 `'count' | 'trace'`（传第三个值直接抛）；
  逐 kernel 数字要从 `get_default_kernel_profiler()._statistical_results` 结构化读，
  字段名是 `total_time/min_time/max_time`（**没有 `avg`**），单位 ms。
- 只包 `Field.to_numpy` 无效：`ScalarField` 自己重定义了一份，必须按实际类逐个 patch。
- taichi 的 `DataType` 不是 numpy dtype，`np.dtype(f.dtype)` 抛 `TypeError`，
  `to_string()` 给 `'f32'`，numpy 不认 `'f32'` ⇒ 必须自建 itemsize 表。

---

## 1. MLUPS 吞吐（raw，无任何钩子）

| 网格 nr×nz | 格点 | 步时 (ms) | **MLUPS** | 说明 |
|---|---|---|---|---|
| 41×68 | 2 788 | 8.81 | **0.316** | 生产网格（default numpy 演化后端） |
| 81×136 | 11 016 | 11.05 | 0.997 | |
| 161×272 | 43 792 | 19.90 | 2.201 | |
| 321×544 | 174 624 | 59.13 | 2.953 | |

同一算例换成 `refreshBackend: kernel`（见 §6 建议 1）：

| 网格 | 步时 (ms) | MLUPS | 加速 |
|---|---|---|---|
| 41×68 | 3.70 | **0.753** | 2.38× |
| 321×544 | 51.91 | 3.364 | 1.14× |

纯流体腿（`ax_poi_force`，只有 D2Q9 + 壁面）：

| 网格 | 步时 (ms) | MLUPS |
|---|---|---|
| 33×96 = 3 168 | 1.13 | 2.79 |
| 129×384 = 49 536 | 1.80 | **27.53** |

> **生产网格上 ax 的 MLUPS 只有 0.3**，而 5万格的纯流体腿能到 27.5 —— 差 90×不是网格大小，
> 是每步 29 次 kernel launch + 10 次 `ti.sync` + 每步 14 次数组往返（§3、§4）。

---

## 2. 逐函数耗时（staged，生产网格 41×68，默认 numpy 演化后端，步时 9.35 ms）

| 调用 | ms/step | 占步时 | 性质 |
|---|---|---|---|
| `lb.refresh_evolution_fields` | **5.214** | **55.8 %** | **纯宿主持 numpy**（11 次 `to_numpy` + 3 次 `from_numpy`） |
| `scalar.step_ab_scalar_sources` | 0.513 | 5.5 % | kernel（最大的一颗） |
| `flow.ab_step_fluid` | 0.308 | 3.3 % | kernel |
| `scalar.step_ab_macro_scalar` | 0.306 | 3.3 % | kernel |
| `scalar.swap_scalar_G` | 0.234 | 2.5 % | kernel（**真拷贝，不是指针交换**） |
| `scalar.sync_scalar_g_at_boundary` | 0.225 | 2.4 % | kernel |
| `scalar.apply_scalar_BC` | 0.213 | 2.3 % | kernel |
| `flow.ab_macro_from_G` | 0.200 | 2.1 % | kernel |
| `flow.swap_G` | 0.192 | 2.1 % | kernel（**真拷贝**） |
| `scalar.reset_scalar_sources` | 0.187 | 2.0 % | kernel |
| `flow.ab_inject_pyro_mass` | 0.185 | 2.0 % | kernel（默认开启） |
| `flow.apply_flow_BC` | 0.184 | 2.0 % | kernel |
| `scalar.reset_scalar_G` | 0.166 | 1.8 % | kernel |
| `lb._prepare_scalar_substeps` | 0.071 | 0.8 % | 纯宿主，0 launch |
| `lb.update_temperature_BCs` | 0.013 | 0.1 % | 纯宿主 |

叶子合计 8.47 ms / 步时 9.35 ms（90.6 %），其余 ~0.9 ms 是 `step()` 自身的 Python 簿记。

---

## 3. 逐 kernel self time（kernels mode，生产网格，`refreshBackend: kernel`，步时 3.91 ms）

| kernel | launch/步 | self time (µs/步) | 备注 |
|---|---|---|---|
| `step_ab_scalar_sources` | 1 | **324.7** | 全模型最大的一颗（D2Q5 + 每物种，≈31+23·nsp 次访存/格） |
| `step_ab_macro_scalar` | 1 | 130.7 | 含化学反应块 |
| `ab_step_fluid`（内部循环） | 1 | 117.3 | |
| `swap_scalar_G` | 1 | 80.5 | |
| `ab_macro_from_G` | 1 | 56.8 | |
| `refresh_evolution_fields_kernel` | 1 | 52.4 | 替代宿主 numpy 版的整块开销 |
| `apply_scalar_BC` | 2 | 50.3 + 31.9 | |
| `sync_scalar_g_at_boundary` | 2 | 50.1 + 45.4 | |
| `swap_G` | 1 | 49.3 | |
| `reset_scalar_G` | 1 | 49.2 | |
| `ab_step_fluid`（外壁环） | 1 | 48.6 | |
| `reset_scalar_sources` | 1 | 48.4 | |
| `apply_flow_BC` | 1 | 48.0 | 只碰 2×nr 个面元 |
| `ab_inject_pyro_mass` | 1 | 47.2 | |
| `ab_step_fluid`（serial 尾） | 1 | 0.5 | |
| `snode_reader/writer_*_serial` | ~13 | 合计 ≈ 0.003 ms | **这就是那 ≥12 次 `field[None]` 标量往返的实体** |
| **kernel self time 合计** | **≈29 次 launch** | **1 234 µs** | 占步时 **31.6 %** |
| **宿主 + launch 开销** | | **2 679 µs** | 占步时 **68.4 %** |

### 3.1 「每 launch ~47 µs 的地板」
`apply_flow_BC`（只做 2×nr=82 个面元的工作）、`reset_scalar_sources`（写 22 KB）、
`ab_inject_pyro_mass`（22 KB 的读改写）三者工作量差 10 倍以上，self time 却分别是
**48.0 / 48.4 / 47.2 µs** ⇒ 这是这台机器在这个尺寸下的**每次 launch 固定成本**，
不是算量。16 颗并行 kernel × 47 µs ≈ **0.75 ms，占 kernel 总时间的 61 %**。
（`ti.sync` 本身不贵：10 次/步合计 0.13 ms。）

---

## 4. 主机-设备数据交换

### 4.1 CPU 上实测（numpy 演化后端，默认）

| 腿 | to_numpy | from_numpy | 数组字节/步 | to_numpy 耗时 | from_numpy 耗时 | `ti.sync` |
|---|---|---|---|---|---|---|
| 41×68 | 11 次 | 3 次 | 0.117 MiB | **3.91 ms** | **0.99 ms** | 10（0.16 ms） |
| 81×136 | 11 | 3 | 0.462 MiB | 4.10 ms | 0.99 ms | 10（0.23 ms） |
| 161×272 | 11 | 3 | 1.838 MiB | 4.94 ms | 1.24 ms | 10（0.20 ms） |
| 321×544 | 11 | 3 | 7.328 MiB | 4.70 ms | 1.15 ms | 10（0.24 ms） |

- 全部 14 次往返 **来自唯一一个调用者**：`lb.refresh_evolution_fields`
  （仪器按调用栈归因，`transfers_by_caller` 里只有它一条）。
- 换成 `refreshBackend: kernel` 后：**to_numpy 0 次 / from_numpy 0 次 / 数组往返 0 字节**。
- 另有 **≥12 次标量级设备↔宿主访问/步**（Python 作用域里的 `field[None]`），
  在 Taichi CPU 上表现为 `snode_reader/writer_*_serial` kernel，各 ~0.2 µs（合计可忽略）；
  它们的**存在**由 `_evolution.py:232-236, 237, 254, 467-469` 与 `_io.py:333-336, 1690-1694` 决定。

### 4.2 GPU 上会怎样（**推算，不是读数**）
- 默认 numpy 后端在 GPU 上：每步 14 次同步拷贝（生产尺寸字节量仅 0.117 MiB ⇒ 带宽不是问题，
  **延迟与串行化才是**），叠加 10 次 `ti.sync` ⇒ 一步被切成 ~24 个串行段。
- `refreshBackend: kernel` 后数组往返归零，但 **≥12 次 `field[None]` 标量往返与 10 次
  `ti.sync` 仍在**（代码面清点，见仪器与 §0 的坑列表）。
- 生产网格只有 2 788 个格元 ⇒ GPU 并行度 2 788，本仓库既有记载（AGENTS 性能基线：
  「RTX 4060 在 <1e5 格上输 CPU」）与本读数一致。

---

## 5. 内存 / 显存 / 带宽占用

| 网格 | 场字节 | **B/格** | 进程 RSS | 强制作业流量/步 | 有效带宽 | 占 17.7 GB/s |
|---|---|---|---|---|---|---|
| 41×68 | 1.00 MiB | **375 B/格** | 261…266 MiB | 1.00 MiB | 0.28 GB/s | **1.6 %** |
| 81×136 | 3.89 MiB | 370 B/格 | 269…272 MiB | 3.89 MiB | 0.80 GB/s | 4.5 % |
| 161×272 | 15.39 MiB | 369 B/格 | 289…290 MiB | 15.39 MiB | 1.38 GB/s | 7.8 % |
| 321×544 | 61.31 MiB | 368 B/格 | 354…365 MiB | 61.31 MiB | 1.20 GB/s | 6.8 % |
| 纯流体 33×96 | 0.25 MiB | **82 B/格** | 204 MiB | 0.25 MiB | 0.23 GB/s | 1.3 % |
| 纯流体 129×384 | 3.61 MiB | 77 B/格 | 214 MiB | 3.61 MiB | 2.11 GB/s | 11.9 % |

读法与口径：
- **B/格 是常数**（全模型 ≈ 370 B/格，纯流体 ≈ 80 B/格）—— 内存占用只跟格点数线性相关，
  没有任何随 species 数/核数爆炸的隐藏缓冲。
- 「强制作业流量/步」= 全部场驻留量按**每步至少过一遍**算的下界；真实访存更高
  （`step_ab_scalar_sources` ≈ 31+23·nsp 次/格，见仪器报告
  `internal_reports/ax_strict_ab_field_access_table.md`），但**下界就已经说明问题**：
  生产尺寸下占可用带宽 1.6 %，最粗的加密腿也只有 ~7 %。
- **结论：ax 在任何本仓库尺寸下都不是带宽瓶颈**，整个工作集在生产尺寸只有 1 MiB，
  常驻 L3。**不要为带宽去做访存合并/分块**；要动的是 launch 数和宿主往返。
- RSS（204…365 MiB）与场字节几乎无关：差值是 Python + Taichi runtime + 线程池，
  是常数项，不是求解器数据。

---

## 6. 线程占用与扩展性

`cpu_max_num_threads`（Taichi CPU 线程池），`refreshBackend: kernel`：

| 网格 | 1 线程 | 4 线程 | 16 线程 | 16 线程加速比 |
|---|---|---|---|---|
| 2 788 格 | 4.52 ms | **3.36 ms** | 3.70 ms | **0.82×（比 1 线程还慢）** |
| 174 624 格 | 209.73 ms | — | **51.91 ms** | **4.04×**（16 线程效率 25 %） |

- 生产尺寸上多线程**无收益甚至倒退**（2 788 个线程分给 16 个核，每个核 174 个线程，
  调度/同步成本吃掉了并行红利）；4 线程是最优点。
- 大网格上 16 线程也只到 4.04×，瓶颈落在内存子系统（实测这台机器的 copy 天花板
  ~17 GB/s，单线程就已经到顶，多线程不涨）。

---

## 7. 优化建议（按「实测收益 / 风险」排序）

### 建议 1（**已实施**，，`feat/ax-evo-refresh-device-only`）：删掉宿主 numpy 刷新路径，改 device-only
被测算例的默认后端把 **55.8 % 的步时**花在一次宿主 numpy 往返上（5.21 ms/步），
而它的设备版只要 **0.05 ms**（self time）—— **~95×**。

**实施方式**：不再是「推荐打开一个开关」，而是**删掉 numpy 路径**——
`AxialEvolution.refresh_evolution_fields` 现在就是那个独立 device 核，
`step()` 不再有 backend 分支，`refreshBackend` 键保留为弃用垫片（`"numpy"` 发
`DeprecationWarning` 后走同一路径，因为逐位等价）。设计与 2D/3D 施工单：
`docs/design/evolution_refresh_device_only.md`。

| 网格 | 删除前 | 删除后（**默认路径**） | 加速 | MLUPS 前 → 后 |
|---|---|---|---|---|
| 41×68（生产） | 8.81 ms | **3.29 ms** | **2.68×** | 0.316 → **0.846** |
| 81×136 | 11.33 ms | 5.12 ms * | 2.21× | 0.972 → 2.152 |
| 161×272 | 19.44 ms | 11.74 ms * | 1.66× | 2.253 → 3.732 |
| 321×544 | 60.23 ms | 53.79 ms * | 1.12× | 2.899 → 3.246 |

\* 加密腿是**开关 A/B** 读数（改造前跑同一份仪器、只切后端）；生产网格那行是
**改造前后各跑一遍默认路径**（raw mode，同一仪器版本，8.808 → 3.294 ms）。

**等价性口径（精确措辞，别再升级）**：重构对 device 路径**逐位中性**（pre/post 两树
注入 30 % 转化后 `solid/rhos/coefDarcy` 逐位相同）；与**旧 numpy 路径**相比
`solid`/`rhos` 逐位相同、`coefDarcy` 在 **X≠0 时差 ≤1 ulp（相对 9.0e-8）**、
X=0 时逐位相同。原稿这里写的「零物理风险」**已按实测收紧**。门换成了
测试内 numpy oracle + 零主机往返门 + 负向门（`tests/axisym/test_ax_evo_refresh_device.py`，8 passed）。

### 建议 2（按算例决定）：`refreshInterval: N` + 线程数按网格选
- `refreshInterval: N` 把演化场刷新节流成 1/N 步一次（同样有 config 门与测试腿），
  但会改变演化场的时间分辨率 ⇒ **需要重新对标 OF 锚点**，属物理决策不是性能决策。
- 线程池：生产尺寸用 **4 线程**（3.36 ms，比 16 线程快 9 %）；≥1e5 格才上 16 线程（4.04×）。

### 建议 3（最大剩余空间，但要单开一次会话）：减少 launch 数
生产尺寸下 **68.4 % 的步时是宿主+launch 开销**，16 颗并行 kernel 的固定地板就占
0.75 ms。可做的事按性价比：
1. **`swap_G` / `swap_scalar_G` 现在是全量拷贝 kernel，不是指针交换**
   （`_flow.py:1512`、`_step_sources.py:1956`，各 9 分量/格与 5 分量/格）。
   生产尺寸 0.19+0.23 = 0.42 ms/步（kernel 总时间的 34 %）；17 万格上 5.77 ms/步（步时的 11 %）。
   改双缓冲指针互换能整块删掉，**但它动的是步进语句序列 ⇒ f32 轨迹会变**，
   必须走仓规的「独立会话 + 位级 A/B + 重归档」，不能夹带在清理提交里。
2. 把小标量事务核融合（AGENTS 已记：10 → 5 launches）。
   上界估算：每少一次 launch 省 ~47 µs 地板 + ~90 µs 宿主开销 ⇒ 16 → 6 颗约省
   **0.6…1.3 ms/步**（生产尺寸 16…35 %）。同样受位级规则约束。

### 建议 4（不要做）：为带宽做任何优化
生产尺寸整场 1 MiB、强制作业流量只占可用带宽 1.6 %，最粗加密腿 7 %。
分块/访存合并/压缩分布在这个尺寸**没有可测收益**，只会增加语句数（而语句数正是当前的瓶颈）。

### 建议 5（GPU 路线的前置条件）
第 1 条**已由建议 1 自动满足**（device-only ⇒ 每步 0 次数组往返）。剩下两条：
① 把 `_evolution.py` 里那 ≥12 次 `field[None]` 标量往返挪进 kernel 或宿主镜像变量
（`t`、`_chem_active`、`_chem_step_counter`、`bc_TF_val` 等），
② 把 10 次 `ti.sync` 减到最少。另外 GPU 只在 **≥1e5 格**才可能赢（2 788 格对 GPU 是
灾难性欠载）。本机无 CUDA，**以上是代码面推算，未经 GPU 实测**。

---

## 8. 复现

```powershell
$env:PYTHONPATH='src'
# 三个 mode 分开进程（mode 之间会互相污染计时）
.venv/Scripts/python.exe scripts/experiments/ax_perf_profile.py --config configs/ax688_diag_surf_ofgas.yaml --mode raw    --steps 150
.venv/Scripts/python.exe scripts/experiments/ax_perf_profile.py --config configs/ax688_diag_surf_ofgas.yaml --mode staged  --steps 150 --out _tmp/perf/x.json
.venv/Scripts/python.exe scripts/experiments/ax_perf_profile.py --config configs/ax688_diag_surf_ofgas.yaml --mode kernels --steps 150 --out _tmp/perf/x.json
# 缩放腿：--dx 与 --dt 同步缩放（见 §9 的口径警告）
… --dx 2.5e-4 --dt 5e-4 …
# 演化后端 A/B：--evo-backend kernel|numpy   线程池：--threads N
```
驱动脚本（本轮实际用的矩阵，含 4 尺度 × 3 mode、evo 后端 A/B、线程扫描、纯流体腿）
留在 `_tmp/perf/run_matrix.ps1`、`run_matrix2.ps1`、`run_kernels.ps1`；
聚合器 `_tmp/perf/traffic.py`、`show.py`、`xfer.py`。

## 9. 口径警告（引用前必读）

1. **缩放腿不是同一个物理问题**：`d_lu = D·dt/dx²`。本轮 `--dt` 随 `--dx` **线性**缩放
   （保 dt ∝ dx），于是每加密一档 `d_lu` **翻倍**，径向子步数 `m = ceil(4·d_lu)`
   随之 1 → 2 → 3 → 6。6.25e-5 腿上 `step_radial_substeps` 吃 **21.4 ms/步**
   （`_radial_substep_flux_pass` 5 次 × 2.73 ms + `_book_pass` 5 次 × 0.74 ms），
   即 17.5 万格那档的 ~36 % 是子步，不是内存。**要让缩放腿只测内存，DT 必须按 dx² 缩放。**
2. **每 launch ~47 µs 是本机读数**，换机器要重测；§3.1 的地板论证（三个工作量差 10× 的
   kernel self time 相同）不依赖机器架构，依赖的是「这些核在这个尺寸上都是小核」。
3. **§4.2 与建议 5 是推算**，本机无 GPU。
4. `internal_reports/ax_strict_ab_field_access_table.md`（子代理产出）里的访存清单里，
   `reactions.update_dS` 的闭式访存数标的是 **UNKNOWN**（依赖反应数与化学计量），
   因此本文的带宽估算只用「驻留量下界」，没有用它做逐 kernel 字节数。