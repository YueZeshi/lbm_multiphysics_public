# 转化驱动场刷新：device-only（ax 落地 / 2D·3D 可借鉴）

仪器 `scripts/experiments/ax_perf_profile.py`；剖析报告 `tests/docs/experiments/ax_perf_profile_2026-10.md`。

---

## 0. 一句话

**宿主 numpy 的 `refresh_evolution_fields` 路径已被删除**：ax 的转化驱动场刷新
（`porosityEvolution` / `darcyUdf`）现在只有一条 device 路径——一个独立的 elementwise
`@ti.kernel`。**物理等价性的准确口径**：重构本身**逐位中性**（改造后树 vs 改造前 device 路径：
solid / rhos / coefDarcy 全部逐位相同）；但与**旧的 numpy 路径**相比，`solid` / `rhos` 逐位相同、
`coefDarcy` 在 **X≠0 时最大相对差 1 个 f32 ulp**，X=0 时逐位相同（见 §7）。

本文的 §6 是给 2D/3D 的施工单——它们现在还在跑 numpy 路径。

---

## 1. 这条 numpy 路径当初为什么存在，以及为什么现在不需要了

**初衷（不是性能选择，是正确性规避）**：Taichi 1.7.4 会把**内联进步进核**的 UDF 调用错编译
（`LBM.common._udf` 记录的病灶：阻力路径内联 UDF ⇒ `rho` 飞到 1e17 量级，确定性、与
adv_opt/cache 无关）。于是把刷新放到宿主 numpy 上：**步进核永远看不到 UDF 调用**。

**为什么它现在成了纯负债**：

| | numpy 宿主路径 | 独立 device kernel |
|---|---|---|
| 步进核是否内联 UDF | 否 | **同样否**（UDF 只出现在一个独立 elementwise 核里） |
| 病灶防护 | 成立 | 成立（同样的「零接触」性质，而且是**结构性**的：核是独立的，没有别的语句能碰到它） |
| 数组往返 | 每步多次 `to_numpy` / `from_numpy` | **0** |
| 数值口径 | X=0 逐位；X≠0 时 `coefDarcy` 与 device 侧差 ≤1 ulp | 同左 |
| GPU 可用性 | 每步多次同步拷贝，逐步串行 | 无往返 |

关键判断：**「UDF 不得进阻力/步进路径」这条不变量，由「独立核」满足；numpy 路径只是满足它的
第一种办法，不是唯一办法。** 第二种办法（独立 device 核）在 numpy 路径出生时就已被证明等价——
那条证明一直以「opt-in 开关 + 单夹具门」的形式躺着，代价是默认路径继续慢一个量级。

**这不是「优化」，是「删除一个已经没有存在必要的兼容层」。** 但等价性有确切边界，
见 §7：**solid/rhos 逐位相同，`coefDarcy` 在转化启动后差 ≤1 ulp**。

---

## 2. 改了什么（ax）

| 文件 | 改动 |
|---|---|
| `LBM_ax/_evolution.py` | 删除宿主 numpy 版 `refresh_evolution_fields`；`refresh_evolution_fields_kernel` **改名**为 `refresh_evolution_fields`（成为唯一刷新实现，名字与 2D/3D 的 mixin 同名，减少跨格式歧义）；`step` 去掉 backend 分支，无条件调 device 刷新 |
| `LBM_ax/_core.py` | 删除 `evo_refresh_backend` 字段（没有第二个后端就没有开关） |
| `LBM_ax/_io.py` | `set_evolution_refresh_backend` 变成**弃用垫片**：`"kernel"` 直接接受；`"numpy"` 发 `DeprecationWarning` 后**映射到 device 路径**（等价性边界见 §7，不是行为变更）；其它值仍 `ValueError` |
| `tests/axisym/test_ax_evo_refresh_kernel.py` → `test_ax_evo_refresh_device.py` | 见 §3 |

**保留的东西**（都不是 numpy 路径）：
- 刷新**仍以独立核运行**，步进核语句序列**一字未改**——`porosityEvolution` / `darcyUdf` 的
  步进核接触面为 0（AGENTS 的「零语句变更」规矩）。
- `set_porosity_evolution` / `set_darcy_udf` 里的一次性 mask OR 仍用 numpy：
  那是**加载期一次性**的集合运算，属于「numpy 只做最简单代数」的允许范围（不是逐步路径）。
- `TS_darcy_udf_np` / `TS_emis_udf_np` 属性仍在（`compile_expression` 的二元返回契约，
  两个 probe 脚本在用），但 ax 的**逐步路径不再读它们**。
- ax 的 `emissivityUdf` 本来就是**核内逐点求值**（`_step_sources.py` 的辐射块），从来
  不走刷新路径——这一点在 2D/3D 不成立（那边是刷 `TS.emissivity` 场），移植时要注意。

---

## 3. 三道门（让「删除」不是「赌」）

删除一个默认路径，必须留下比它更强的证据。这里是三根柱子，缺一不可：

### 门 1：等价性（oracle 在测试里，不在产品代码里）
`tests/axisym/test_ax_evo_refresh_device.py::test_device_refresh_matches_numpy_oracle`
用**测试内重写的 numpy oracle**（按产品核的语句顺序、同样的 f32 运算）重算
`solid / rhos / coefDarcy`：`solid`/`rhos` **逐位**比，`coefDarcy` 比 **≤1 个 f32 ulp**
（设备侧 ti.func 在 f32 求值、oracle 的 numpy 孪生体在 float64 求值——容差必须取
**f32 的 spacing**，先转 float64 会把门限缩小九个数量级）。

配套活性腿 `test_oracle_has_teeth`：① 刷新必须真的把场推离 `solid0`（loader 种子），
否则逐位比较是在拿自己比自己；② 人为滞后一步（darcy 读刷新前的 solid）必须被判负。

> **为什么 oracle 必须写在测试里而不是复用产品代码**：原来的门是「numpy 后端 vs kernel
> 后端」，一旦 numpy 后端被删，这条门就变成自己比自己——**读数还是绿的，但已经没有牙了**
> （仓规：「门出了绿判据之前，先问它是否读到了东西」）。冻结一份独立 oracle 才保住判别力。
> 同理，「注入转化」也不能省：本仓夹具的固相质量守恒 ⇒ 等再久 `solid` 也不动（§7）。

### 门 2：稳态步进零主机往返（可迁移的通用门）
`...::test_steady_state_step_makes_no_host_array_transfer`
在 N 步稳态步进期间给**所有**场类的 `to_numpy/from_numpy` 打计数补丁（仪器同款：
按实际类逐个 patch，`ScalarField` 自己重定义了一份，只 patch 基类是无效的），
断言 **to_numpy = from_numpy = 0**。这条门**不依赖物理、不依赖 oracle**，且可以
**原样搬到 2D/3D**（§6 步骤 5）。

> 这条门是「device-only」这个决定的**可执行定义**：不是「我们记得不调 numpy」，
> 而是「如果有人又调了，门会红」。

### 门 3（负向）：路径不可能被静默恢复
`...::test_host_refresh_path_is_absent` 断言求解器上不存在宿主 numpy 刷新入口，
并断言 `set_evolution_refresh_backend("cuda")` 这类未知值仍然被显式拒绝（不静默降级）。

---

## 4. 收益的形状（为什么收益随网格变小而放大）

删掉宿主 numpy 路径后，收益来自**每一步的固定主机往返成本**：网格越小，这部分成本摊到
越少的格点上，加速比越大——这是 launch-bound 网格的特征。因此「刷新」不是可以忽略的簿记，
它的耗时占比要由仪器逐函数量出来，而不是凭网格规模推断。逐函数耗时表、网格阶梯与开关 A/B
读数见 `tests/docs/experiments/ax_perf_profile_2026-10.md`。

---

## 5. 删除前的逐位一致性全家桶（删之前先证）

原门只覆盖一个夹具，且**冻结了化学** ⇒ X 恒为 0，也就是说老门根本没走过 X≠0 的分支。
删除前补了跨家族的电池（每腿一个子进程，30 步，比对
`solid / rhos / coefDarcy / TS_emissivity / TS_S / TF_S / rho / sp_S`）：见 §7。

> 老门「冻结化学」这件事本身就是它**只证明了退化分支**的证据——这也是把它换成
> oracle 门 + 全家桶电池的直接理由。

---

## 6. 2D/3D 施工单（照着做）

现状：2D/3D 走 `common/_evolution_udf.py::PorousEvolutionMixin.refresh_evolution_fields`
（宿主 numpy），`set_evolution_refresh_backend("kernel")` 对它们直接 `NotImplementedError`。
它们的逐步活路径是 `LBM2D/_evolution.py` / `LBM3D/_evolution.py` 调
`maybe_refresh_evolution`。

**步骤**：

1. **先量基线**：`python scripts/experiments/ax_perf_profile.py --config <2D或3D配置> --mode staged`
   （仪器是格式无关的：`SimulationRunner` 路径 + 对象图遍历）。记下
   `transfer_per_step` 与 `refresh_evolution_fields` 那一行。**没有基线就不要动**。
2. **写 device 核**（每个格式一份，或者共享一份模板）。要照抄的语义顺序**逐条对齐**
   宿主版，否则逐位等价会破：
   - porosity：`solid = min(Σ is_solid FIX 物种 / rho_matrix, 1)`，**只写 mask 内**；
     写完 `solid` 之后再算 `rhos = ρ_sol`。
   - darcy：**读更新后的 `solid`**（不是旧值！顺序错了就静默错一个子步），
     `X = clip(1 - solid/solid0, 0, 1)`，`coefDarcy = Dc(X, max(1-solid, EPS)) · dx²`，
     只写 mask 内。
   - emissivity（**2D/3D 独有**，ax 没有这一步）：`ε(T)` 用**上一步的** `TS.S` 反算物理温度，
     `Trange` 是仿射映射不是限幅（ax 无 clamp，别照抄 2D/3D 的 clamp），
     **只更新已经播种过（`emis > 0`）的格**。
3. **别碰步进核**。UDF 只能出现在这个独立核里——这是 1.7.4 病灶的结构性防护，
   不是风格问题。（`LBM.common._udf` 模块 docstring 是原始记录。）
4. **mask 纪律**：多区算例（薄层 + 壁面 + 塞子）必须沿用 `_evo_mask` 包络。无包络的整域写
   会把未被覆盖的壁面格 `solid` 清零，壁面热路死掉、温度冻在初始化值。**这条比性能重要**。
5. **搬两道门**（§3 门 2、门 3）+ 逐位 oracle 门（oracle 按宿主版的语句顺序重写）。
   先让门**在宿主版还在的时候红一次**（把 device 核接上去但用宿主版做 oracle，
   断言等价），确认门有牙，再删宿主版。
6. **归档数字**：若逐位成立，全部归档腿无需重锚；**若不成立**（f32/f64 中间量差异），
   登记差异腿并重跑 OF 对标，不要默认「接近就行」。
7. 收益预期：**2D/3D 网格比 ax 大**，所以这一项在 2D/3D 上的**加速比会明显低于 ax**
   （nx·ny 大一个量级 ⇒ 同样的固定往返被摊薄）。**先量再承诺**。

---

## 7. 等价性的准确口径（三层，缺一层就会说错话）

**第一层：重构是逐位中性的。** 改造后树 vs 改造前树的 device 路径，注入转化后
`solid / rhos / coefDarcy` **全部逐位相同**（隔离树 A/B，pre/post 各跑一遍）。

**第二层：与旧 numpy 路径的差别是 ≤1 ulp，且只在 X≠0 时出现。** 注入转化（X>0）后：
`solid`、`rhos` 逐位相同；`coefDarcy` **最大相对差 = 1 个 f32 ulp**。机理：device 侧
`TS_darcy_udf` 是 f32 的 `ti.func`，numpy 侧孪生体在 float64 下求值，再乘 `dx²` 才落回 f32。

> **这推翻了旧门「两后端逐位一致」的措辞强度**：那条门在 X=0 分支上成立
> （公式退化成精确常数），一旦 X≠0 就是 1 ulp 之差。**别再引用「逐位」，引用「≤1 ulp」。**

**第三层：全家族电池（X=0 域）。** 跨配置家族（生产腿 / 解析球 / drho 质量源 / 多区 mask /
仅孔隙 / 仅 Darcy）各跑 30 步，逐位全等。比对字段：
`solid / rhos / coefDarcy / TS_emissivity / TS_S / TF_S / rho / 三个输运物种`。

> **电池自身的局限（如实登记）**：这些配置的 wood / intermediate / char **三者都标了
> `is_solid`**，闭合反应链守恒固相质量，所以 `solid = ρ_sol/ρ_matrix` 合乎物理地静止、X≡0。
> 电池因此只覆盖 X=0 域；X≠0 的口径由上面第一、二层的注入腿给出。两层合起来才是完整的
> 等价性论证。

**由此产生的登记项（未做）**：依赖 `coefDarcy` 的 OF 对标归档腿，其 `coefDarcy` 在转化启动
之后与归档值可能相差 ≤1 ulp，该差会经阻力通道向下游传播。本次改动**没有**重跑全部归档腿；
如需逐位复现归档报告，必须在旧树（改造前的父提交）上跑。**这是决策项，不是已完成的验收。**

---

## 8. 建仪器时踩到的 Taichi 1.7.4 坑（移植时会再遇到）

1. `@ti.kernel` 方法在 `@ti.data_oriented` 类里是 `_BoundedDifferentiableMethod`，
   **只继承 object**：`isinstance(x, ti.Kernel)` 为 False，且它**不是 descriptor**——
   直接调用类字典里的原始对象会撞 `assert not hasattr(clsobj, '_data_oriented')`。
   唯一正确的做法：包 `getattr(obj, name)` 的返回值（metaclass 在属性访问时注入 owner）。
2. `print_kernel_profiler_info` 只接受 `'count' | 'trace'`；逐 kernel 数字要从
   `get_default_kernel_profiler._statistical_results` 读，字段是
   `total_time/min_time/max_time`（**没有 `avg`**），单位 ms。
3. `ScalarField` 自己重定义了一份 `to_numpy`，**只 patch 基类 `Field` 无效**；
   要按实际类逐个 patch。
4. taichi 的 `DataType` 不是 numpy dtype：`np.dtype(f.dtype)` 抛，`to_string` 给
   `'f32'`，而 **numpy 不认 `'f32'`** ⇒ 字节统计必须自建 itemsize 表。
5. 每颗 kernel 有**固定的 launch 地板**（工作量差一个量级的核 self time 相同）。
   任何「逐 kernel 优化」先减 launch 数，减 launch 数比减访存有效一个量级。
