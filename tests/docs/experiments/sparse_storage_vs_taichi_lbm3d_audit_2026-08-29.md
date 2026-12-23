# 稀疏存储机制对照审计 — taichi_LBM3D《sparse_storage_analysis.md》 × 本仓库稀疏实现

> 依据：外部分析文档 `D:\YZS\taichi_LBM3D-main\docs\sparse_storage_analysis.md`（，块级
> pointer 稀疏机制逐行分析）；本仓库 `src/LBM/common/_snode.py`、`LBM2D|LBM3D|LBM_ax` 全部稀疏路径
> 逐文件审读；Taichi **1.7.4 CPU**（与 `.venv` 锁定版本一致）实测探针 7 组（§5，全部可复现）。
> 关联：`docs/dev/sparse-macro-fields.md`（内部交接文档）、
> `tests/docs/experiments/complex_geometry_sparse_sweep.md`（36 配置矩阵）、
> **施加计划见 `docs/dev/sparse-storage-adoption-plan.md`**。
> 作者：开发会话 | 日期：

---

## 0. 结论速览

| 判定 | 内容 |
|------|------|
| 总体 | 两库稀疏化**同族**（Taichi pointer(块)→dense(块内) 块级稀疏），本仓库在多项工程决策上**已优于**参考库（单树、SOA+`ti.static` 免 `dynamic_index`、显式预激活含 ghost 平衡态、`_logical_arr` 导出裁剪） |
| 借鉴意义 | 参考文档 §8 九条检查清单：本仓库 **4 条已完整做到、3 条部分做到、2 条未做**；其中"padding 守卫"（§8.2）与"新增场防错误物化"（§8.1）两条在 之后出现了**新的违反面**（x/y 方向、fill/from_numpy 路径） |
| 新发现 | 对照过程中在本仓库锁定一个 **Taichi 1.7.4 层面的静默缺陷**：特定 pointer 几何（子节点总数 ∈ {3,6,7}）下 struct-for **确定性漏访已物化块内的格点**（§5.1）——比参考文档任何一条都严重，因为它让稀疏物理"部分冻结"且无任何报错 |
| 可用性判定 | 当前稀疏模式仅在 **纯流场 + blk 对齐网格 + 矩阵覆盖过的 pointer 几何** 下可信（dense≡sparse 36 配置已证）；稀疏 × 热/化学/IC/restart/GPU 组合**不可用或静默错**（§3） |
| 建议 | 按 `docs/dev/sparse-storage-adoption-plan.md` 三阶段施加：P0 红测试固定证据 → P1 数据安全（bulk 写 API / padding 守卫 / checkpoint 重构 / 遍历完整性自检）→ P2 收益释放（惰性 AOS 镜像、blk 扫参、稀疏×热决策）→ P3 产品化（config/preflight/文档） |

---

## 1. 机制对照表

| 维度 | taichi_LBM3D（参考文档） | 本仓库（lbm） | 评估 |
|------|--------------------------|----------------|------|
| 稀疏粒度 | 3³ 块（`n_mem_partition=3`，偏小） | 4³ 块（`_sparse_blk=4` 硬编码：`LBM3D/_core.py:170`、`LBM2D/_core.py:263`、`LBM_ax/_core.py:47`） | 同级偏小；两边都未扫参（参考 §7 明确建议 3/8/16） |
| 树结构 | 类版单树（rho/v/f/F 同块）/ 脚本版双树（宏观与 f/F 各一棵） | 3D 最大统一：`_cell_root` 一棵 3D pointer 树挂 `rho/drho/v/_sparse_iter/rhos/rhos0/f_comp[19]/F_comp[19]`（`LBM3D/_core.py:171-195`），标量 S/raw_S/dS/g_comp 构造期也挂同树（`LBM3D/_scalarField.py:40-57`）；2D 分布函数因 2D-dense 不能挂 3D-pointer 之下另立 2D 树（`_snode.py:10-11`） | **优于参考**。但见 §3-S6：`_LiveSNode` 的 root-rebuild 会让"晚放置"字段静默分裂到独立树 |
| 分布函数布局 | 类版 `Vector.field(19)` AOS；脚本版 4 指标量场 + **`dynamic_index=True`**（额外寻址代价） | 19 个标量场 SOA + `ti.static(range(19))` 编译期展开，全库无 `dynamic_index` | **优于参考脚本版**（免变址开销；代价是 checkpoint/导出镜像另说，见 §3-S3） |
| 块物化时机 | 惰性：init kernel 带 `solid==0` 守卫，"首写即分配" | 显式：`_activate_fluid_blocks` 预激活三类格点（域边界 / 固流界面 1 层 ghost / 流体），并**同步写 rho=1/v=0 + 平衡态分布**（`LBM3D/_initialize.py:261-348`） | **各有千秋**：显式激活确定性更强、ghost 有初值（参考库对"物化块内固体点存 0 分布"未处理）；但惰性语义我们并未真正放弃——运行期任何写入仍会静默物化（§5.2-E2），因此参考 §8.1 的"错误物化"风险照样适用 |
| 遍历方式 | `for i,j,k in rho`（pointer 树自动只遍历已物化块） | `for i in ti.grouped(self._sparse_iter)`——`_sparse_iter` 是与宏量场同树同叶的占位场，靠"块的叶存在性"实现同等跳过 | 等价（本仓库多一个占位场，换来 2D/3D 统一迭代面）；**但 LBM_ax 例外：全部 kernel 仍 `ti.ndrange(nr,nz)` 全域遍历**（`LBM_ax/_core.py:463-509`）→ ax 稀疏只省内存不省计算（§3-S9） |
| padding 守卫 | 脚本版 kernel 首部 `i<nx and j<ny and k<nz`（文档 §4 强调**稀疏必需非冗余**） | 3D 仅 z 维守卫 `if i[2] >= self.nz: continue`（ 修，`docs/dev/sparse-macro-fields.md` §3.7）；**x/y 无任何守卫**；2D 同样 x/y 无守卫 | **部分违反参考 §8.2** → §3-S2 |
| 固体/几何场 | `solid` 全域稠密是设计约束（§5/§8.9） | `solid` 始终 `shape=(nx,ny,nz)` 稠密（`LBM3D/_core.py:177`） | 一致 ✅ |
| 导出 | `to_numpy()` 返回含 padding 密组，切片 `[0:nx]` 兜底（§8.5） | `_logical_arr()` 统一裁剪（`common/_shared_io.py:210-228`）——但 **checkpoint 与 check_python 路径绕过**（§3-S5） | 部分 ✅ |
| 块回收 | 永不释放，内存按历史并集（§8.7） | 同样永不释放；另叠加"激活只发生在 `init_simulation`"（§3-S8） | 一致（已知代价） |
| 显存预算 | pointer 元数据与数据同堆，`device_memory_fraction=0.5` 经验值（§8.6） | `config/_config_loader.py:82-94` 的 `ti.init(arch=gpu...)` **未设任何显存比例** | 未做（本仓库 3D 主要在 CPU/WSL，风险暂时低） |
| 开关形态 | 构造参数 `sparse_storage=True/False`，kernel 零改动 | `sparse_grid` **属性必须在 `__init__` 前预置**（`_core.py` hasattr 守卫），config/CLI/runner **完全无入口**，只有 tests 用 `__new__` 手法开 | 未做产品化（§3-S7） |
| 同口径 benchmark | §8.8 要求（同后端、warm-up 排除、预期"省内存未必省时"） | 36 配置矩阵只验了**数值一致性**，无任何内存/耗时收益测量 | 未做（§3-S7） |

**一句话总评**：参考文档最有价值的三条经验——(1) 存储/计算解耦（kernel 零改动）、(2) 稀疏收益高度依赖"大实心区"几何、(3) §8 清单式防坑——本仓库已吸收了 (1)（并做得更彻底）与 (3) 的大半；(2) 的**收益量化从未做过**，而这恰是我们 WSL 4GB 预算（CONTRIBUTING.md）最需要的数据。

---

## 2. 我们相对参考库的增量（正面清单，防止改坏）

1. **显式预激活 + ghost 平衡态**：参考库混合块内的固体点 f/F 槽"存在但从不使用"；我们的 ghost 层固体点被写入非 0 平衡态（`_activate_point`），因为 NEE/bounce-back 路径会**读**固体邻点分布——这是参考库没有的读取面，我们的处理是正确且必要的，勿删。
2. **`_LiveSNode` 活代理**（`common/_snode.py:38-71`）：修掉 taichi 1.7.4 "kernel 编译后 place 静默丢字段"（`Struct function get_ch_S27_to_S203 not found`，交接文档 §7）。这是参考库完全没有暴露的坑。
3. **`_init_all_distributions` 的 `ti.static(not sparse_grid) or solid[i]<1` 守卫**（`LBM3D/_initialize.py:202`）：参考 §8.1"新场无条件写入会错误物化"的镜像实现，BC 初始化侧同样有（`LBM2D/_initialize.py:227-244`）。
4. **`default_init` 稀疏跳写**（`LBM3D/_initialize.py:46`）：防"全域写 rho 激活全部块"——正是交接文档 §3.1 踩过的退化坑。
5. **dense≡sparse 36 配置矩阵**：参考库只有定性描述，我们有可回归的等价性测试（`tests/flow/test_complex_geometry_sparse.py`）。

---

## 3. 差距与缺陷清单（按严重度排序）

### S1【CRITICAL】Python 侧 bulk 写 API 在 pointer 场上是"struct-for 语义"，未激活块静默丢数据

参考 §3"首写才分配"的镜像问题：`field.fill()` / `field.from_numpy()` **不会**物化 pointer 块，
只写**已物化**格点；无任何报错。实测（§5.1-E1）：空稀疏场 `fill(1.0)` → 0 格点被写；已物化场
`from_numpy(全量数组)` → 只覆盖旧激活块。

受影响的现存调用面（全部在 `sparse_grid=True` 时**静默错**）：

| 调用 | 位置 | 稀疏下的后果 |
|------|------|--------------|
| 流场 IC `lb.rho.fill(rho)` / `lb.v.fill(v)` | `src/LBM/app.py:294-296`（`_load_flow_ic`） | IC 全丢 → 激活时又被 `_activate_point` 写回 rho=1 默认值（`LBM3D/_initialize.py:300-305`），用户初值静默失效 |
| 热/组分 IC `init_field(TF.S, ...)` → `from_numpy` | `app.py:309-315` + `common/_shared_io.py:365-396`（`_param_to_ndarray` 恒产逻辑形数组） | **双态失效**：网格非 blk 对齐 → 稀疏场 shape 是 padded（实测 ValueError：`ti.field shape (12,8) != (10,8)`）响亮崩溃；网格恰好对齐 → shape 匹配、from_numpy 变 struct-for **只写已物化块 = 静默部分丢失** |
| CONTRIBUTING.md "Temperature Init Order (CRITICAL)" 的 `TS.S.fill(...)` 配方 | 文档级流程 | 稀疏下 fill 是 no-op → g_comp 按 S=0 建平衡态 → 温度场直接塌到地板 |
| checkpoint restore 全家桶：`rho/drho/rhos/rhos0/S/raw_S/dS.from_numpy(ckpt[...])` | `LBM3D/_io.py:732-743,760-763,797-800`；`LBM2D/_io.py:750-783`；ax `_io.py:743-746,764-765` 同型 | runner `_run_restart` **跳过 init_simulation**（`src/LBM/run/runner.py:524-530`）→ 新构造的 solver 上 0 个块已物化 → **整个 restart 恢复静默变全零**（只有稠密的 `solid` 恢复成功）。交接文档 §6"稀疏快照 restore 需先激活"只是提醒，代码未落实 |

> 与参考文档的对应：§8.1/§8.5 的"错误物化"是**多了**分配；我们这条是**少了**写入。同一枚硬币
> 的两面：任何"绕过块物化状态的 Python 级 bulk API"都必须稀疏化改造。

### S2【HIGH】x/y padding 格无守卫：越界读稠密 `solid` + padding 当流体处理（参考 §4/§8.2 的未完成项）

- pointer 树覆盖块对齐后的 padded 空间（`_snode.py:24-32`），块一旦物化，**块内 padding 格点
  也会进入 `ti.grouped` 遍历**（实测 §5.1-E3）； 只给 z 维加了 `i[2]>=nz` 守卫
  （交接文档 §3.7），x/y 同型问题未修。
- 受影响遍历面（全部只靠 `solid[i]` 判断，无域守卫）：`LBM2D/_flow.py:229,306,402,462`、
  `LBM2D/_evolution.py:826,838,871,883`、`LBM3D/_evolution.py:874,1269,1310,1388`、
  `LBM3D/_scalarField.py:90,122`、SLBM/ax 对应点。
- 失败链：padding 格 `solid[i]` **越界读稠密场**（实测 §5.1-E4：静默返回 0.0，无边界检查）→
  被判为流体 → 碰撞+推流 → 写 `f_comp/F_comp` padding 叶 → 在独立 2D 树上**错误物化垃圾块**
  （内存渐漏，导出/统计被污染）。
- 为何 36 矩阵没抓到：全部测试网格 blk 对齐（80×40 / 48×24×4 / 64×32 / ax 16×32，交接文档
  §7"已知测试尺寸"自认）。**任何 nx%4≠0 的生产网格（真实几何换算物理尺寸时非常常见）都会
  踩中**。

### S3【HIGH】pointer struct-for 漏访已物化块内格点——Taichi 1.7.4 新缺陷（参考文档未覆盖，本审计实测发现）

- 现象：`pointer(块).dense(块内)` 树上 `for I in ti.grouped(field)` **确定性**漏访块内格点，
  漏访模式只依赖 pointer 层子节点总数 T=nbx·nby(·nbz)：
  - **T ∈ {3, 6, 7} → 漏**：T=3 漏掉叶内整列 (x_local=3, y_local=0..3)（4 格）；T=6/7 漏掉
    叶内角格 (3,3)（1 格）；
  - T ∈ {1,2,4,5,8,9,10..32,36,42,49,50,72,128,200}（抽样）→ 完整；
  - `bitmasked` 树同样漏（同 T 同模式）→ **非 pointer 惰性物化特有**；kernel 内写入物化与
    Python 写入物化结果一致 → **非写入路径特有**；单线程/默认线程一致。
- 物理含义：落入坏集合的网格 = **每块每步冻结 1~4 个格点**（分布永不更新），流体中出现
  "隐形的静止点阵"，无任何报错——比崩溃更危险。
- 暴露面：现有 36 配置矩阵的 T（72/200/128/32）全部落在好集合 → 历史 PASS 与未来小网格
  （如 12×4 通道的 `(3,1,1)`、3×2 分区）会中招。
- 上游相关性：与 [taichi-dev/taichi#7112 "Certain pointer-based SNode tree behaves incorrect
  in packed mode"](https://github.com/taichi-dev/taichi/issues/7112) 症状相近（未验证同根因，
  值得以本仓库最小复现向上游报告）。
- 复现脚本：`%TEMP%\ti_one.py`（模式）/ 本审计 §5.1-E5 表格；建议固化成
  `tests/core/test_sparse_traversal_completeness.py`（进施加计划 T1）。

### S4【HIGH】AOS 镜像场 `f/F/g/G`：恒全稠密 + 永不同步，稀疏收益腰斩且 checkpoint 数据是死的

- `self.f = ti.Vector.field(19, float, shape=(nx,ny,nz))`、`self.F`（`LBM3D/_core.py:191-194`）、
  每标量 `g/G`（`_scalarField.py:44-56`）、2D 同型（`LBM2D/_core.py:309-324`）——**永远稠密分配**，
  且全仓库 **没有任何运行时代码写它们**（grep 实证：`self.f[` 零命中；只有 `_io.py` 的
  `to_numpy/from_numpy` 读写镜像）。
- 后果：
  1. 稀疏模式省下的 SOA（3D：19+19 分布 ≈152 B/cell）恰好被保留的 AOS 镜像抵消一半
     （总 336 B/cell 中镜像占 152）——CONTRIBUTING.md 内存表按"两种模式同价"算，稀疏的真实收益
     ≈ 45%，从未被声明；
  2. checkpoint 里的 `f_k/F_k/g_k/G_k` 永远是**初始零值**（保存自从未同步的镜像）——
     "分布函数级 restart"事实上不存在，现状全靠"宏量恢复 + 下一步重平衡"续命（AA 下近似合理，
     瞬态精度损失未声明）；
  3. `tests/flow/test_lbm2d_evolution.py:39-50` 的 `f` 总和不守恒测试因 `0==0` **空洞通过**。
- 参考 §2.1 的启示（类版把 f/F 作为 Vector 分量与 rho/v 同块 place，天然无镜像）正对应此问题：
  要么删镜像/惰性化，要么把它们挂上同一稀疏树。

### S5【MEDIUM-HIGH】统计/校验路径绕过 `_logical_arr`：padding 零污染

- `check_python` 用原始 `self.rho.to_numpy()` / `TF.S.to_numpy()`（`LBM3D/_io.py:882,912,947`）：
  稀疏下拿到 padded 数组——未物化区读回 0，`np.min(rho)<0` 类假阳性/假阴性混发；`get_variable`
  路径同型。
- checkpoint **save** 同样绕过：`data["rho"] = self.rho.to_numpy()`（`LBM3D/_io.py:594-600`）→
  稀疏 npz 尺寸按 padded（最坏 ≈ (4/3)³ 体积膨胀）；且与稠密 checkpoint 形状互不兼容
  （同一物理网格 dense/sparse 存档不可互换）。

### S6【MEDIUM】`_LiveSNode` 晚放置字段分裂独立树，激活共享悄悄退化（已知但无防护）

- taichi 每次 kernel 编译替换全局 root，`_LiveSNode.place()` 检测到后**重建新树**
  （`_snode.py:44-71`）。构造期任何穿插 kernel 之后的 place（化学 `reactions.dS`、按开关晚建的
  标量场等）都会落到与 `_cell_root` **不同的 pointer 树**：块激活集不再一致（某树某块已物化、
  另一树未物化），"同叶共驻"退化为"同 tiling 异树"。交接文档 §7 自述"**无稀疏+热/化学测试覆盖
  该场景**"。
- 参考 §8.1"新增场必须同时改两条分配路径"的等价物；我们的代理机制把显式错误变成了**静默的树
  分裂**，需要测试锁定 + 构造 kernel-free 化（或至少分裂时告警）。

### S7【MEDIUM】稀疏无产品入口、无收益量化、无内存预算联动

- `sparse_grid` 无 config/CLI/factory/runner 透传（grep `src/LBM/config`、`src/LBM/run` 零命中），
  与 CONTRIBUTING.md"config-driven 优先"的推荐工作流脱节——最需要大网格省内存的炉膛类算例
  （Park 45k、WSL 4GB 预算）反而开不了稀疏。
- `run/preflight.py:44-47` 内存模型恒按 336 B/cell 稠密估（无稀疏折扣项），无法回答"开了稀疏
  这个网格能装下吗"；CONTRIBUTING.md 的 4GB 红线本可被稀疏显著缓解，潜力未兑现。
- 无同口径 benchmark（参考 §8.8）：峰值 RSS、步时、物化率 vs 固含率，全部缺失。

### S8【MEDIUM】稀疏 × 热/化学的能力边界未定义（参考 §5"省不掉的部分"之深化）

- 激活集只覆盖流体+边界+1 层 ghost；`macro_scalar_dense` 名义"TS needs every solid cell"
  （`LBM3D/_evolution.py:1307-1310`）在稀疏下**不成立**——深固体块不进遍历，固体内部温度导热
  在厚障碍/大颗粒（正是我们的热解 char-layer 场景）中失真。2D/3D 交接文档 §6 已承认
  "深固体宏量不更新（已知限制）"，但无人声明这对 pyrolysis 意味着什么。
- 参考 §5/§8.9 的坐标很有启发：`solid` 必须全域稠密是设计约束；对我们而言同样成立的是
  **"TS 若要物理正确，固体块必须物化"**——即稀疏收益应按"流体块数 vs 总块数"重新定义，而不是
  笼统"省一半"。需要实验给出：TS 全域物化 + 流场 SOA 保持稀疏 的组合下净收益还剩多少。
- 相变/移动界面（熔化、热解退缩）：块永不回收（同参考 §8.7），且熔体新前锋落在初始 ghost 层
  之外时无"再激活 + 平衡态初始化"钩子——首个进入步分布从 0 起步（风险登记，暂不修）。

### S9【LOW / 文档性】

- LBM_ax 稀疏只省内存不省计算（全域 `ndrange` 遍历 + `+=0.0` 激活技巧，
  `LBM_ax/_core.py:463-509`）——收益模型与 2D/3D 不同，需文档化。
- `field.shape` 语义：交接文档 §3.2 称"返回逻辑形状不含 padding"，**与 1.7.4 实测不符**
  （`from_numpy` 报错信息即 `ti.field shape (12, 8)`——padded）。以实测为准并更正文档。
- GPU × 稀疏：pointer 元数据同堆风险（参考 §8.6），`ti.init` 未设 `device_memory_fraction`；
  S3 漏访在 GPU 后端是否复现未测。
- `util/neighbor_table.py`（节点级 gather/scatter 原型，D2Q9-only）与块稀疏是参考 §6 表格里
  的**两条不同路线**，当前无集成、无定位说明——保留为"理论最省"路线的储备即可，勿混用。

---

## 4. 对照参考文档 §8 检查清单的逐项判定

| # | 参考清单 | 本仓库状态 |
|---|-----------|------------|
| 1 | 新增场写两条分配路径 + init 守卫防错误物化 | **部分**：kernel 路径有守卫（§2.3/2.4），但 Python bulk API 路径反向失效（S1）+ 晚放置树分裂（S6） |
| 2 | 稀疏保留 `i<nx` padding 守卫 | **部分**：仅 z（S2） |
| 3 | 变址访问查 `dynamic_index` | ✅（SOA + `ti.static`，结构性规避） |
| 4 | 遍历从已 place 场取索引 | ✅（`_sparse_iter` 同树叶）——但受 S3 taichi 缺陷影响需完整性自检 |
| 5 | 导出 `to_numpy` 裁 padding | **部分**：`_logical_arr` 覆盖 VTK/导出，ckpt/check_python 绕过（S5） |
| 6 | 显存 `device_memory_fraction` | ❌（S9，CPU 环境暂低危） |
| 7 | 块永不回收（历史并集） | 已知一致（S8 补充：无再激活钩子） |
| 8 | dense/sparse 同口径 benchmark | ❌（S7） |
| 9 | solid 全域稠密是约束，勿稀疏化 | ✅ |

---

## 5. Taichi 1.7.4 实测记录（审计证据，全部进程隔离可复现）

环境：`.venv`（taichi 1.7.4, llvm 15.0.1, win, python 3.12.12）；探针脚本见临时目录
`ti_sparse_probe/ti_probe2~7/ti_one*/ti_bm.py`（施加计划 T1 会固化为仓内测试）。

| # | 探针 | 结果 |
|---|------|------|
| E1 | pointer 场 `fill()/from_numpy()` | 不物化任何块；空树上二者 = **完全 no-op（静默）**；已物化块上只写旧激活格点；`from_numpy` 逻辑 shape → `ValueError: ti.field shape (12,8) does not match (10,8)`（padded） |
| E2 | kernel 写邻居块 | 正常首写物化（与参考 §3 一致）；写后整叶进入遍历 |
| E3 | padding 遍历 | `pointer(3,2)+dense(4,4)`，逻辑 (10,8) 写满 → 访问 90 格 > 80：**块内 padding 格确被 `grouped` 访问**（x/y 方向）；z 同理（已由 z 守卫挡） |
| E4 | 稠密场越界读 | `d[11,9]`（shape (10,8)）**静默返回 0.0**，无边界检查 → padding 格在 `solid[idx]` 处被当成"流体"（S2 失败链实锤） |
| E5 | 遍历完整性 vs pointer 尺寸 | 单块物化、叶 4×4，`for I in grouped` 计数：**T=nbx·nby∈{3,6,7} 漏访**（(3,1)→12/16 整列缺；(3,2)/(6,1)/(7,1)…→15/16 角缺），T∈{1,2,4,5,8..32,36,42,49} 完整；`bitmasked` 同漏；kernel 写入物化与 Python 写入物化同漏；单线程/多线程同漏（S3） |
| E6 | 现有矩阵尺寸安全性 | (12,6,1)/(20,10,1)/(16,8)/(48,1) 等矩阵实测 16/16 完整 → 36 配置 PASS 与本缺陷不矛盾 |
| E7 | `field.shape` | pointer-placed 场对外 shape = **padded**（更正交接文档 §3.2） |

---

## 6. 对既有业务的影响评估

- **Park/热解 45k CPU 运行**（稠密，336 B/cell×45k≈15 MB，量小）：不受影响；但同类几何放大
  （真实炉膛 ≥ 数百万格）时，稀疏是 CONTRIBUTING.md 4GB 红线的唯一工程出路，本审计给出其启用前置
  条件（P1 完成前**不得**在生产开 `sparse_grid`，尤其禁 restart/IC fill/非对齐网格）。
- **36 配置等价性矩阵**：是 S1/S2/S3 的"幸存者偏差"证明——只测了 blk 对齐 + T 好集合 + 纯流。
  施加计划的 T2/T3 会把三个盲区补成红测试。
- **稠密模式零影响**：本审计未在任何稠密路径发现回归（S3 是稀疏树专属；S4 镜像在稠密下只是
  浪费内存）。

## 7. 优先级 → 施加

S3≈S1 > S2 > S4 > S5 > S6 > S8 > S7 > S9。全部整改项、验收门与工作量见
**`docs/dev/sparse-storage-adoption-plan.md`**。
