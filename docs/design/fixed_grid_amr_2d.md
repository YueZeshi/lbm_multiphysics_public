# 固定网格二维块结构 AMR（静态加密）

> 接手开发先读交接文档 `docs/design/fixed_grid_amr_handoff.md`（文件地图、踩坑表、
> 能力矩阵、门怎么跑、后续入口）；本文只讲设计与界面代数。

## 范围

`LBM.amr.FixedAMR2D` 是**静态**两级块结构 AMR 编排器：粗层是覆盖全域的
`LBM2DSolver`，细层是若干固定矩形加密区，每个加密区由一个独立求解器承载。
加密区用**粗层单元索引** `RefinementRegion(i0, i1, j0, j1)` 声明，运行时
**不移动、不重建**：动网格 regridding 不在本设计范围内。

首版约束：D2Q9、AB 流、BGK（MRT 可选）、`r ∈ {2, 3, 4}`、halo ≥ 1（默认 1）。
细层内部用周期边界，所有细层边界数据由粗层经 halo 提供；粗层四边边界由调用方
以 `bcs` 给出。热/化学/多孔/辐射通道尚未在细层启用。3D/ax 与 AA 不在首版范围：
AA 依赖全局 even/odd 相位，独立分层求解器无法共享。

## 界面代数

记粗步长 `dt`、细步长 `dt/r`。一个粗步内的调度：

1. **细→粗限制**：每个被覆盖粗格 `(ci,cj)` 的 9 个 DDF 取其 `r×r` 细子格
   DDF 的算术平均。这是 DDF 空间的保守限制——`Σ_q f_c` 等于细子格
   `Σ_q f_f` 的均值。粗层全域保持 active（**不设 wall_mask**），因此粗层
   流送直接穿过界面，不产生固壁反弹造成的动量耗散。
2. **粗步**：粗层正常推进 `t → t+dt`。
3. **粗→细 halo**：第 `m` 个细子步（结束于 `t+(m+1)dt/r`）用线性插值
   `f_int = (1−α)f(t) + αf(t+dt)`，`α=(m+1)/r`，在粗层对应格上取值，
   写入细层 halo 的 `f_comp`。细层 active 单元保留自身演化状态。
4. 每个 halo 写入后，**所有**细格的 `rho/v` 都从当前 `f_comp` 重算
   （`rho = Σ_q f`，`u = Σ_q e_q f / rho`）。若只写 halo 却把 active 的
   `rho` 留成 0，碰撞核会把 active 质量直接打没（曾导致细层质量每步 ×0.58）。
5. r 个细子步完成后，粗层时间推进一位。质量账本 `mass()` 只累加
   粗层 active 单元 + 细层 active 单元，各自乘各自格面积；被覆盖粗格是
   冗余表示，不计入账本。

## 不变量与门

- `tests/amr/test_fixed_amr_2d.py`
  - 均匀流 60 步：质量相对漂移 ≤ 1e-6，x 动量相对漂移 ≤ 1e-5；
  - 局域高斯扰动 40 步：逐格有限、质量漂移 ≤ 2e-4；
  - 初始化一致性：细层（含 halo）的 `r×r` 子格平均等于粗格 DDF；
  - 限制算子：人为标号后逐格核对粗格 DDF = 子格均值；
  - 参数化：`r=4`、两块非重叠加密区、MRT 各 30 步有限且守恒；
  - 配置校验：非法区域、`r`、空区域、重叠、越界（无粗格余量）全部报错。

## 加密区形状选择

`RefinementRegion` 是轴对齐矩形；细长矩形可以表示"整条线加密"，多个小块
也可以拼出一条曲线。形状选择的实测对比见
`tests/docs/experiments/amr_patch_shape_study_2026-12-06.md`（64×32 粗格、
r=2、光滑脉冲 vs 全域细格参考，五种布局）：

- 线状矩形（竖条/横条）不比局部方块差，最终 RMS(ρ) 约 2.0–2.6e-4；
- 用 5 个小块拼斜线反而最差（3.66e-4），因为界面总长度上升；
- 若待加密结构是明确的带/线，用一块与结构对齐的细长矩形；孤立结构用
  一到两块紧凑方形 patch；不要把一条曲线拆成许多相接小块。

该对比只覆盖 2D/BGK/AB/周期 BC/光滑脉冲，属定性布局依据，不是跨格式精度承诺。

## 多层嵌套（`NestedAMR2D`）

`LBM.amr.NestedAMR2D` 把同一套界面代数递归化，支持任意级数的**固定**嵌套
（实测三级，r=2/3）：`RefinementRegion(i0,i1,j0,j1,children=(...))` 中
`children` 是相对父 patch 单元索引的更细区域；所有级共享同一 r 与 halo。
调度按深度优先前序：

1. 父级把自身 step 前的 DDF 限制（restrict）到子级覆盖区；
2. 父级 step；
3. 每个子步用 `f(t)→f(t+dt)` 线性插值写子级 halo，并递归执行子级的一整套
   r 子步（子级再对其子级重复同样过程）。

注册在 `tests/amr/test_nested_amr_2d.py`：配置校验、三级初始化一致性、
均匀流 40 步守恒、高斯脉冲有限性、三级 vs 全域细格参考、r=3、深层级联动。
`FixedAMR2D` 的两级 API 与 9 项旧门保持不变。

## 缓存式设备端界面交换

`src/LBM/amr/_gpu_exchange.py` 把界面映射（限制用的细→粗子格索引、覆盖用的
粗→细 halo 三元组）在构造时算好并常驻 Taichi field，粗细 DDF 快照也在设备端
`ti.field(shape=(9,nx,ny))` 内完成；每粗步不再做 Python 逐格循环或
`to_numpy`/`from_numpy` 往返。`_restrict` 在 kernel 内遍历 r×r 子格取均值，
`_overlay` 用粗层 step 前/后快照做时间插值并重算细层 rho/v。两级与嵌套驱动
共用同一 `InterfaceExchange`。

实测（`tests/docs/experiments/amr_gpu_exchange_ab_2026-12-06.md`）：数值与
向量化 host 交换一致；CPU 后端耗时持平（小 kernel 启动开销抵消收益）。GPU
后端在本机 Vulkan 上波动很大（7–26 ms/粗步），短配对曾给出 30.33 → 23.31 ms，
但 100 步长配对分布完全重叠，**不能声称有可靠加速**；设备端交换本身约
1.5 ms/粗步，总时间受求解器 launch 与 Vulkan 运行时主导。该交换是性能基础设施，不改变
界面代数本身：halo 仍是 Dirichlet DDF 覆盖，精度限制照旧。

## 多格式适配（3D / ax）

`src/LBM/amr/_layout_exchange.py` 把交换器与格式解耦：`LayoutExchange` 接收
父/子求解器、粗格上的矩形区域、`r`/`halo`、维数、速度表以及 per-cell 的
`f = G · scale` 因子。D2Q9/D3Q19 的 `f_comp` 是 tuple-of-fields，ax 的
`G_comp` 是 `ti.Vector.field(9)`；两者分别用标量 kernel 与 `ti.Vector` staging
kernel 处理。映射常驻 Taichi field，粗/细时间快照在设备端，交换仍在 kernel 内完成。

- `FixedAMR3D` / `Region3D(i0,i1,j0,j1,k0,k1)`：D3Q19、AB（强制，AA 相位无法跨层同步）、BGK/MRT，`r ∈ {2,3,4}`。均匀流 8 步质量漂移 0；高斯扰动有限性门通过。
- `FixedAMRAxial` / `AxialRegion(i0,i1,j0,j1)`：ax 严格 Guo 2009、`G = r_cell·f`，细层 `r_field` 按 `(i0·r + (a−halo) + 0.5)·dx/r` 重写以满足 R29 的 cell-centred 口径；`f = G/r_cell` 的 per-cell scale 在限制/覆盖两侧都参与运算。
- 门：`tests/amr/test_fixed_3d_ax.py`（配置校验、均匀流守恒、有限性、半径口径）。

**遗留限制**：ax 内部 patch 的径向 face0/face1 若给周期 BC，高 r 的 `G` 会被搬到低 r 格，`rho=G/r` 出现 ±2 % 跳变，10 步质量漂移约 6.7e-4；该门因此暂用 1e-3 canary。3D 早期测得的 5.4e-3 漂移并非 AB 失配，而是 `mass()` 漏乘 `(1/r)^3` 的体积换算（细格 rho 和按粗格 dx³ 计）；修正后 6 步漂移 1.16e-4，门恢复 2e-4。偶发微小漂移来自粗细界面时间插值（halo 在 t 与 t+dt 间线性插值），不是求解器丢质量。

## 已知限制

- 所有层共用单一 r 与 halo；不支持逐区不同加密比或 2:1 balance 之外的跳级。
- 无动态加密/粗化、无负载平衡。
- 细层不接热/化学/多孔/IBM/辐射；只有流场 D2Q9。
- halo 目前是 Dirichlet 型 DDF 覆盖；非平衡外推（NEQ extrapolation）尚未实现，
  对强剪切界面的高阶精度未做标定。
- 门只覆盖均匀流与光滑扰动；强非定常旋涡/高 Mach 算例尚未标定。
