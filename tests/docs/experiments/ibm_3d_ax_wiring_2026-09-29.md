# IBM 3D + ax 接线开发（，feat/ibm-3d-ax）

**前置**：2D IBM 力权重回归修复 + 圆柱 V&V 见
`lbm2d_cylinder_vv.md`（§0 事故记录）。本篇接续：把 IBM 从
「只有 2D 可用」扩到三个求解器，并给 3D 补上物理验证。

## 0. 起点（接手时状态）

| 求解器 | 已有 | 缺失 |
|--------|------|------|
| LBM2D | 完整链路（本次 V&V 验证过） | — |
| LBM3D | `ibm_read_v/rho` 两个 accessor | `enable_ibm`、IBManager 创建、`force()` 力项、步进钩子、**IBManager 本体只有 2D stencil** |
| LBM_ax | IBManager 创建（ax 形状检测）+ 步进钩子（`_evolution.py:276/366`） | `enable_ibm`、strict 内核力项（AGENTS 台账「IBM 完全未接线」） |

## 1. IBManager 维度化（common/_ibm.py）

- 标记升级为 **3 分量**（2D/ax 存 z=0），`set_markers` 接受 (N,2)/(N,3)。
- 3D：`_delta_3d`（φ4 三轴积）、4×4×4 interp/scatter stencil、
  `f_ibm (nx,ny,nz)`；`_is_3d` 由 `lbm.nz > 1` 判定。
- 铺撒核从格点中心 gather 改**标记中心 atomic scatter**：gather 是
  O(N_cells·N_markers)（3D 生产规模 432k×320 ≈ 138M 距离判断/步，占步进
  ~60%，4 MLUPS）；scatter 为 O(N_markers·4^nd)。**等价性**：D=10 圆球
  Cd 两版逐位一致（4.906）；f32 求和顺序非确定仅末位 ulp。
- W 约定：3D 与 2D 同（guo_shift=True ⇒ W=1）；**ax 分支返回 1.0**
  （strict `_acceleration` = u0+a/2 偏移 + 全权重源）。

## 2. 3D 接线与验证

接线：`_core.py` 创建 IBManager；`enable_ibm`（AA/SLBM **响亮拒绝**——2D
静默 no-op 两个月的教训）；`force()` 并入 `f_ibm`（`ti.static` 门，OFF
时编译消除）；`step()` AB 路径 pre-collision（step_kernel 前）+ post
（bc_tail 后），镜像 2D 时序。

**Re=20 圆球**（D=10，域 120×60×60，blockage 16.7%，320 标记，U0=0.05）：

- 12k 步全程有限，umax 收敛 0.083 ≈ 1.66×U0（肩部加速，物理正确）；
- Cd = **4.906 ± 0.005** vs Clift-Grace 无 confinement 2.58——**读高 90%**；
- 标记滑移：max|ux|/U0 = 0.062（D=10 宽域，bulk 良好），但**标记级分布
  异质**——少数标记钉在 0.6-0.9，中位 ~0.1。机理：3D Σw 归一化耦合的
  自响应 ≈ Σw²/(Σw)² = 0.125（2D 的一半），叠加 Fibonacci 分布局部密度
  差异 ⇒ 个别标记欠收敛。**登记为 IBM 后续项**（标记级无滑移异质性）。
  ⚠ 教训：首版 smoke 脚本滑移未除以 U0（raw 值比 0.1 阈值）——归一化
  错误让「无滑移良好」的假读数存活了一晚，守卫脚本归一化后才暴露。

判读（同族证据）：2D 圆柱同 IBM 机制在 D=10（12.5% blockage）读 3.54 vs
圆柱文献 ~2.0 = **+77%**——φ4 扩散界面 + 粗格在 D≈10 是这族方法的已知
强分辨率区；3D 球面边界层更贵。**结论：3D IBM 接线正确、稳定、bulk 无
滑移成立，绝对 Cd 在 D=10 是分辨率受限读数**，D=16 收敛腿见 §4。

## 3. ax 接线与验证

接线：`enable_ibm` 只开 **strict AB**（plain 复用的 `_ext_acc` 站点刻意
不接、AA 相位布局未推导——都响亮拒绝）；标记力密度除以局部 ρ 变加速度，
并入 `_acceleration` 与 `_acceleration_at_velocity`（strict 的两个加速度
入口，i/j/rho 均在作用域；wall/axis 行经后者保持一致）。

**smoke**（nr=24, nz=80，轴上半圆标记旋转成球，体力驱动 2000 步）：
全程有限、max 标记滑移（场最大速度归一）≈ 0.2、W=1.0、Σf_ibm_z < 0
（流体被球拖住，方向物理正确）。ax 耦合是 2D stencil（自响应 0.25），
滑移明显好于 3D。**定量拖曳验证已做 = §7.4**（Haberman-Sayre 爬流球，
封闭管零净通量夹具，λ=0.2/Re=0.08 两分辨率腿）；结论仍是「粗格回归
canary，非文献精度声明」。

## 4. 3D 分辨率收敛腿（D=16）

| 量 | D=10（120×60×60） | D=16（176×96×96） | Clift-Grace 无 confinement |
|----|------|------|--------|
| Cd (Re=20) | 4.906 ± 0.005 | **4.432 ± 0.017** | 2.58 |
| umax/U0 | 1.66 | 1.62（肩部加速，均物理） | — |
| slip | 0.05 | —（有限性+收敛达标） | — |

同 blockage（16.7%）下 Cd 随分辨率**下行**（4.91→4.43，−10%/+60% 分辨率），
方向正确但斜率慢：两点一阶外推渐近线 ~3.6。注意「无 confinement 文献」
本身不是这批运行的正确参考——blockage 16.7% 的圆球管壁修正（Haberman-
Sayre 族）本身放大 30-50%，叠加 φ4 界面层。**判读**：与 2D 圆柱同 IBM
机制在同 D 读高 77% 完全同族——接线正确、稳定、无滑移；绝对 Cd 在
D≤16 是「分辨率 + blockage + 扩散界面」三因素叠加的受限读数，定量对标
需要 D≥40（4 MLUPS 量级下 CPU 预算外，本机未做）。慢道守卫带
[4.4, 5.4] 因此是**固定粗格回归 canary**（约定破坏会 wild-shift 或 NaN），
不是文献精度声明。

## 5. 常驻守卫

- `tests/flow/test_ibm_3d_guard.py`：快道 smoke（有限性+滑移）+ AA 拒绝；
  慢道 Re=20 圆球 Cd 带 **[4.4, 5.4]**（= D=10 粗格固定回归 canary，与 §4 的
  D=16→4.43 收敛读数同族；**不是文献精度声明**，见 §4 判读）。
- `tests/axisym/test_ax_ibm_guard.py`：拒绝矩阵（AA/plain/未知模型）+
  smoke（无滑移 + 力通道活性 f_ibm≠0）+ strict W=1 约定 +
  慢道爬流球 HS 阻力带（见 §7.4）。
- `tests/axisym/test_ax_ibm_ring_weight.py`：合力重构（环体积加权）四条
  代数门 + 门限活性自检（见 §7.2/§7.3）。**独立成模块的原因不是整洁而是
  稳定**：本机同进程累积 ~9 个 Taichi 求解器会在 kernel launch 上 access
  violation，而串行 runner 每模块一个子进程 ⇒ 拆开即稳（§7.5）。

## 6. 复现

```bash
# 判决台（版本控制内，非 _tmp/）
.venv/Scripts/python.exe scripts/experiments/ax_ibm_ring_weight_calibration.py predict  # 门限的解析预测（零 JIT）
.venv/Scripts/python.exe scripts/experiments/ax_ibm_ring_weight_calibration.py jit      # 门限的实测读数（单求解器）
.venv/Scripts/python.exe scripts/experiments/ax_ibm_hs_drag.py weight   # 加权代数自检
.venv/Scripts/python.exe scripts/experiments/ax_ibm_hs_drag.py sphere --nr 20 --a 4
.venv/Scripts/python.exe scripts/experiments/ax_ibm_hs_drag.py ladder --legs 4,8 --steps 20000  # §7.4 表（a=8 腿的自动步数是 40000，须显式钉 20000）
# 慢道腿要显式放行（默认道 -m 'not slow' 会 deselect）
.venv/Scripts/python.exe -m pytest tests/axisym/test_ax_ibm_guard.py -m "slow or not slow"
.venv/Scripts/python.exe -m pytest tests/flow/test_ibm_3d_guard.py tests/axisym/test_ax_ibm_ring_weight.py -q
# 判据台 print 的 GBK 可编门（AST 口径；退出码 = 命中数）
.venv/Scripts/python.exe scripts/experiments/_gbk_print_scan.py scripts/experiments/ax_ibm_hs_drag.py scripts/experiments/ax_ibm_ring_weight_calibration.py
```

上述 IBM 腿的实测道次读数（本轮收口复跑）：`test_ax_ibm_ring_weight.py` **5 passed**
（4 条代数门 + `test_hs_analysis_windows_are_per_ruler`，默认道，14 s）；
`test_ax_ibm_guard.py -m "slow or not slow"` **6 passed**（5 快 + 1 慢 HS 腿，98 s）。
两支判据台在 `sys.stdout.encoding = gbk` 的原生控制台短腿实测 exit 0。

3D 冒烟/Re=20 圆球腿由 `tests/flow/test_ibm_3d_guard.py`（快道 + slow 道 Cd 带）
承载；本节原先引用的 `_tmp/ibm3d_smoke.py` / `_tmp/ibm3d_sphere_re20.py` /
`_tmp/ibm_ax_smoke.py` 是本轮会话的临时探针，其判据已迁入守卫测试与
`scripts/experiments/ax_ibm_hs_drag.py`（`_tmp/` 被 gitignore，判决证据不留那里）。

## 7. ax 合力重构 + 爬流球定量对标（ 续，本篇收口）

§3 的 ax 腿只证明了「力通道活着 + 无滑移 + 方向对」。要把 IBM 当**测力计**
用，缺的是两件事：把 `f_ibm` 场折成一个可与文献比的量（§7.1–7.2），以及
把那个量的门限标定到「既留裕度又有齿」并验其可判别（§7.3）。做完之后才
有 §7.4 的 Haberman-Sayre 对标。

### 7.1 半格口径修复：ax 径向是 cell-centred

φ4 核原先对所有维度用同一套 `i0 = floor(p)` / 节点位 `i`。这对 2D/3D 正确
（壁面 on-grid，节点即格点），对 **ax 径向错半个格**：`r_field[i] =
(i+0.5)·dx`，回转轴在 0 号行的**左面**而非行心（AGENTS「边界几何已验证」
条）。后果不是报错而是界面整体外移半格——球心放在轴线上时，极点标记
（r=0）落在行 0（r=0.5·dx）而不是轴上，标记与它要约束的流体错开半格。

修复 = 两个 `ti.func`（`_support_origin` / `_node_position`）按
`ti.static(self._is_ax)` 分派：ax 径向走 `i0 = floor(p−0.5)`、节点位 `i+0.5`，
其余方向逐字不变。`ti.static` 使 2D/3D 的生成码里**常量根本不出现** ⇒
本轮改动对 2D/3D 位级惰性（复验：`test_ibm_cylinder_guard` 2 passed/1 慢道
deselect、`test_ibm_3d_guard` 2 passed/1 deselect、`test_ibm_config_path`
8 passed，全部默认道，各自独立子进程）。

注意标记坐标的口径：`app.py` 把几何半径除以 DX 存成 LU，那是**物理半径**，
而 φ4 的参数必须是「到节点心的距离」——所以 +0.5 只能加在节点侧，不能加在
标记侧（后者会把整架又搬回去，且壁面判断跟着错）。

### 7.2 环体积加权是合力的定义，不是修正

ax 的注入站点是 `a += f_ibm/ρ`（strict `_acceleration` /
`_acceleration_at_velocity`），所以 `f_ibm` 是**三维体积力密度**；θ 积分后的
动量方程两边都带 `r`，源项**不**额外带 `r`。子午格 (i,j) 代表的体积是环体积
`2π r_i,lu dx²` ⇒ 物理力只可能是

    F = 2π Σ_ij r_i,lu · f_ibm[i,j,·]

`hydro_force()` 就按这条实现（f64 求和避开 f32 累加地板，最后乘 W）。
**面的和（`Σ_ij f_ibm`）是线积分**，实测只到环加权的 **0.011…0.027 倍**——
它能过符号检查，却永远不可能和 Stokes/Haberman-Sayre 的数比。`r_field` 存
米，换算成 LU 必须 `/dx`（与标量闭合面半径、MEM 壁通量同一把量纲刀）。
`_ibm_particle_integrate` 用同一口径（`2π/dx · r_field`），否则粒子被线积分
加速 = 量纲不自洽。

为什么读**场**而不是读标记：极点标记的 4×4 支撑有半壁落在 `i<0`，被边界
裁切；耦合权重按本格 `Σw` 归一化，所以「场和 == 标记和」仍精确成立
（§7.3 第 1 条实测），但只有场和带得出 `r` 权重 ⇒ 合力必须从场折。

### 7.3 门限的标定，和「齿到底来自哪里」

环加权质心恒等式（单标记：场环加权 == `2π r_m F_m`）的门限取 `1e-5`。这个
数不是拍的，两侧都量过（`scripts/experiments/ax_ibm_ring_weight_calibration.py`，
`predict` = 零 JIT 解析预测，`jit` = 实测；同进程只建一个求解器——多次
`ti.init` 在本机是 SIGSEGV 族）：

| 标记径向位置 | 同口径一阶矩偏差 ⟨r⟩−r_m | node-frame 回归（= 修掉的 bug） |
|---|---|---|
| `p = i+0.5`（行心） | 实测 **6.2e-08…8.7e-08**（解析 0） | **+0.5 lu**，相对 3.4 %…8.3 % |
| `p = i`（界面） | 实测 **≈0…2.6e-08**（解析 0） | **+0.5 lu**，同上 |
| `p = i+0.8`（两点之间） | 相对 **1.25e-03…2.72e-03**（纯核离散） | +0.521 = 0.5 + 自身核误差 |

⇒ `1e-5` 比实测地板高约 2 个量级、比最小回归签名低约 3 个量级。

**关键的一条判读**：φ4 的径向一阶矩在 `i+0.5` **和** `i` 两处都是机器 0
（4 点支撑的两组「偏移/权重」各自对称：`{−1,0,1,2}` 配 `{.25,.5,.25,0}`，
`{−1.5,−0.5,0.5,1.5}` 配 `{.0732,.4268,.4268,.0732}`）。所以**判据位置的
选择不是判别来源**——把标记挪个位置不会让这条门长出齿；齿**只来自口径
一致性**（核认为的节点位置必须与环权重读的 `r_field` 同一套约定）。这条
认识写进活性自检 `test_node_frame_regression_has_teeth`（零 JIT）：它解析地
重建 node-frame 回归形态，要求「+0.5 lu 签名还在」且「回归签名 / 核离散
地板 > 3」，否则就是判据本身失效而不是代码回归。

### 7.4 Haberman-Sayre 爬流球：两把尺子 × 两个分辨率

夹具 = **封闭管零净通量**（HS 原题的远场静止条件），不是「体力驱动绕球」：
轴向体力由控制器实时调节，使远场截面环加权通量回到 0。控制器用**圆管解析
增益 `R²/(8ν)`**（第一版写成倒数 `8ν/R²` ⇒ 增益 4 量级、当场发散），割线
迭代，幅值上限 `0.2U/gain`。判据前置 = 远场截面通量 `U_far/U` 必须回到零
（不是假设，是读数）。参考解 `D_HS = 6πμaU·K(λ)`，
`K(λ)=1/(1−2.104λ+2.093λ³−0.348λ⁵)`，λ=a/R、R=nr·dx，纯格子单位
（dx=dt=1，ρ=1 ⇒ μ=ν）。

| 腿 | nr×nz | a | λ | Re | ν_lu | D_ibm | D_tot | D_HS | D_ibm/D_HS | D_tot/D_HS | D_tot/D_ibm | U_far/U | slip med/max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 粗（CI 慢道） | 20×400 | 4.0 | 0.200 | 0.080 | 0.1 | 1.774854e-02 | 1.496949e-02 | 1.265426e-02 | **1.4026** | **1.1830** | 0.8434 | +0.00246 | 0.0192 / 0.0451 |
| 细（报表腿） | 40×800 | 8.0 | 0.200 | 0.080 | 0.2 | 6.666661e-02 | 6.362727e-02 | 5.061705e-02 | **1.3171** | **1.2570** | **0.9544** | +0.00002 | 0.0612 / 0.0712 |

（本表 = **末段窗修正后**的复跑读数。首版把一枚按 `len(d_ibm)` 算的窗套到
`d_mem` 上，细腿 D_tot 被平均在整个测量窗的前 3/4 → 旧读 1.2629/0.9586 已作废，
机理与门见 §7.5③；粗腿几乎不动（1.1827→1.1830），因为它的两条历史窗恰好在
同一平台区。判据带的结论未被这次修正改变。）

两把尺子是**独立**的：`D_ibm` = 标记级（环加权标记力，即 IBM 自己声明的
受力）；`D_tot` = 种群级动量预算 `F_wall − F_drive`（MEM 只读后处理核
`wall_pair_probe()`，符号化壁抽取，F_wall = `2π·raw/dx`；生产步进内核零
接触）。20000 步窗内漂移 D_ibm 1.5e-04/2.3e-04、D_mem 1.2e-03/1.2e-03
（即读数已定常）。

**判读**：界面绝对分辨率翻倍（a=4/nr=20 → a=8/nr=40，λ 与 Re 固定）后
两把尺子的互证从 0.8434 收拢到 **0.9544**（互差 15.7 % → 4.6 %），过预测从
1.4026 回落到 **1.3171**——方向与 2D 圆柱（D=10 读 +77 %）和 3D 圆球（D=10
4.906 / D=16 4.432 vs Clift-Grace 2.58）同族：**φ4 扩散界面 + 粗格在
a≈4…8 是分辨率受限读数**。两把尺子**一同**停在 HS 之上（粗腿 +40 %/+18 %、
细腿 +32 %/+26 %）⇒ 差额不是「标记侧 vs 预算侧」的系统性分歧（那种分歧
不会随分辨率消失），而是界面离散本身；预算侧没有独立可调的接线错误信号。

**如实登记的相反读数**：归一化标记滑移在加密腿上**变大**（median
0.0192 → 0.0612，max 0.0451 → 0.0712）。它与 §2 记载的 3D「标记级滑移
异质」同一族（自响应 Σw²/(Σw)² 与局部标记密度决定的逐标记耦合质量，不是
全局分辨率的单调函数——a=8 腿的标记数随弧长翻倍、每个标记的代表面积也
变大）。两腿都在守卫门 `slip_med < 0.2` 内；**不**把这条写成结论，写成
观察 + 后续项。

CI 只跑便宜的 a=4 腿（`@pytest.mark.slow`，默认道 `-m 'not slow'` 不收集 ⇒
宣称「ax IBM 守卫通过」必须标明道次）；a=8 腿 nr=40×nz=800、20000 步，属
报表腿，判据台 `scripts/experiments/ax_ibm_hs_drag.py ladder --legs 4,8`。

### 7.5 本轮踩到的仪器级缺陷（写死，防复发）

1. **`ext_f` 布局**：ax 是 `[径向, 轴向, 未使用]`——`_ext_acc()` 硬编码第三
   分量为 0，把轴向驱动写进 `ext_f[2]` 会被**静默丢弃**（场不动、力恒零、
   没有任何警告）。夹具一律写 `ti.Vector([0.0, drive, 0.0])`。
2. **控制器增益的倒数**：`R²/(8ν)` 写成 `8ν/R²` 不报错，只表现为「步数越
   多越炸」；任何把物理量折成控制律的仪器，先单独验增益的量纲与量级。
3. **一枚窗套两条历史 = 前 3/4 当末段 / 空片当 NaN**：判据台把 `hydro_force`
   （每 `sample` 步）与 MEM 壁通量（每 `probe_every` 步）两条历史各自平均，却
   只按 `len(d_ibm)` 算一枚切片套给 `d_mem`。默认 `probe_every=200 < sample=1000`
   ⇒ `d_mem` 长 5 倍，那枚切片落在它的**前 3/4**（不是末段），两把尺子被平均在
   不同时间段；反方向（短腿）给出**空片** → `.mean()`=NaN 一路打印到报表。
   两种症状都不报错，且**漂移自检读的是另一枚（正确的）窗**，所以看着完全健康。
   处置 = 抽出纯函数 `tail_slices(n_ibm, n_mem)` 各按各的长度取末 1/4 + 少于 2 点
   响亮 `ValueError`；门 = `test_ax_ibm_ring_weight.py::test_hs_analysis_windows_are_per_ruler`
   （零 JIT，齿 = 「复用 d_ibm 起点」在 `n_mem≠n_ibm` 时必然落在自身尾窗之前）。
   ⇒ 规矩：**每把尺子的分析窗按自己的长度算；共用切片即缺陷**。
4. **控制台编码**：Windows 原生控制台是 GBK，判决台 print 里的 `⇒ ⟨⟩ −`
   之类码位直接 `UnicodeEncodeError`——**判据台必须一键可复现且不吃
   `PYTHONIOENCODING`**，打印文案一律 GBK 可编（本轮已把
   `ax_ibm_ring_weight_calibration.py` 的 predict 文案改成 ASCII 数学式）。
   **这条纪律本轮才真正被机器化**：先前归档的两条 HS 腿是在 UTF-8 stdout 下跑的
   （`_tmp/ax_ibm_hs_a*_long.log` 按 UTF-8 解码、而本会话 `sys.stdout.encoding`
   = gbk），于是 `ax_ibm_hs_drag.py` 里埋着两枚从未引爆的雷（远场行 `⇒`、
   `--steps` 的 `help` 串 `²`）——在普通控制台上这条腿会在**跑完 2 万步之后**才死。
   仪器 = `scripts/experiments/_gbk_print_scan.py`（**AST 口径**：只查真正进
   stdout 的字面量——`print()` 实参、argparse `help=`/`description=`/`epilog=`、
   `raise` 消息；docstring 不查，它们不打印）。现存两支 IBM 判据台 = 0 命中；
   短 sphere 腿 + `predict` 腿在 gbk 下实测 exit 0、日志按 GBK 解码。
5. **同进程 ~9 个求解器 = kernel launch access violation**（Taichi 1.7.4 +
   Windows，与 AGENTS 记载的「同进程装 20 个求解器的环境级编译错」同族）。
   处置 = ①环加权门独立成 `test_ax_ibm_ring_weight.py`（串行 runner 每模块
   一子进程）；②该模块内三腿共用一个 module-scope 求解器——合法因为
   `_ibm_clear_f` 每步清零 `f_ibm`、`set_markers` 整体替换标记，而铺撒/插值
   核一律按 `n_markers` 门控（历史标记行不会被读到）；③按仓规「失败模块
   先原样重跑一次再判定」——本轮有一次摘要打印后于退出段崩溃，原样重跑
   exit=0，判为环境级而非代码回归。


