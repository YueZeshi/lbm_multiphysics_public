# ax 固体标量（TS）门覆盖审计 — 850 mm 三层床 leg 2：哪道现成的门本可以抓到 ω→2，以及该补的那道门

> **勘误（，晚于本文件）**：本文件把 ω→2 / α 当作不稳定机制来审门覆盖，
> 但根因**不在固相链、不在 α**，而在 `_step_sources.py` 里 Phase-5 融合（`2c82c691`）
> 的「清 `G_comp` 与散播同趟」写-写竞态——流体臂与固相臂同时受害。**§1 的「没有任何
> 现成的门能看见它」这一结论仍然成立且更有力**（那道门要看的是 `ΣH ≡ r·S` 的不变量，
> 不是 ω 的上界）；本文件提议的新门形状需要相应改向。详见
> `docs/devlog//.md` 第 3 节。

> **任务**：task-12（owner chem-leg-scout）。**写范围**：仅本文件。
> **方法**：纯静态阅读 + 机械枚举 + 纯 math 计算。**未运行任何 Taichi / 求解器 / SimulationRunner / 测试**
> （AGENTS R07：机器被 task-14 的算例占用；R59：本文件**不代表任何道次为绿**，一个字都没跑）。
> **行号绑定** `develop@5a09c256`（`git rev-parse --short HEAD` → 5a09c256；`git branch --show-current` → develop）。
> **姊妹文件**：`tests/docs/experiments/ax_bed_850mm_leg2_solid_stability.md`（task-10，同一对象、逐项增益表与
> 齐一场不动点定理）。本文件只回答**门的问题**，不重述那份的推导。

---

## 0 一句话判决

**没有任何一道现成的门能在 leg 2 的参数点上观察到这次失稳**：全套 `tests/axisym|core|scalar` 里**执行得到**的
标量扩散率最大值对应 **ω = 1.990128**（`tests/axisym/test_ax_ts_gradient_energy_conservation.py:50`），而 leg 2
生产配置的**导出固体**扩散率给出 **ω = 1.9971216**；唯一把这两个生产值写进源码的门
（`tests/axisym/test_ax_conduction_analytic.py:126-129` 的 `PRODUCTION_D_LU`）**两腿都被 `pytest.xfail` 跳过**
（`:144-156`），它真正跑的那道只断言**下界** `d_lu > 1.111e-5`（`:242-245`）——那是"τ>0.5"的地板，**不是精度上界**。
同时：commit `8693812e` 的"位级 A/B 5/5 全等"经复核**声明属实且仍然是空命题**——它的夹具走 **CONSTANT 分支**
（`scripts/experiments/ax_bitwise_ab.py:82` 传 `set_solid_thermal_diff(3.4e-7)`），而那次改动只碰 **DERIVED 分支**
（`src/LBM/LBM_ax/_step_sources.py:594` `_solid_diffusivity` 的 `rhos/solid`）。**覆盖缺口 = 生产用它、套件不跑它。**

---

## 1 口径与分母（R62：门必须自证读到了东西）

三步机械枚举，全部可复现（§7 给命令）：

| 层 | 计数 | 怎么数出来的 |
|---|---|---|
| 三个测试目录的文件数（分母Ⅰ） | **224** | `git ls-files tests/axisym tests/core tests/scalar` |
| 触碰 ax 标量时间积分入口的文件（分母Ⅱ） | **35** | `git grep -l -E "set_solid_thermal_diff\|set_fluid_thermal_diff\|TS_diff_model\|TF_diff_model\|set_initial_temperature\|init_scalar_g_from_S"` 于同三目录 |
| 带**字面量**扩散率实参的调用点 | **44**（分布在 30 个文件） | 正则 `set_(fluid\|solid)_thermal_diff\(\s*([0-9]…)` 逐行解析 |
| 模块级 `D_LU` 常量 | **7** | 正则 `D_LU\w*\s*=` 逐行 |
| 传**物理 α**（非 d_lu）的调用点 | **4** | 同上，值 < 1e-4 |
| **本审计实际打开读过的门文件** | **≈20** | 见 §2 表的出处列 + §3 候选表（每个都给了 file:line） |

**四舍五入出去的部分要说清**：以变量传 d_lu 的夹具（如 `tests/axisym/test_ax_scalar_closure_operator.py:47` 的
`D_LU = 1.36e-3`）不被上面那条正则捕获，我是**逐个人工读**出来的；因此 §2 的分布表是"字面量 44 点 + 常量 7 点 +
人工读到的 5 个变量参数夹具"的并集，**不是**全部夹具。这是本审计的分母口径，不是全部。

（R72：上面的计数是 **5a09c256 当次枚举的读数**，不是"现状"；重数命令在 §7，任何人在别的树上跑都会得到自己的数。）

---

## 2 现成夹具/门的 ω 分布（ω = 1/(3·d_lu+0.5)）

| 夹具或门 | d_lu | τ | ω | 会执行吗 |
|---|---|---|---|---|
| `tests/axisym/test_ax_ts_gradient_energy_conservation.py:50`（`:100`/`:247` 同一值） | 8.2672e-4 | 0.502480 | **1.990128** | 会（slow 道） |
| `tests/scalar/test_scalar_tau_floor.py:63` | 1.0e-3 | 0.503000 | 1.988072 | 会（2D） |
| `tests/axisym/test_ax_scalar_closure_operator.py:47`（人工读） | 1.36e-3 | 0.504080 | 1.983813 | 会 |
| `scripts/experiments/ax_bitwise_ab.py:82`（`8693812e` 用的位级 A/B） | 6.8e-4 | 0.502040 | 1.991874 | 会（手动脚本，非套件） |
| `tests/core/test_lbm3d_audit_regressions.py:34`（3D） | 3.0e-3 | 0.509000 | 1.964637 | 会 |
| `tests/axisym/test_ax_axis_link_budget.py:17`（`D_LU = 0.10`） | 0.10 | 0.800000 | 1.250000 | 会 |
| `tests/axisym/test_ax_wall_dirichlet_max_principle.py:66` | 0.20 | 1.100000 | 0.909091 | 会 |
| `tests/axisym/test_ax_config_path.py:181` | 0.40 | 1.700000 | 0.588235 | 会 |
| `tests/axisym/test_ax_conduction_analytic.py:127`（`PRODUCTION_D_LU["688K_leg"]`） | 8.2672e-4 | 0.502480 | 1.990129 | **不会**（`pytest.xfail`） |
| `tests/axisym/test_ax_conduction_analytic.py:128`（`PRODUCTION_D_LU["879K_leg"]`） | 2.4802e-4 | 0.500744 | **1.997029** | **不会**（`pytest.xfail`） |
| **leg 2 生产** `configs/ax_bed_850mm_thermal.yaml` 石英（derived） | 2.402150e-4 | 0.500721 | **1.9971216** | **无任何门** |
| **leg 2 生产** 同上 生物质（derived） | 5.284731e-4 | 0.501586 | 1.993680 | **无任何门** |

**读法**：ω 随 d_lu **变小**而升（τ = 3d+0.5）。所以"离 2 最近"= "d_lu 最小"。执行得到的门里最小的 d_lu 是
`8.2672e-4`（ω = 1.990128），生产是 `2.402150e-4` ——**套件离失稳区间的最近距离是 d_lu 差 3.44×**、ω 差
6.99e-3。而且这个偏差方向是**系统性**的：夹具文档自己承认它**故意挑大 d_lu 来压过 f32 消去地板**
（`tests/axisym/test_ax_scalar_closure_operator.py:13-18`："the audit is run at d_lu = 5e-3 (4x the production
value)"）⇒ **夹具的参数选择与失稳区间反相关**，不是偶然漏掉。
（生产导出值出处：`configs/ax_bed_850mm_thermal.yaml:284-293` 声明 `thermalDiff: {type: derived}`；
`src/LBM/LBM_ax/_step_sources.py:594` `_solid_diffusivity`；`α = k/(ρ_matrix·cp)`，ρ_matrix = 110/0.05 = 2200、
k = 0.25、cp = 2400、DT = 2.62808e-4 s、DX = 2.276e-4 m。）

---

## 3 候选门逐个审计：为什么都抓不到

| # | 候选门 | 出处（绑 5a09c256） | 为什么它**不能**变红 |
|---|---|---|---|
| G-A | 唯一的**解析-精度**门 | `tests/axisym/test_ax_conduction_analytic.py`：`PRODUCTION_D_LU` `:126-129`、`ω*` 窗口自述 `:150-155`、`rms < 0.06` 断言 `:226`、下界断言 `:242-245` | ① 两腿都先 `pytest.xfail`：解析窗口需要 `steps = 0.1·48²/d_lu = 230.4/d_lu` = 278 690（688 K）/ 928 962（879 K）步，而 `PRODUCTION_STEP_BUDGET = 20000`（`:144-156`）⇒ `:226` 的 6 % 断言**从不执行**；② 真正在跑的 `test_production_lattice_diffusivities_are_inside_the_derived_bound` 只断言 `d_lu > floor`，floor = `(1/OMEGA_SCALAR_MAX − 0.5)/3` = 1.111e-5（同式另见 `tests/axisym/test_ax_setter_contract.py:127` `D_LU_FLOOR`）⇒ **只有下界、没有上界**，ω = 1.9971216 完全合法。它自述知道的 ω* ∈ (1.99013, 1.99703) **没有任何断言站在上沿**。 |
| G-B | 位级 A/B（`8693812e` 用） | `scripts/experiments/ax_bitwise_ab.py`：`dx=dt=5e-4` `:68`、`set_fluid_thermal_diff(1e-4)` `:81`、**`set_solid_thermal_diff(3.4e-7)` `:82`**、`solid.fill(0.6)` `:83`、`rhos.fill(240.0)` `:84` | 夹具的**固体**扩散率是常量 ⇒ `TS_diff_model != DERIVED` ⇒ `_solid_diffusivity` 的导出分支**不被执行**。两棵树在这个分支上的差别对 SHA256 不可见（哈希只覆盖被执行的路径）。**这是本审计最重要的单点**：那次交付的"5/5 全等"是关于该改动的**空命题**（§4）。 |
| G-C | 能量/守恒族门 | `tests/axisym/test_ax_ts_gradient_energy_conservation.py`、`tests/axisym/test_ax_strict_multiphysics_conservation.py`、`tests/axisym/strict/test_guo2009_species_transport_conservation.py` | 它们闭的是**能量/梯度预算**，不是"齐一场保持齐一"；且夹具 ω ≤ 1.990128。齐一场是精确不动点（task-10 §5），源项在 ΔT=0 时 ≈0 ⇒ 这类门在**没有扰动源**时天然绿，即使 ω 再靠近 2。 |
| G-D | 子步数/告警族 | `tests/axisym/test_ax_substep_count_cache.py`、`src/LBM/LBM_ax/_io.py:2730-2785`、`_warn_scalar_closure_cfl` | leg 2 三家族 **m ≡ 1**（`m = max(1, ceil(4·d_lu))`，4·d_lu ≤ 2.114e-3 ⇒ `m_max = 1`，`src/LBM/LBM_ax/_io.py:2780`）⇒ 该门只断言"m 没变"，而 `step_radial_substeps` 的循环体从不执行（同文件 `:2859-2866` 自述 no-op）。 |
| G-E | 流场 ω 门 | `tests/axisym/test_ax_bgk_omega_clamp.py`、`test_ax_bgk_omega_bound_advisory.py:40`、`test_ax_scalar_omega_cap_removed.py` | 前两者是**流场** ν→ω 的 AST/量测门，与标量 `D_lu→ω` 无交集；`test_ax_scalar_omega_cap_removed.py` 是**删掉标量 ω 帽**的回归门——取向相反：任何"把 ω 夹住"的修法都会先撞它。（登记，供裁决。） |
| G-F | 手工台账（leg-2 C5） | `scripts/experiments/ax_bed_850mm_leg2_check.py`（task-6）、`tests/docs/experiments/ax_bed_850mm_leg2_plan.md:186-247` C5 | 它是**产物侧**、手动跑、容差 40 %（C5 的解析终点是一阶径向后向差分 ~±30 %）。失稳在前 200 步的相对失配量级在 1e-3 以下 ⇒ 40 % 容差**结构性**看不见它。 |

**结论**：唯一把生产 d_lu 写进源码的门 G-A **被自己的步数预算 xfail 掉**，唯一"位级"证明 G-B **不执行被改的分支**，
其余四道测的是别的东西。缺的不是"更严的容差"，而是**一道在导出分支上、在 ω→2 附近、能打印出收缩率的门**。

---

## 4 R70 活性复核：`8693812e` 的 5/5 位级 A/B（在 5a09c256 上重查）

`8693812e` 的提交正文自述：**"门：位级 A/B 5/5 SHA256 与改前全等（改动只在 DERIVED 分支，夹具走 CONSTANT）"**。

- 改动位置：`src/LBM/LBM_ax/_step_sources.py:594` `_solid_diffusivity` —— `D = k/(cp_s·max(rhos,EPS))`
  → `rhos_matrix = rhos/max(solid,EPS); D = k/(cp_s·max(rhos_matrix,EPS))`。**只在 DERIVED 分支内。**
- 夹具：`scripts/experiments/ax_bitwise_ab.py:82` 传的是**字面常量** `3.4e-7`（`_case` `:65-120`，`dx=dt=5e-4`
  `:68`）⇒ 走 CONSTANT 分支，`_solid_diffusivity` 不被调用。
- **判定：声明属实**（夹具确实走 CONSTANT），**且这正是缺口**：位级 A/B 在同一分支上比较两棵树，只能否定
  "被执行的路径改变了输出"。对"只改不执行分支"的改动，**它必然全等，与改动对错无关**。这正是 R63/R70 说的
  "绿腿可能从未执行被测对象"。
- **导出分支的活性盘点**（本次机械枚举 + 人工读）：
  - 声明固体导出 **31 个入库 config**（含 `configs/ax_bed_850mm_thermal.yaml`、`configs/ax_bed_850mm_pyrolysis.yaml`、
    `configs/studies/jet_bed_ax_leg2.yaml`、`configs/studies/jet_bed_case1_ramp.yaml`、`wood_sphere_ax_*`、
    `park_macro_ax_m3_*_p7fam`、`ax688_long_derivedk` 等；全集见 §7 命令）。
  - **加载器入口唯一**：`src/LBM/config/_config_loader.py:1381` `lb.set_solid_thermal_diff_derived()`
    → 实现 `src/LBM/common/_shared_io.py:1098`；模型标志 `TS_diff_model == THERMAL_DIFF_MODEL.DERIVED`
    （`src/LBM/LBM_ax/_io.py:2330`、`:3388`、`:3462`）；常量入口 `set_solid_thermal_diff`
    （`src/LBM/LBM_ax/_io.py:3281-3284`）。
  - **测试里的调用点只有 3 处**：`tests/axisym/test_ax_fluid_diffusivity_parity.py:301`、`:323`（**宿主侧**参考态
    求值 `_reference_runtime_dlu()` / `_scalar_substep_counts()` / `_warn_scalar_closure_cfl()`，**不 step**）、
    `tests/core/test_static_audit_fixes.py:50`（把 setter 打桩成 `_noop` 的静态夹具）。
  - 该文件里**真正 step 的** parity 腿（`test_derived_matches_constant_inside_cfl_window` `:159-167` 等）切换的是
    **FLUID** 导出（`_build(..., derived=True)` → `:99` `set_fluid_thermal_diff_derived()`），其**固体始终是常量**
    （`:89` `set_solid_thermal_diff(2e-7)`）。
  ⇒ **固体导出分支：零条带 step 的活腿；只有宿主侧参考态门 + 一个静态桩。** 生产 leg 2 / leg 3 用的正是它。

---

## 5 提议的门：`tests/axisym/test_ax_ts_derived_omega_invariant.py`

**要闭的不变量**（三臂，各自独立可失败）：

**臂 A — 导出↔常量等价（直接抓 `8693812e` 那类缺陷）**
夹具：ax、`nr=17, nz=32, dx=dt=1`（沿用 `tests/axisym/test_ax_fluid_diffusivity_parity.py::_build` 的规模约定），
居中 solid 板，`rhos = ρ_matrix`（2200 石英等价）、`solid = 1.0`、`cp = 2400`、`k = 0.25`、`Trange [280,1300]`、
`TS_S = 1.960784e-2`（300 K）全场齐一，源项全关（`exchangeCoef=0`、辐射 off、板面 `zeroGradient`/`none`）。
不变量：**`_reference_runtime_dlu()["TS"]` 必须等于同 α 的常量腿**：
`set_solid_thermal_diff_derived()` vs `set_solid_thermal_diff(α_const)`，`α_const = k/(ρ_matrix·cp)`。
容差：`rel ≤ 1e-9`（纯代数恒等式，只受 f64 表达限制；`tests/axisym/test_ax_fluid_diffusivity_parity.py:273` 已用同一
量级 `rel=1e-9` 对 FLUID 腿断言，本次只是把同一把尺移到 SOLID）。
**负控（必须变红）**：把夹具的 `rhos` 字段改成**表观密度** `110`（= 110/0.05，即 `8693812e` 之前的输入）而
`_solid_diffusivity` 仍按 `rhos/solid` 解释 ⇒ 比值 = 1/solid = **20×**（石英）⇒ 该臂必须红，且打印这个 20×。
这条负控把"改前代码"复现成一个**语义**对照，不依赖回滚源码。

**臂 B — ω 附近的收缩率（把 lead 的假设变成可证伪的读数）**
夹具：同臂 A，但 `d_lu` 取**生产导出值** `2.402150e-4`（⇒ τ = 0.500721、**ω = 1.9971216**），
并按 R24 的仿射映射给 300 K 一个**明确的 ghost 扰动**：对 5 个槽按棋盘号 ±δ（取 δ = 1e-6·r，f32 可分辨且
远高于 1.19e-7 的 eps）。
读数（**必须打印**）：每步的偏差振幅 `A_n = max_i |ΣH_i − r_i·S_i|`，以及 `A_n/A_{n-1}` 的线性拟合斜率，
**与解析预期 `|1−ω| = 0.9971216` 并排打印**。
断言与地板论证（R32/R63）：`fit_ratio ≤ 1.0 + 1e-6`。地板 = 单步 f32 量化 × 步数：`N·eps_f32 = 2000×1.19e-7
= 2.4e-4`（偏差量的绝对地板）；**失稳签名**与之相差极大——若出现 ω>2 型放大，增长因子 ≥ `2ω−1 = 2.994`/步，
10 步即 `5.4e4` 倍 ⇒ **容差 1e-6 相对量级高于地板、低于信号 ~10 个数量级**（这正是 R32 要的两侧余量）。
**负控（必须变红）**：`τ` 蓝图里不可造 ω>2（τ = 3d+0.5 ≥ 0.5 ⇒ ω ≤ 2），所以负控**不能**用 d_lu 造；
改用**人为把 rescale 变成非幂等**的语义对照——即在夹具里把 `TS_S` 每步强制乘 `1+1e-5`（模拟 B4b
"无账创建/销毁"，`src/LBM/LBM_ax/_step_sources.py:1048-1062` 自述的 self-confirming 通道）⇒ 该臂必须红。
这条负控同时验证"为什么 B4b 值得一道断言"。

**臂 C — `ΣH == r·S` 断言（代码自己点名欠的那道门）**
`src/LBM/LBM_ax/_step_sources.py:1048-1062` 逐字写着该 rescale "creates or destroys solid energy with no
account … SELF-CONFIRMING … an ASSERTION is the right end state. Making it loud is owed."
断言：健康步上**每个 solid 胞** `|scale_g − 1| ≤ 1e-6`（`:1063-1067`），并把**触发胞数与最大偏差**打印出来；
`sum_h ≤ EPS` 的跳过胞（`:1065`）单独计数并打印（那是冷异常/死胞的诊断量，见 task-10 §8-①）。
**负控**：把 `TS_S` 在 init 之后、第一步之前手工偏置 +1e-3（不进分布）⇒ 该臂必须红并点名该胞。

**为什么印这几个量：失败签名 → 门读数**（签名来自 task-9 regression 与 E4 实测，；门的职责是让
这三个数字**在命名空间中可见**）：

| 实测失败签名（leg-2 生产点） | 门必须打印的量 | 健康夹具上的值 | 失稳跑上的值 |
|---|---|---|---|
| 流体臂 **step 1** `scale_g_max = 4.93` —— rescale 在**绑定** | `max\|scale_g − 1\|`（TF 臂） | ≤ 1e-6 | 3.93 |
| 固体臂 `if sum_h > EPS` 在 **step 2 跳过 1600 / 10098** 胞 | solid 胞中 `sum_h ≤ EPS` 的**计数** | **0** | 1600 |
| 同上，**step 10 跳过 4728 / 10098** 胞 | 同一计数（每步打印） | 0 | 4728 |

**道次与位置**：新增 `tests/axisym/test_ax_ts_derived_omega_invariant.py`，`pytestmark = pytest.mark.slow`
（与全 ax 标量族一致；**默认快道会 deselected 它**，R58 ⇒ 必须在 `make test-slow` 里点名跑，且报告里写
"slow 道 + 收集数/通过数 + 树名"，R59）。
**门槛来源（R63）**：精度判据不是新发明的数字，直接取现成标定仪器的读数——
`scripts/experiments/measure_scalar_omega_bound.py`（`NZ = 25` ⇒ L=24、Fo=0.1、**轨迹采样取最坏** RMS，
文档头 `:1-40` 自述它替代了拟合的 `OMEGA_SCALAR_MAX = 1.95`，改用导出界 `1/TAU_MIN ≈ 1.9996`，并明确
"that leaves the ACCURACY edge" 为待测对象）。`test_ax_conduction_analytic.py:150-155` 引用它的结果：
`d_lu=8.2672e-4` 读 **0.05993**（PASS，余量 0.1 %）、`d_lu=2.4802e-4` 读 **0.06037**（FAIL）
⇒ ω* ∈ (1.99013, 1.99703)。**注意它是 script 不是门**：没有道次收集它，这正是"覆盖缺口"的另一半——
仪器在，门不在。
**为什么放 `tests/axisym/`**：对象是 ax 导出固体扩散率，不是几何/工具；同目录已有一个宿主侧同类门
（`test_ax_fluid_diffusivity_parity.py`），可复用其 `_build` 与 `_reference_runtime_dlu` 口径。

**可选加强（供裁决，不在本文件执行）**：给 `test_ax_conduction_analytic.py:242-245` 的"只查下界"补一条
**精度上界**断言：`ω ≤ 1.99703`（该文件 `:150-155` 自述的实测 ω* 上沿）或等价的 `d_lu ≥ PRODUCTION_D_LU["879K_leg"]`，
并在超界时响亮失败并指路本文件。注意这会与 `test_ax_scalar_omega_cap_removed.py` 的"禁止加帽"取向**表面冲突**：
本提议加的是**精度区间检查**（在 physics 之上），不是 kernel 内的钳位，两者可并存——需要 owner 裁决口径。

---

## 6 未做声明与局限（R59/R72）

- **没有跑任何测试/求解器**：本文件所有 ω/d_lu 都是**静态**从源码字面量与配置算出来的（§7 的命令可复核）。
  因此**不得**被引用为"某门通过/失败"的证据；它只证明**门的覆盖面**。
- 分母口径见 §1：字面量 44 点 + 常量 7 点 + 人工读到的变量参数夹具 5 个；**不是**全部 224 个文件的穷举。
- 未读实现体的环节：`_scalar_dlu_table()` / `_min_solid_density()` 的内部（task-10 §10 已登记同一空白）；
  本文件的 `ω` 由 `D = k/(cp_s·max(rhos/solid,EPS))` 与 `DT/DX²` 复算，不依赖它们。
- 行号全部绑 `5a09c256`；跨合并/跨树引用前须重新核对（R72）。

---

## 7 复现（纯静态，无求解器）

```powershell
$env:PYTHONIOENCODING='utf-8'; cd D:\sylvain\projets\lbm_multiphysics
git rev-parse --short HEAD                      # 期望 5a09c256（行号绑定）

# 分母Ⅰ/Ⅱ
(git ls-files tests/axisym tests/core tests/scalar | Measure-Object).Count        # 224
git grep -l -E "set_solid_thermal_diff|set_fluid_thermal_diff|TS_diff_model|TF_diff_model|set_initial_temperature|init_scalar_g_from_S" -- tests/axisym tests/core tests/scalar | Measure-Object

# 全部字面量扩散率实参 -> d_lu/tau/omega（本篇 §2 表由它产出）
$code = @'
import re, subprocess
pat = re.compile(r"set_(fluid|solid)_thermal_diff\s*\(\s*([0-9][0-9.eE+-]*)\s*\)")
for f in subprocess.run(["git","ls-files","tests/axisym","tests/core","tests/scalar"],capture_output=True,text=True,encoding="utf-8").stdout.split():
    for i,l in enumerate(open(f,encoding="utf-8").read().splitlines()):
        m=pat.search(l)
        if m and float(m.group(2))>=1e-4:
            v=float(m.group(2)); print(f"{f}:{i+1} {m.group(1)} d_lu={v} tau={3*v+0.5} omega={1/(3*v+0.5)}")
'@
$code | .venv/Scripts/python.exe -

# 生产导出 ω（不 import 仓库，纯 math）
.venv/Scripts/python.exe -c "DX=2.276e-4;DT=2.62808e-4;K=0.25;CP=2400.0
for tag,rho,sol in (('quartz',110.0,0.05),('biomass',600.0,0.60)):
    a=K/((rho/sol)*CP); d=a*DT/DX**2; print(tag,'alpha',a,'d_lu',d,'tau',3*d+0.5,'omega',1/(3*d+0.5))"

# 8693812e 的改动位置与夹具分支
git show --stat 8693812e
git grep -n "rhos_matrix" -- src/LBM/LBM_ax/_step_sources.py
git grep -n "set_solid_thermal_diff" -- scripts/experiments/ax_bitwise_ab.py

# 声明固体导出的入库 config（应有 31 个）
.venv/Scripts/python.exe -c "import subprocess,yaml
n=0
for f in subprocess.run(['git','ls-files','configs'],capture_output=True,text=True,encoding='utf-8').stdout.split():
    try: d=yaml.safe_load(open(f,encoding='utf-8'))
    except Exception: continue
    if not isinstance(d,dict): continue
    b=d.get('thermalPropertiesSolid')
    if isinstance(b,dict) and isinstance(b.get('thermalDiff'),dict) and str(b['thermalDiff'].get('type','')).lower()=='derived':
        n+=1; print(n,f)"
```

**关键 file:line（绑 5a09c256）**：`src/LBM/LBM_ax/_step_sources.py:594`（`_solid_diffusivity`）、`:1048-1062`
（B4b 自述）、`:1063-1067`（rescale）、`:166-168`（碰撞 Σ 形式）、`:1147`/`:1152`/`:1160-1164`（径向 F_des 记账与夹钳）；
`src/LBM/LBM_ax/_io.py:2330`/`:3388`/`:3462`（`TS_diff_model == DERIVED`）、`:2730-2785`（m = max(1,ceil(4·d_lu))）、
`:3281-3284`（常量 setter）、`:2859-2866`（substep no-op）；`src/LBM/common/_shared_io.py:1098`（导出 setter）；
`src/LBM/config/_config_loader.py:1381`（唯一加载入口）；`scripts/experiments/ax_bitwise_ab.py:68/81/82/83/84`；
`tests/axisym/test_ax_conduction_analytic.py:126-129/144-156/226/242-245`；
`tests/axisym/test_ax_ts_gradient_energy_conservation.py:50/100/247`；
`tests/axisym/test_ax_fluid_diffusivity_parity.py:89/99/301/323`；
`tests/axisym/test_ax_setter_contract.py:127`；`tests/axisym/test_ax_scalar_closure_operator.py:13-18/47`。
