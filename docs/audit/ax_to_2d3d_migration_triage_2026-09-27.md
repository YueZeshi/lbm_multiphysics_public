# ax → 2D/3D 结论迁移分诊表（）

分支：`feat/2d3d-hygiene-audit`。四项提交 = `26ea7dc7`(#5) `4c718caa`(#6)
`f37e8804`(#7) `38f5b9b3`(docs+tests)，基线 `7edcde7d`；随后并入
`gitee/develop@775f395c`（15 提交，含 yaml 单位制 SI 迁移与 ax A22 阻力两条工作线）
⇒ 合并树 `871e8af2`，**全部读数在合并树上复验通过**（见 §7）。
方法：把近期在 LBM_ax / LBM3D 审计里定案的结论逐条拿到 LBM2D、LBM3D 里
**先判机理是否通用，再决定迁移或明确拒绝**。判据不是「ax 改了所以别处也该改」，
而是「这个缺陷的成因里有没有 `G=r·f`、`r=0` 轴线、`r_face=i·dx` 面半径、
D2Q5 各向异性这些 ax 几何构件」——有则拒绝并写明理由，没有则迁移并给位级证据。

三项迁移全部带**判决探针**（`scripts/experiments/`，纳入版本控制）+
**回归测试**（`tests/`），且证明**当前 227 个跟踪 config 无一可触达**改变后的
行为路径 ⇒ 归档数字零位移。最后一节登记本轮顺带发现但**未修**的既有缺陷。

## 1. 已迁移

| # | ax/3D 结论出处 | 2D/3D 里的同一缺陷 | 修复形态 | 位级中性装置 |
|---|---|---|---|---|
| 5 | LBM3D 复核审计 **H1**（`docs/audit/LBM3D_AUDIT_REFIX.md` §2.2，原始条目在 `LBM3D_FIELD_SOLVER_AUDIT.md`） | `LBM2D/_chemical.py` 的 `class Specie(ScalarField, SpecieMixin)`：MRO 让**无模型**的 `ScalarField.diff_coefficient` 遮蔽 `SpecieMixin` 的版本 ⇒ 任何非 CONSTANT 物种扩散模型被静默丢弃 | 基序改为 `(SpecieMixin, ScalarField)`，与 3D 同序 | 无旗标；CONSTANT 腿解析结果逐位不变（探针表第 1/4 行） |
| 6 | LBM3D 复核审计 **H3**（同文件 §6.2；`mrt_collide_D3Q7` 通量矩改读局部 `1/tau`） | `LBM2D/_collision.py` 的 `mrt_collide_D2Q5` 用 `_init_mrt_rates` 在**构造期按 f32 烤死**的 `s_mrt_q5[1..2]` 弛豫通量矩，忽略自己传进来的 `tau` 参数 ⇒ MRT 下 PRANDTL/DERIVED/SCHMIDT 全被一个初值替代 | 新增编译期形参 `local_flux_rate`；`ScalarField._mrt_local_flux_rate` 属性（**读而非存**）按模型决定 | CONSTANT 字段传 `False` → 继续走烤好的表；ax 两处调用点显式钉 `False` |
| 7 | ax 的「一个键两个存储」静默降级族（台账 A4/A8/A9 同族） | `shapeFactor` 有两处同名存储：setter 写 `TS.shapeFactor`（只被 `LBM2D/_thermal.py:conductivity` 读），而气固换热乘的是求解器级孪生 `self.shapeFactor`——**全仓无写者** ⇒ 2D 上恒 ×1.0；ax 上 `TS_shapeFactor` 从未初始化 ⇒ 一旦接线就是把物理乘 0 | 删两处死孪生（2D/3D/ax 共三处分配 + 2D 两条换热乘式）；`SharedIOMixin.set_solid_shape_factor` 对 3D/ax 由「收下不用」改 `NotImplementedError`，LBM2D 保留 override | 乘 1.0 的移除经双树 `git archive` 摘要 A/B 证明位级中性（见 §4） |

### 1.5 三项的共同形状

三条都是同一个仓库红线（「配置键写了不生效」）的不同投影：

- #5：模型开关被**属性解析顺序**吃掉——最隐蔽的一种，因为 `Specie` 确实「有」
  `diff_coefficient`，只是解析到了错的那一个。
- #6：模型开关被**求值时机**吃掉——率集在 `__init__` 烤死，之后 setter 怎么写都不影响 MRT，
  而 BGK 每条腿都读局部 `tau(i)`，所以症状只在 MRT 下出现。
- #7：模型开关被**存储身份**吃掉——名字相同、字段不同，写者只覆盖其中一个。

⇒ 迁移时的通用探针问题（下次审计可直接复用）：
「这个 setter 写的名字，被哪个 kernel 读？读的那个是不是同一个对象？」
「这个模型开关在 BGK 路径生效、在 MRT 路径有没有对应读物？」
「同名属性在基类和子类/宿主上是否各有一份存储？」

## 2. 已拒绝迁移（ax 几何特有，2D/3D 无对应物）

| ax 结论 | 拒绝理由 |
|---|---|
| 面半径必须用 `r_face=i·dx` 而非索引 `i`（标量闭合 root-cause） | 成因是 `H=r_field·φ` 与径向面半径的**米/索引**混用；直角网格的流送与宏量不含任何 `r` 因子，也没有「面半径」这个量。 |
| 轴线 `r=0` 闭合（`_axis_readout_authoritative`、镜面轴面、轴格 4/3 读数） | 域内不存在 `r=0`；2D/3D 的宏量恢复是逐格 `Σf`，无 `1/r` 奇异。 |
| `G=r·f` 体积因子（任何把 G 类量换算成 LU 力/通量的式子都要 `/dx`） | ax 专有存储约定；2D/3D 没有带米制 `r` 的第二套分布。 |
| mode-20 逐链接面通量闭合 + 径向 FV 子循环（`d_lu ≲ 1/4` 窗口） | 2D/3D 的扩散由 BGK/MRT 松弛本身给出，不做「每步把面通量强制为 Φ」的显式 FV 替换 ⇒ 该 CFL 窗口概念不成立。对应位置上的既有约定是 2D 标量 ω 下限 `TAU_SCALAR_MIN`（D_lu 地板 4.2735e-3，已在 `_scalarField.py` 注释里定案并带 `RuntimeWarning`）。 |
| 「raise 腿必须配同族 accept 腿」 | 已在 hygiene 分支自身的 thermal IC 守卫上落实（`test_ax_format_hygiene.py` 的 `{TF,TS}` 接受腿），非 2D/3D 缺陷；本轮把它当作写新守卫的纪律沿用。 |

## 3. 已扫描并确认为空：§17.4 `ti.static` 块作用域吞值

ax 的「`ti.static` 块内 `x = ti.static(...)` 遮蔽外层变量、块尾丢弃、无报错」
（基准报告 §17.4）在 2D/3D 是否是潜伏缺陷？答案：**当前不是**。

- 工具：`scripts/experiments/scan_static_if_shadowing.py`（AST 谓词四条：
  裸名 `X = ti.static(...)` 存储 + 直接位于编译期条件块内 + `X` 在祖先帧已绑定 +
  `X` 在该块之后的兄弟语句里被 Load 且中途未重绑定）。
- 读数与阳性对照（工具可信度）：见 §4.4。对照用**修复前**的
  `_flow.py`（`git show 45aa86d7^`，即回绕 bug 那条真实历史）作为正样本夹具，
  所以「0 候选」是被证明过的空读数，不是一把找不出东西的尺子。
- 判定纪律：残留候选逐个读码人工裁决，而不是把谓词调到安静为止
  （ax 那次 96 处扫描 → 2 处真实的比例就是这么来的）。

## 4. 验证记录

> 道次必须标明：`pyproject.toml` 的 `addopts` 含 `-m 'not slow'`。
> `tests/scalar/test_lbm2d_scalar_model_resolution.py` 跑了**两条道次**
> （默认道 + `-m slow`），各自数字见 §4.5 的表。

复现命令（全部串行，JIT 环境变量 `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OPENBLAS_NUM_THREADS=1 TI_CPU_MULTI_THREAD=0`，解释器 `.venv/Scripts/python.exe`）：

```
python scripts/experiments/specie_diff_model_resolution_probe.py
python scripts/experiments/scalar_mrt_flux_rate_probe.py
python scripts/experiments/lbm2d_shape_factor_probe.py split|hash|refusal
python scripts/experiments/scan_static_if_shadowing.py
python scripts/experiments/scan_static_if_shadowing.py --self-check
python scripts/experiments/scan_config_model_coverage.py --list
python -m pytest tests/core/test_solid_shape_factor_scope.py -q
python -m pytest tests/scalar/test_lbm2d_scalar_model_resolution.py -q
python -m pytest tests/scalar/test_lbm2d_scalar_model_resolution.py -q -m slow
# 顺带的邻域复验（#7 保留的 2D 语义 / 新形参在 ax 侧可编译）
python -m pytest tests/core/test_static_audit_fixes.py tests/scalar/test_lbm2d_rosseland.py -q
python -m pytest tests/scalar/test_lbm2d_rosseland.py -q -m slow
python -m pytest tests/axisym/strict/test_ax_ab_mrt_moment_source.py \
    tests/axisym/strict/test_guo2009_mrt_bgk_limit.py -q -m "slow or not slow"
python scripts/audit_ax_cases.py --only park_open_paper_ax_mrt --steps 200
```

### 4.1 #5 物种模型解析（探针步骤 [2]）

夹具 `dx=0.001, dt=1e-5`（`dt/dx²=10`），2D 与 3D 各三条腿
（constant 1e-3 / Schmidt Sc=0.7 / 省略 diffusivity 用出厂 `diff=1e-5`）：
`diff_coefficient` 一律解析到 `common.SpecieMixin`，`D_lu` 与 `D_lu(tau)` 一致。
两处要点：

- Schmidt 腿 `_D_phys = 0.000e+00` 而 `D_lu = 1.4286e-02` ——  mixin 版本按
  `Sc` 与局部 ν 现算，不依赖 `_D_phys`，这正是修复前丢失的那一半。
  修复前解析值为 0，但 `tau` 的 ω=1.95 地板把它抬到 `D_lu = 4.2735e-03`
  ⇒ 可观测量是「最大扩散」而不是「不扩散」，而正确值 1.4286e-02 高于地板，
  所以这一腿是**真实的行为变化**（BGK 侧从地板值改为按 Sc 取值）。
- 省略 diffusivity 腿：解析值由 `0` 变为出厂 `diff=1e-5` ⇒ `D_lu = 1.0000e-04`，
  但 `D_lu(tau) = 4.2735e-03` —— 两个值**都**落在 2D 标量 ω=1.95 地板之下，
  所以这一腿的可观测量前后相同（= 地板），修的只是「记录在字段上的值对不对」。
  写在这里是为了不让它冒充一条行为修复；2D 标量地板是**既有文档化行为**
  （`_scalarField.py` 的 `TAU_SCALAR_MIN` 注释 + 越界 `RuntimeWarning`）。

### 4.2 #6 标量 MRT 通量率（探针步骤 [3] + 回归步骤 [9]/[10]）

`scalar_mrt_flux_rate_probe.py` 三条腿读数（`dx=dt=1e-3`，`dt/dx²=1000`，
每条腿都标定到 `D_lu=0.05`；TF/TS 的**陈旧烤表值 = 0.03**，即构造默认
`3e-5 m²/s`）：

| 腿 | 模型 | 局部率？ | kernel 里 D_lu | ω(局部) | ω(烤表 m1) | D_lu(烤表) |
|---|---|---|---|---|---|---|
| TF CONSTANT | CONSTANT | False | 0.05000 | 1.53846 | 1.53846 | 0.05000 |
| TF DERIVED | DERIVED | True | 0.05000 | 1.53846 | **1.69492** | **0.03000** |
| TF PRANDTL | PRANDTL | True | 0.05000 | 1.53846 | **1.69492** | **0.03000** |
| SP CONSTANT | CONSTANT | False | 0.05000 | 1.53846 | 1.53846 | 0.05000 |
| SP SCHMIDT | SCHMIDT | True | 0.05000 | 1.53846 | **0.00000** | **0.00000** |

最后一行是 H3 在 2D 最尖锐的形状：`set_specie_diff_Schmidt` 从不写 `_D_phys`
⇒ 烤表时 `_D_phys <= 0` 分支给出 **ω=0**，通量矩**完全不弛豫**（自由流送），
而不是「零扩散」。方差生长实测（64×3 周期、300 步、σ₀=4 格，
`D_meas = d(variance)/dstep / 2`）：

| 腿 | BGK | MRT 修复后 | MRT 修复前 | 后/BGK | 前/BGK |
|---|---|---|---|---|---|
| TF CONSTANT | 0.0503 | 0.0503 | 0.0503 | 1.0000 | 1.0000 |
| TF DERIVED | 0.0503 | 0.0503 | **0.0303** | 1.0000 | **0.6023** |
| TF PRANDTL | 0.0503 | 0.0503 | **0.0303** | 1.0000 | **0.6023** |
| SP CONSTANT | 0.0503 | 0.0503 | 0.0503 | 1.0000 | 1.0000 |
| SP SCHMIDT | 0.0503 | 0.0503 | **0.6604** | 1.0000 | **13.1417** |

⇒ 修复后 MRT 与 BGK 在**所有**腿上到 4 位一致（`fixed/BGK = 1.0000`），
且门 `0.9 < ratio < 1.1` 写在
`tests/scalar/test_lbm2d_scalar_model_resolution.py::test_mrt_reproduces_the_bgk_diffusion_of_a_state_dependent_model`
（slow 道，三条腿：TF DERIVED / TF PRANDTL / SP SCHMIDT）。
**ax 侧形参变更已实测可编译**：唯一走到 `mrt_collide_D2Q5` 的 ax 算例
`configs/park_open_paper_ax_mrt.yaml` 经 `scripts/audit_ax_cases.py --only … --steps 200`
→ **OK**（wall 117 s，|u|max=1.37e-02、ρ=0.980..1.000），即两处钉 `False`
的调用点接线正确、ax MRT 标量内核照常构建（途中那条
`Atomic add may lose precision: f32 <- f64` 是 `M5/invM5` 的既有告警，非本轮引入）。
这条同时兑现了 `docs/audit/CROSS_FORMAT_CONSISTENCY.md` §2.3 为 #5
预写的验收（「解析扩散方差增长对比 D=ν/Sc」）——**口径差异需说明**：本门比的是
MRT 对 BGK，BGK 侧的绝对正确性由探针的 `D_lu == expected` 列给出
（BGK 每条腿都精确到 0.0503），不是另立一支绝对方差门。

**CONSTANT 位级中性**（探针 `const` 段 + 回归
`test_constant_leg_keeps_the_baked_table_bit_identically`）：
把 CONSTANT 腿强制成 `local_flux_rate=True` 会**移动**它——
`max|Δfield| = 1.343e-08`、`rel = 1.545e-08`、场 SHA 由 `e5ac89b94cc4` 变到
`1126b37b1187`（SP 腿同：`7bd8fee303e8` → `491bcdd58fac`）。而自然解析
（`natural`）与强制 `False` **逐位相等**。⇒ `_mrt_local_flux_rate` 是
**位级复现装置**而非精度装置，这一条是本轮拒绝「像 3D 那样无条件切换」的直接证据。

### 4.3 #7 shapeFactor 作用域与位级中性（探针步骤 [4]–[6]）

**split 腿**（判决「谁真的读它」，两存储同名时代的核心问题）。夹具：均匀
TF/TS 场一步，比对 `factor=1.0` 与 `factor=0.5` 两个读数的比值：

| 读法 | factor=1.0 | factor=0.5 | 比值 |
|---|---|---|---|
| 分子传导项 = `TS.conductivity` 在 (4,3,0) | 2.000000e-01 | 1.000000e-01 | **0.5000** |
| 气固换热项 = 一步内 `mean(TS.S)` 抬升（`h_sav`） | 1.899898e-08 | 1.899898e-08 | **1.0000** |

⇒ 因子只作用于**传导**，与本仓自己的三处措辞一致（`docs/LBM_TOOLBOX_PLUGIN.en.md:202`、
loader 日志、字段注释的 "scales molecular part only"）。`set_solid_shape_factor(0.5)`
写进去的是 **`TS.shapeFactor`**（= 传导那半的唯一读者），而
`solver-level self.shapeFactor = <absent>` —— 曾经被换热乘的那份孪生存储已经不存在。
换热腿比值恰 1.0 就是「死孪生」的行为学证据：改配置里的因子，换热功率一毫不动。

**hash 腿**（位级中性，BGK + CONSTANT、8×6 周期、50 步，四场 SHA 前 16 位）：

| 腿 | TF | TS | rho | v |
|---|---|---|---|---|
| 默认（不调 setter） | `ed0e9ab905c98cb0` | `89c60a4a93462b82` | `c90489868a1a64a7` | `23e0d633afc8c9c5` |
| 显式 1.0 | 同上 | 同上 | 同上 | 同上 |
| 显式 0.5 | 同上 | 同上 | 同上 | 同上 |

**这条腿的证明力有限，必须写清**：0.5 腿逐位不变是**预期**而非发现——场均匀 ⇒
无梯度 ⇒ 无传导通量，唯一活着的读者在此刻乘什么都是 0；让因子可观测的是
`split` 腿的换热读数。真正的「删除死孪生不改轨迹」证据来自独立的
**双树 A/B**：同一支 `lbm2d_shape_factor_probe.py hash` 分别跑在
`git archive HEAD` 解出的隔离树（`_tmp/ab_head/`，仍带死孪生）与工作树上，
三腿 × 四场 SHA **逐位相同**（就是上表那一组哈希）。它判的是「少乘一次恒等于
1.0 的因子 + 少一次场读」是否为位级空操作 —— 答案是肯定的，因为在 2D 里那份
求解器级孪生从来没有写入者，恒为 1.0。
（两份日志在 gitignored 的 `_tmp/` 下，但**判决装置 = `scripts/experiments/` 里那支
探针**，任何树可原样重跑 —— 见 AGENTS「判决探针必须落在版本控制里」。）

**refusal 腿**（不静默降级）：`LBM3DSolver` 与 `LBM2DAxialSolver` 上
`set_solid_shape_factor(0.5)` 均抛 `NotImplementedError`，文案点名格式并指路
（"no kernel reads a solid shapeFactor in this format (only LBM2D applies it, to
solid thermal conductivity). Remove `thermalPropertiesSolid.shapeFactor` or run it
in LBM2D; the value would otherwise be accepted and never used."），且两棵树的
字段集合里 `shapeFactor` 存储**不存在**（`shapeFactor storage absent in the field
set`）⇒ 拒绝发生在写任何场之前。ax 侧原本更糟：`TS_shapeFactor` 从未初始化，
若被读到是 `0.0` 而非 `1.0`。

已确证的机制事实（读码，非测量）：

- 2D 的烤表是 **f32**：`arr = np.array([0.0, ω, ω, 1.0, 1.0], dtype=np.float32)`
  而 3D 的 `s_mrt_q7 = ti.field(ti.f64, shape=(7))`。这就是 3D 的 H3 修复可以
  无条件用局部 `1/tau`、而 2D 必须留 `_mrt_local_flux_rate` 旗标的全部原因：
  把 CONSTANT 字段从 f32 量化过的表改道到 f64 局部率，会移动轨迹
  （实测相对差 1.5e-08 / 50 步量级），而「移 1.0 因子」与「加零值算术」在
  f32+LLVM 下都不保证位级等价（AGENTS：生产内核零接触是硬约束；§30 合并复验
  23/23 DRIFTED）。
- 调用点清点（`grep -rn mrt_collide_D2Q5 src/LBM`）：2D 四处传字段自己的
  `_mrt_local_flux_rate`（`_step_sources.py:255`/`:402`、`_evolution.py:595`/`:715`
  = AB/AA × 物种/TF-TS 全覆盖），ax 两处传字面 `False`
  （`_flow.py:1452`、`_collision.py:182` 内 `mrt_collide_D2Q5_axial` 的调用；
  合并 `gitee/develop` 后前一处行号由 1365 位移，两侧在该文件内改动无重叠）。
  ax 的拒绝理由写在 `_collision.py` 注释里：该 `@ti.func` 与 2D 共享，
  而 ax 除 AB+BGK 外的组合按决策处于 WIP，不在本轮迁移内。

### 4.4 §17.4 扫描器（步骤 [7]）与它的阳性对照

```
python scripts/experiments/scan_static_if_shadowing.py            # 全包扫描
python scripts/experiments/scan_static_if_shadowing.py --self-check  # 尺子自检
```

- **全包**：`scanned 51 file(s) in LBM2D, LBM3D, LBM_ax, common` → **0 candidates**，
  exit 0。
- **「0」单独不值钱**，所以 `--self-check` 把正对照做进了脚本：用
  `git show 45aa86d7^:src/LBM/LBM_ax/_flow.py`（= §17.4 修复**之前**那棵树）
  取到临时目录后扫它，要求命中 `SELF_CHECK_EXPECT = 4`；再扫工作树的
  `LBM_ax/_flow.py`，要求 0。实测输出正是 4 → 0，且四条命中逐字对应基准报告
  记载的两处真遮蔽：
  | 变量 | 块位点 | 块后读到它的行 |
  |---|---|---|
  | `periodic_zmin` | 1769（块起 1768） | [1775, 1848] |
  | `periodic_zmax` | 1772（块起 1768） | [1777, 1850] |
  | `periodic_zmin` | 1842（块起 1841） | [1848] |
  | `periodic_zmax` | 1845（块起 1841） | [1850] |

  即「两个变量 × 两个循环各一处」。为什么是 4 而不是 2：修复前的形态把同一对
  谓词在两个流送循环里各写了一遍，扫描器按块位点报告（AX §17.4 的记载是循环 1
  先修、循环 2 后在 09-24 全仓审计里加固），所以判定级读数是 **4 个块位点 = 2 个变量**。
  这条自检同时是**防工具烂掉的门**：将来谁改这个谓词改到认不出原始 bug，
  全包那句「0 candidates」立即失去意义，而只有自检会红。
  （此前正对照放在 gitignored 的 `_tmp/sc_selfcheck/` 里，属 AGENTS 明令禁止的
  「判决证据不在版本控制」——已收进脚本。）

### 4.5 回归门与道次

| 步骤 | 命令 | 道次 | 读数 |
|---|---|---|---|
| [8] | `pytest tests/core/test_solid_shape_factor_scope.py -q` | 默认（`-m 'not slow'`） | **4 passed**（作用域契约：2D 写进 `TS.shapeFactor`；3D/ax 点名拒绝；拒绝发生在写场之前；`common/_thermal_base` 注释防「重新加回未读存储以凑平」） |
| [9] | `pytest tests/scalar/test_lbm2d_scalar_model_resolution.py -q` | 默认 | **8 passed, 4 deselected**（三条 #5 解析钉 + 三条旗标逐模型 + 无扩散模型字段保持烤表） |
| [10] | 同上 `-m slow` | slow | **4 passed, 8 deselected, 165.28 s**（`test_mrt_reproduces_the_bgk_diffusion_of_a_state_dependent_model[TF DERIVED\|TF PRANDTL\|SP SCHMIDT]` + `test_constant_leg_keeps_the_baked_table_bit_identically`） |
| [11] | `pytest tests/core/test_static_audit_fixes.py tests/scalar/test_lbm2d_rosseland.py -q` | 默认 | **19 passed, 7 deselected**（前者的桩类 `set_solid_shape_factor = _noop` 与新 mixin 方法共存无冲突；后者仍在的 `TS.shapeFactor` 存储被其 2D 测试直接写） |
| [12] | `pytest tests/scalar/test_lbm2d_rosseland.py -q -m slow` | slow | **7 passed, 30.60 s**（含 `test_shape_factor_scales_molecular_part_only`，shape_factor=0.5 只压分子项、辐射项相加——#7 保留的那半语义未被触动） |
| [13] | `pytest tests/axisym/strict/test_ax_ab_mrt_moment_source.py tests/axisym/strict/test_guo2009_mrt_bgk_limit.py -q -m "slow or not slow"` | 两道次合并 | **10 passed, 1 skipped**（skip = 既有的 ax 非 AB+BGK WIP 决策） |
| [14] | `python scripts/audit_ax_cases.py --only park_open_paper_ax_mrt --steps 200` | 独立进程（非 pytest） | **1/1 OK**，wall 117 s，`|u|max=1.37e-02`、`ρ=0.980..1.000`（ax 唯一 MRT 标量腿，证明钉 `False` 的两个调用点能编译） |

⚠ 道次照例必须写明：`[10]` 这四条在仓库默认道**一项都不收集**——#6 的
行为门与位级中性门**只在 slow 道存在**。
`[10]` 期间两条 TF/TS DERIVED/PRANDTL 腿各打了一次既有的
`D_lu=0.0003 < 0.0042735 — diffusion floor at ω=1.95` `RuntimeWarning`，
属 2D 标量地板的文档化行为（夹具把 λ 设在小 D_lu 上以显出模型差），非缺陷。

## 5. 语料中性（`scan_config_model_coverage.py`，纯静态、无 JIT）

三个迁移点都要求「模型选择」或「非 1 因子」才能触达，所以中性问题可以纯静态回答。
脚本按 YAML 结构遍历（**不是** grep：这些文件里 `type:` 在 BC/输出/几何/物性
各段都被重载，文本搜索会把 446 个 `type: none` 记成扩散率覆盖）。

227 个 config（`configs/`、`examples/`、`src/LBM/config`；排除 `_tmp`/`tmp`。
本项在合并 `gitee/develop@775f395c` 后从 223 抬到 227 —— 新增的四个文件
（`_ax688_asphere_dry_viz`、`_vv_darcy_scan_base`、`_vv_sphere_viz_nos`、
`vv_sphere_flow_solid_fine`）全是 `collision: bgk` + `type: constant`，
没有一个落进下面的触达桶，故七个桶的命中数**一字未变**）：

| 桶 | 命中 | 含义 |
|---|---|---|
| `shape_factor` | **0** | 没有任何 config 传非 1 的 `shapeFactor` ⇒ 新增的 3D/ax `NotImplementedError` 在跟踪语料里无从触发，只影响新算例 |
| `species_model` | **0** | 没有 config 选非 CONSTANT 物种扩散 ⇒ #5 修的是可达性，不动归档数 |
| `thermal_model` | **39** | TF/TS 非 CONSTANT；**全部落在 `[.../bgk]`**（脚本 `--list` 可逐条核） ⇒ 对 #6 惰性 |
| `property_model` | **29** | conductivity/capacity 非 CONSTANT；同上，全部 BGK |
| `mrt` | **1** | 唯一 MRT config = `configs/park_open_paper_ax_mrt.yaml`（ax），而 ax 两处调用点钉 `False` |
| `mrt_and_nonconstant` | **0** | 交集为空：没有任何 config 同时走 MRT 与非 CONSTANT 物性 ⇒ #6 的行为变化在归档语料里不可达，CONSTANT→烤表 分支因此已经充分 |
| `unparsable` | **0** | 扫描无遗漏文件 |

⇒ **本轮没有任何一个跟踪 config 的数值轨迹会改变**；位级工作只需覆盖
「新写的算例」与「显式开旗标的算例」。

## 6. 顺带发现，本轮未修（登记）

1. **LBM2D AB 的 `fixedValue` 标量 BC 报出全零 TF 剖面**（AA 腿正常）。
   在隔离的 HEAD 树（`git archive`）里复现完全相同 ⇒ **既有缺陷，非本轮引入**，
   且与本表三条无因果关系（三条都不在 BC 盖章路径上）。未立案归因。
2. **`test_bgk_split_10k`（长程扩散）红**：与本轮改动无关的长程精度门，
   同样在隔离树复现。
3. **2D 缺「格尺度不变性」门**：ax（`test_ax_config_flow_format.py`）与 3D
   （`test_validation_poiseuille_3d.py::test_lattice_scale_invariance`）都有
   「同一无量纲问题在 `dx=1` 与 `dx≠1` 两条腿上剖面必须一致」的守卫，
   2D 的 Poiseuille 验收模块**没有**（只有形状 R² + 壁面 + AA 偏差三条）。
   ⇒ 这是 ax「面半径量纲」教训里**真正可通用**的那一半，但它是**测试覆盖**
   缺口而非代码缺陷，且补上去可能直接落在脏 `dx` 的 ulp 放大带上，
   需专门一轮按 A10 纪律先量地板再写门。
   **（ 结案 → 见 §8：地板实测 `0.000e+00`，门已补齐。）**
4. **`src/LBM/config/config.yaml` 的 `thermalPropertiesSolid.normalize.Trange: [0, 1]`**
   本轮只加了 `shapeFactor` 的生效范围注释，`Trange` 的量纲口径**未审**。
   若该缺省真被某个算例继承，`v_scale = 1` 会把温度归一化压到非物理尺度
   （S5 壁面扩散那次「BC 传裸 0.0 = 0 K」的同族风险）。
   **（ 结案 → 见 §10：该风险不止成立，而且比预想更糟——`[0,1]` 不是
   「尺度不对」而是**硬钳制**，`_case_factory` 的缺省带 + 300 K 初值使全部
   config 驱动的热算例测试长期跑在 1 K 场上；四道守卫已落地并证明 163 条
   跟踪配置零触发。）**
5. **2D 标量 MRT 的质量漂移 +2.24e-06（300 步）**，BGK 同夹具 `-1.36e-07`
   （SP 腿 `-1.38e-07`）。它由 `scalar_mrt_flux_rate_probe.py` 顺带量到，
   三条特征都指向「MRT 标量通道的既有口径」而非本轮改动：
   **与旗标无关**（`fixed` 与 `legacy` 两列同值）、**与模型无关**（五条腿全部
   `+2.24e-06` 一字不差 —— 一个随模型变的缺陷不会给常数）、**量级在 f32 之上
   但在已登记的 M5-vs-`Σg` 口径注记之下**（`tests/scalar/test_diffusion_accuracy.py`
   里那条「守恒账必须读分布层 `Σg` 而非被除过的 `S`」的同类约定）。
   ⇒ 未立案归因；若要立案，先按 A10 纪律确认它是否落在该夹具的量化地板之上。
   写在这里的理由：本轮的 parity 门（`0.9 < ratio < 1.1`）**故意不覆盖**它——
   那条门闭的是方差生长率不是质量，别把它读成「MRT 标量质量账已验」。

## 7. 并入 `gitee/develop` 后的复验（同日晚，合并树 `871e8af2`）

四项提交落在 `feat/2d3d-hygiene-audit` 后，`gitee/develop` 已前进 15 个提交
（`7edcde7d..775f395c`）。本轮工作与之的重叠面 = **恰好三个文件**：
`src/LBM/LBM_ax/_core.py`、`src/LBM/LBM_ax/_flow.py`、`src/LBM/config/config.yaml`
（按 `git diff --name-only` 对两侧取交集，非人工猜测）。合并**无冲突**，
且「每一侧到合并树」的双向 diff 证明这是一次真正的两侧并集：

| 文件 | `git diff 38f5b9b3 871e8af2`（= 远程带进来的） | `git diff 775f395c 871e8af2`（= 本轮带进来的） |
|---|---|---|
| `LBM_ax/_core.py` | +9（`_drag_exact_expint` 旗标与其推导注释） | +5/−1（`TS_shapeFactor` 存储移除的注释块） |
| `LBM_ax/_flow.py` | +110/−23（全部落在 62–283 行的 `_acceleration` 拖曳分派：A22 derived 阻力速度、`_drag_exact_expint` 指数积分器、`_axis_drag_physical` 掩码） | +1/−1（`mrt_collide_D2Q5(..., False)` 的钉位，在第 1452 行） |
| `config/config.yaml` | +5/−2（缺省配置**落地 `units: si`** + `bodyForce`/`velocity` 两处单位注释） | +1/−1（第 68 行 `shapeFactor` 的「仅 LBM2D 生效」行内注释） |

⇒ 三处都是**同一文件内的不同区域**（ax 的阻力/单位链 vs 本轮的标量 MRT 形参与
shapeFactor 存储），git 自动合并没有把任何一侧吃掉；复验按「读合并树而不是读
合并日志」逐条核对（`grep` 到行号级别），而不是相信 `--no-conflict`。

**全部读数在合并树上原样复现**（同一台机器、同一串行环境、`.venv` 解释器）：

| 步骤 | 命令 | 道次 | 合并树读数 | 与合并前 |
|---|---|---|---|---|
| [2] | `specie_diff_model_resolution_probe.py` | 独立进程 | 六腿 `diff_coefficient → common.SpecieMixin`、`D_lu(tau)==expected` 全等；`no silent drops detected` | 一致 |
| [3] | `scalar_mrt_flux_rate_probe.py` | 独立进程 | `all legs clean`；CONSTANT 强制 `True` 仍移动：TF `SHA e5ac89b94cc4 → 1126b37b1187`、SP `7bd8fee303e8 → 491bcdd58fac`，`rel 1.545e-08` | **SHA 逐字相同** |
| [4]–[6] | `lbm2d_shape_factor_probe.py split\|hash\|refusal` | 独立进程 | 传导比值 0.5000 / 换热比值 1.0000、`solver-level self.shapeFactor = <absent>`；hash 三腿四场 SHA 与 §4.3 表逐字相同；3D/ax 双双 `NotImplementedError` + 存储不存在 | 一致 |
| [7] | `scan_static_if_shadowing.py` | 独立进程 | 51 file(s) → **0 candidates** | 一致（远程在 `_flow.py` 的 +110 行未引入该形态） |
| [7b] | `scan_static_if_shadowing.py --self-check` | 独立进程 | 正对照 `45aa86d7^` → **4**、工作树 → **0**、`self-check PASS` | 一致 |
| [8] | `pytest tests/core/test_solid_shape_factor_scope.py -q` | 默认 | **4 passed** | 一致 |
| [9] | `pytest tests/scalar/test_lbm2d_scalar_model_resolution.py -q` | 默认 | **8 passed, 4 deselected** | 一致 |
| [10] | 同上 `-m slow` | slow | **4 passed, 8 deselected, 165.26 s** | 一致（记录值 165.28 s） |
| [11] | `pytest tests/core/test_static_audit_fixes.py tests/scalar/test_lbm2d_rosseland.py -q` | 默认 | **19 passed, 7 deselected** | 一致 |
| [12] | `pytest tests/scalar/test_lbm2d_rosseland.py -q -m slow` | slow | **7 passed, 30.79 s** | 一致（记录值 30.60 s） |
| [13] | `pytest tests/axisym/strict/test_ax_ab_mrt_moment_source.py tests/axisym/strict/test_guo2009_mrt_bgk_limit.py -q -m "slow or not slow"` | 两道次合并 | **10 passed, 1 skipped**（skip = 既有的 ax 非 AB+BGK WIP 决策；这两条模块远程未改） | 一致 |
| [14] | `audit_ax_cases.py --only park_open_paper_ax_mrt --steps 200` | 独立进程 | **1/1 OK**，wall 116 s，`|u|max=1.37e-02`、`ρ=0.980..1.000` | 一致 |

§4 复现清单里的 `[2]`–`[14]` **全部**在合并树上重跑过（含 `[13]`：这两条 ax MRT
模块远程未改，但 `LBM_ax/_flow.py` 的 `_acceleration` 被改了 110 行，所以值得跑一遍
确认钉 `False` 的调用点与新的拖曳分派并存无碍）。

语料中性一并复核（§5 的七桶在 227 个 config 上命中数一字未变）。

### 7.5 合并带进来的新前提（影响后续迁移，不影响本轮结论）

1. **`basic.units: si` 成为配置约束**（`b273f956` + 吸收提交 `a9810417`；LU 印章逐位
   不变）。合并区间 `38f5b9b3..775f395c` 内实际被改的 yaml = **169 个**
   （168 个 `configs/*.yaml` + 默认模板 `src/LBM/config/config.yaml`），清单
   `configs/_units_migration_manifest.json` 登记 **166 条**、其中 **136 条**带点名
   改值记录 —— 提交标题里的「153 配置」是首轮迁移数，加上吸收的 13 个 develop 新
   配置正好 = 166。**三个数不矛盾，但都不是 153**，引用时按上面这组。
   ⇒ §6 第 3 条（2D 缺格尺度不变性门）的**优先级上升**：SI-first 之后
   「`dx≠1` 的算例」从例外变成常态，2D 那条只有形状 R² 的验收覆盖面相应变薄；
   且新写的 2D 守卫必须自己声明 `units: si`（AGENTS 已把这条列为硬约定）。
2. **ax 阻力路径多了三个默认 OFF 的钩子，且两两互斥**（A22-b = setter 级
   `ValueError`；三者 = `dragSeedCompensation` / `axisDragPhysical` /
   `darcyExactIntegrator`）。其中 A22 正解把阻力改到**物理速度**上
   （`u_drag_r = f(u0r+0.5εext_r+s)/(1+βf/2)`），指数积分器则揭示
   代数隐式解的**每步实际映射**是 Padé `(1−β/2)/(1+β/2)` —— β>2 为负，
   动量被反射而非耗散。⇒ 下一轮迁移的候选判据：这两条的机理与 `G=r·f`/轴线
   **无关**（`s=1/(6r_lu)` 那一项才是 ax 几何的，比值式的阻尼映射不是），
   而 2D/3D 的 Guo 拖曳是同一族 `(1−ω/2)` 梯形权重的显式/隐式混合
   ⇒ 按同一把尺子重查「2D/3D 的 β→大 时一步映射是否也翻号」，
   并沿用「换力形式必测一步实际映射」这条纪律（不动点相同的两种写法可以差 30 倍）。
   **（ 更新本条的现状）**上句「三个默认 OFF、两两互斥」已被两处改变：
   `darcyExactIntegrator` **翻为生产缺省 ON**，且它与 `dragSeedCompensation` 是
   **正交的两个口径**（WHICH velocity × HOW integrated）⇒ 可组合，互斥矩阵只剩
   `axisDragPhysical` ⊕ 其余两枚。本条给 2D/3D 的候选判据（比值式阻尼映射与轴线
   无关、可按同一把尺子重查）**已由 §9 执行并结案**；反过来，ax 这次的翻默认
   依赖的正是 §9 那条纪律的可迁移性 ⇒ 若将来在 2D/3D 也做精确指数积分，
   须照 ax 的「钉代数腿 / 吃新缺省」二分类先把两侧 A/B 仪器收口
   （`ax_drag_exact_integrator_default.md` §5）。
   **（ 当日再修正：本条上句的「翻为生产缺省 ON」已撤回——缺省回到代数腿。）**
   预登记的发货下限 **G2 实测红**（λR=30/nr=16 精确指数腿 NaN@1958 对代数腿 NaN@687，
   两腿都炸 ⇒ 翻默认换不到它承诺的那条判据），按同一份预登记总则执行回退。
   **对本条的读法不变、且更强**：①「正交两口径可组合」是实现层事实、与缺省无关
   （`dragSeedCompensation` ∘ `darcyExactIntegrator` 双开即可拿到组合腿）；
   ②互斥矩阵仍只剩 `axisDragPhysical` ⊕ 其余两枚；③「钉代数腿 / 吃新缺省」二分类
   是本轮真正的长期产出 —— 它抓出的静默换腿**与缺省方向无关**：缺省从 ON 回退到 OFF
   同样会把只在 X 分支调用钩子的 A/B 仪器静默改写，所以全部对照腿一律显式钉位；
   ④对 2D/3D 的告诫照旧，且多一条：**翻默认之前先问「这条门测的是不是被修的通道」**
   —— ax 这次的判负不是指数积分算错，而是发货判据落在了 Padé 不翻号的档位上
   （β=0.70），属本仓 A15「门限先验可达成性」的同族第二次踩。
3. **Brinkman 接受域的控制变量是 `δ = √(ν_lu/β) = 1/√(ε·D_lu)` 而非 β**（AGENTS
   已记载：把 δ 钉在 0.5 格、β 一路降到 0.2 照样 1.1 万步后发散 ⇒ β 既不是
   上限也不是判据）。对 2D/3D 的读法要先核实一件事：**两格式目前没有任何
   按 β 或 δ 分档的稳定性告示**（在 `LBM2D/`、`LBM3D/` 的碰撞/核心/UDF 模块里
   按 `warn` × `darcy|beta|poro` 交叉 grep 零命中）。⇒ 因此这条不是
   「把 2D/3D 的 β 告示改成 δ」，而是登记成一个**新缺口**：
   ax 那次「按错的自变量发警报 = 假警报」的教训，在 2D/3D 这边对应的是
   「多孔算例跑崩前没有任何可操作的告示」。下一轮迁移按这条重新分诊，
   勿沿用本表 §2 的旧判据。

## 8. §6 第 3 条结案：2D 格尺度不变性门已补（`feat/lbm2d-lattice-scale-invariance`）

**先量地板再写门**（A10 纪律），判据台 =
`scripts/experiments/lbm2d_lattice_scale_invariance_probe.py`（版本控制内，非 `_tmp/`）。
无量纲工作点 `NX=40, NY=20, ν_lu=0.1, F_lu=1e-4, AB, 2000 步`，
五条单位腿（三条「干净」dx = 1 / 2 / 1/2，两条「脏」dx = 2e-4 / 5e-4），
BGK 与 MRT，f64 与 f32 各一遍。

| 量 | BGK | MRT |
|---|---|---|
| `u_max / u_theory − 1` | **−0.710241 %** | **−1.150239 %** |
| `ν_eff/ν`（抛物线曲率反解） | 1.00441933 | 1.00701692 |
| `wall/u_max`（f64） | 5.420e-16 | 7.778e-17 |
| `wall/u_max`（f32） | 4.989e-07 | 5.011e-07 |
| 五条腿相对 `dx=1` 腿的最大逐点差 | **0.000e+00** | **0.000e+00** |

两点结论：

1. **2D 的流场单位链是精确不变的**（中心线与**全场**都到 0，脏 `dx` 上也不出现
   ax 那种 ulp 带）。机理核对：`dx`/`dt` 在流路径上**只**被
   `LBM2D/_io.py::set_viscosity`（`visco[None] = μ·dt/dx²`）消费，`ext_f`
   直接按格子单位裸读（`_core.py:626`、`_flow.py:159-160`、`:1319-1329`）；
   与 ax 的关键差别 = 2D **没有按格的几何 `dx` 项**（ax 的
   `r_field=(i+0.5)·dx` 才会把浮点表示误差放大成 1e-5…1e-4 带）。
   ⇒ 因此阈值不必按 A10 抬高，直接沿用 3D 的 `1e-9` 严格哨兵；
   将来若 2D 引入按格几何 `dx`，须先重测地板。
2. **本轮的真正收获是覆盖而非缺陷**：三条旧门（形状 R²、绝对壁量、AA 偏差）
   对「整场幅值差 1 %」完全失明；新门把 2D 拉到与 3D 同一把尺子上，
   且 3D 在同一工作点的读数（`ν_eff/ν` = 1.00428 / 1.00691，
   `test_validation_poiseuille_3d.py` 模块 docstring 第 43 行的权威记载，
   STEPS=1500）与 2D 的
   1.00442 / 1.00702 逐位同族 ⇒ 两格式共享同一机理（离散壁距 + Guo 梯形权重），
   不必各自立案。

**步数是门的一部分**：幅值赤字随步数单调收敛（BGK −1.978 %@1500 →
−0.710 %@2000 → −0.305 %@3000；MRT −2.408 % → −1.150 % → −0.749 %）
⇒ **改 `STEPS_INV` 必须重标 `AMP_TOL`/`NU_EFF_TOL`**（3D 同一条教训，
写在 `test_validation_poiseuille_3d.py` 的改判记录里）。

落地 = `tests/flow/test_validation_poiseuille_2d.py::TestPoiseuilleUnitChain2D`
（12 项，类级 `@pytest.mark.slow`，一次步进多条断言的 `_LEGS` 缓存）：
幅值 / `ν_eff` / **格尺度不变性（中心线 + 全场两条断言）** /
`ν_lu` 读回（读场不读代理）/ 相对壁面无滑移 / 无 NaN。
旧三条门与其阈值**一字未动**（AA 偏差 6 % 的归档判据仍成立）。

道次与验收（合并后的当前树，串行环境，`.venv` 解释器）：
`pytest tests/flow/test_validation_poiseuille_2d.py::TestPoiseuilleUnitChain2D -q -m slow`
= **12 passed, 60.43 s**；整模块两道次
`pytest tests/flow/test_validation_poiseuille_2d.py -q -m "slow or not slow"`
= **18 passed, 239.77 s**（6 条旧门 + 12 条新门，旧门阈值未动）。
探针用法：`.venv/Scripts/python.exe scripts/experiments/lbm2d_lattice_scale_invariance_probe.py f64|f32 [--steps N]`。

## 9. §7.5 第 2、3 条结案：一步实际映射实测 + β 分档稳定性告示（`feat/2d3d-darcy-drag-advisory`）

### 9.1 判据台：为什么量「一步映射」而不是「稳不稳」

ax 的那条纪律（§7.5 第 2 条引的「换力形式必测一步实际映射」）在这边同样成立，
理由更硬：**不动点两种写法完全一样**（`F_ext/(eps·nu·coef)` 在显式与隐式通道上
是同一个数），所以任何以定态读数为判据的测试都分不出这两族；而「跑久了没炸」
也不是判据（β=2.5 的显式通道要几百步才长回量级）。⇒ 直接量
`m = ΔU_{n+1}/ΔU_n`：全周期、全场均匀的盒子，只有 x 方向一点体力
`F = 1e-6`，取**带符号** x 动量的格子平均做 `U_n`。均匀场使对流项恒零，
剩下的只有阻力与碰撞，所以 `m` 在**每一步**都是精确常数 —— 这也让
`|m| > 1` 的发散腿照样可读（稳态驱动判据会先炸掉）。

台子 = `scripts/experiments/lbm2d3d_darcy_one_step_map_probe.py`（版本控制内；
判决证据按台账纪律不放 `_tmp/`）。β 网格
`.05/.2/.5/1/1.5/2/2.5/3/4/6`，`nu_lu = 0.1`、`solid = 0.5`（⇒ `eps = 0.5`）、
格 `16×16×8`；差分窗 `n = 3→10`。
**估计量有效性**：映射穿过 `m ≈ 0` 的那一行不可读（显式族在 β≈1、Padé 族在 β≈2），
脚本对该行打 `ratio spread` 注记 ⇒ 读邻居，不读它自己。表里 `[u]` 即此。
独立交叉核对 = `U_end` 列：2D SLBM 在 β=1.5/2/3/6 读到
6.666e-07 / 5.000e-07 / 3.333e-07 / 1.667e-07 = **恰好 `F/β`**，
而 2D AB 在 β=2 把动量模整掉（−2.069e-14）、β=6 停在 −1.628
（= 不动点的 1.6e6 倍、每步乘 `|1−β|`）—— 定点与映射两本账分开闭。

### 9.2 实测：八条通道

| 通道 | 实测一步映射 | 归类 |
|---|---|---|
| 2D AB | `1 − β`，6 位（.950000 .800000 .500000 [u] −.500000 −1.000000 −1.500000 −2.000000 −3.000000 −5.000000） | 显式 |
| 2D AA | 每个可读 β 与 AB 完全相同 | 显式 |
| 2D ET（β=1.5/2/3） | −.500000 −1.000000 −2.000000 | 显式 |
| 2D SLBM | `1/(1+β)`（.952646 .833877 .667686 .501562 .401671 .334470 .285426 .247131 .187355 .142845） | 隐式（宏量整除） |
| 3D AB `DARCY` | `1 − β`，4 位（.949912 .799740 .499611 [u] −.499381 −.998765 −1.498072 −1.997339 −2.995818 −4.988366） | 显式 |
| 3D AB `DARCY_HIGH` | Padé `(1−β/2)/(1+β/2)`，6 位（.951220 .818182 .600000 .333333 .142857 [u] −.111110 −.199998 −.333333 −.500000） | 隐式力 |
| 3D AA **未武装** | `1 − β`，6 位（与 2D AB 逐位同） | 显式 |
| 3D AA **武装**（几何角色腿） | Padé，6 位（与 `DARCY_HIGH` 同族） | 隐式 |

⇒ **显式族在 β ≥ 2 全部翻号并且 `|m| ≥ 1`**（β=2 精确 −1，此后每步幅值再 ×(β−1)），
所以 §7.5 第 2 条猜的「2D/3D 的 β→大 是否也翻号」= **是**；但迁移进来的内容
**不是**「照抄 ax 的指数积分器」，而是下面两条格式各自的事实。

### 9.3 预测被实测推翻的那半：3D AA 有**两条**已实现映射

预判是「3D AA 的恢复修正 `v /= 1 + β/2` 使它走 Padé」——只在一个入口路径上对。
读内核：那条除法门控在 `porous_fraction > 0`（`LBM3D/_evolution.py:416-426`，
门在 :425），而 `porous_fraction` **全仓只有一个写入者** =
`SharedIOMixin.set_geometry_roles`，它由 `app.py` 在
`materialRole: porous` 的配置路径上调用；`set_poro_Darcy` 与直接写场都不碰它。
⇒ 走 config 几何角色的 AA = Padé（任意 β 稳定）；走 API 的 AA = 显式 `1 − β`
（β ≥ 2 与未修的 AB 同病）。两条腿都测了（表里各一行）。
2D 那边 `porous_fraction` 有分配但**无内核读取者** ⇒ 2D 没有条件可言。

**连带后果（已写进 `set_poro_Darcy_high` 的 AA 拒绝文案）**：设计文档
§16.1 的「AA 稳、AB 炸」机理闭环**只在 config 几何角色那条腿上成立**。
当年据它写成「AA 的大 Darcy 场景继续用 DARCY 即可」的拒绝理由，现在必须点名
条件，否则一个走脚本 API 的 AA 算例会被这句话送到 β ≥ 2 的周期-2 发散上 ——
这正是本仓库最反对的那类「文档给的安慰不成立」。

### 9.4 §7.5 第 3 条的原文要改一半：缺口不是「没有告示」，是「按错的自变量发告示」

原话：「两格式目前没有任何按 β 或 δ 分档的稳定性告示」。核实结果分两半：

* **2D 确实为零**（且 2D 压根没有隐式通道可退：`DARCY_HIGH` 在 `app.py:1086`
  对 2D 显式拒绝）⇒ β>2 的 2D 多孔算例此前跑崩前无任何可操作提示。
* **3D 有**一条：`set_poro_Darcy` 里的 `coef_LU > 1e3` 经验警告
  （ 对角探针留下，注释自记「coef_LU 6e2 稳 / 6e4 step6 爆」）。
  它的**自变量选错了**：稳定边界是 `β ≥ 2`，即 `coef_LU ≥ 2/(eps·nu_lu)`
  —— 一条既**不必要**也**不充分**的固定阈值。两个方向都能举出反例：
  `nu_lu = 0.1, eps = 0.5` ⇒ 真边界 `coef_LU = 40`（旧门在 40…1e3 之间全部漏报）；
  `nu_lu = 1e-3, eps = 0.9` ⇒ 真边界 `coef_LU ≈ 2222`（旧门在 1e3…2222 之间误报稳跑）。
  更要紧的是 `coef_LU = coef_phys·dx²` 而 `nu_lu = nu·dt/dx²` ⇒
  **`dx` 在 β 里精确相消**（`β = eps·nu·dt·coef_phys`，只随 `dt` 动），
  而旧门单看 `coef_LU` ⇒ 同一物理算例加密一格网格，旧警告会在没有任何物理变化
  的情况下改口。⇒ 新告示按 β 发，并显式告诉用户 `dx` 不是旋钮、`DT` 才是。

### 9.5 落地实现

| 位置 | 内容 |
|---|---|
| `common/_shared_io.py:426-560` | `EXPLICIT_DRAG_UNSTABLE_BETA = 2.0`（含推导注释）、空默认 `_EXPLICIT_DRAG_STREAMING`（**未自证的格式一律沉默**）、`_DRAG_REMEDY`、一次锁 `_drag_stability_checked`、`_drag_implicit_arm_mask`（默认 `None`）、`_warn_explicit_drag_stability`（:461-560） |
| `LBM2D/_io.py:242-249` | 成员 = `{AB, AA, ET}`（ET 按实测入伙：半步偏移改的是力**何时**打，不是阻力**如何**积分）；remedy = 「2D 无隐式大 Darcy 通道 ⇒ 只能降 DT / 降 coefDarcy / 抬该局域孔隙率」 |
| `LBM3D/_io.py:165-186` | 成员 = `{AB, AA}` + `_drag_implicit_arm_mask` 返回 `porous_fraction > 0` 的格（AA 时）；remedy 指 `darcy-high` |
| `LBM2D/_io.py:251-257`、`LBM3D/_io.py:188-215` | 两条 `set_poro_Darcy` 的 docstring 说明告示**不在** setter 里、以及旧 `coef_LU` 门为何被替换；3D 侧带上 parkphys 的换算 |
| `LBM2D/_evolution.py:244-249`、`LBM3D/_evolution.py:176-186` | 钩在 `step` 首步：`if self.poro and not self._drag_stability_checked` |
| `LBM3D/_io.py:264-283` | `set_poro_Darcy_high` 的 AA 拒绝文案改为点名两条映射与入口路径条件（拒绝在 :276） |

**为什么必须落在首步**（不是 setter）：`coefDarcy` 有两条互不相干的入口 ——
`initialCondition.solid.porousModel: darcy` 走 `set_poro_Darcy`（按区掩膜、物理 m⁻²），
`porousMedia.darcy` 走 `_config_loader.py:730` 的 `_set_coef` **整场 LU 填充、
不经任何 setter**；脚本侧还常年在 setter 之后才写 `solid`
（`tests/flow/test_lbm3d_darcy_high.py` 就是），而 β 里 `eps = 1 − solid`。
语料里最直白的例子 = `configs/pine_bed_3d_A_base.yaml`：它声明
`porousMedia.model: darcy` 却**不给** darcy 值，系数由驱动脚本
`scripts/cases/run_pine_bed_3d_pyrolysis.py:64-65` 的
`lb.coefDarcy.from_numpy(...)` 直接写场 ⇒ 该家族**结构上不可能**被任何
setter 时期的检查看到，而首步检查看得见。

**五道可证性门**（沿用 ax `_warn_porous_advective_window` 的两条设计约束：
绝不声称安全、标定域外一律沉默）：`streaming ∈` 实测集、
`poro_model ∈ {DARCY, DARCYFORCHHEIMER}`、`viscosity_model ∈ {NONE, CONSTANT}`、
`eos == INCOMPRESSIBLE`、只算 `0 < solid < 1` 的格，再减去隐式武装格。
SUTHERLAND/MIXTURE 使 `nu` 按格变化、压缩性 EOS 使内核把 `nu` 除以 `rho`
（而 `rho` 只有跑起来才知道）⇒ 沉默是**已知盲点**不是「一切正常」。
Forchheimer 的读数注明是**下界**（二次项 `-eps·coefForchheimer·|u|` 叠在同一条率上）。
`NONE` 粘度在内核里按 `visco·dt/dx²` 现算（`_evolution.py:1960-1961` /
`_flow.py` 同支），host 侧必须做同一换算，否则 `nu_lu = 0.1` 的算例被读成 `nu_lu = 0.1·dx²`。

### 9.6 语料读数：这条**不是**中性的（但只发 warning，归档轨迹仍位级不变）

迁移进来的第一、二轮都靠「语料零命中」自证中性；这次不行，且**不该**行 ——
一条正确的稳定性告示就应该在真算例上开口。核对：

* **零轨迹影响**：`warnings.warn` 是唯一副作用，不写任何场、步进内核语句
  未变 ⇒ 所有归档数字位级可复现（与「生产内核零接触是硬约束」同一条）。
* **真阳性锚点**：`configs/park_macro_3d_688_parkphys.yaml`
  （`darcy: 6.0e10` m⁻² @ DX=1e-3 ⇒ `coef_LU = 6e4`；`nu = 1.5e-5` @ DT=1e-3
  ⇒ `nu_lu = 1.5e-2`；`porosity: 0.4`）⇒ **β = 360**，超实测边界 180 倍 ——
  它就是 §16.1 里 step 6 爆掉的那条 3D 腿。旧门在这条腿上碰巧也报（6e4 > 1e3），
  但它把边界**放后了 3 倍**：parkphys 自己的真边界是
  `coef_LU ≥ 2/(0.4·1.5e-2) = 333`，即 `coef_LU = 500`（β = 3，已在发散）
  在旧门下完全沉默；反向的误报见 §9.4 的 `nu_lu = 1e-3, eps = 0.9` 例
  （真边界 2222 > 1e3 ⇒ β = 1.35 的稳定跑被喊）。
* **配置路径实跑已证**（不只算式）：`scripts/experiments/lbm2d3d_parkphys_advisory_leg.py`
  以 `run_case(park_macro_3d_688_parkphys.yaml, steps=1, mode="verify")` 走完整
  loader + `SimulationRunner` 路径 ⇒ **`n_runtime_warnings = 1`**，消息点名
  `beta = eps*nu_lu*coefDarcy_lu = 360`、最坏带阻格 `(8, 15, 15)`（球内），
  1 步跑完正常退出（本轮在最终树上复跑逐字相同）。它只判「配置路径能否触达告示」，
  判据内容仍以 §9.1 的映射台为准。
* **假阳性风险已排除**：pine_bed 驱动缺省下 asbestos 带
  （`--asb-darcy 1.0e8`、`--asb-porosity 0.3`，DX=1e-3、DT=5e-3、nu=1.5e-5
  ⇒ `coef_LU = 100`、`nu_lu = 0.075`）**β = 2.25** ⇒ 落在报的一侧；同脚本
  wood 带（`darcy = 2.5e6`、`eps = 0.45`）⇒ **β = 0.0844** 落在沉默的一侧。
  两条带分处边界两侧 = 门不是恒开也非恒闭；边界本身的两侧由回归门逐项钉住
  （β = 2/3 发话 + β = 0.5/1.5/1.999 沉默，§9.8），这里只算 pine_bed 的缺省参数
  落在哪一侧 —— 该配置在普查里记 **undecidable**（yaml 不写系数），
  所以它是「告示会不会在真实参数上开口」的算式证据，不是实跑证据。
* **门在语料内可满足**：全仓 180 个跟踪配置**全部**显式声明 `eos:`，其中
  **178 个** `incompressible`（例外 = `ax_poi_comp.yaml:30`、`poi3d_comp.yaml:29`
  的 `ideal_gas`，本来就该沉默）⇒ 「EOS 门把整族挡在告示之外」不成立。
  （顺带纠正本轮早前的「只有 3 个配置声明 eos」——那是 `git grep` 模式写坏
  （BRE 里 `\s` 未定义）造成的假读数。）

**语料普查（把上面「几个例子」换成一张覆盖 180 个配置的账）**
= `scripts/experiments/lbm2d3d_explicit_drag_beta_census.py`（纯 host：只读
git 跟踪的 yaml，不 import Taichi、不建求解器 ⇒ 可与在跑的求解器并行），
按**告示自己的门的顺序**逐条复核，并复算告示键的那个量
`β = eps·nu_lu·coefDarcy_lu = eps·nu_phys·dt·coef_phys`（`dx` 精确相消）。
本轮读数（`--edge=2`）：

| 桶 | 条数 | 是谁 |
|---|---|---|
| out-of-scope | 153 | ax 族（另一支内核）/ 非 2-3 维 |
| speaks | **1** | `park_macro_3d_688_parkphys.yaml`（β = **360**，`particle` 区） |
| silent（有真阻力） | 17 | park/thick_particle/open 族 β = **0.015**（`darcy: 2.5e6`）、`sv3d_plic_radcheck` β = 0.0495（全语料最高的静默腿） |
| silent（无阻力） | 4 | `compare_3d_pyrolysis`、`dpm_settling_2d`、`poi3d_force`、`poi3d_inc` |
| implicit-channel | 1 | `park_macro_3d_688_parkphys2.yaml`（`porousModel: darcy-high` = 实测 Padé 通道，告示按 `PORO_MODEL` 门结构性沉默 —— **不是**「不知道」） |
| undecidable | 4 | pine_bed 三条（yaml 只写 `porousMedia.model: darcy`，系数由驱动脚本逐区写 ⇒ host 无从定界）+ `poi3d_comp`（`eos: ideal_gas`） |

⇒ 27 条 2D/3D 在射程内，**只有 1 条会发话，且它是已知的真阳性**（§16.1 的
step-6 爆腿）；普查算出的 360 与求解器侧实跑打印的 `= 360` 是同一口径的两条
独立路径（host yaml vs 设备读数），互为交叉验证。普查自身的四条回归腿写在
`tests/core/test_darcy_drag_stability_advisory.py` 末节（默认道，纯 Python）：
数值字符串识别的 accept 腿、parkphys = speaks/360、parkphys2 = implicit-channel、
pine_bed = undecidable（**不许**被归进 silent），外加一条「全体 `beta` 非空的
记录，其 verdict 必须等于 `beta >= edge` 的比较结果」的自洽门。

⚠ 普查第一版把 `DX: 1e-3` 读成字符串就退回 undecidable —— YAML 1.1 的
float resolver 只认**带符号**指数，故 `1e-3`/`6.0e10` 都落为 str，由
`_config_loader.normalise_numeric_strings` 在加载期统一转换。后果是 24 条
undecidable 里 20 条死在这一把钥匙上，且**看起来像语料事实**。修法 = census
镜像同一正则（`_FLOAT_STR_RE`），并把这条坑升成回归腿
`test_yaml_numeric_string_shorthand_is_read_like_the_loader`。教训：
**工具自己的不可判定率也是一个测量**，读数前先问「它读的是 yaml 还是求解器看到的 yaml」。

**因此这次迁移的语料后果是**：1 条既有配置首步多一条 RuntimeWarning（内容
正确、指向 §9.2 实测的发散带），0 条轨迹改变。与 ax 的 `Re_adv` 告示同一个
设计约束 —— 宁可把「算不出界」明写成 undecidable，也不给「大概没事」。

### 9.7 顺带扫出、**登记但未修**的三条跨格式分歧

量 β 时逐行读了两格式的粘度口径，撞见三条「同一物理量在 2D/3D 不是同一个数」的
分叉。三条都不在本轮迁移的射程内（改它们 = 改归档轨迹），故只登记：

1. **3D `darcy_force` 内部粘度口径不统一**（`LBM3D/_evolution.py:55`）：
   `DARCY`（:2033）与 `DARCY_HIGH`（:2047）用**运动**粘度
   `kinetic_viscosity(i)`，而 `SPHERICAL`（:2029）与
   `DARCYFORCHHEIMER`（:2052）用**动力** `viscosity(i)`。
   在 `eos: incompressible` 下两者相等 ⇒ 目前无害；一旦配 `ideal_gas`，
   同一算例换 poro 模型就改阻力口径（差 `1/ρ`）。2D 侧无此问题
   （`LBM2D/_flow.py:170` 在 poro 分支**之前**统一取 `kinetic_viscosity`）。
2. **`kinetic_viscosity` 的除法条件不同**：2D（`_flow.py:102-107`）对
   **任何** `eos != INCOMPRESSIBLE` 都 `nu /= rho`，3D
   （`_evolution.py:1981-1985`）只在 `eos == IDEAL_GAS` 才除
   ⇒ `vanderwaals` 腿上 2D 的 `tau` 与 Darcy 率都带 `1/ρ`、3D 都不带。
   这正是本告示把 `eos == INCOMPRESSIBLE` 列为可证性门的原因之一
   （告示只在两格式口径一致处开口，见 `_shared_io.py:478-483`）。
3. **MIXTURE 粘度的静默地板差一个量级**：3D `viscosity` 以
   `visco = 0.1`（LU）起手再累加组分（`_evolution.py:1959`，非化学算例
   恒返回 0.1 —— 该「静默地板」已在审计 S21 的 docstring 里记载），
   2D 以 `0.0` 起手（`_flow.py:78`）⇒ 同配 `conductivity/viscosity: mixture`
   的两相算例在两格式上的基准 `nu_lu` 差 0.1（2D 那边若组分项为空则
   `tau = 0.5` = ω=2 边缘）。未立案为缺陷，因为没有任何配置这样写；
   登记以免将来按「两格式同口径」想当然。

### 9.8 验收（标明道次）与环境

判据台（`scripts/experiments/lbm2d3d_darcy_one_step_map_probe.py`）本身是
`__main__` 脚本、不被 pytest 收集；回归门 =
`tests/core/test_darcy_drag_stability_advisory.py`；邻域复验 = 3D `darcy-high`
与 2D Darcy 阶梯两个既有模块。各道次分别执行、串行环境
（`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TI_CPU_MULTI_THREAD=0`，
`.venv/Scripts/python.exe`）：

| 道次 | 命令 | 读数 |
|---|---|---|
| 默认（`addopts = -m 'not slow'`） | `pytest tests/core/test_darcy_drag_stability_advisory.py -q` | **44 passed, 2 deselected**，62.69 s |
| slow | `pytest tests/core/test_darcy_drag_stability_advisory.py -q -m slow` | **2 passed, 44 deselected**，125.22 s |
| 邻域全道（防告示误报回归） | `pytest tests/flow/test_lbm3d_darcy_high.py tests/flow/test_darcy_ladder_2d.py -q -m "slow or not slow"` | **17 passed**，1128.02 s（18 min 48 s） |

（前两行的 44 = 39 条运行时段 + §9.6 那 5 条普查腿；普查腿纯 Python、不建求解器，
按文件路径 import 判据台，因此可与在跑的求解器共存。第三行是**最终树上**的邻域复验：
3D 隐式大阻力门 `darcy-high` 与 2D Darcy 阶梯（全域孔隙盒 `u = F/(ε·ν·K)`，
`set_poro_Darcy` 直接把系数打进 β≪2 的带）在告示在场时全部照旧绿 ⇒
「新增一条首步 RuntimeWarning」不改变任何既有轨迹、也不在任何已验收算例上假报警。）

门的内容：越界读数（β=2/3 + 消息子串逐项）、β<2 沉默（0.5/1.5/1.999 三点，
含**边界本身不报**）、`dx` 不变性（dx = 1 / 2 / 0.25，`dt = dx`、
`set_viscosity(NU_LU·dx)` ⇒ 三腿 β 恒等）、`NONE` 粘度的 `dt/dx²` 换算、
Forchheimer 下界措辞、成员集与实测腿一一对应
（`MEMBER_LEGS` = 2D AB/AA/ET + 3D AB/AA，且断言
`declared == set(MEMBER_LEGS)` —— 往集合里加一条未测路径会让这条红）、
以及六条**沉默**腿（2D SLBM 的隐式整除、3D `DARCY_HIGH` 的隐式力、
未实测的 SPHERICAL/ERGUN、SUTHERLAND/MIXTURE 的按格粘度、压缩性 EOS、
无阻力格）、AA 的 `porous_fraction` 门控随武装程度逐格变化
（未武装报 / 全武装沉默 / 半武装只报未武装侧）、首步 `step` 触发一次后
锁死（第二免费）、外加 §9.6 的五条普查腿（YAML 数值短记法与加载器同读法 /
parkphys = speaks 且 β=360 / parkphys2 = implicit-channel / pine_bed =
undecidable / 「凡 β 非空必与 `beta >= edge` 同判」的自洽门）。

**夹具本身踩过一次错**（值得记）：`LBM2DSolver`/`LBM3DSolver` 的构造参数是
**物理尺度**而非格数，`NX=12, dx=2` 得到的是 6×6 网格，于是
`_darcy` 里 12×12 的掩膜在 `set_poro_Darcy` 的 `np.maximum` 上
广播失败（`shapes (6,6,1) (12,12,1)`）。正解 = 按 `dx` 缩放外延
（保持**格数**在三条 `dx` 腿间一致，那才是本门要的东西）并让掩膜形状取自
场自身，而不是硬编 `NX×NY`。

**环境（写下以免将来的截断被读成物理）**：3D `DARCY_HIGH` 腿在整 β 扫描中
两次中断 —— 一次 β=1.5 抛 `TaichiCompilationError`（建 `_css_solid_point`
时 AssertionError），一次 β=2.0 硬退出且**连 traceback 都不留**；两次都在
新进程里按单 β 重跑正常完成。这是 AGENTS 记载的 Win64 / Taichi 1.7.4 偶发
LLVM 编译抖动（「偶发 IMAGE_REL_AMD64_ADDR32NB 编译崩溃」一族），
不是 β 相关的求解器失败。⇒ 在该通道上重跑判据台时：(i) 中断的腿按**单 β
进程**补，别重发整张列表；(ii) **缺失的行不是证据**。
另外 `ticache.lock` 冲突会使离线缓存整轮失效（冷编译），跑判据前先看日志里
有没有那句 `Please run 'ti cache clean'`。

## 9.9 并入 `gitee/develop` 的第二次取证（本支成型期间远端又前进 5 提交）

本轮 §9 的提交（`be685966`）落回本地后，`git fetch gitee` 显示
`gitee/develop` 已从 `e78851e2` 前进到 `6f9066a2`，而本支同时有
`7458d247` / `cbdf173b` / `be685966` 三条远端没有的提交。祖先判定
（`git merge-base --is-ancestor`）：

- `e78851e2` **是** `gitee/develop` 的祖先 ⇒ 本支 §4/§7 那批 hygiene 提交
  已通过远端的 `ade60226`（「吸收另一台机器的 2D/3D hygiene 六提交」）进入 develop；
- `be685966` **不是** `gitee/develop` 的祖先 ⇒ 这是**内容分叉**，不是祖先落后，
  因此 develop 不能快进，必须先并再推。

远端新增 5 提交（`e78851e2..gitee/develop`）与本支的重叠面：

| 提交 | 内容 | 与本支的关系 |
|---|---|---|
| `ad6ca176` | develop 静态分析收口（lint/typecheck 两道转绿 + 三条红线探针入库）；`LBM2D/_core.py`、`LBM3D/_core.py` 各 1 行 | 门禁口径由此变成**合并后必须复跑**的两道 |
| `ade60226` | merge：吸收另一台机器的 hygiene 六提交（含 `LBM2D/_chemical` `_collision` `_evolution`…） | 与本支共享祖先，无冲突 |
| `934ffd16` | 移除 `data/SRdataset`（954 MB / 25 npz，零引用） | 纯数据 |
| `a479940d` | ax 物性属性桥登记门 + 移除 3D 死 MRT 率函数（`LBM3D/_core.py` −37 行、`LBM3D/_io.py` 的 `set_viscosity` MRT 注释 :129） | **同文件不同函数**：该注释块在 :129，本支改的是 :146-283 的多孔段 ⇒ 自动合并干净 |
| `6f9066a2` | docs：3D MRT 改前/改后双腿入账 | 只碰文档 |

`common/_shared_io.py` 远端**一次都没动** ⇒ 告示块落在干净基线上。合并
`8c8780b6` **无冲突**（`git status` 合并后为空）。

**合并树复验**（串行 JIT 环境，逐道次标明；44+2 = §9.8 同一模块）：

| 检查 | 命令 | 读数 |
|---|---|---|
| lint 门禁（develop 新增的口径） | `.venv/Scripts/python.exe -m ruff check src/ tests/ --quiet` | 绿（exit 0，无输出） |
| typecheck 门禁 | `.venv/Scripts/python.exe -m mypy src/LBM/config src/LBM/run src/LBM/util src/LBM/GEO src/LBM/common/_protocols.py` | `Success: no issues found in 28 source files` |
| 告示默认道 | `pytest tests/core/test_darcy_drag_stability_advisory.py -q` | **44 passed, 2 deselected**，66.02 s |
| 告示 slow 道 | `pytest tests/core/test_darcy_drag_stability_advisory.py -q -m slow` | **2 passed, 44 deselected**，124.50 s |
| 物性桥登记门（`a479940d` 新建，纯 AST 无 JIT） | `pytest tests/core/test_ax_property_bridge_registration.py -q` | **4 passed**，1.86 s |
| 语料普查复扫（纯 host） | `python scripts/experiments/lbm2d3d_explicit_drag_beta_census.py --edge=2` | **同读数**：180 扫描 / speaks 1（parkphys β=360）/ silent 21（最高 0.0495）/ implicit-channel 1 / undecidable 4 / out-of-scope 153 ⇒ 远端本轮**没有增删配置**，§9.6 那张账在合并树上照抄 |

⚠ 邻域两条多孔模块（`test_lbm3d_darcy_high.py` + `test_darcy_ladder_2d.py`，
17 项全道）在 §9.8 记的是**合并前的告示树**上 17 passed（1128.02 s）。合并树
（`8c8780b6`）上同命令复跑已补齐：**17 passed, 39 warnings，1115.31 s**
（18 min 35 s，退出码 0）。⇒ 两条读数各自绑定自己的码树但**判据一致**：
`a479940d`/`ad6ca176` 改了 `LBM3D/_core.py` 使离线缓存失效（冷编译），
耗时与热缓存腿同量级 ⇒ 编译抖动没有吃掉任何一条腿，合并树上邻域无回归、
告示也不在任何已验收多孔算例上假报警。

## 10. §6 第 4 条结案：`Trange` 不是「归一化口径」而是**硬钳制**（`feat/2d3d-darcy-drag-advisory`）

一句话结论：**该风险不止成立，而且比 §6.4 写的时候更糟。** `[0, 1]` 不是
「尺度选得不对」，而是作用在**归一化量**上的**逐步硬钳制** —— 所以带的两个端点
同时是整场运行的物理下限与上限。缺省 `[0, 1]` 与工厂自己写的 300 K 初值配对，
使**全部** config 驱动的热算例（含 `tests/misc/test_config_driven_run.py`
那条 `_thermal_runs`）长期跑在 1 K 场上，而判据只验有限性 ⇒ 这类门常年不响。

本轮迁移的是**守卫那一半**（四道，全部可证明中性）；ax 在这条上真正的结论
—— **删掉钳制** —— 是行为改变，**故意没有迁移**，判据与蓝图登记在 §10.7。

### 10.1 机理：钳制吃的是归一化温度，所以「映射」和「天花板」是同一个键

2D/3D 的宏量恢复每步把归一化温度过一遍钳制对：

| 格式 | 钳制点（`S = ti.min(ti.max(0.0, Σg), 1.0)`） |
|---|---|
| LBM2D | `LBM2D/_step_sources.py:540`（TS）、`:547`（TF）、`:741-748`（AA/ET 宏量，`ti.max(0.0,·)` 后 `ti.min(·,1.0)`）、`:848-855`（纯固体 TS） |
| LBM3D | `LBM3D/_evolution.py` 同类钳制 **10 处**（`:637`、`:685-686`、`:882-883`、`:1003`、`:1711-1712`、`:1806-1807`） |
| LBM_ax | 同一对 —— **已在 删除**，见 §10.7 |

`_step_sources.py:744-746` 的原注释把前提写反了：

> The physical range `[v_ref, v_ref+v_scale]` stays safely bounded by `[0, 1]` in normalized units.

不是「物理范围安全所以归一化落在 [0,1]」，而是「**归一化被钳在 [0,1]**，
所以任何带外的物理温度都不可能出现」。于是历史上三处能让一个算例静默毁掉
自己的温度：

1. **`_case_factory._default_thermal`** —— `build_case(temperature=True)` 曾发
   `Trange: [0, 1]` **同时**写 300 K 初值 ⇒ `norm(300 K) = 300`，第一次恢复就把
   全场钉到 `S = 1` = **1 K**。本轮改为 `[0.0, 2000.0]`（`_case_factory.py:316`）。
2. **`load_thermal_properties_{fluid,solid}`** —— `normalize.get("Trange", [0, 1])`
   ：有 `normalize:` 段而**不写** `Trange` = 静默拿到一条硬顶在 1 K 的带。
3. **没有任何加载期站点**把声明的物理温度对照它自己的带 —— 于是
   `fixedValue: 1500` 配 `Trange: [300, 1300]` 也照样「跑起来」，跑的是 1300 K。

前两条与 ax 记载的签名同族（「TF 轴行撞 1300 K 顶」「裸配置 10 s 撞 2000 K 钳制」
—— AGENTS 里 mode-16/mode-20 那两条生产签名就是**同一个键**在 ax 上的表现）。
另有一条独立的退化面：`v_scale = T_hi − T_lo`，所以 `hi == lo` 使
`get_normalized_value` 除零（0/0 → NaN 或 inf → 全场死），`hi < lo` 使**每一次
单调加热**都变成负的归一化值再被地板钳回起点。两者过去都不响。

### 10.2 判据台：四条腿（先写预测，后跑，跑完不改口）

`scripts/experiments/lbm2d3d_trange_clamp_probe.py`（`factory` / `rail` /
`fixed` / `census`；前三腿 import Taichi 并 JIT，`census` 纯 host 只读 yaml，
可与在跑的求解器并存）。预测写在首跑之前、原样留在 docstring 里。
在守卫落地**之后**的树上重跑（串行环境、`.venv/Scripts/python.exe`）：

| 腿 | 读数 | 角色 |
|---|---|---|
| `factory` | `Trange=[0.0, 2000.0]`；TF `S min/max = 0/0.164566`、phys `0/329.131 K`、**触地板 14/450 格**、触天花板 `0/450`；TS `S 0.15/0.15`、phys `300/300` | 「缺省仍然健康」的见证腿。它**修前**给的是 `S max == 1.0` 精确、phys max == `T_hi` == **1 K**、300 K 初值被销毁 —— 该读数出自守卫前的存档跑，现已无法从这条腿复现 |
| `rail` | 同一算例把带**显式**改回历史的 `[0, 1]` ⇒ **加载期 ValueError**：`initialCondition.thermal.TF = 300.0 normalizes to 300 for Trange [0.0, 1.0], i.e. strictly outside [0, 1]. The kernels clamp the NORMALIZED temperature to [0, 1] every step, so this case would silently run pinned at the band bound instead of at 300.0.` | 守卫在**真实 runner 路径**上的拒绝侧证据（单测门用桩件覆盖同一规则） |
| `fixed` | 与 `factory` 逐字相同（同带同初值同 3 步）| 交叉验证：修的是**缺省**，不是某条腿的特例 |
| `census` | 见 §10.4 表 | 中立性证明：守卫在跟踪语料上**零触发** |

探针自检是硬的：求解器腿带 `expect_raise`，未按要求抛错即
`SystemExit("expected a ValueError from the band guard, got none")` ⇒ 拒绝侧
退化会把探针本身跑红，而不是静默印一组「看着对」的读数。

### 10.3 落地的四道守卫

| # | 守卫 | 位置 | 拒绝什么 |
|---|---|---|---|
| 1 | `check_Trange` | `common/_shared_io.py:57`，由 2D `LBM2D/_io.py:317`、3D `LBM3D/_io.py:339`、ax `LBM_ax/_io.py:1613/1619` 的 `set_*_Trange` 调用 | 非列表 / 短于 2 / 非数值 / `not (hi > lo)`（同时兼拒 NaN 与倒序）。**放在 setter 里**，所以直接 API 路径（脚本、前端）与 loader 路径同受约束 |
| 2 | `_require_Trange` | `config/_config_loader.py:756`（调用点 :802/:888；`module.temperature=true` 而整段 `normalize:` 缺席时由 :794/:880 拒绝） | 「要温度却没有带」。报错**点名当前生效的缺省是哪一个**：2D/3D 的 `ScalarField` 构造默认是 `v_ref=0, v_scale=1`（即 [0,1]），而 ax 是 `300/2000` —— 同一句「用了默认带」在两族上含义相反，不点名就是假可诊断 |
| 3 | `_check_T_in_band` | `app.py:180`；挂在热 IC（`T`/`TF`/`TS`，:958）、每个 `fixedValue`（含**隐式**缺省值）、ramp 的 `start` 与 `end` | 归一化后**严格**落在 `[0, 1]` 之外的声明温度。端点**含**在内 ⇒ 见 §10.4 |
| 4 | `check_ramp_rate` | `common/_shared_io.py:94`，接线 `app.py:244`（TF ramp）/`:285`（TS ramp）与 `config/_config_loader.py:1067`（辐射 `Tambient` ramp） | 步进器积不出来的速率。语义：`val = min(start + rate·t, end)` ⇒ `end` 只是**上行**天花板；`rate < 0` 永远下行，越过 `end`、并在热面上越过 `T_lo` 地板进入同一静默整流；在 `Tambient` 腿上还会穿过 0 进入**符号翻转的 T⁴ 驱动**。用 `not rate >= 0.0` 写，顺带拒 NaN。放在 `set_*_BC` **之前** ⇒ 被拒配置不会留下「BC 已盖章、ramp 未登记」的半套状态 |

3 + 4 合起来给出的是**轨迹级**保证：端点在带内且 `rate >= 0` ⇒ 整个 ramp 期间
面上的值恒在带内（步进器单调、被 `end` 封顶）。加载期只看两个端点拿不到这个
结论 —— 这正是第 4 道存在的全部理由。

两条实现细节值得记：

- **YAML 1.1 把无符号指数记法（`1e-3`）读成字符串**，历史上报错发生在 Taichi
  字段赋值深处。守卫不复用那条路径，先 `_as_physical_temperature`（`app.py:167`）
  / `_num` 做数值修复并在坏键上点名，等于顺手把这条老坑也收在同一个位置。
- **加载顺序使两道守卫看到最终带**：`run/runner.py:276` 建求解器 →
  `:301` 热物性（带在此定稿）→ `:313` BC → `:394` IC，所以 §10.3 的 3 号
  校验读到的 `v_ref/v_scale` 不可能是「将被后面覆盖的中间值」。

### 10.4 语料中性：守卫为什么可以既严格又零破坏

`census` 腿（纯 host，读跟踪中的 yaml） 读数：

| 量 | 读数 |
|---|---|
| 温度使能的跟踪配置 | **163** |
| 声明温度**严格**带外（守卫会 raise） | **0** |
| 无可用带可判（`_require_Trange` 会 raise） | **0** |
| ramp `end` 恰好坐在 `T_hi`（允许，运行时才到达） | **6** |
| ramp `end` 严格带外（守卫会 raise） | **0** |
| 贴**下**界的受检声明（`eps = 0.02` 内） | **544**，跨 **122** 配置 |
| ramp 块（BC 热面 + 辐射） | **15** 块 / 9 文件，`rate` **全部 10**（无一依赖缺省） |

**端点含在内 = 中立性的唯一杠杆**。544 处贴着 `T_lo` 的声明就是「环境温度 =
`[300, …]` 的下限」这一常规写法，6 处 `end: 1300` 恰在 `T_hi` 是炉温爬升段刻意
把钳制当上限用（`configs/park_micro_tga_ax_v2clamp.yaml` 干脆把这层意思写进了
文件名）。一条「必须严格落在内侧」的规则会在这 550 处全部 raise；一条「只拒
严格带外」的规则在 163 条配置上一处都不响，却把 §10.1 那三类真实缺陷
（1 K 缺省带 / 无带兜底 / 带外 fixedValue）全部挡在加载期。**这就是本仓库
「正确配置行为零变化、写错的配置从静默错跑变响亮报错」那条 hygiene 原则**，
与 ax 09-26 审计同一口径。

那 544 处贴下界不是「没事」：它们意味着这些算例里任何**低于环境**的冷却都会被
整流到地板。本轮**故意不管**这一类（见 §10.7 —— 它的正解是删钳制而非再收紧），
但把量写在这里，以免将来有人把「零 raise」读成「零暴露」。

回归侧的自洽门：`tests/core/test_trange_band_guard.py`
（`test_corpus_is_neutral_to_the_band_guard`，`checked > 1000` 活性自检）+
`test_corpus_ramp_rates_are_integrable`（扫**全部**跟踪 yaml 而非仅热配置 ——
只带辐射段的配置没有 `module.temperature`， thermal-only 扫描会整批漏掉它；
`found >= 15` 同样是不扫东西就恒绿的活性自检）。

### 10.5 唯一的测试漏斗成本

`tests/core/test_static_audit_fixes.py::TestS10AxOnlyKeys` 的四条合成夹具此前
不带 `normalize` 段 ⇒ 2 号守卫生效后按契约拒绝它们。处置 = 给四条夹具各补
`"normalize": {"Trange": [300, 1300]}`，**不是**放宽守卫。合起来
`test_trange_band_guard.py` + `test_static_audit_fixes.py` = **67 passed**。
在 §10.8 那轮串行验收里，这是**唯一**被改到的既有测试文件 —— 其余道次（含热
config 驱动的 `test_config_driven_run`、`test_end_to_end`、`test_evo_udf_2d3d`、
3D 气相反应、F06、ax 固相 K / hygiene / 物种守恒）都在**未修改**的夹具上照旧绿。

### 10.6 开放读数：TF 有 14/450 格坐在地板上，原因未定位

`factory`/`fixed` 腿里 TF 最小值**恰好**是带底（`S = 0`，即物理 0 K；14 格），
而 TS 全程稳定在 300 K。已核对并**排除**的假设：隐式 `fixedValue 0.0` ——
工厂在无 `bc` 参数时发的是 `thermalFluid: {type: zeroGradient}` /
`thermalSolid: {type: none}`（`_case_factory.py:116-117`，两者都**没有** `value`
键），而 `ScalarField` 的缺省 BC 是 `[BC.periodic] * 4`（`_scalarField.py:95`）。

⇒ **登记为未解释，不写成结论。** 注意它不是本轮守卫造成的（守卫只看声明值、
不写场），也不是「3 步内的物理」——3 步、300 K、无源项的场出现 0 K 格值得单独
一支探针。下一步先读那 14 格的坐标（入口列？角格？）再看是谁写的 `S`。

### 10.7 **故意没有迁移的那一半**：ax 的结论是「删掉钳制」

本轮最重要的判读修正：这条 ax 结论的**权威内容不是守卫，而是移除**。

- **代码**：`LBM_ax/_flow.py:2765-2777`（ 用户定案）——
  `Trange [Tmin, Tmax] is a LINEAR MAP, not a physical limit … S outside [0, 1]
  extrapolates the mapping linearly (T = v_ref + S·v_scale) in BOTH directions —
  **no floor, no ceiling**`；runaway 防护交给速度限幅 + scarcity scaling，
  **不靠温度钳位**。
- **量化证据**（`tests/docs/experiments/ax_thermal_defects_derivation.md`
  §病灶 1）：机理 = 被钳住的宏量在下一步碰撞里造出 `feq(T_clamp)`，于是
  ① 地板钳制把带底处的数值下冲**整流成净加热** —— 闭合探针实测 **3.6× 假热**，
  Bessel 冷瓣被钉在带底、衰减只走到解析值的 **64 %**；② 天花板**静默冻结**
  一切「炉温 + 放热超过 `T_max`」的算例（879 K 炉的 R4 放热即此），并毒化焓账本。
- **ax 的四步修复蓝图**：(1) 不钳**状态**（可选一条很宽的护栏带，如 `[-2, +3]`，
  只挡 NaN 级灾难）；(2) 钳制移到**读速率**的站点（Arrhenius LUT、换热、辐射、
  容量）；(3) 分布-宏量一致性；(4) 门 = `test_no_nan_after_10_steps_chem` 家族
  + 新探针「均匀 300 K + 纯吸热源 ⇒ TS **允许**掉到 300 K 以下且总量守恒」
  + micro-TGA 20 s 腿在固定观测口径下核对。

**为什么 2D/3D 不跟**：删钳制是**行为改变** —— 它移动每一条已验收热腿的轨迹
（`_case_factory`、`park_*`、`thick_particle_*` 全族），按本仓库的规矩需要一个
独立专项 + 语料级重归档才能做，不属于「迁移一条 ax 审计结论」的范围。本轮迁的
守卫那一半是**可证明中性**的（§10.4），两半因此分开记账。

**ax 蓝图第 (2) 步在 2D/3D 已有一半基础设施**：读速率侧的温度钳制早就共享在
`common/_reaction_base.py:30`（`ARRHENIUS_T_MIN = 300.0`）与 `:464`
（`T_clamped = ti.max(ARRHENIUS_T_MIN, ti.min(T, ARRHENIUS_T_MAX))`）——
即化学 LUT 不依赖宏量钳制就已经安全（ax 注释里那句「负 S 是合法物理态，
下游 Arrhenius LUT 自带钳制」在 2D/3D 同样成立）。**换热 / 辐射 / 容量三处
仍无对应读数钳制**，所以真要删 2D/3D 的钳制，缺的是那三处 + 归档重跑。
`_step_sources.py:744-746` 那句假前提注释本轮**未改**（它属于「删钳制」那次
一起动的文本，改早了会让读者以为钳制已经不在了）。

### 10.8 验收（标明道次）

**先说树身份**（这轮验收踩到的环境问题必须写进账）：改动集最初在 `D:/YZS/lbm`
主工作树上跑完（见下表两轮），随后被工具侧 `git stash` + `reset` 收走并切到了
另一分支。本轮把 `stash@{0}` 在**隔离工作树** `D:/YZS/lbm-wt-trange`（分支
`feat/2d3d-darcy-drag-advisory`，基线 `42fae096`）上 `git stash apply` 恢复
（干净应用，11 files changed, +493/−34），并把两份未跟踪证据文件
（`scripts/experiments/lbm2d3d_trange_clamp_probe.py`、
`tests/core/test_trange_band_guard.py`）复制进去。**在不并行跑 JIT 的前提下**
于该提交树上重跑了两条不碰 Taichi 编译的道次：

```
.venv/Scripts/python.exe -m pytest tests/core/test_trange_band_guard.py tests/core/test_static_audit_fixes.py -q
    → 67 passed in 9.24s          # §10.5 的 67 由此在提交树上证实
.venv/Scripts/python.exe scripts/experiments/lbm2d3d_trange_clamp_probe.py census
    → 163 / 0 / 0 / 6 / 0 / 544(over 122) / 0   # 与 §10.4 逐字相同
```

⇒ 下面「语料中性」与「67 passed」两行描述的就是被提交的内容；JIT 道次描述的是
内容相同（stash 干净应用）但组织方式略有差异的同一改动集。

**判据台四腿**（`scripts/experiments/lbm2d3d_trange_clamp_probe.py <leg>`，
串行环境 `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
TI_CPU_MULTI_THREAD=0`；两轮读数一致）：

| 腿 | 命令 | 实测读数 |
|---|---|---|
| `factory` | `... probe.py factory` | `Trange=[0.0, 2000.0]` IC 300、3 步：TF `v_ref=0 v_scale=2000`，`S min/max = 0/0.164566`（物理 `0/329.131`），**在轨格数 floor 14/450、ceiling 0/450**；TS `S=0.15/0.15`（= 300/300 K），两轨均 0/450。rc=0 |
| `rail` | `... probe.py rail` | 历史缺省带 `[0.0, 1.0]` + 工厂自己的 300 K 初值 ⇒ **加载期 `ValueError`**：`initialCondition.thermal.TF = 300.0 normalizes to 300 for Trange [0.0, 1.0], i.e. strictly outside [0, 1]`，消息并指向「修复前它整场静默按 1 K 跑」——即 `factory` 腿读到的那个带底。rc=0（预期拒绝腿） |
| `fixed` | `... probe.py fixed` | 与 `factory` 逐字相同（`S min/max = 0/0.164566`、floor 14/450、TS 恒 300）⇒ 修好带之后读数不变，§10.6 那 14 格与守卫无关 |
| `census` | `... probe.py census` | §10.4 的中性普查（163 热配置 0 拒绝 / 6 条 ramp `end` 恰在上界 / 544 条贴着下界 / 0 条无法判定） |

**pytest 道次**（默认 `-m 'not slow'` 会把其中 6 条整模块 deselect，故一律显式
`-m "slow or not slow"`；每条一个子进程，串行）：

| 道次 | 模块 | 结果 | 用时 |
|---|---|---|---|
| band-guard-unit | `tests/core/test_trange_band_guard.py` | 48 passed | 6.64 s |
| cfg-driven | `tests/misc/test_config_driven_run.py` | 4 passed | 150.75 s |
| end-to-end | `tests/misc/test_end_to_end.py` | 9 passed | 22.57 s |
| evo-udf-2d3d | `tests/core/test_evo_udf_2d3d.py` | **见下方争议条目** | 670.60 s |
| gasrxn-3d | `tests/flow/test_lbm3d_gas_phase_reaction.py` | 3 passed | 865.22 s |
| f06-2d | `tests/flow/test_f06_competing_reactions.py` | 1 passed | 279.78 s |
| ax-solidk | `tests/axisym/test_ax_solid_k_species.py` | 12 passed | 215.46 s |
| ax-hygiene | `tests/axisym/test_ax_format_hygiene.py` | 28 passed | 55.33 s |
| ax-species-conserv | `tests/axisym/strict/test_guo2009_species_transport_conservation.py` | 2 passed | 131.77 s |

**一处必须记账的矛盾读数（唯一未结项）**：上表的八条 JIT 道次来自
`_tmp/band_guard_full.log`（21:31:07→22:12:58，`FAILURES: none`），但**同一台
机器上还有一轮更早的启动** `_tmp/band_guard_lanes.log`（约 21:11→21:51:45），
两轮**重叠了约 20 分钟**——这违反本仓「绝不并行跑 pytest/JIT」的纪律，所以两轮
里任何分歧都不能直接判成代码问题。两轮的分歧**恰好只有一条**：
`evo-udf-2d3d::test_2d_udf_keys_plumb_and_run` 在前一轮 `1 failed, 3 passed`，
在后一轮 `4 passed`。失败签名**不是物理断言**，而是 Taichi 的源码归属错位——
traceback 指 `_shared_io.py:313 in has_nan_v`，打印出来的却是 `add_species` 的
签名，最终死在 `assert args.kwonlyargs == []`。本轮守卫正是在
`_shared_io.py` 前部插入了 `check_Trange` / `check_ramp_rate`（行号整体下移），
旧源码快照 + 离线缓存（同一运行里 `ticache.lock` 争用告警全程存在）就能造出这
个假象。**处置 = 不写成已通过**：该腿需要在提交树上**单跑**裁决；当前机器上
有用户自己的 axgrid 求解腿在运行，不得插入并行 JIT，故登记为待办。

**ramp `end` 顺序修复与这些读数的关系**（避免读者误以为读数出自旧代码）：
「校验 `end` 早于盖章」的重排发生在前一轮启动之后。它只改**拒绝路径**的落地
时机，而 `census` 实测语料中「ramp `end` 严格越界」= **0 条** ⇒ 没有任何配置
走到那条分支，JIT 道次的读数不受重排影响。unit 道次在重排后单独复跑过
一次（48 passed，6.81 s）。

**补记：争议腿的机制有结构性证据（不需要 JIT）**。把失败 traceback 的行号对着
两个版本的 `_shared_io.py` 核了一遍：

| | `has_nan_v` 定义行 | 该行号处的实际内容 |
|---|---|---|
| 提交树（本改动集） | **385** | 313 行 = `def add_species(self, name, *, fixed=..., molar_mass=..., is_solid=...)`（**带 keyword-only 形参**） |
| 基线 `42fae096` | **318** | 313 行落在 `has_nan_v` 前面的 kernel 块内 |

⇒ 报错信息「`_shared_io.py`, line 313, in `has_nan_v`」= **一条记录着旧源码
位置的编译请求，配上了新文件同一行号的内容**，于是 Taichi 的 AST 变换器把
`add_species` 的签名当成 `has_nan_v` 的函数体去建，死在
`assert args.kwonlyargs == []`。偏移量与本轮对该文件的 `+70/−2` 同量级，
且**同一内容在另一轮里 4 passed**（非确定性）⇒ 归「陈旧源码快照 / 离线缓存」
这一环境类（AGENTS 记载的 `ticache.lock` 争用即它的可见面），**不是**行为变化。
绿色主张仍需一次**无并行**的单跑裁决；本轮机器上用户的 axgrid 求解腿在运行，
按「绝不并行跑 JIT」的纪律不插入，登记为待办。
