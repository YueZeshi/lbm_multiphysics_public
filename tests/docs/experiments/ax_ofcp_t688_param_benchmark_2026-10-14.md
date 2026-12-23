# ax OF 参考例参数对标（688 K）——三条读数、两条修复、一条够不到

日期： ｜ 分支：`feat/ax-idealgas-expansion-source` ｜ 作者：Sylvain (ZeshiYUE)

这一批把 ax 688 K 热解腿从「文献参数」换到 **OF 参考例（porousGasificationFoam）自己的
真实参数集**上跑，再与实验/文献对标。结论是**之前算的确实不对**，但不对的地方与最初
怀疑的地方不是同一处：真正的除数错误（`rhos` 冻结）**本轮没能修到**，能修到的两处
（球面面积份额、UDF 常量表达式）已修并各自带齿验证。下面每一条都给出可复核的读数。

---

## 0. 夹具与归档

- 配置：`configs/ax_ofcp_T688*.yaml`（本轮新增 8 份，见 §6）。
- 时间：`DT = 5e-3 s`，`endTime = 1200 s` ⇒ **240 000 步/腿**；checkpoint 每 10 000 步。
- 网格：`nr=41 / nz=68`；checkpoint 里 `solid>0` 的格 = **281**。
- 归档：`ckpt_ofcp_T688*/step_*.npz`（15 条腿全部跑满 1200 s）。
  ⚠ `ckpt_*/` 在 `.gitignore`（`.gitignore:138`）⇒ **只提交配置与仪器，不提交输出**。
- 对标对象：OF 例的真实属性 + 实验炉温 688 K；`te`（`Y_char = 1` 的时刻）是主判据。

---

## 1. 读数 A：`rhos` 冻结 —— 三本固相热账除以一个不动的除数

**量化（`ckpt_ofcp_T688*/step_0240000.npz`，中位数，`solid>0` 的 281 格）：**

| 腿 | t=1201 s 的 `rhos / Σ(solid FIX)` |
|---|---|
| `ckpt_ofcp_T688`（归档基线） | **4.04828** |
| `ckpt_ofcp_T688_rhosfix` | **4.41827** |
| `ckpt_ofcp_T688_noLTNE` | 4.47101 |
| `ckpt_ofcp_T688_strictgeom` | 4.55841 |
| 全部 15 条腿 | **4.01 … 4.56**（t = 0 时恒为 **1.000**） |

**为什么这是错的**：`rhos` 是**表观固相密度**，其定义就是 `Σ(solid FIX)`（代码与 docstring
都这么断言）。固相烧掉后 `Σ(solid FIX)` 掉到 142 kg/m³，而 `rhos` 仍是 630；三本固相侧
热账（LTNE 交换 / 反应热 / 出生焓）除的是 `cp·rhos` ⇒ **除数是初值**，在 t = 1200 s
偏 4 倍。这不是「口径选择」，是**除数与自己声明的定义不一致**。

**本轮改动**：`_ab_refresh_rhos`（env `DSH_AX_REFRESH_RHOS`，默认 ON）把 `rhos` 的写
从 `poro_evo` 门里解耦出来 —— 刷新一旦运行，`rhos` 就跟随 solid FIX 账本。

### 1.1 REACH LIMIT：这条修复**够不到**它要修的腿（本轮最重要的反向读数）

写 `rhos` 的那一行在 `if env:` 里，而 `env = _evo_mask > 0`。`_evo_mask` **只**由
`set_porosity_evolution` / `set_darcy_udf` 写，而 `app.py:1156 / 1172` 只在配置声明了
`porosityEvolution` / `darcyUdf` 时才调用它们。**整个 `ax_ofcp_T688_*` 家族两个键都没有。**

活体探针（`scripts/experiments/ax_rhos_refresh_reach_probe.py`，夹具 `configs/ax_ofcp_T688_rhosfix.yaml`，
跑 4 步后敲掉一个 is_solid FIX 物种的 30 %，再步进 2 步）：

```text
poro_evo=False  darcy_udf_on=False  _ab_refresh_rhos=True  evo_refresh_interval=1
_evo_mask>0 cells = 0   solid>0 cells = 281
before: median rhos/Sum = 1
after : median rhos/Sum = 1.42857
rhos moved  : False  max|drhos| = 0
solid moved : False
Sum fell by : 1.42857
```

⇒ **刷新每步都在跑，却什么都不写**；`rhos` 仍冻结，战役腿仍拿旧除数（上表 4.048 /
4.418 就是**改动之后**的树跑出来的读数）。这条 flag 唯一真正生效的场合是
**standalone-darcy**（`darcy_udf_on` 为真而 `poro_evo` 为假）——那里刷新本来就在跑，
现在顺带写 `rhos`。

**登记为下一步（未做）**：给这些「没有演化区声明」的 config 一个 mask 源（或在核内换判据），
然后按仓规做**归档腿 A/B**。在那之前，`DSH_AX_REFRESH_RHOS` 的默认翻转对战役腿是
**惰性**的，不许当成已修。

---

## 2. 读数 B：球面面积份额按**格体积**分 —— 极点格被按整格加热

**现象**：`vtk_ofcp_T688_rhosfix_0.vts` 里 `radiation_surface` 在全部 **36** 个边界格上
是**同一个值 1.1279022**，而它们的固相占据率跨度 **0.0026 … 0.6000**。

**机理**：`_axis_sphere_cell_areas` 原式 `share = A_sphere · V_i / ΣV` ⇒ 每格拿到同一个
`S/V`。它当初是**故意**的（docstring 写着「uniform flux over the sphere」、让阶梯皮等温），
但温度增量是 `A/(ρ·cp)`，而 `ρ_solid = 1050·solid` 精确成立（实测 2.72/0.0026 = 1046、
630/0.6 = 1050）⇒ **极点格只持有整格 18 % 的固相，却拿整格的面积份额，每单位质量被加热
快 1/0.1803 = 5.5 倍**。

**实测后果**：极点探针在相图里高出实验 **5–9 倍**、赤道探针 1.4–1.9 倍；**同一个表面上
两点在 t = 100 s 差 61 K**。

**修复**：`share ∝ solid_i · V_i`。总量仍然精确（`ΣA_i = A_sphere · Σ(solid_i V_i)/Σ(solid_j V_j) = A_sphere`），
而单位质量增量 `A_i/(ρ_i V_i) ∝ (solid_i V_i)/(solid_i V_i) = const` —— 这才是
「球面均匀热流」真正要求的东西。取不到 `solid` 场时回退到体积加权（不抛错）。

**门**：`tests/core/test_analytic_radiation_area.py::test_area_share_is_solid_weighted`
（3 条腿：① 总量仍 = 4πR²；② 占据率跨 10× 时 `S/V` 必须跟着变；③ `S/V / solid` 必须均匀）。
同文件 fixture 还补了 `Lr`/`Lz` —— **此前 6/10 条腿死在 validator 里**
（`AttributeError: 'SimpleNamespace' object has no attribute 'Lr'`），所以
**面积分布一直没有门**，这正是本缺陷能活下来的原因。

**有齿（实测）**：把 `vol = b_vol[sel] * b_solid[sel]` 退回 `vol = b_vol[sel]` ⇒ 该腿红
（`S/V` 全格 5248.29157175，min == max）；恢复后 **11 passed**。

### 2.1 真几何上的验收读数（并行会话的 radfix 腿，`radfix_leg_verdict.md`）

上面那条 5.5 倍是从**占据率 0.18** 反推的估计；`paperprop_radfix` 腿（240k 步、`tmax =
698.58 K`）在**真实几何**上量出来的是：

| 帧 | `radiation_surface` 唯一值数 | `share` 之和 | 单位质量增量 `share/(rho_solid·V)` 的极差 |
|---|---|---|---|
| PRE-FIX `vtk_ofcp_T688_rhosfix_0.vts` | **1**（全格同值） | 2.0268300103e-06 | **151.849143×** |
| POST-FIX `..._radfix_0.vts` | **25** | 2.0268298965e-06 | **1.000000×** |

总量守恒到 5.6e-8 相对（代数上承诺精确 = `A_sphere`），只有**分配**动了。151.849×
正是 `solid_max/solid_min = 0.6/0.003951` —— 底部极点那个切片**每单位质量被加热快 152 倍**，
比估计的 5.5 倍更糟。探针层面：`max|TS_surface − TS_ofs|` 从**其余 15 条腿的 113…215 K**
降到 radfix 腿的 **11.22 K**；相图里极点探针**落到赤道探针上**（450/500/550 K 比值
1.09/1.13/1.59 对赤道 0.94/1.00/1.38，而 pre-fix 是 6.5/6.0/8.7 对 1.41/1.49/1.85）。

⚠ 该验收文档与本节的 radfix 腿**由并行会话产出，本批提交时尚未入库**；本节引用其读数，
出处是上面那个路径。它同时报告一个**真的输出路径事故**（见 §7.2）。

---

## 3. 读数 C：YAML 的浮点常量不是 AST

`emissivityUdf: "0.25"` 这种**纯数字**表达式会被 YAML 解析成 `float`，而 `ast.parse`
要求 `str` ⇒ 第一次 `load` 就崩（不是静默错，是崩）。修复 = `validate_expression` /
`compile_expression` 入口各加一行 `expr = str(expr)`。
门：`tests/core/test_emissivity_udf_seed_guard.py`。

---

## 4. 道次（绑本工作树，见提交信息里的 commit）

- `tests/core/test_analytic_radiation_area.py`：**11 passed**；有齿复验 **1 failed / 10 passed**（见 §2）。
- `compileall` / `ruff F821,F811,E9` / 常驻 shadow-def + merge-orphan 门：见 §5 合并记录。
- **ax 快道全量未跑**（成本 3 h 量级，且 `test_ax_temperature_mapping` 一个模块占 77 %），
  slow 道亦未跑 ⇒ 本批的读数只覆盖上面点名的门。

---

## 5. 合并记录（`origin/develop@c5de461e` → 本支）

- 分叉性质：`git merge-base HEAD origin/develop` = `f58b1470` = **本支 HEAD~3**；
  对方 15 提交（wood-sphere 标定战役 + 2D 稳定边巡检 + 批量测试归因），本支 3 提交。
  两侧**都独立修过「气侧热容 × 孔隙率」**这一处物理（对方 `e770e7f2` 用
  `porosity_at()` 铺 3 个站点，本支 `880a2f16` 用 `fluid_capacity()` + 开关铺 4 个站点）——
  但对方的实现经由本支 `d0285146` 那次合并**已经在本支祖先里**，所以合并树上没有重复计数，
  且本支最新的出生焓修复（`d1e51976`，cp 必须相消）在合并树上**逐字保留**（`_chemical.py:872`
  的 `REGRESSION FIXED` 段仍在，`denom` 形态在 `:887`）。
- 唯一文本冲突：`tests/core/test_analytic_radiation_area.py` 的 `_axis_border` fixture ——
  **两侧各自补了同一处缺失的 `Lr`/`Lz`**（同一处真 bug 被两边同时发现）。解冲突取本支侧
  （带成因注释），语义相同。
- 合并树上的门与读数见 `CONTRIBUTING.md` 本轮小节。

**合并提交 `97d35180`；合并树上的门（全部在合并树上跑）：**

- `compileall src tests scripts` **EXIT=0**；全仓 `ruff --isolated --select F821 src tests scripts`
  **All checks passed**；冲突标记扫描 **0**。
- 常驻门 `tests/misc/test_no_shadowed_definitions.py` + `test_merge_orphan_call_scan.py`
  + 本批四支门（面积 11、emissivity、capacity 9、evo-refresh）合跑 = **36 passed / 0 failed**
  （3 min 14 s）。
- **合并树上一枚红腿，已归因为「本支自己留下的陈旧门」并修掉**（提交 `487db424`）：
  `test_ax_fluid_capacity_volumetric.py::test_all_three_shared_callers...` 断言
  「≥3 个 `fluid_capacity` 读者」，而本支 `d1e51976`（出生焓恢复 cp 相消）**故意**把出生焓
  站点从该 helper 上摘掉 ⇒ 实测 "found 2"。归因是**量出来的**：合并树与 HEAD 在这支门文件、
  `_chemical.py`、`_step_sources.py` 上**逐字相同**（`_collision.py` 只有 develop 那 2 行
  `ti.max(cm, 1.0) → cm`）⇒ 红在 HEAD 上就存在，合并没有引入也没有掩盖。修法是**把判据换成
  物理决策本身**（新腿 `test_the_birth_enthalpy_companion_does_not_route_through_the_capacity`
  钉住 `denom = max(rho)` 且窗口内不得出现 `cap_f`），**有齿**：把 `cap_f` 种回窗口 ⇒ 该腿红
  并打出「cp must cancel」；种回文件已按字节还原。模块读数 **9 passed**。
- `tests/axisym/test_ax_evo_refresh_device.py` 在合并树上通过 ⇒ 本批对 `refresh_evolution_fields`
  的改动没有破坏它的 numpy oracle（该 oracle 的 `else` 分支按 `poro_evo` 门 rhos，夹具恒为
  `poro_evo=True`，所以**新默认路径它覆盖不到** —— 与 §1.1 的 reach limit 是同一件事，
  登记在 §7.1）。

---

## 6. 本轮新增/未入库清单

**入库**：8 份配置 `configs/ax_ofcp_T688_{eps025,eps035,h1e5,h5e4,paperprop,paperprop_radfix,rhosfix,strictgeom}.yaml`
＋ 3 个仪器 `scripts/experiments/plot_{four_arms_688,hotspot_700K,two_surface_probes}.py`。
**不入库**：`ax_perf_head_kernels.json` / `ax_perf_head_staged.json`（根目录性能 dump，属
未跟踪杂项）。

---

## 7. 未做（登记，不许读成已做）

1. **让 `rhos` 刷新到达 `ax_ofcp_T688_*` 腿**（§1.1）—— 本批最大的未决项，需要 mask 源 +
   归档腿 A/B。在那之前，这 15 条腿的固相热账**仍然按旧除数**算。
2. **radfix 腿已经跑了（并行会话），但它的 pre-fix 对照被一次输出路径事故吃掉了**：
   `ax_ofcp_T688_paperprop.yaml` 与 `..._paperprop_radfix.yaml` **共用全部三条输出路径**
   （`outputControl.vtk.path` / `sampling.output_dir` / `checkpoint.path`）且都 `clear: true`
   ⇒ radfix 腿**删掉了 pre-fix 腿的 61 帧 VTK、重写了它的 18 份 sampling CSV、覆盖了它的
   24 个 checkpoint**（`sampling_ofcp_T688_paperprop` 现在只含 radfix 的数据）。设计中的
   「同属性 pre/post 对照」因此**不存在**；§2.1 的 (a) 场算术（纯几何恒等式）与 (c) 相图不受
   影响。守卫已在 `sweep_leg_guard.py` 里武装（并行会话的改动，**本批提交时未入库**），但
   **尚未强制**。真 A/B 的两条便宜路径：给每条腿独立输出目录，或用
   `ckpt_ofcp_T688_paperprop/step_0010000.npz`（t = 50 s）做 checkpoint 重启 A/B
   —— pre-fix 代码 = **`7e657951^:src/LBM/app.py`**（本批之前，`git show HEAD:` 已是修后）。
3. 新配置注释里带 **GBK 有损编码**（`锛歄F 鐨?te` 一族，与 `src` 里登记过的 252 处同源）。
   按仓规**不猜着改**，只登记。
4. ax 快道全量 / slow 道未跑（§4）。
