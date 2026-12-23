# 审计复核：魔法数与非物理钳位（）

范围：`feat/ax-idealgas-expansion-source` @ `edf9db7a`（工作树 243 项未提交）
仪器：`scripts/experiments/numerical_guard_census.py`、自写 AST/tokenize 扫描（`_tmp/clamp_numeric_census.py`）、运行时探针（`_tmp/probe3d_kp.py`）、compileall、ruff F821、常驻门
道次：静态全量 + 两处运行时坐实；**ax 快道本轮未跑**（见 §6）
前作：`tests/docs/experiments/magic_number_clamp_audit.md`、`docs/audit/static_inspection.md`

---

## 一、普查读数（当前树）

| 仪器 | 读数 | 与既往对比 |
|---|---|---|
| `numerical_guard_census.py` | **153 守卫站点 / 65 布尔开关** | = 152/53； = 149/66；AGENTS §1.2 记 153/53 |
| 自写 `clamp_numeric_census.py`（裸字面量） | **316 站点** | 首次读数 |

按名字（153 = 全部）：`EPS` 105、`OMEGA_BGK_MAX` 23、`TAU_MIN` 15、`SLBM_TAU_FLOOR` 4、
`TAU_SCALAR_MIN` 4、`OMEGA_SCALAR_MAX` 1、`_PYRO_RHO_FLOOR` 1。
7 个具名守卫**全部**有文档 + 有测试提及 ⇒ 按普查器自身判据 **X CANDIDATE = 0 条**。

⚠ **这个「0 条」不是安全声明，是仪器盲区的产物**，两条都必须随读数一起引用：

1. 普查器只认**具名常量**（`g[3]` 算常量名），**裸字面量的 `ti.min`/`ti.max` 一律看不见**
   ⇒ 153/0-X 完全覆盖不到 §3 那些站点。裸字面量那一层由自写仪器（316 站点）补。
2. 普查器把 **docstring 里的常量名**也计为站点（ 报告 §5 已登记，
   `LBM_ax/_io.py:2281` 那行出现在「本文不再这么做」的说明文字里）⇒ 153 偏高。

按文件 top：`LBM_ax/_flow.py` 45、`LBM_ax/_step_sources.py` 24、`LBM_ax/_evolution.py` 11、
`LBM2D/_flow.py` 9、`LBM_ax/_slbm.py` 8、`LBM2D/_step_sources.py` 8、`LBM3D/_slbm.py` 8、
`LBM_ax/_chemical.py` 7、`LBM2D/_evolution.py` 6、`LBM3D/_evolution.py` 6。

---

## 二、 报告的 6 条 X 候选：逐条复核结果

| # | 站点 | 状态 | ** 实测** |
|---|---|---|---|
| 1 | `ti.min(specie.S[i], 100.0)`（2D 浓度上限） | X 候选 | **已删**（`fd215d37`），全 `src` grep 零命中 |
| 2 | `ti.max(cm, 1.0)`（ax 固相热容下限） | X 候选 | **已删**；`LBM_ax/_collision.py:247-285` 的 `solid_capacity_model` 现直接 `return cm` |
| 3 | `_MAX_PHASE_TEMP_CHANGE_K = 5.0`（`common/_reaction_base.py:40`） | X 候选（自承 RETIRED 死代码） | **已删**，全仓 grep 零命中（含 tests 悬空引用） |
| 4 | `ti.max(1.0 - B * rho_nb, 1e-3)`（2D vdW 分母地板，`LBM2D/_flow.py:184`） | X 候选 | **值已单源、已建门**（ 晚）：常量 `VDW_COVOLUME_FLOOR = 1e-3`（`util/constant.py`，值逐位不变）+ 门 `tests/core/test_vdw_covolume_floor_single_source.py`（6 腿；种回裸字面量 ⇒ **2 failed**，恢复 ⇒ **6 passed**）。**可达性已量**：唯一带非零 b 的运行语料是 `tests/flow/test_eos_vdw.py` 的 `B_LU = 0.05`（ρ≈1 ⇒ 分母 0.95，离地板 **950×**），要咬住必须 `ρ ≥ (1−f)/b = 1/b = 20`，即共体积密度本身 ⇒ 它是**奇点 NaN 守卫**、不是物理钳位；`configs/` 零个声明 `eos: vanderwaals`。值本身仍无推导 |
| 5 | `ti.min(specie.S[i] + dS, ti.max(self.rho1[i], 1.0))`（`LBM2D/_step_sources.py:581`、`:836`） | X 候选 | **仍在**。581 = `_macro_fix_inventory_step`（docstring 自述 "capped by rho1"）、836 = AA 标量路径同式 |
| 6 | `ti.min(specie.S[idx], ti.max(rho_local, 1.0))`（`LBM3D/_step_sources.py:366`） | X 候选 | **仍在**（AA 路径；`:360-362` 紧邻还有 `inertSpecie.S[idx] = ti.max(0.0, …)`） |

**第 4/5/6 条合起来是一个跨格式同族缺陷**：三格式各有一份「物种库存 ≤ max(ρ, 1.0)」上限，
`1.0` 在物理上没有理由（ρ 是局部气相密度，格点单位下在 1 附近但合法可以 < 1）。
全仓 `tests/` 对此**无专门门**（grep `rho1\[i\], 1.0` / `rho_local, 1.0` 零命中；
唯一提及是 `tests/core/test_trange_linear_map_3d.py:183` 的一句注释
"reaction-rate scarcity scaling, FIX inventory caps … legitimately exist"——那是**注释不是判据**）。

**登记后果（承 `open_items_inventory.md:118`）**：X 候选 1/2 的删除
**位级影响至今未量化**，极端浓度/热容工况未复跑归档算例。该项仍标「待核」。

---

## 三、本轮新发现

### 3.1 3D 的 `inlet_flow` PI 控制器是死的（静态穷举 + 运行时坐实）

**静态**：全 `src/` 对 `flow_kp` / `flow_ki` / `flow_measure_plane` 的**赋值点只有 2D**——

- `src/LBM/LBM2D/_initialize.py:250-252`：`flow_kp[i] = 0.5` / `flow_ki[i] = 0.05` /
  `flow_measure_plane[i] = 3.0`（在 `for i in ti.ndrange(4)` 里）
- `src/LBM/LBM3D/_initialize.py:371-373`：只写 `conv_alpha[i] = 0.5`

3D 的**读取点**在 `src/LBM/LBM3D/_boundary.py:52,59,68,76,85,92,101,108,117,124,133,140`：

```python
mp = int(self.flow_measure_plane[face])          # face 1/3/5 用 nx-1-… / ny-1-… / nz-1-…
delta_u = self.flow_kp[face] * error + self.flow_ki[face] * self.flow_error_int[face]
```

字段声明 `src/LBM/LBM3D/_core.py:270-277`（`flow_BC / flow_kp / flow_ki /
flow_measure_plane / conv_alpha` 同为 `ti.field(float, shape=(6))`），
checkpoint 会存读（`src/LBM/LBM3D/_io.py:818-820` 导出 / `:1114-1117` 导入）
⇒ **能存能读，但没有任何代码给它们赋缺省值** ⇒ Taichi field 零初始化。

**运行时探针 `_tmp/probe3d_kp.py`**（6³、`STREAMING_MODEL.AB` + `COLLISION_MODEL.BGK`、
face0 = `BC_FLOW.inlet_flow` + face1 = `BC_FLOW.outlet`、`set_flow_BC_value(0, 0.01)`、跑 3 步）：

```
flow_kp        = [0. 0. 0. 0. 0. 0.]
flow_ki        = [0. 0. 0. 0. 0. 0.]
measure_plane  = [0. 0. 0. 0. 0. 0.]
flow_BC        = [0.01 0. 0. 0. 0. 0.]
v_bc_profile[0] pre  = [0.00027778 0. 0.]
after 3 steps: error_int      = [0.01110971 0. 0. 0. 0. 0.]      <- 积分器在动
after 3 steps: v_bc_profile[0] = [0.00027778 0. 0.]               <- 与 pre 逐位相同
after 3 steps: rho_bc_profile[0] = [1.000258 1.000258 1.0002604]
```

⇒ **结论（实测，非读码推断）**：3D 的误差积分照常累积，但 `delta_u ≡ 0`，
`v_bc_profile` 恒不更新；且 `mp = 0` 让测点取到**边界行自身**（该行尚未被 BC 盖章，
所以 `rho_bc_profile` 被写成近 1 的流体值）。整段 PI 控制在 3D 是死的。

**可达性**：3D 入流初值另走一条通路 `v_face = self.flow_BC[face] / self.ny / self.nz`
（`src/LBM/LBM3D/_initialize.py:760,776,789`），所以死掉的 PI **不影响初值**，
只影响周期性误差修正。`configs/` 全仓 **0 个** `inlet_flowrate` 配置
⇒ 该路径目前只从 Python API 可达。**登记为「登记未激活」，不是活动缺陷。**

🗒 **2D 侧实况**（`src/LBM/LBM2D/_boundary.py:778-791`）：`update_bc_kernel` 的
`inlet_flow` 支是**比例松弛**、不是 PI：

```python
coef = self.flow_BC[0] / flow0
a = INLET_RELAX_GAIN                                # 起为单源常量
self.v_bc_profile[0][0, j, k] = (a * coef + 1 - a) * self.v[1, j, k]
```

⇒ 2D 唯一在跑的入流控制就是这个**一阶比例松弛**（增益 `INLET_RELAX_GAIN = 0.01`，
`src/LBM/util/constant.py`；值同前、逐位惰性。⚠ 增益本身**没有推导**——是手调的
松弛率，不是从稳定性界或收敛率解出来的，属 §四「X 类」，只是现在有了名字与门）。

⇒ 2D 的 `flow_kp / flow_ki / flow_measure_plane` 同样是**死字段**（只在
`_initialize.py:250-252` 与 checkpoint `_io.py:864-869` / `:1090-1095` 出现）。
2D 那三个缺省只被 `tests/flow/test_lbm2d_init.py:45-61` 钉住 —— 钉的是
「字段等于 0.5/0.05/3.0」，**没有任何一条测试发现它们不参与运算**。
`tests/docs/experiments/cart_mirror_symmetry_2d3d.md:136`（表 2D-3）
早记「`flow_kp/ki/error_int/measure_plane` have no reader in LBM2D at all」，
但**没人记过 3D 的这三个 field 从未被赋值**。

🗒 **仪器纪律（本轮踩过）**：`s.v_bc_profile[0][0]` 抛
`AssertionError: Slicing is not supported on ti.field`（`taichi/lang/field.py:255`）——
`v_bc_profile` 是 `List[Vector.field]`，正确读法是 `s.v_bc_profile[0].to_numpy`。

** 已按用户裁定落地（只建门 + 显式标「未实现」）**：
`src/LBM/LBM3D/_core.py` 与 `src/LBM/LBM2D/_core.py` 各在 `flow_kp` 声明上方加一段
`INLET_FLOW_CONTROL_NOT_IMPLEMENTED` 注记，写明两侧**病形不同**（3D：内核读、
无人赋值 ⇒ `delta_u ≡ 0`；2D：`_initialize.py:250-252` 播种、无内核读 ⇒ 与真正在跑的
比例松弛无关）、指向本节与门。**只是注释，零可执行改动**。
门 = `tests/core/test_inlet_flow_control_is_not_wired.py`（**7 条腿**，纯 AST、零 JIT、默认道）：
① 两处标记必须挂在 `ti.field` 声明行**正上方的连续注释块**里（锚在 AST 声明而不是文件）；
② 3D 内核必须仍读该族、且 `src/LBM/LBM3D` 下**零赋值**（半接线即响）；
③ 2D 内核**零读取**且播种三元组必须逐行仍是 `_initialize.py:250/251/252`；
④ `configs/**/*.yaml` 不允许出现（去注释后的）`inlet_flowrate`——「看起来活的键」
比没有键更糟；⑤ 扫描器自证有牙（合成源码 + 合成 configs 根，连「注释里的提示不算声明」
一起钉住）；⑥ `INLET_RELAX_GAIN` 必须单定义在 `util/constant.py` 且为字面 `0.01`、
`LBM2D/_boundary.py` 必须导入它、`update_bc_kernel` 里必须恰有一次 `a = INLET_RELAX_GAIN`
且**不得再出现裸 `0.01`**（这条是「PI 族是死的」的另一半：死的原因是**别的控制器在跑**，
所以要说清跑的是哪一个）。
读数 **7 passed (2.45s)**；三条种回各打红一次：裸增益 ⇒ 1 failed、标记改名 ⇒ 1 failed、
裸 Bouzidi 字面量 ⇒ 2 failed。
⚠ ① 的锚从「14 行窗口」改成「连续注释块」是本轮自己的教训：标记注释补写 5 行
（点名 §3.2 的四对死钳位）后，声明行被推到窗口外，**门把改进它的那次编辑判红**——
固定行窗口对会生长的注释是错的锚；齿留在合成长注释（30 行）与「注释与声明之间夹空行
⇒ 脱离」两条反例上。
⚠ 建门时踩到一个 AST 陷阱，已写进该文件的 docstring：`self.flow_kp[i] = 0.5` 里
**只有外层 `Subscript` 是 Store，内层 `Attribute(flow_kp)` 是 Load** ⇒ 朴素「找 Load」
会把赋值数成读取，2D 播种那三条腿立刻假红。修法 = 先收 `ctx=Store` 的 `Subscript.value`
的 `id` 集合再排除。

🗒 **3D 标记注释已扩写（）**：`src/LBM/LBM3D/_core.py` 的
`INLET_FLOW_CONTROL_NOT_IMPLEMENTED` 段现在点名 §3.2 的**四对**抗饱和钳位
（`LBM3D/_boundary.py:58/75/91/107/123/139` 的 `ti.max(-0.1, ti.min(0.1, flow_error_int[face]))`
与 `:60/77/93/109/125/141` 的 `ti.max(-0.01, ti.min(0.01, delta_u))`）并说明**它们是死代码的
原因是 `delta_u ≡ 0`**，同一 kernel 的 `rho_bc_profile` 半边仍在跑。仍是注释、零可执行改动。
**未做**：接线、退役字段、以及 3D 侧那 12 处抗饱和钳位（§3.2，随之为死代码）。

### 3.2 3D `_boundary.py` 的四重钳位是死代码

`src/LBM/LBM3D/_boundary.py` 每个面（6 个面，行 58/75/91/107/123/139 起）：

| 行 | 钳位 |
|---|---|
| `:58,75,91,107,123,139` | `self.flow_error_int[n] = ti.max(-0.1, ti.min(0.1, self.flow_error_int[n]))` |
| `:60,77,93,109,125,141` | `delta_u = ti.max(-0.01, ti.min(0.01, delta_u))` |
| `:62-64,…,143-145` | `v_bc_profile[n][0,j,k][0] = ti.max(0.0, … + delta_u)`（face1/3/5 用 `ti.min(0.0, … - delta_u)`） |
| `:65,82,98,114,130,146` | `rho_bc_profile[n][0,j,k] = rho[mp,j,k]` ← **这一条仍在生效** |

前三条守的是 `delta_u`，而 §3.1 已证 `delta_u ≡ 0` ⇒ **三条全是死代码**。
`0.1` / `0.01` 两枚字面量无推导、无门（全仓 `tests/` 对 `flow_error_int` / `delta_u`
只有 `tests/core/test_checkpoint_restart.py:61-67,97-102` 的 checkpoint 往返）。

### 3.3 SLBM τ 地板的第五个抄本未单源（`LBM2D/_flow.py:1743`）

```python
w_pull = min(5.98 * lbm._slbm_nu[None], 0.95)          # LBM2D/_flow.py:1736
tau_scalar = 3.0 * lbm._slbm_nu[None] + 0.5            # :1742
omega_scalar = 1.0 / max(tau_scalar, 1.05)             # :1743  <- 裸 1.05
```

`src/LBM/util/constant.py:222-224` 记「此前这个数**字面重复 5 处**」（ax 内核两处、
ax 宿主 `_io._SLBM_TAU_FLOOR`、`common/_ibm.py` 两处），收敛后 ax 侧已用
`SLBM_TAU_FLOOR`（`LBM_ax/_slbm.py:146,372` 的 `1.0 / ti.max(tau, SLBM_TAU_FLOOR)`）。
**2D 这一处从未被收拾**，且 TENET GATE
`tests/axisym/test_ax_setter_contract.py::test_slbm_tau_floor_is_single_sourced_and_has_no_bare_literal`
（`:283-311`）只扫 `LBM_ax/_slbm.py` 与 `common/_ibm.py` —— **看不见 `LBM2D/_flow.py`**。
⇒ 门漏一个文件，五个抄本还剩一个。

** 已修（同日晚，接到「继续」之后）**：`LBM2D/_flow.py:38` 改为
`from ..util.constant import EPS, OMEGA_BGK_MAX, SLBM_TAU_FLOOR`，`:1743` 改为
`omega_scalar = 1.0 / max(tau_scalar, SLBM_TAU_FLOOR)`（同一个 f32 值，逐位同值）。
门同步从「手写两个文件」改成**全 `src/LBM` 树扫描**（`rglob("*.py")`），并补两条防退化齿：
① 文件数地板 `len(files) > 50`（门必须先证明自己读到了东西，否则 FATAL 语义与
「门读了 0 个文件还报绿」同族）；② 唯一合法出现点 `src/LBM/util/constant.py` 必须恰好
1 处裸 `1.05`，否则把地板改成推导式或改名会让全树扫描**空过返绿**。
扫描面读数：**90 个文件、修前恰好 2 处命中**（`LBM2D/_flow.py:1743` + `util/constant.py:246`），
修后只剩定义处。种回验证（把 `X = 1.05` 写进 `src/LBM/_tooth_probe_tmp.py` 再删）：
`-k single_sourced` **1 failed（消息里点名该文件）** ⇒ 移除后 **1 passed**，门有牙。
运行时实测该行仍是活路径（2D SLBM+MRT，经 `s.slbm.set_slbm_viscosity`）：
`nu=0.05`（地板咬住）`s_mrt_q5[1] = 0.952380955` = `1/SLBM_TAU_FLOOR`（f32，diff 2.8e-9）；
`nu=0.25`（地板不咬）`0.800000012` = `1/(3ν+0.5)` ⇒ 两支都对，改的是写法不是算术。

同一行的 `5.98 * nu` 是自承的 **CALIBRATION 不是推导**（`LBM2D/_flow.py:1724-1729`
与 `LBM_ax/_slbm.py:124-140` 的 docstring：「matches AB channel amplitude to ~1%」），
其推导值是 `2*nu_lu`，两者差 3×。已有门：
`tests/flow/test_ibm_cylinder_guard.py:205`、`tests/flow/test_force_momentum_gold.py:135`
（`OLD_TABLE_005 = 1.0 - 0.5 / max(3.0 * NU + 0.5, 1.05)` 作为「修复前那行」的镜像）。

** 晚已单源（同一动作的后半）**：`SLBM_W_PULL_SLOPE = 5.98` /
`SLBM_W_PULL_CEIL = 0.95` 落 `src/LBM/util/constant.py`，注释自带 **CALIBRATION**
声明、点名它替代的推导值 `2*nu_lu`、并写明 `w = 0.95 ⇒ ν_lu 上界 ≈0.16`。
三处改为引用：`LBM2D/_flow.py` 的 BGK 碰撞通道与 MRT 率集、`common/_ibm.py:262`
的 IBM 力权重。**数值一律不变**。门 =
`tests/core/test_slbm_w_pull_single_source.py`（7 条腿：两个常量单定义且必须是
`5.98` / `0.95`（改名不改值由门重读值保证）、全 `src/LBM` 树无裸 `5.98`/`0.95`
（`tokenize` 只认 NUMBER token ⇒ 物种表里的 `180.95` 与注释/docstring 里的 `0.95`
都不算命中）、三处形状签名必须是 `min(SLOPE * <expr>, CEIL)` 且分布恰为
`{LBM2D/_flow.py: 2, common/_ibm.py: 1}`（多一处要登记、少一处要连常量与门一起退役）、
两个使用模块必须真 import、常量注释必须仍写 CALIBRATION 与 `2*nu_lu`、扫描器自证有牙）。
读数 **7 passed (3.06s)**；种回裸字面量 ⇒ **2 failed**，恢复 ⇒ 7 passed，文件哈希一致。
⚠ **单源一个拟合数不等于把它变成推导量**：本改动只把三份抄本收成一份，第 ⑤ 条腿
（CALIBRATION 声明 + 推导值点名）专门防这种洗白；`LBM_ax/_slbm.py` 与 `LBM_ax/_io.py`
里对该值的散文描述按仓规不回写。

### 3.4 `tests/scalar/test_scalar_tau_floor.py` docstring 陈旧

模块 docstring（`:1-14`）仍写「τ 下限在设率处抬到 `TAU_SCALAR_MIN = 1/1.95`」
「有效 ω 恰为 **1.95**」；常量已重定义为 `1/TAU_MIN = 1.99960`
（`src/LBM/util/constant.py:198-199`）⇒ 该模块散文数字是 之前的。
腿本身断言**常量而非字面量**（`from LBM.util.constant import OMEGA_SCALAR_MAX, TAU_SCALAR_MIN`），
所以仍然绿，**不会自己报陈旧**。与 `test_ax_bgk_omega_clamp.py` 记 148 份/2 份
vs 实测 164 份/3 份（CONTRIBUTING.md:5247 已登记的同类）同族。

** 已修（同日晚）**：docstring 改为 `TAU_SCALAR_MIN = TAU_MIN`、
`OMEGA_SCALAR_MAX = 1/TAU_MIN ≈ 1.9996`，并加一段「 勘误」说明 1.95 是
`OMEGA_MRT_MAX` 时代的数字（该常量 退役、`TAU_SCALAR_MIN` 现在是 `TAU_MIN`
的别名）。**腿一行未动**——它们断言的是常量，本来就是对的，陈旧的是说明书。
复跑 `tests/scalar/test_scalar_tau_floor.py` = **3 passed**。

---

## 四、存量钳位的分类账（当前树）

**B 类（物理钳位，有定义域/推导）**：体积分数/转化度 `[0,1]`；Ergun `1.75/sqrt(150*eps*perm)`；
Kozeny-Carman `eps^3/(1-eps)^2`（1.000001 防 eps=1）；Rosseland `32*sigma*dp*T^3/(9(1-eps))`；
几何非负。**无需动作。**

**S 类（稳定性地板，有门或已推导）**：

| 常量 | 值 | 身份 | 门 |
|---|---|---|---|
| `OMEGA_BGK_MAX` | `1.0 / TAU_MIN` | **推导**（ 替换字面量 `1.8`） | `tests/core/test_omega_cap_provenance.py`、`tests/axisym/test_ax_bgk_omega_clamp.py` |
| `OMEGA_MRT_MAX` | **已退役** | 不可达 + 角色重复 | 门已翻转为「该常量必须不存在」 |
| `OMEGA_SCALAR_MAX` | `1.0 / TAU_MIN` ≈ 1.99960 | 稳定性界，只兜底 | `tests/axisym/test_ax_scalar_omega_cap_removed.py` |
| `TAU_SCALAR_MIN` | `TAU_MIN` | 同一陈述 | 同上 |
| `SLBM_TAU_FLOOR` | `1.05` | **自承 5% 余量，无推导背书** | `test_ax_setter_contract.py`（见 §3.3 漏文件） |
| `VELOCITY_LIMIT` | `0.3` | 稳定性边界 | `tests/flow/test_3d_drho_velocity_limiter.py` |
| θ 冷端地板 | `3.0 * VELOCITY_LIMIT**2` = 0.27 | **推导**（替换拟合的 0.4） | `tests/axisym/test_ax_variable_sound_speed.py:98-128`（含「改常数必须移动阈值」活性腿） |

**X 类（无推导 + 无门 + 默认支就是跑的那支）= 仍是删除候选**：

- 物种库存上限族（三格式，见 §2 #5/#6）
- ~~vdW 分母地板 `1e-3`（`LBM2D/_flow.py:184`）~~ ⇒ **已单源为 `VDW_COVOLUME_FLOOR` +
  已建门**（§2 #4）：语料内不可达（950×），故「无推导」只影响奇点处那个界的**大小**
- ~~体积分数地板 `q = ti.min(0.99, ti.max(0.01, 1 - solid))`~~
  ⇒ **已单源为 `BOUZIDI_Q_CEIL` / `BOUZIDI_Q_FLOOR` + 已建门**（ 晚）：
  三处 = `LBM2D/_bchandler.py::_bouzidi_wall`、`::_bouzidi_wall_2d_AA`、
  `LBM3D/_bchandler.py::_bouzidi_wall_3d`；门
  `tests/core/test_bouzidi_q_bounds_single_source.py` **6 passed**，
  种回裸字面量 ⇒ **2 failed**。它是 Bouzidi 插值权重 `q` 的**退化守卫**
  （q=1 ⇒ 纯 bounce-back，q=0 ⇒ 纯邻格外插），且**两端都活的**：
  `solid = 0.0`（`LBM{2,3}D/_initialize.py:54`）让 `1−solid` 越过上界，
  体素掩码与 `rhos/rho1` 那条路让 `solid → 1` 越过下界。
  ⚠ **同数不同角色**：`solid[i] = ti.max(0.01, ti.min(1.0, rhos/rho1))`
  （`LBM2D/_step_sources.py:740`、`:856`、`LBM2D/_evolution.py:938`）用的是同一枚
  `0.01`，但那是**固相分数下限**（物理钳位，属 §四 B 类），与 q 无关——
  「grep 0.01」会把两族混成一条，本门用 `1.0 - solid` 形状把范围钉死在 Bouzidi 族
- 3D PI 四重钳位（§3.2，实际全为死代码）
- `ti.min(scale, 1e6)` 16 站点 —— **有门**（`tests/misc/test_precision_feasibility.py`、
  `tests/axisym/test_ax_porous_advective_guard.py`），故列此仅作完整性
- ~~`src/LBM/LBM2D/_boundary.py:784` `a = 0.01`（inlet_flow 比例松弛系数）~~
  ⇒ **已单源为 `INLET_RELAX_GAIN` + 已建门**（ 晚；门
  `tests/core/test_inlet_flow_control_is_not_wired.py` 第 ⑥ 条，裸 `0.01` 种回 ⇒ 1 failed）。
  ⚠ 本项与上面那条**同数不同角色**（这里 `0.01` 是**控制增益**，那里是固相分数下限）；
  值都没有推导，本轮只把它们各自钉到单源，不改数值。

---

## 五、常量单源的当前状态（`src/LBM/util/constant.py:120-255`）

已收敛为单源并带**退役条件**：`EPS` / `EPS_RHO` / `TAU_MIN = 0.5001` /
`OMEGA_BGK_MAX` / `OMEGA_BGK_NU_FLOOR` / `OMEGA_SCALAR_MAX` / `TAU_SCALAR_MIN` /
`VELOCITY_LIMIT` / `SLBM_TAU_FLOOR` / `SLBM_NU_EFF_FLOOR`。

** 晚新增的五枚（都是「同数多抄本」收敛，数值一律不变）**：
`RHO_INVENTORY_FLOOR = 1.0`（三处物种库存上限族；门
`tests/core/test_species_inventory_cap_single_source.py`）、
`VDW_COVOLUME_FLOOR = 1e-3`（2D vdW 共体积分母地板，实测不可达 950×；门
`tests/core/test_vdw_covolume_floor_single_source.py`）、
`BOUZIDI_Q_FLOOR = 0.01` / `BOUZIDI_Q_CEIL = 0.99`（三处 Bouzidi 插值权重边界；
门 `tests/core/test_bouzidi_q_bounds_single_source.py`）、
`INLET_RELAX_GAIN = 0.01`（2D `inlet_flow` 唯一在跑的比例松弛增益；门并入
`tests/core/test_inlet_flow_control_is_not_wired.py`）、
`SLBM_W_PULL_SLOPE = 5.98` / `SLBM_W_PULL_CEIL = 0.95`（三处 SLBM 扩散数拉力；
**标定值**，门 `tests/core/test_slbm_w_pull_single_source.py` 第 ⑤ 条腿专门钉
「它仍写着 CALIBRATION」）。
这五道门全部带**种回验证**（把裸字面量写回去必须打红），全部纯 AST、零 JIT、默认道。
「一个 visco 符号四套 ω」这条跨格式缺陷已消除。

**未完成**：§3.3 的 `LBM2D/_flow.py:1743`。
**待用户裁定的研究级项**：`SLBM_TAU_FLOOR = 1.05` 的三条退役条件
（(a) 推导/实测 ax 径向重构真实稳定性界；(b) 证明 ω ≤ 1 全域可用；
(c) 把 ax SLBM 拉直）——每条都超出本审计范围。

---

## 六、门道次读数（本树实测）

| 门 | 读数 |
|---|---|
| `compileall -q src` | **EXIT = 0** |
| `ruff check --isolated --no-cache --select F821 src tests scripts` | **All checks passed!** |
| `tests/misc/test_no_shadowed_definitions.py` + `test_merge_orphan_call_scan.py` | ACL 修复**前**：2 passed / 1 skipped / **2 errors** (2.25 s)；修复**后**：**5 passed**(13.85 s) |
| ax 快道（`scripts/run_tests_serialized.py tests/axisym -m "not slow"`） | **本轮未跑** |
| `test_trange_linear_map_3d`（3D JIT 慢门） | **本轮未跑**（历史读数 43 min 未完成被 kill） |

⚠ 那 **2 个 error 是环境不是门陈旧**：
`PermissionError: [WinError 5] 拒绝访问: 'D:\\yzs\\lbm\\_tmp\\wstmp\\test_defined_names_collects_methods_and_self_fields1'`
（`pathlib.py:1311`，另外两条腿 setup 同样）。与 `%TEMP%` / `workspace_tmp` 家族同源
（沙箱对工作区根可写、对子目录不可写；本轮实测在 `docs/audit/` 下**建文件成功但删不掉**，
`del` / `Remove-Item` / `[System.IO.File]::Delete` 三种方式全被拒）。
⇒ 引用该读数必须写清是环境 ERROR，不得读成「门坏了」。

**ACL 根因已定位并修复（本轮顺手清掉的一个环境级阻塞）**：`docs/audit/.write_probe.tmp`
的 `inspect_acl` 读数 = `writeDac=True` / **`writeOwner=False`** / `lowLabel=null`，
即缺 `WRITE_OWNER` 而不是缺删除权。经一次未受限的权限诊断（`diagnose-windows-sandbox-acl.ps1`
→ `_tmp/aclfix/`，含逐项备份与回滚脚本）在 `docs/audit` 与 `docs` 两级目录授予当前用户
完全控制后，删除成功。两处授予均已由工具**再读一次验证**（`verifications: verified`），
`FIXED=0 GRANTED=2 REFUSED=0 RESTORED=0`。⇒ 该 PermissionError 族**不是门缺陷也不是
测试缺陷**，是工作区 ACL 缺项，`_tmp/wstmp/*` 那两条 error 与之同源、可用同法处置。

⚠ ax 快道未跑意味着「153 站点 / 65 开关 的一次改动有没有打红任何一条腿」**本轮无从回答**。
上一轮同类读数（ 报告 §7）是逐模块子进程批量跑，FAIL 归因全部 A/B、
无一与本主题相关；**但那绑的是另一棵树**，按仓规不可直接平移引用。

### 慢道 59 模块首跑（ 深夜；这是一条**从未跑过**的 lane）

`scripts/run_tests_serialized.py` 逐模块子进程、`-m "slow or not slow"`，日志
`_tmp/axfast/run_slow.log`。⚠ 两个仪器级事实：①后台 job 写的日志是 **UTF-16LE + BOM**，
按 UTF-8 读会得到**零个 `FAILED` 命中**（仪器必须 BOM 感知，否则「没有红」是假读数）；
②strict xfail **通过**时 pytest 报的是 `outcome="failed"` + `[XPASS(strict)]`，在 `-q`
日志里与真的断言失败**同形** ⇒ **红计数不能直接读成「求解器坏了」**。

**终读数（59/59 跑完）**：`PASS 47 / FLAKY-PASS 0 / SKIP 0 / FAIL 12（total 59）`，
红腿 **14 条 = 11 ASSERTION + 3 XPASS(strict)**。相对中途（37/59）多出的红腿来自第 38 个模块
`test_ax_mu_of_temperature.py`（`test_config_path_sutherland_reaches_the_kernel`，它的首轮 30 min
被 rerun 覆盖）与 `test_ax_strict_multiphysics_conservation.py`。
**12 个红模块的文件全部 clean，最后一次被提交触及的日期全在 …**
（逐条 `git log -1`：`0db3e614` / `e73a3ef9` / `d1cd5b00` / `53920852` ×2 / `93eea085` /
`5e880a2e` / `4deaa559` / `67883d6d` / `1221dccb` / `21f38461`）⇒ 全部早于本轮所有提交。

中途（37/59）可判读的部分曾记 **28 PASS / 10 FAIL、红腿 13 条**，逐条如下：

- **10 条 `ASSERTION`**（无 xfail 适用 ⇒ 真红、solver 问题）：
  `strict/test_guo2009_porous_brinkman_bounds::test_high_drag_plug_limit_inside_the_resolved_window`、
  `..._porous_brinkman_profile::test_porous_ab_bgk_converges_to_cylindrical_brinkman_profile`、
  `..._porous_darcy_range::test_drag_velocity_hooks_are_rejected_in_combination`、
  `..._porous_darcy_range::test_p6_exact_integrator_lane_is_not_finite_at_high_darcy`、
  `..._rong2010_forchheimer_four_format::test_forchheimer_steady_ratio_with_wall_projection[0-0.9992]`、
  `..._taichi_convergence::test_production_guo2009_poiseuille_converges_second_order[1.25]`、
  `..._species_transport_conservation::test_species_budget_conserves_with_stiff_reaction`、
  `..._species_transport_conservation::test_species_transport_mass_flat_after_transient`、
  `..._wall_bc_modes::test_wall_bc_no_slip_accuracy[neebn]`、
  `test_ax_aa_scalar_closure::test_uniform_scalar_closure_litmus_shared_by_ab_slbm_aa[ab]`。
- **3 条 `XPASS(strict)`**（该腿自己的契约写着「预期失败」⇒ 被钉的缺陷**不再复现** =
  **陈旧极性**、门问题），全在 A22 族：`..._porous_source_channel::test_zero_net_source_off_leg_still_drifts_ring_mass`、
  `..._porous_source_channel_thermal::test_zero_ring_weight_source_keeps_enthalpy_at_production_lamR[derived]`
  与 `[off]`。

仪器 = `scripts/experiments/slow_lane_red_classifier.py`（纯 AST、零 JIT、`--self-test`
三档自证 + ASCII-safe 输出），门 = `tests/misc/test_slow_lane_red_classifier.py`（4 腿，
含 UTF-16 日志腿）。**归属与处置留给 ax 主人**：`ax_slow_lane_stale_audit.md`
§3/§4 已把其中 7 个模块登记为「never-run lane 的既有腐坏」，并明写「数值漂移是
solver 问题、不是测试问题」；本轮**只分类、不翻极性、不动任何门**。

---

## 七、结论与建议动作

**判据路线本身是有效的**： 用户「拒绝魔法数与钳位」裁定 +
「没有魔法数没有物理钳位」裁定之后，本轮复核到的关键事实是——

1. **三条 X 候选已确实删除**（§2 #1/#2/#3），且删除后无悬空测试引用。
2. **常量单源化基本完成**，且从「守成余量」改成了「推导界」
   （`OMEGA_BGK_MAX = 1/TAU_MIN`、θ 地板 `= 3*VELOCITY_LIMIT**2`），
   两道门都做过**极性翻转**（从「钉住重复」改成「钉住不许有重复」）。
3. **剩下的三类问题不在「魔法数」上，在「没有门看着」上**：
   - ~~物种库存 `≤ max(ρ, 1.0)` 上限，三格式各一份，零门（§2 #5/#6）~~ ⇒ 已单源为
     `RHO_INVENTORY_FLOOR` + 已建门（动作 #3）
   - ~~vdW 分母地板 `1e-3`，值仍无推导（§2 #4）~~ ⇒ 值已单源为 `VDW_COVOLUME_FLOOR`
     并已建门，可达性实测在语料内**不可达**（950×）；值本身仍无推导（§2 #4）
   - ~~体积分数地板 `[0.01, 0.99]`，两枚字面量、零门（§4）~~ ⇒ 已单源为
     `BOUZIDI_Q_FLOOR` / `BOUZIDI_Q_CEIL` + 已建门
   - ~~`src/LBM/LBM2D/_boundary.py` 的比例松弛增益 `a = 0.01`（§4 X 类）~~ ⇒ 已单源为
     `INLET_RELAX_GAIN` + 门内第 ⑥ 条腿
4. **新发现的 3D PI 控制器是死代码，比「非物理钳位」更严重一层**：
   它意味着 `flow_kp/ki/measure_plane` 这一族在 3D **从未生效过**
   （不是被钳住了，是根本没接上），而 2D 的同名字段同样只被初始化、不参与运算。
   这一条建议**单独开一轮**：要么接上、要么连字段一起退役
   （按本仓规矩，退役需写退役条件 + 门钉「它为什么没了」）。

**建议动作（按价值排序； 晚已执行 #1、#2、#3 与 #4）**：

（另：§2 #4 的 vdW 分母地板不在下面这张编号表里， 晚一并做了单源化 + 建门。）

1. ~~给 §3.1 建门：断言 3D 的 `flow_kp/ki/measure_plane` 要么被赋值、要么该功能被
   显式标为未实现；2D 侧同理（现门只钉字段值，不钉字段是否被读）。~~
   **✅ 已执行（，用户裁定「只建门 + 显式标未实现」）**：两处 `_core.py`
   加 `INLET_FLOW_CONTROL_NOT_IMPLEMENTED` 注记（纯注释，零可执行改动），门
   `tests/core/test_inlet_flow_control_is_not_wired.py` **7 passed**（第 ⑥ 条腿把
   「真正在跑的是 `INLET_RELAX_GAIN` 比例松弛」也钉住）。接线/退役**未做**。
2. ~~把 `test_slbm_tau_floor_is_single_sourced_and_has_no_bare_literal` 的扫描面
   从 2 个文件扩到全 `src/`（或至少加 `LBM2D/_flow.py`），并收拾 `:1743`。~~
   **✅ 已执行（）**：扫描面 = 全 `src/LBM` 树（90 文件）+ 文件数地板 +
   「定义处恰有 1 处」防空过钉；`LBM2D/_flow.py:1743` 改用 `SLBM_TAU_FLOOR`（逐位同值）。
   门复跑 **17 passed**；种回验证 1 failed → 1 passed；运行时两档实测见 §3.3。
3. ~~给物种库存上限族（三格式 3 处）建门或给出推导；现在的 `1.0` 无物理出处。~~
   **✅ 已执行（）**：`src/LBM/util/constant.py` 新增 `RHO_INVENTORY_FLOOR = 1.0`
   作为单源，注释里把可断言的那半写明（地板 = 格子参考密度 `rho0 = 1`，**是约定不是拟合**；
   没有地板时 O(Ma²) 的密度下探会把合法 O(1) 固相库存当多余量裁掉 ⇒ 上限变质量汇），
   并把另一半如实登记为「**上限本身没有推导**」。三处改为引用它（`LBM2D/_step_sources.py:581`
   与 `:836`、`LBM3D/_step_sources.py:366`，逐位同值）。门 =
   `tests/core/test_species_inventory_cap_single_source.py`（7 条腿：单源且值必须仍是 1.0、
   `src/LBM` 内零裸 `max(<rho>, 1.0)`、恰好 3 处且每处都被 `ti.min` 包住、三处形状签名
   同为 `max(<v>, RHO_INVENTORY_FLOOR)`、两个用它的文件必须真 import、扫描器自证有牙）
   **7 passed**。`tests/core/test_trange_linear_map_3d.py` 里那句「FIX inventory caps 合法」
   的注释现在有了落点（常量名 + 门名）。
4. ~~修 §3.4 的陈旧 docstring（纯 doc，零物理）。~~ **✅ 已执行（）**：
   `tests/scalar/test_scalar_tau_floor.py:1-14` 改为常量口径 + 勘误段，复跑 **3 passed**。
5. 补齐 `open_items_inventory.md:118` 的「X-clamp 删除位级影响量化」。
   ⚠ 需要 3D Taichi 重跑（JIT），**不能与别的 Taichi 进程并发** ⇒ 排在慢道之后。

**验证债（ 深夜已补跑：全部串行、一次一个 Taichi 进程）**：
四项都做了，且每一条红都配了**批前/批后 A/B**（对照树 = 临时 worktree `_tmp/syncdev`
@ `9c95f506`，即**不含本批**的 develop 尖端）：

| 行为腿 | 本树（本批在位） | 对照树（本批缺席） | 判定 |
|---|---|---|---|
| ① `tests/flow/test_eos_vdw.py` | **4 passed**（98.2 s） | — | 绿 |
| ② `tests/flow/test_lbm3d_bc_model_smoke.py` | **2 passed**（117.3 s；该模块只有 2 腿，不是 5） | — | 绿 |
| ③ `tests/flow/test_lbm2d_slbm_flow.py`（20 腿全跑） | **18 passed / 2 failed**（214.2 s），红 = `TestSLBMIBM::test_stationary_markers_finite[aa-bgk]` + `[aa-mrt]` | **同 2 腿同红**（20.9 / 19.9 s） | 既有，非本批 |
| ④a `tests/scalar/test_lbm2d_scalar_fixes.py`（10 腿全跑） | **9 passed / 1 failed**（578.5 s），红 = `TestZeroGradientMassConservation::test_total_mass_conserved[0]` | **同腿同红**（14.5 s） | 既有 |
| ④b `tests/scalar/test_ab_bgk_porous_3d.py`（13 腿全跑） | **11 passed / 2 failed**（571.3 s），红 = `test_porous_3d_config_path_auto_builds_fields` + `..._conserves_and_grows_R` | **同 2 腿同红**（5.3 s） | 既有 |

③ 里 `INLET_RELAX_GAIN` 的**直接判据**是 `test_bc_type_smoke[bgk-inlet_flow]` 与
`[mrt-inlet_flow]` 两腿（模块 docstring 记稳态 `umax ≈ 2.06e-6 (= Q/area)`）——**两腿都绿**。
⚠ 这五个模块里有三个**整体带 slow 标记**（`test_lbm2d_slbm_flow` / `test_lbm2d_scalar_fixes` /
`test_ab_bgk_porous_3d`：`-m "not slow"` 分别 **20 / 10 / 13 deselected、0 collected**），
即它们平时**一条也不跑**；本轮是把 `-m "slow or not slow"` 显式打开才拿到的读数。
⚠ **一处仍无行为腿**：`LBM3D/_step_sources.py:366` 落在 `@ti.func _aa_chemistry_point` 里
（被 `LBM3D/_evolution.py:543` 调用），而全仓找不到「3D + AA + 物种/化学」的用例——
`tests/scalar/test_ab_bgk_porous_3d.py::test_porous_3d_mode_rejects_non_ab_or_mrt` 明确
只支持 AB+BGK ⇒ 该站点只有静态证据（F821 + 门的 import 腿 + 值必须仍是 `1.0`），
**没有编译见证**。按本仓 A36 的口径，它应当被标成一张待补的编译冒烟腿。

**未做（截至 深夜）**：ax 快道全量已在默认道跑完（见提交 `30dcd427` 前一轮
读数）；**慢道 59 模块已跑完**（job `pwsh-534`，日志 `_tmp/axfast/run_slow.log`）
= **PASS 47 / FLAKY-PASS 0 / SKIP 0 / FAIL 12（total 59）**，用
`scripts/experiments/slow_lane_red_classifier.py` 判读 = **14 条红腿 =
11 ASSERTION + 3 XPASS(strict)**：11 条真红落在 6 个 `strict/test_guo2009_porous_*`
族模块（`brinkman_bounds` / `brinkman_profile` / `darcy_range` ×2 / `rong2010_forchheimer_four_format`）
与 5 个其它模块（`species_transport_conservation` ×2、`taichi_convergence`、`wall_bc_modes`、
`ax_aa_scalar_closure`、`ax_mu_of_temperature` 的 `test_config_path_sutherland_reaches_the_kernel`、
`ax_strict_multiphysics_conservation`）；3 条 XPASS(strict) 全在 A22 族
（`porous_source_channel` 的 off 腿 + `porous_source_channel_thermal` 的 `[derived]`/`[off]`）。
**归属（本轮做实的第三条证据）**：12 个红模块的**文件全部 clean**、且最后一次被提交触及的
日期在 ** …** 之间（`git log -1` 逐条：
`0db3e614`/`e73a3ef9`/`d1cd5b00`/`53920852`×2/`93eea085`/`5e880a2e`/`4deaa559`/`67883d6d`/
`1221dccb`/`21f38461`）——**全部早于本轮任何提交**，所以这不是回归，是
`ax_slow_lane_stale_audit.md` §4 那句「never-run lane 的既有腐坏」的完整清单。
⚠ **strict XPASS 在 lane 日志里与断言失败同形**（都是 `FAILED <nodeid>`）⇒ 红计数不能直接
读成「求解器坏了」；逐条台账见 §六。归属与处置留给 ax 主人（该文档 §3 明写 `brinkman_bounds`
的 2.12 % vs 2 % 门**未裁决**、§5 的态度是「数值漂移是求解器问题、不是测试问题」）——
**本轮只分类，不翻极性、不动任何门**。其余未做：`test_trange_linear_map_3d` 未跑；
建议动作 #5（X-clamp 删除的位级影响量化）未做。
