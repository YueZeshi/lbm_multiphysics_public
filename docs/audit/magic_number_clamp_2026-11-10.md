# 魔法数与非物理钳位：第三轮复核 + 三处修复（2026-11-10）

范围：`develop` @ `ddc27b70`（工作树另带 qz350 实验产物，与本轮无关）
前作：`docs/audit/numerical_guard_clamp_audit_2026-10-16.md`（绑 `edf9db7a`，读数不可平移引用）
仪器：`scripts/experiments/numerical_guard_census.py` + 自写 AST 扫描（`src/LBM` 全树）
道次：静态全量 + 三处运行时坐实（2D 多孔+化学探针）+ 三道新门（含种回验证）

---

## 一、当前树读数

| 仪器 | 读数 |
|---|---|
| `numerical_guard_census.py` | **214 守卫站点 / 119 布尔开关**（10-16 为 153/65，增量来自 ax qz350 功能） |
| 具名守卫里的 X CANDIDATE | **1 条**（`_P_ABS_FLOOR`，"no gate can see it"） |
| AST 扫描：`@ti.kernel` / `@ti.func` / 裸浮点字面量 | **153 / 477 / 740**（已排除 `0,1,0.5,2,-1,1e-12`） |
| 其中格子结构常量 | `3.0×234 / 1.5×92 / 4.5×83 / 9.0×52 / 36×25 / 18×16`（D2Q9/D3Q19 权重，**不是魔法数**） |

⚠ 普查器的既有盲区不变：它只认**具名常量**，裸字面量的 `ti.min/ti.max` 一律看不见。
本轮 §二 的两条正是从这个盲区里捞出来的。

---

## 二、本轮修复（3 项，全部带门 + 种回验证）

### 2.1 2D 固相体积分数被钉在 0.01 —— **非物理钳位**（唯一有物理后果的一条）

同一物理角色（`porosityEvolution` 用固相物种密度重算 `solid`）在四格式里有两种算术：

```python
# LBM2D/_evolution.py:826、_step_sources.py:666、:767（AB 与 AA 两条路径）
self.solid[i] = ti.max(0.01, ti.min(1.0, self.rhos[i] / self.rho1[i]))
# LBM_ax/_evolution.py:493、common/_evolution_udf.py:228（ax 与 2D/3D 共享 UDF）
s = ti.min(rho_sol / ti.max(rho_matrix, EPS), 1.0)      # 无地板
```

`solid` 是**体积分数**，定义域是 `[0, 1]`：完全热解（`rhos → 0`）后该格应当变成纯流体。
钉 0.01 的后果（三格式分叉 + 三处物理偏差）：

- 孔隙率永远到不了 1 ⇒ 气相 `α ∝ 1/(1−solid)` 与气相热容 `× (1−solid)` 恒偏 1 %；
- 该格 `solid > 0` 恒成立 ⇒ **永远参与固相热传导**，与「已经没有固体」直接矛盾；
- 与 ax / 3D 不是同一道算术（违反 R13）。

**可达性实测**（探针 `_tmp/probe_solid_floor.py`：2D AB+BGK+poro+chemistry，8×8，`solid=0.6`、
把 FIX 物种 `S` 清零后跑一步）：

| 树 | `solid` 最小值 |
|---|---|
| 修复前（`max(0.01, ...)`） | **0.010000** |
| 修复后（`max(0.0, ...)`） | **0.000000** |

⚠ 它是**安静的错误**：带 char 残留的算例（qz350 床 char ≈ 25 %）`rhos/rho1 ≫ 0.01`，
地板从不咬住；只有无灰/全气化模型显形 —— 而那类模型恰恰用来标定产率。
10-16 审计把「体积分数 `[0,1]`」整体归入 B 类「无需动作」，漏在**下限不是 0**这一点上。

修复：三处 2D 站点与 ax / 共享 UDF 统一为 `ti.max(0.0, ti.min(1.0, <ratio>))`（逐位同值于
ratio ≥ 0 的全部工况）。门 = `tests/core/test_solid_fraction_domain.py`（8 腿：零下限、
站点普查 4 处、四处同形、扫描器有牙）；种回 `0.01` ⇒ **1 failed**。

### 2.2 `ti.min(scale, 1e6)` 全树 16 处裸字面量 —— **R19 违规**

`eps = 1 − solid` 是气相体积分数，多孔平衡态的二阶层 `4.5(e·u)²·scale − 1.5u²·scale` 与
SLBM / Guo 力项都带 `scale = 1/eps`。`eps → 0` 时 `u²/eps` 在 f32 溢出，inf 经 feq 污染全场。
10-16 审计记它「有门、仅作完整性」，**实测不成立**：16 处（2D 7 / 3D 6 / ax 3）全是裸 `1e6`，
无单源、无门锁值。

修复：新增 `INV_POROSITY_MAX = 1e6`（`util/constant.py`，注释写明「等价孔隙率地板 1e-6、
是奇点守卫不是物理钳位、工作域离本界 1e4× 以上、值本身无推导」），16 处改引用。
门 = `tests/core/test_inv_porosity_max_single_source.py`（10 腿：单源 + 值 + 全树无裸
`min(<expr>, 1e6)` + 16 站点分布 + 使用方 import + 扫描器有牙）；种回 ⇒ **2 failed**。
逐位同值，零行为改变。

### 2.3 `_P_ABS_FLOOR` —— 普查器唯一剩下的 X CANDIDATE

`common/_pressure_ledger.py` 的私有常量（绝对压力地板 1 Pa）：具名、有散文、**零测试提及**。
消费者是 2D 与 ax 共用的 `ledger_p_abs`；一旦有人把它改回 `EPS`（1e-12）或删掉 `max`，
负密度过冲的格子会让 `rho_g = p/(R T)` 拿到负密度，经质量源换算毒化全场而无腿会响。

修复：上移到 `util/constant.py` 为 `P_ABS_FLOOR = 1.0`（R19：物理常量进常量表），
`_pressure_ledger.py` 改为 import（旧私有名不留别名，全树零命中）。
门 = `tests/core/test_p_abs_floor_single_source.py`（4 腿：单源 + 值 + 旧名不得复活 +
消费者必须 import 且在 `ledger_p_abs` 里用它、内核无裸 1.0 + 扫描器有牙）；种回 ⇒ **1 failed**。

---

## 三、仍存清单（本轮**未动**，按价值排序）

### 3.1 物理常量散落在内核里（R19 同类，但无行为风险）

| 站点 | 值 | 身份 | 建议 |
|---|---|---|---|
| `LBM3D/_evolution.py:360,1489,1939` | `1.75 / sqrt(150.0 * eps^3)`、`150` | **Ergun 常数**（Ergun 1952） | 单源 `ERGUN_A=150` / `ERGUN_B=1.75`，附出处 |
| `DPM/_base.py:198` | `C_D = 0.44` | 球体阻力系数高 Re 极限（Schiller–Naumann 分段） | 命名 + 出处 + 分段说明 |
| `LBM2D/_evolution.py:1065,1072`、`LBM3D/_evolution.py:1963,1970` | `273.15` | 摄氏/开尔文偏移（物理常量） | 单源 `KELVIN_OFFSET` |
| `GEO/stl_reader.py:193,222` | `1.414` | `√2`（表面场对角线权重） | 改 `ti.sqrt(2.0)` 或命名 |

### 3.2 3D PI 抗饱和钳位（死代码，随未接线功能一起处置）

`LBM3D/_boundary.py:50-133` 六个面各一对：`flow_error_int` 钳 `±0.1`、`delta_u` 钳 `±0.01`。
10-16 审计已证 3D 的 `flow_kp/ki/measure_plane` 从未被赋值 ⇒ `delta_u ≡ 0` ⇒ 这三条是死代码。
`src/LBM/LBM3D/_core.py` 已有 `INLET_FLOW_CONTROL_NOT_IMPLEMENTED` 注记点名它们。
**处置应随「接线 vs 退役」一并做，单独删钳位没有收益。**

### 3.3 占位值与哨兵（显式、无需动作）

- `_chemical.py:530-531` / `_reaction_base.py:490-491` 的 `600.0`：温度关闭时的**等温化学驱动
  占位温度**，源码已标 `placeholder`。
- `_core.py:1242,1249` / `_shared_io.py:293-305` 的 `±1e10`：`max/min` 统计哨兵，不是物理界。
- `LBM_ax/_flow.py:318,372,375,503` 的 `1.0e-4`：`beta` 是否生效的分支阈值，可辨但无推导。

### 3.4 审计已裁定、本轮复核仍成立

`BOUZIDI_Q_FLOOR/CEIL`（插值退化守卫，两端都活）、`RHO_INVENTORY_FLOOR`、`VDW_COVOLUME_FLOOR`、
`SLBM_TAU_FLOOR`（自承 5 % 余量）、`INLET_RELAX_GAIN`（手调增益）、
`SLBM_W_PULL_SLOPE/CEIL`（CALIBRATION）—— 全部已单源 + 有门，**不要重开**。
`OMEGA_BGK_MAX` / θ 冷端地板是**推导值**（非拟合），是前几轮把「守成余量」换掉的成果。

### 3.5 覆盖缺口（本轮实测发现，非代码缺陷）

- **2D 多孔 + 化学没有 config 算例**（`configs/` 里 `porosityEvolution` 全是 ax688 系列），
  也没有行为腿覆盖 `solid` 更新路径 ⇒ §2.1 的修复只有探针证据，没有常驻编译见证。
  按仓规应补一条「2D poro+chem 一步冒烟」到 `tests/scalar/`。
- `tests/axisym/test_ax_cell_volume_book.py::test_r_weighting_census_requires_registration`
  在本树**既有失败**（`LBM_ax/_step_sources.py` 实测 `(22, 0)` / 基线 `(19, 0)`；该文件
  自 `3fc623dc`(2026-11-06) 未被触碰，与本轮改动无关）—— 属 `r/2π` 普查漂移的登记欠账。

---

## 四、门道次读数（本树实测）

| 门 | 读数 |
|---|---|
| `tests/core/test_inv_porosity_max_single_source.py` | **10 passed**；种回 `1e6` ⇒ 2 failed |
| `tests/core/test_solid_fraction_domain.py` | **8 passed**；种回 `0.01` ⇒ 1 failed |
| `tests/core/test_p_abs_floor_single_source.py` | **4 passed**；种回私有名/裸 1.0 ⇒ 1 failed |
| `tests/core/test_bouzidi_q_bounds_single_source.py` + `test_species_inventory_cap_single_source.py` + `test_no_shadowed_definitions.py` | **15 passed** |
| `tests/misc/test_precision_feasibility.py` | **3 passed**（`1e6` 的 f16 动态范围腿不受符号名影响） |
| `tests/flow/test_lbm2d_slbm.py -k chem`（2D 化学路径，`slow or not slow`） | **20 passed**（133.8 s） |
| `tests/axisym/test_ax_cell_volume_book.py` | **13 passed / 1 failed**（见 §3.5，既有） |
| `scripts/check_syntax.py` | Syntax OK — 0 error |
| `ruff check src tests` | All checks passed |

---

## 五、结论

三条修复的共同点：**它们都不是「值调错了」，而是「同一个角色在格式之间写法不同」**——
2D 的固相地板比 ax 多一枚 0.01，`1e6` 被抄了 16 份，绝对压力地板只有一处却没人看着。
这正是 R13 / R19 要防的形态，也是普查器「只认具名常量」看不见的那一层。

判据保持不变：**能写成门的规则才留在文档里**。本轮三条都做过种回验证（缺陷写回去必须打红）。
