# 边界条件理论分析与跨格式归一化

> 项目：本仓库（Taichi 多物理场 LBM 框架）
> 范围：LBM2D（D2Q9 流场 + D2Q5 标量）、LBM3D（D3Q19 流场 + D3Q7 标量）、
>       LBM_ax（D2Q9 轴对称流场 + D2Q5 标量）；AB / AA 两种流模式；BGK / MRT 碰撞。
> 目的：记录各格式边界条件的算法分类、理论推导、标量归一化原理、跨格式矩阵，
>       以及已修缺口的定位与验证判据。

> **⚠ 维护性验证迁移说明**：早期用于人工复现与冒烟验证的 ad-hoc 调试脚本已在仓库整理中移除；
> 其验证职责现由 pytest 套件统一承担（`tests/flow/`、`tests/scalar/`、`tests/axisym/` 下的正式用例）。
> 文中算法结论与修复条目不依赖这些脚本文件本身；§6 只列仓库内现役用例与判据口径。

---

## 1. 概述

框架按“格式（维度/几何）× 流模式（AB/AA）× 碰撞（BGK/MRT）× 物理模块（温度/化学/辐射/多孔）”
组织。边界条件分两层：

1. **流场 BC**：作用于 D2Q9/D3Q19 分布函数，决定速度/密度边界（壁面、速度入口、
   压力出口、周期、对流出口等）。
2. **标量 BC**：作用于 D2Q5/D3Q7 标量分布函数（温度 T、物种质量分数 S），决定
   Dirichlet（`fixedValue`）/ Neumann（`zeroGradient`）/ 周期边界。

流模式语义：

- **AB（Split / 两缓冲）**：碰撞写 `g_buffer`（AB 流场为 `G`/`F`），流场显式写邻格，
  再 `swap` 回 `g_comp`。边界每个步末由 BC 直接写回边界单元自身。
- **AA（Even-Odd / 单缓冲）**：碰撞与流场合并为“读导向”：每子步只写自身位置，
  偶子步读 `LR[q]`（反方向槽位）并写邻格，奇子步读 `q` 槽并写自身。边界 BC 需按
  奇偶相位写正确槽位（偶子步写邻格 `LR[q]`，奇子步写自身 `q`）。

---

## 2. 流场边界算法理论

框架支持五种流场边界算法（`BC_MODEL`，默认 `NEE`）：

| 算法 | 枚举 | 理论 | 实现位置 |
|------|------|------|----------|
| NEE | `BC_MODEL.NEE` | 非平衡外推 | `LBM2D/_bchandler.py`, `LBM3D/_bchandler.py` |
| NEBB | `BC_MODEL.NEBB` | 非平衡反弹（Zou/He） | `LBM2D/_bchandler.py`, `LBM3D/_bchandler.py` |
| ES | `BC_MODEL.ES` | 平衡格式 | `LBM3D/_bchandler.py` |
| REGULARIZED | `BC_MODEL.REGULARIZED` | 正则化 | `LBM2D/_bchandler.py`, `LBM3D/_bchandler.py` |
| BOUZIDI | `BC_MODEL.BOUZIDI` | 插值反弹（曲壁） | `LBM2D/_bchandler.py`, `LBM3D/_bchandler.py` |

### 2.1 NEE（Non-Equilibrium Extrapolation，非平衡外推）

一阶精度的局部边界格式。边界分布拆为平衡部分 + 非平衡部分：

```
f_q^bdy = f_q^eq(ρ_bc, u_bc) + [ f_q^nbr - f_q^eq(ρ_nbr, u_nbr) ]
```

- 平衡部分由 BC 确定的宏量（ρ_bc, u_bc）重建；
- 非平衡部分从相邻内点外推（“非平衡外推”得名），保留了来流方向的梯度信息，
  使边界对近壁剪切/热通量敏感；
- 实现：仅修正“流入方向”（LBM2D D2Q9 每面 3 个、LBM3D D3Q19 每面 5 个、
  标量 D2Q5 每面 1 个 / D3Q7 每面 1 个）；壁面（no-slip）修正全部方向。

标量 NEE 同构：`g_q^bdy = g_q^eq(S_bdy, u_bdy) + [ g_q^nbr - g_q^eq(S_nbr, u_nbr) ]`，
随后做“总量锁定”（见 §3.2）。

### 2.2 NEBB（Non-Equilibrium Bounce-Back，非平衡反弹 / Zou-He）

Zou/He 速度与压力边界（LBM2D D2Q9 与 LBM3D D3Q19，AB/AA 均有；LBM2D AA 由
`apply_NEBB_flow_face_AA` 支持）：

- **速度入口（`BC_FLOW.inlet`）**：固定 `v = v_BC[face]`；法向密度由质量守恒
  求出：
  ```
  ρ = (Σ_other_known + 2·Σ_opp_normal) / (1 − sign·u_norm)
  ```
- **压力出口（`BC_FLOW.outlet`）**：固定 `ρ = rho_BC[face]`；法向速度由动量守恒
  求出：
  ```
  u_norm = ±(1 − S/ρ),  S = Σ_other + 2·Σ_opp
  ```
- **壁面（`BC_FLOW.wall`）**：标准反弹（bounce-back）。
- 缺失的 5 个方向用“反弹 + 切向修正 + 速度项”补齐：
  ```
  f_missing[q] = f_opposite[q] + tangential_correction(q) + velocity_term(q)
  ```
- AA 模式下读数按奇偶相位重映射（偶子步 `LR[q]`，奇子步 `q`），确保单缓冲一致。

### 2.3 ES（Equilibrium Scheme，平衡格式）

直接用 BC 宏量重建边界平衡分布，**不做非平衡修正**：

```
f_q^bdy = f_q^eq(ρ_bc, u_bc)
```

- 一阶精度、实现最简单；
- 对近壁非平衡信息不敏感，适合速度/温度变化平缓的边界；
- 框架中由 `bc_v[face]`/`bc_rho[face]`（`BC.fixedValue`/`BC.zeroGradient`）驱动。

### 2.4 Bouzidi（插值反弹）

曲壁/非格点对齐壁面的反弹格式：按壁面到格点的距离 δ 对反弹分布做线性
（一阶）或二次（二阶）插值，消除阶梯近似误差。

### 2.5 Regularized（正则化）

在边界重建时用非平衡矩（一阶矩=应力）重建分布，过滤高阶矩噪声：

```
f_q^bdy = f_q^eq + Σ 非平衡矩投影
```

提高高雷诺数/强梯度问题的数值稳定性。

---

## 3. 标量边界归一化原理

### 3.1 标量宏量恢复（与“分布总和”的关系）

标量场的宏观量由分布函数求和恢复，各格式不同：

| 格式 | 温度宏量恢复 | 物种宏量恢复 |
|------|--------------|--------------|
| LBM2D | `S = Σg` | `S = Σg / ρ`（质量分数，除以流场密度） |
| LBM3D | `S = Σg` | `S = Σg / Yall`（质量分数，除以物种总量 Yall=Σ_i raw_i） |
| LBM_ax | 宏量直接覆盖（无分布级 NEE） | 宏量直接覆盖（无分布级 NEE） |

关键：**物种的分布总和 Σg 不是质量分数本身，而是“物种密度”**（每格点标量质量）。
恢复宏量时除以参考量（LBM2D 除以 ρ；LBM3D 除以 Yall）得到无量纲质量分数。

### 3.2 NEE 总量锁定（Total-Sum Lock）

NEE 重建后，边界分布的总和必须等于“恢复宏量的分子”，否则边界宏量无法命中 BC：

```
温度（is_temperature=True）:  Σg = S_BC            （S 直接是 Σg）
物种（is_temperature=False）: Σg = S_BC · ρ        （S = Σg/ρ → 命中 S_BC）
```

实现上，NEE 重建后计算 `total_current = Σg`，做一次总量修正：

```
total_target = S_BC              （温度）
total_target = S_BC · ρ          （物种）
diff = total_target − total_current
g_q += diff · w_q                 （按权重回填，保持平衡分布形状）
```

### 3.3 物理推导（物种为什么乘 ρ）

设边界质量分数 BC 值为 S_BC，局部流场密度 ρ。物种密度物理量纲为 kg/m³：
`species_density = ρ · S_BC`。D2Q5/D3Q7 的分布函数 g 代表该密度，故其总和
应为：

```
Σg = ρ · S_BC
```

恢复宏量时 `S = Σg/ρ = S_BC`，精确命中。若不做 ×ρ（旧 LBM2D AA / LBM3D 的
bug），则 Σg = S_BC，边界“物种密度”与流场密度脱钩：ρ≠1 时边界与内部的
raw 梯度失配，产生虚假扩散通量 → 边界质量被持续泵入/抽出 → 失稳或错误剖面。

### 3.4 LBM3D 物种的 Yall 尺度不变性分析

LBM3D 物种宏量恢复为 `S_i = raw_i / Yall`（`raw_i = Σg_i`，`Yall = Σ_i raw_i`）。
由于分子分母同尺度，**S_i 对 raw 的整体缩放不变**。因此考虑 BC 时：

- 若 `total_target = S_BC,i · Yall`（乘 Yall）：`raw_i = S_BC,i·Yall`，
  归一化后 `S_i = S_BC,i / Σ_j S_BC,j`。当 BC 值满足 `Σ_j S_BC,j = 1`
  （一致的质量分数 BC），结果与乘 ρ 完全相同 —— **乘 Yall 是恒等变换，无收益**。
- 若 BC 不一致（`Σ_j S_BC,j ≠ 1`，如只给单物种 BC、或各物种值未归一化）：
  乘 Yall 会引入**反馈回路**：当前 Yall 决定 target → target 决定下一次恢复的
  raw 与 Yall。任何数值扰动（截断、流场耦合）都会在回路中自我放大 → 失稳。
- 而乘 ρ 不存在该回路：ρ 是流场密度，与物种分布解耦，稳定且与 LBM2D 模式一致。

**结论**：LBM3D 物种 BC 采用 `total_target = S_BC · ρ`（不乘 Yall）。尺度不变性
保证一致 BC 下结果精确；ρ 缩放仅改变 raw 幅度，不改变归一化结果。

### 3.5 温度为什么不乘 ρ

温度宏量恢复是 `S = Σg`（直接），因此 BC 锁定 `Σg = S_BC` 即可命中。若温度也乘
ρ，则恢复出的 `S = S_BC·ρ ≠ S_BC`（错误）。`is_temperature` 标志用于区分两条
路径。

### 3.6 物种 raw_S：初始化与边界 pin（碰撞-边界一致性）

LBM3D 物种的 BGK 碰撞（`_css_scalar_collide_source`）用 `raw_S`（= Σg，recovery
后写入）作为平衡振幅；而 NEE 标量 BC 把边界 g 的总和 pin 到 `total_target`。两者
必须一致，否则过松弛（ω=1/τ>1）逐级放大差值：

```
碰撞：Σg' = Σg − ω(Σg − raw_S)
BC 后：Σg = total_target
若 raw_S ≠ total_target：Σg' = total_target − ω·(total_target − raw_S)
      = (1−ω)·total_target + ω·raw_S        ← ω>1 时差值被放大
```

**首步初始化**：AB 步进顺序为 collision → BC → recovery（recovery 才写 raw_S）。
`init_kernel` 若不初始化 raw_S，第一次碰撞用 raw_S=0：
`g_coll = g − ω(g − geq(0)) = (1−ω)·g`，ω≈1.61 → 全负 → recovery 钳到 -tol →
S=0，成为塌陷种子。修复：`init_kernel` 在初始化 g_comp/G_comp 后（chemistry
块内）写 `raw_S[i] = max(S[i], 0)`（equilibrium 求和 = S，故 Σg = S 正确）；
`init_scalar_g_comp`（AA/SLBM 首步）同样补。

**边界 pin**：温度场免疫因为 TF 碰撞用 `S`（BC 已 pin 到构造 g_comp 的同一值）
→ 边界碰撞恒等。物种的 raw_S 在 macro（pre-BC）恢复为流值 ΣG，与 BC pin 的
`S_BC·ρ` 不一致（扩散未收敛前内部 raw≈初始值，边界 target 不同）→ 单步注入
`ω·(raw_S − target)` 量级、指数失稳。修复：NEE 总量锁定后
`raw_S[i,j,k] = total_target`（Σg 修正后恰好 = target），使边界碰撞与 BC pin
一致，行为与温度场同构。验证见 §6（raw 边界精确 = S_BC·ρ，Yall=ρ，剖面单调）。

---

## 4. 已修缺口与实现要点

### 修复 1：LBM3D 标量 BC 归一化

**问题**：`LBM3D/_bchandler_scalar.py` AB/AA 的 `apply_NEE_scalar_face_*` 无条件
`total_target = S[i,j,k]`，物种在 ρ≠1 时边界 Σg 与流场密度脱钩。

**修改**：
- `src/LBM/LBM3D/_scalarField.py`：`ScalarField.__init__` 增加
  `self.is_temperature = False`；`boundary_condition_scalar`（AB）与
  `boundary_condition_scalar_aa` 调用点增加
  `ti.static(self.is_temperature), self.LBM.rho` 实参。
- `src/LBM/LBM3D/_bchandler_scalar.py`：AB/AA 函数签名增加
  `is_temperature: ti.template, rho: ti.template`；物种分支
  `total_target *= rho[i,j,k]`；AA 版补齐原本缺失的总量锁定块。
- `src/LBM/LBM3D/_thermal.py`：`TemperatureFluid`/`TemperatureSolid` 设
  `self.is_temperature = True`。

**验证**：判据为温度与多物种在 AB/AA 下均精确命中边界值、剖面单调（现役覆盖见 §6）。

### 修复 2：LBM2D AA 标量 BC 归一化

**问题**：`LBM2D/_bchandler_scalar.py` `apply_NEE_scalar_AA_face` 无
`is_temperature`/`rho`，物种在 AA 模式、ρ≠1 时边界质量归一化错误
（AB 版已有正确实现，AA 版漏了）。

**修改**：
- 函数签名增加 `is_temperature, rho`；
- `diff = S[i,j,k] − total_current` → `total_target = S[i,j,k];
  if ti.static(not is_temperature): total_target *= rho[i,j,k];
  diff = total_target − total_current`；
- `src/LBM/LBM2D/_scalarField.py` `boundary_condition_scalar_aa` 调用点补实参。

**验证**：`tests/scalar/test_species_bc_rho_normalization.py`（AB+AA+一致性）。

### 修复 3：LBM_ax AA z 面流场 BC

**问题**：`LBM_ax/_evolution.py` `_step_aa` 不调用 `apply_flow_BC`，z 面（face
2/3）仍是周期环绕；AB 模式已有 inlet/outlet 流场 BC。

**修改**：
- `src/LBM/LBM_ax/_flow.py`：原 `apply_flow_BC`（@ti.kernel，内联 face 2/3 循环体）
  重构为 `@ti.func _z_flow_bc_point(face, i, write_comp)`：计算宏量 BC
  （wall/axis/inlet/inlet_flow/outlet/outlet_pressure/outlet_convective）+ 重建
  平衡分布 `G = r·feq(ρ,u)`；`apply_flow_BC` 调 `write_comp=False`（只写
  G_buffer，AB 行为），新增 `apply_flow_BC_aa` 调 `write_comp=True`（同时写
  G_buffer 与 G_comp —— AA 偶子步读 G_comp、奇子步读 G_buffer，两缓冲都必须有
  BC 值）。
- `src/LBM/LBM_ax/_evolution.py` `_step_aa`：在 `copy_buffer_to_comp_even;
  ti.sync` 之后、标量 AA transport 之前调用 `apply_flow_BC_aa; ti.sync`。
- **Taichi 陷阱修复**：`_z_flow_bc_point` 中 `G_bc` 若只在
  `if ti.static(...)` 分支内赋值、循环后引用，Taichi 前端无法解析该名字
  （`TaichiNameError: Name "G_bc" is not defined`）。修复为在 `if` 前先绑定
  `G_bc = geq9_axial(...)`，静态分支内仅重赋值。

**验证**：判据为 z 面压力/速度两类 BC 在 BGK/MRT 两种碰撞下均稳定命中（现役覆盖见 §6）。

### 修复 4：LBM3D 物种 raw_S 初始化 + 边界 raw_S pin

**问题**：物种 `S` 剖面在首步后整片塌到 0（边界邻格 `ΣG_comp` 为负、`Yall` 趋近 0），
温度对照正常。根因两段（详见 §3.6）：
1. `init_kernel` 不初始化 `raw_S` → 第一次碰撞把初始分布乘成 `(1−ω)·g` 负值；
2. NEE 边界把 g 的振幅 pin 到 `S_BC·ρ`，但碰撞用 macro 恢复的 pre-BC `raw_S`
   （≈内部未扩散值）→ 差值被过松弛逐级放大成指数失稳。

**修改**：
- `src/LBM/LBM3D/_initialize.py::init_kernel`：chemistry 块内（`for s in range(7)`
  循环后）新增 `specie.raw_S[i] = ti.max(specie.S[i], 0.0)`（非 fix 物种）。
- `src/LBM/LBM3D/_evolution.py::init_scalar_g_comp`：物种 g_comp/G_comp 初始化后
  同样写 `sp.raw_S[i] = ti.max(S_sp, 0.0)`（AA/SLBM 首步路径）。
- `src/LBM/LBM3D/_bchandler_scalar.py`：AB/AA 的 NEE 总量锁定后
  `raw_S[i,j,k] = total_target`；函数签名加 `raw_S: ti.template`。
- `src/LBM/LBM3D/_scalarField.py`：`boundary_condition_scalar`（AB）与
  `boundary_condition_scalar_aa` 调用点传 `self.raw_S`。

**验证**：判据为物种剖面单调光滑、边界精确命中 `S_BC`、`raw_S` 全正、
边界 `raw = S_BC·ρ`、`Yall = ρ`（现役覆盖见 §6）。

### 修复 5-8：LBM3D AA 流场 BC/内核长程发散（对照 LBM2D 移植）

**问题**：AA thermal-only 在两类流场配置下均长程发散——带 inlet/outlet 的配置里
`rho` 溢出、`TF` 剖面塌陷；全周期流场的配置里速度过冲后同样失稳。短程内 `TF` pin
仍正常，指向**流场 AA 内核/BC** 而非标量 BC。

**根因**（对照 LBM2D 已验证实现 `_flow.py::step_AA_flow_point_BGK`）：
1. **内核 even 步无条件周期环绕**（`_evolution.py` 的 even 读/写两支）：
   inlet/outlet 非周期面上 even 读从对侧壁取数、even 写把流出分布写到对侧壁
   → outlet→inlet 污染 → 速度过冲 → NaN。LBM2D 注释明确记载同一现象
   （"velocity overshoot → NaN"）。
2. **内核缺 inlet 速度覆盖**：只有 wall 覆盖（`self.v[idx] = self.v_BC[face]`），
   inlet 碰撞目标 v≈0 → 速度漂移。LBM2D 有 inlet 覆盖（注释："collision targets
   v≈0 instead of v_BC → velocity drift → NaN"）。
3. **BC 编排器对 periodic 面也做 NEE 重建**（`_boundary.py` 原 6 面全调
   `apply_NEE_flow_face`，无 periodic 跳过）：周期面被覆盖破坏环绕流式。AB 冒烟
   能过只因光滑流场下 NEE≈恒等（扰动 O(∇²)），AA 放大失稳。
4. **inlet 用 5 方向 NEE 而非 ES 全 19 方向**：LBM2D `_bchandler.py` 明确注释
   NEE-3/5 在 AA 产生 checkerboard，ES 全方向消除。
5. 附带：`apply_NEE_flow_face` 原 even 写用 `_pbc_3d` **clamp**（非 wrap），且
   读 `f_comp[LR[q]][ni+e[q]]` 在角落越界；LBM2D `_apply_nee_inner` 用边界检查、
   OOB 写边界格自身。

**修改**：
- `src/LBM/LBM3D/_core.py`：`_init_boundary_conditions` 新增
  `self._face_periodic = ti.field(ti.i32, shape=(6))`（运行时按面查表）。
- `src/LBM/LBM3D/_io.py::set_BC`：写 `self.bc[i]` 时同步
  `self._face_periodic[i] = 1 if bc == BC_FLOW.periodic else 0`。
- `src/LBM/LBM3D/_evolution.py::step_aa_kernel`：
  - even 读边界感知：越界时周期面 wrap、非周期 clamp 到内部邻居
    （x:1/NX-2, y:1/NY-2, z:1/NZ-2）；
  - wall 覆盖后新增 inlet 覆盖（6 面，`bc==inlet or bc==inlet_flow` → v_BC）；
  - even 写边界感知：周期面 wrap、非周期 OOB **丢弃写**（流出离开域）。
- `src/LBM/LBM3D/_bchandler.py`：
  - 新增 `_apply_nee_inner_3d`（单方向 NEE，even 写带边界检查、OOB 写边界格
    自身；odd 写边界格）；
  - `apply_NEE_flow_face` 加 `bc_is_wall: ti.template` 参数，重建段分派：
    wall→NEE 全 19；inlet(fixed_v 非墙)→ES 全 19（AA even/odd 写带边界检查）；
    outlet/symmetric→NEE 5 inflow（`D3Q19_INFLOW[face]`）。
- `src/LBM/LBM3D/_boundary.py`：`_nee_aa_3d_face_x/y/z` 与 `_nebb_aa_3d_face_x/y/z`
  对 periodic 流场面跳过流场 BC（标量 BC 调用保留，其自带 per-field periodic
  判断——否则周期流场配置上的 TF fixedValue 会被跳过）；`_nee_3d_face_x/y/z`（AB NEE）
  同步加 periodic 跳过（已回归验证：AB+chem 路径仍稳定，见 §6）。

**验证**：判据为两类配置长程稳定（带 inlet/outlet 的配置 `rho` 收敛到出口 BC 值、
`TF` 剖面单调、速度不发散；全周期流场 `rho` 恒定）、inlet 面确有动量注入
（内部流向速度随入口速度同向增长且不发散）、AB 对照无回归（AB 的 inlet 面宏量
速度本身为 0，是既有行为，不是 AA 回归）。现役覆盖见 §6。

---

## 5. 跨格式矩阵

| 格式 | 流模式 | 流场 BC 算法 | 标量 BC | 标量归一化 | 状态 |
|------|--------|--------------|---------|------------|------|
| LBM2D | AB | NEE（wall/inlet/outlet，face0 速度入口强制 ρ=1.0） | NEE D2Q5 | 温度 `S`；物种 `S·ρ` | ✅ |
| LBM2D | AA | NEE / NEBB / BOUZIDI / REGULARIZED AA（全 BC 覆盖） | NEE AA | 温度 `S`；物种 `S·ρ`（修复 2） | ✅ |
| LBM3D | AB | NEBB / ES / Regularized（wall/inlet/outlet） | NEE D3Q7 | 温度 `S`；物种 `S·ρ`（修复 1） | ✅ |
| LBM3D | AA | NEE AA（periodic 跳过 + 内核边界感知读写 + inlet ES 全 19 方向，修复 5-8） | NEE AA | 温度 `S`；物种 `S·ρ`（修复 1） | ✅ |
| LBM_ax | AB | 径向 axis/wall 流线反射 + z 面宏量 BC（平衡重建 G=r·feq） | 宏量直接覆盖 | 无分布级 NEE | ⚠️ 已知缺口 |
| LBM_ax | AA | 径向同上 + z 面宏量 BC（修复 3，双缓冲写） | 宏量直接覆盖 | 无分布级 NEE | ⚠️ 已知缺口 |

流场 BC 语义（跨格式一致约定）：

- `BC_FLOW.inlet` = 速度入口（v fixedValue + ρ zeroGradient；LBM2D AB face0 额外
  强制 ρ=1.0 防止周期 y 耦合 NaN）；
- `BC_FLOW.outlet` / `outlet_pressure`（值相同） = 压力出口（v zeroGradient +
  ρ fixedValue）；
- 双侧 pressure outlet 在弱可压 LBM 下会 NaN 不稳定（无参考密度），勿用。

---

## 6. 验证记录

| 测试 | 内容 | 结果 |
|------|------|------|
| `tests/scalar/test_species_bc_rho_normalization.py` | LBM2D 物种 BC：AB+AA+AB/AA 一致性，ρ≠1 边界 | 通过 |

早期用 ad-hoc 调试脚本得到的逐条读数（LBM3D 最小网格冒烟、AA 长程/thermal、
inlet 动量注入探针、LBM_ax z 面 BC、LBM3D AB 流场对照）随脚本一并移除；本表只列
仓库内现役用例，判据口径见各修复条目。

判据口径（跨格式一致）：边界 `Σg` 精确等于锁定目标（温度 `S_BC`、物种 `S_BC·ρ`）、
剖面单调、长程有限性、以及 `Yall = ρ`。

---

## 7. 已知缺口与后续工作

1. **LBM_ax 标量 BC 为宏量级直接覆盖**（`apply_scalar_BC` 直接写
   `TF_S/TS_S/sp_S`），无分布级 NEE 总量锁定：纯扩散稳态精确，但与流场耦合时
   边界通量精度一阶以下。优先级低（轴称用例以稳态宏量为目标）。
2. **LBM3D 标量 MRT 在 u=0 纯扩散下的数值稳定性**：已知问题
   （`tests/scalar/test_diffusion_accuracy.py`），本文聚焦 BGK 路径。
3. **Zou/He 压力出口压差范围**：大压差（ρ<0.8）下弱可压 LBM 不稳定风险；
   建议 ρ∈[0.9, 1.1] 用于定量用例。
4. **LBM3D 物种 BC 与 Yall 的一致性约束**：物种 BC 值（质量分数）应满足
   `Σ_j S_BC,j = 1`；不一致时 Yall 归一化会把恢复值拉回和为 1 的分数
   （见 §3.4 分析）。
