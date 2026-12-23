# LBM 边界条件系统 — 详细文档

> 作者: ZeshiYUE (Sylvain) | 版本: 1.0 | 更新:
> 本文档以 **LBM2D BGK 格式** 为验证基准，记录边界条件的
> 三层架构、算法实现、调用链，以及向 LBM_ax / LBM3D 推广的对照矩阵。
> 验证基线见文末 §验证。

> **⚠ 维护性验证迁移说明**：早期用于人工复现与冒烟验证的 ad-hoc 调试脚本已在仓库整理中移除；
> 其验证职责现由 pytest 套件统一承担（`tests/flow/`、`tests/scalar/`、`tests/axisym/` 下的正式用例）。
> 文中算法结论不依赖这些脚本文件本身。

---

## 1. 三层边界架构

所有格式（LBM2D / LBM3D / LBM_ax）共享同一套边界概念，分为三层：

### 层 1 — 流场边界类型 `BC_FLOW`（`src/LBM/util/flag.py`）

| 枚举 | 值 | 含义 | 典型用途 |
|------|-----|------|---------|
| `periodic` | 0 | 周期环绕（流步 wrap） | 横向方向（圆管 y） |
| `inlet` | 1 | 固定速度 + 外推密度 | 左侧入口 |
| `outlet` / `outlet_pressure` | 2 | 固定密度 + 外推速度 | 右侧出口（大气压） |
| `wall` | 3 | 无滑移 (v=0) + 零梯度 ρ | 物理壁面 |
| `symmetric` | 4 | 镜像：法向 v=0，切向外推 | 对称面 |
| `inlet_flow` | 5 | 仅流场入口（无标量 BC） | 特殊入口 |
| `outlet_convective` | 6 | Orlanski 对流出口 | 开放边界 |

### 层 2 — 标量场边界类型 `BC`（`flag.py`）

TF（流体温度）、TS（固体温度）、化学物种共用：

| 枚举 | 值 | 含义 |
|------|-----|------|
| `periodic` | 0 | 周期 |
| `zeroGradient` | 1 | ∂/∂n = 0（由内向外推） |
| `fixedValue` | 2 | 指定常量 |
| `convective` | 3 | Orlanski 对流 |
| `noSlip` | 4 | 反弹 (值 = 内点) |

### 层 3 — 算法模型 `BC_MODEL`（`flag.py`）

| 模型 | 值 | 原理 | AB | AA | SLBM |
|------|-----|------|:-----:|:--:|:----:|
| NONE | 0 | 直通 | - | - | - |
| **NEE** | 1 | `f=feq(bdy)+(f_int−feq(int))` | ✅ | ✅ | ✅* |
| **NEBB** | 2 | 无滑移反弹 + 外推 | ✅ | ✅ | ❌ |
| **ES** | 3 | 全方向填 feq | ✅ | ✅ | ✅* |
| **REGULARIZED** | 4 | 应力张量重建 | ✅ | ✅ | 不适用* |
| **BOUZIDI** | 5 | q 插值反弹（弯曲壁面） | ✅ | ✅ | ❌ |

> *SLBM 无分布函数，边界由 `_slbm_bc_point` 在宏量级直接处理（`_slbm_apply_bc`），
> 不读取 `BC_MODEL`——NEE/ES 勾选表示默认配置下工作正常；REGULARIZED 的应力张量
> 重建依赖分布函数，对 SLBM 不适用。SLBM 宏量级 BC 的覆盖范围（Poiseuille 剖面回归、
> 壁面无滑移、各 `BC_FLOW` 类型的有限性）由 `tests/flow/test_lbm2d_slbm_flow.py` 承担。

---

## 2. LBM2D 流场边界（D2Q9）— 已验证 BGK

### 2.1 文件职责

| 文件 | 职责 |
|------|------|
| `LBM2D/_boundary.py` | 编排器：按流模式（AB/AA/SLBM）分发到逐面循环；`LBM2DBoundary` |
| `LBM2D/_bchandler.py` | 算法实现：`apply_*_face` 等模块级 `@ti.func`（编译期内联） |
| `LBM2D/_flow.py` | 流碰撞+流步内核，在 `step_split_fluid_BGK` 等中调用 |
| `LBM2D/_evolution.py` | 步进驱动：决定 BC 模型、调用编排器 |

### 2.2 调用链（AB + BGK + NEE 示例）

```
step → _step_split
  ├─ 1) flow.step_split_fluid_BGK     # D2Q9 碰撞+流步
  ├─ 2) step_split_scalar_sources     # D2Q5 碰撞+流步（可选）
  ├─ 3) flow.macro_fluid              # 宏量恢复（ρ,v）
  ├─ 4) _apply_boundary_NEE
  │      └─ LBM2DBoundary.boundary_condition_nee
  │           ├─ _nee_face_x(0,...) / _nee_face_x(1,...)  # 左右
  │           │    ├─ bchandler.apply_NEE_flow_face_SPLIT  # 流场 BC
  │           │    └─ _apply_scalar_bc(face,...)             # 标量 BC
  │           ├─ _nee_face_y(2,...) / _nee_face_y(3,...)  # 上下 (非周期)
  │           └─ apply_corner_equilibrium(...)            # 4 角
  │      └─ flow.sync_macro_from_f   # 从 f 重算宏量（NEE/REG/BOUZIDI 共用；只刷边界平面）
  ├─ 5) inlet ρ 重置 (周期 y + 入口场景)
  └─ 6) t[None] += dt; tLattice += 1
```

### 2.3 NEE 重建公式

核心（`_bchandler.py:_apply_nee_inner`）：

```
f_out[q] = feq(bdy; ρ_bdy, u_bdy) + ( f_nbr[q] − feq(nbr; ρ_nbr, u_nbr))
```

- 对 **INCOMPRESSIBLE** EOS：`feq = w9·ρ + w9·(3eu + 4.5eu² − 1.5uv)`（无 ρ 因子）
- 对 **COMPRESSIBLE**：`feq = ρ·w9·(1 + 3eu + 4.5eu² − 1.5uv)`
- 标准 NEE 只重建 **3 个穿流方向**（`D2Q9_INFLOW[face]`）；
  出流方向已由流步从内点正确流入。
- **壁面**（`bc_is_wall=true`）：重建全部 9 方向，以强制无滑移。
- **对流 ρ**：只重建 3 穿流方向；非对流 ρ：重建全部 9 方向。

**AA 模式写模式**（`_apply_nee_inner` 内 `even_step` 分支）：
- 偶步：写到 `f_comp[LR[q]][ip]`（流步邻居的 LR 槽）
- 奇步：写到自己 `f_comp[q][i,j]`

### 2.4 NEBB（Zou/He）— 反弹 + 速度/压力

`apply_NEBB_flow_face` 分发三个子例程：

| 子例程 | 边界 | 原理 |
|--------|------|------|
| `_nebb_wall` | wall | 反弹填充缺失方向；密度从已知方向累加（含 2× 对向）；v=0 |
| `_nebb_inlet` | inlet | 设 v=v_BC；由质量通量算 ρ；反弹+平衡修正填缺失方向 |
| `_nebb_outlet` | outlet | 设 ρ=ρ_BC；由动量通量算 v；反弹+平衡修正 |

D2Q9 关键系数：
- 法向方向（e_t=0）：`f = f_opp + (2/3)·ρ·e_n·u_n`
- 对角方向：`f = f_opp + tang_corr + (1/6)·ρ·e_n·u_n ± (1/2)·ρ·(e_t·u_t)`
- `tang_corr = +0.5·e_t·(f_neg − f_pos)` 逐切向轴（静止壁面强制切向速度=0）

**AA 变体**：`apply_NEBB_flow_face_AA` 支持 wall/inlet/outlet，相位感知写
（偶步写邻格 LR 槽、奇步写自身 q 槽）；由 `_boundary.py::boundary_condition_nebb_aa`
（`_nebb_aa_face_x/y`）编排，periodic 面跳过流场 BC。验证：
`tests/flow/test_lbm2d_nebb_aa.py`。

### 2.5 ES（Equilibrium Scheme）

设置宏量 (ρ,v) 后，用 `feq` 填满全部 9 方向。最简单、误差最小。

### 2.6 Symmetric / Regularized / Bouzidi

- **Symmetric**：法向 v=0，切向=邻居（零梯度），NEE 重建缺失方向。
- **Regularized**：用内点非平衡应力张量重建穿流方向：
  `f_bc[q] = feq(ρ_bc,u_bc) + w_q·(Π^neq : (e_q e_q − cs²I)) / (2·cs⁴)`
- **Bouzidi**：`q = clamp(1−solid, 0.01, 0.99)`，
  `f_missing = q·f_opp + (1−q)·f_opp(内点)`（弯曲壁面插值反弹）。

**AA 变体**：REGULARIZED_AA / BOUZIDI_AA 均已实现（`_bchandler.py`）；
偶步写变体 B（自身 + 邻居 LR 槽）、偶步应力从 2 格内点读取；periodic 面跳过。
验证：`tests/flow/test_lbm2d_regularized_aa.py`、`tests/flow/test_lbm2d_bouzidi_aa.py`。

---

## 3. LBM2D 标量场边界（D2Q5）— 已验证 BGK

### 3.1 文件职责

| 文件 | 职责 |
|------|------|
| `LBM2D/_bchandler_scalar.py` | D2Q5 NEE 标量 BC（AA + AB） |
| `LBM2D/_scalarField.py` | `boundary_condition_scalar`（AB）/ `boundary_condition_scalar_aa` 分发 |
| `LBM2D/_boundary.py` | `_apply_scalar_bc`（AB）/ `_apply_scalar_AA_bc`（AA）聚合编排 |

### 3.2 调用链

```
_apply_scalar_bc(face, i, j, k)          # AB (_boundary.py)
  ├─ if chemistry: for sp: sp.boundary_condition_scalar(face,...)
  └─ if temperature:
       ├─ self.TF.boundary_condition_scalar(face,...)
       └─ self.TS.boundary_condition_scalar(face,...)
      → bchandler.apply_NEE_scalar_face_SPLIT(face,...)
```

**周期跳过**：`_apply_scalar_bc` 在 `bc[face]==periodic` 时 `return`，
角单元 (入口+周期) 不会过温。AB 的 y 面（face 2/3）若周期则整条循环跳过
（`_boundary.py` 的 `ti.static(self.bc[2] != BC_FLOW.periodic)` 守卫）。

### 3.3 AB 标量 NEE（`apply_NEE_scalar_face_SPLIT`）

- 边界值：fixedValue → `S[i,j]=s_BC[face]`；zeroGradient/noSlip → 复制内点。
- **非流方向**（`D2Q5_NONFLOW[face]`，3 个与边界平行方向）：
  `g[q] = geq(q, S_bdy, u_bdy) + (g_nbr[q] − geq(q, S_nbr, u_nbr))`
- **穿流方向**（`D2Q5_INFLOW[face][0]`，1 个）：
  - noSlip：`g[q] = g[LR[q]]`（反弹）
  - 其他：同非流方向 NEE 重建
- **质量归一化**：按 `w5[q]` 比例分配质量差
  `diff = S_target − Σg`，`g[q] += diff·w5[q]`。
  - 对 **species**（`is_temperature=False`）：`target = S·ρ`（质量加权，ρ 修正）
  - 对 **temperature**（TF/TS，`is_temperature=True`）：`target = S`（**非质量加权**！）
  - ⚠️ CRITICAL：温度用 `S·ρ` 会在入口 ρ≠1（弱可压缩）时人为抬高温 → 密度-温度反馈 → 流场 NaN。
    由 `is_temperature` 标志区分。
- **G_comp 同步**：AB 写全部 5 方向到流步缓冲 `G_comp[q]=g_comp[q]`。

### 3.4 AA 标量 NEE（`apply_NEE_scalar_AA_face`）

- 同 AB 的边界值设置。
- AA 兼容写模式：偶步写 `g_comp[q][i,j]`，奇步写 `g_comp[opp][ni,nj]`。
- 3 个非流方向直接置 `geq`。
- 同样做质量归一化。

---

## 4. 角 / 边点处理

### 4.1 LBM2D 角点（`apply_corner_equilibrium`）

流场 BC 逐面处理完后，4 个域角需要纯 feq 重建（丢弃被周期环绕或双 BC 污染的邻居贡献）：

```
f_comp[q][corner] = feq(q; ρ_corner, v_corner)    # 全部 9 方向
```

- 角点的 ρ, v 已由逐面 BC 设置。
- AA 传 `even_step`，AB 传 0。

### 4.2 LBM3D 边/角点（3D 推广）

3D 有 12 条边 + 8 个角。NEBB 逐面重建在边/角会以不一致的 ρ/v 写不同缺失方向子集 → 发散。
**Fix**：优先面（流面 inlet/outlet > wall，纯 Python `_nebb_priority_face`）提供 ρ/v，
再对全部 19 方向置 feq（与 NEE 角点一致）。见 `LBM3D/_boundary.py` 的
`_nebb_edge_3d` / `_nebb_corner_3d`。

### 4.3 LBM3D AA 壁面闭包选择（`set_aa_wall_closure`）

3D 的 AA 流送默认用全 19 方向 NEE 壁面重建 + AA 角点平衡。高 ω 下该组合会长程失稳
（20×16×12 力驱动盒、BGK、ω≈1.633：约 700 步 NaN）。显式 opt-in：

```python
s.set_aa_wall_closure("nebb")   # 默认 "nee"；必须在首步前设置，要求 AA 流送
```

配置层同一个选择：`basic.aaWallClosure: nee | nebb`（缺省不写 = `nee`）。加载器在边界条件
载入后把它交给同一个 setter，因此同样的校验（AA 流送、静止壁面、首步前）在 `--check-config`
和运行时都会生效；`aaWallClosure` 写在非 3D 求解器上按 R16 点名报错。非法取值的枚举门在
`_config_validator.py`。

`"nebb"` = 无滑移壁面改用 NEBB 反弹闭包，并跳过 AA 角点平衡。同一夹具实测 1200 步稳定、
Poiseuille R²=0.9978、壁面 ρ 无漂移。依据与实验记录见
`docs/devlog/2026-12/2026-12-09.md`（`e-2026-12-09-aa-hybrid-wall-corners`）；
门 `tests/flow/test_lbm3d_aa_wall_closure.py`。默认路径不变，没有静默回退（R16）。

---

## 5. 关键陷阱（跨格式通用）

1. **NEE 标量 BC 覆盖 G_comp**：标量宏恢复必须 **在** BC 之后运行，读到修正后的 G_comp。
2. **noSlip 标量 = 反弹**：物种在壁面 noSlip 是反弹（镜像出流方向），非零梯度。
3. **角点不稳定（inlet + wall）**：不兼容 BC 于 (0,0) → NaN。用周期 y 消除角点。
4. **NEBB 与 AA（已支持）**：早期 AA 无 NEBB，静默回退 NEE_AA；现已实现
   `apply_NEBB_flow_face_AA`（wall/inlet/outlet，相位感知写），回退行为已移除。
5. **周期 y + 入口密度漂移**：周期流把出口扰动带至入口角 → ρ 漂移逐步放大 →
   弱可压缩 EOS 耦合 → 流场 NaN。Fix：`_step_split` BC 后 `rho[0,j,0]=1.0`。
6. **固体跳过**：`step_split_fluid_BGK/MRT` 顶部 `if solid>=1: continue`（否则 eps=0→scale=1e6）。
7. **双碰撞温度崩溃**：D2Q5 每步只碰撞一次，否则 ω 相关源失配 → TF/TS 解耦 → NaN。
8. **温度质量归一化 ≠ 物种**：温度 `target=S`（非 `S·ρ`），由 `is_temperature` 区分。

---

## 6. 跨格式推广对照矩阵

| 能力 | LBM2D (BGK 已验证) | LBM_ax | LBM3D |
|------|:---:|:---:|:---:|
| 流场 NEE (inlet/outlet/wall) | ✅ | ✅ 部分 | ✅ |
| 流场 NEBB (反弹+Zou/He) | ✅ | ❌ 用宏量覆盖 | ✅ |
| 标量 NEE (AB/AA) | ✅ | ✅ `apply_scalar_BC` | ✅ |
| 标量 fixedValue 归一化 (is_temperature) | ✅ | ✅ | ✅ |
| 角点 feq 重建 | ✅ `apply_corner_equilibrium` | ⚠️ 轴点 | ✅ 边/角  |
| 固体跳过 | ✅ | ✅ | ✅ |
| 周期跳过 (逐面) | ✅ | ✅ | ✅ |
| NEBB 边/角优先面 | ✅ (2D 角) | — | ✅ `_nebb_edge/corner_3d` |

---

## 7. 验证（LBM2D BGK 基准）

| 测试 | 格式 | 结果 |
|------|------|------|
| `test_validation_poiseuille_2d.py` (BGK+AB) | 流场 Poiseuille | ✅ R² > 0.999 |
| `test_diffusion_accuracy.py::TestGaussianDiffusionBGK` | 标量周期扩散 | ✅ AB/AA 两条路径 |

标量 Dirichlet 的验收判据（`_tn` 归一化）：两端 `s_BC` 精确命中、剖面单调、
min/max 落在两端 BC 值之间；AB 与 AA 同判。

### 验证要点

`set_s_BC_value` 内部做物理→归一化转换，**必须传物理温度 K**（如 700 K），
传已归一化值会二次归一化导致 BC 漂移。
