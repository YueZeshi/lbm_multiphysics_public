# 复杂几何 + 稀疏网格纯流场全格式检查 

## 目标

检查所有格式（LBM2D / LBM3D / LBM_ax）的纯流场计算：
- 复杂几何：收缩-扩张通道 + 内嵌障碍物
- 全部 3 种 streaming 模式（SPLIT / AA-evenodd / SLBM）
- 全部 2 种碰撞模型（BGK / MRT）
- 稠密 vs 稀疏网格（`sparse_grid=True` + `_activate_fluid_blocks()`）
- 用户偏好 BC：速度入口（inlet）+ 压力出口（outlet_convective）

## 测试脚本

- `tests/flow/test_complex_geometry_sparse.py` — 主测试矩阵（18 组合 × dense/sparse = 36 用例）
- 几何生成器：
  - `build_2d_geometry(nx, ny)` — 收缩段 + 60% 窄通道 + 3×4 障碍物 + 扩张段（随网格尺寸缩放）
  - `build_3d_geometry(nx, ny, nz)` — 2D 几何沿 z 挤出
  - `build_axial_geometry(nr, nz)` — 轴向突变收缩 + 障碍物

## 验证标准

- 无 NaN/Inf
- 质量守恒：rho_mean ∈ (0.5, 1.5)
- vmax < 0.3 LU（亚音速）
- sparse ≈ dense（速度场一致性）

## 已修复的 Bug（3 个文件，5 处）

### 1. LBM2D `_initialize.py:296` — SLBM sparse 模式 crash (CRITICAL)

**症状**: `SLBM + sparse_grid` 在 `_activate_fluid_blocks()` 崩溃：
`f_comp` 不存在（SLBM 模式 `_init_flow_distributions` 只分配 `u_slbm`，没有 f_comp/F_comp）。

**根因**: `_activate_fluid_blocks()` 无条件写 `self.f_comp[s]`（D2Q9 平衡态），
但 SLBM 没有分布函数存储。

**修复**: 用 `ti.static(self.streaming_model != STREAMING_MODEL.SIMPLIFIED)` 包裹
整个分布函数/标量场初始化块。SLBM 模式只激活 `_sparse_iter`。

**注**: LBM3D 的 `_activate_fluid_blocks` 无此问题（`_init_flow_distributions`
总是分配 f_comp，不区分 streaming 模式）。

### 2. LBM3D `_bchandler.py:79` — `_face_axis_3d` 在 `@ti.func` 中 return (CRITICAL)

**症状**: 任何使用 NEE BC 的 3D 运行（SPLIT 或 AA）在 kernel 编译时崩溃：
`Return inside non-static if/for is not supported`

**根因**: `_face_axis_3d` 标注为 `@ti.func`，但在 `ti.static` if 分支内 `return`。
Taichi 不支持。

**修复**: 移除 `@ti.func` 装饰器，改为纯 Python 函数（face 是 compile-time 常量，
从 `@ti.func` 调用时自动内联为常量）。此函数只做编译期 face→axis 映射，
不应是 kernel 函数。

### 3. LBM3D `_bchandler.py` — `axis` 变量 recreate (CRITICAL, AA 版)

**症状**: 3D AA 模式（`Boundary_condition_NEE_AA` → `apply_NEE_flow_face`）编译崩溃：
`Recreating variables is not allowed`（line 248 与 265 两次 `axis, ... = ti.static(...)`）。

**根因**: 同一 `@ti.func` 内不同 `ti.static` 分支对 `axis` 做解构赋值，
Taichi 视为变量 recreate。

**修复**: 将 `_face_axis_3d` 调用完全内联为 `ti.static(face==N)` 分支
（每个分支直接写死 axis 索引 0/1/2），共 3 处（AA 版、SPLIT 版、Regularized 版）。

### 4. LBM3D `_bchandler.py` — static-if 内变量不可见 (CRITICAL)

**症状**: 内联展开后 `Name "v_bc" is not defined` / `Name "u_conv_rho" is not defined`。

**根因**: CONTRIBUTING.md 已知 pitfall：`ti.static(if)` 分支内定义的变量分支外不可见。

**修复**: 在 `ti.static(bc_is_convective_v)` 分支入口预声明 `v_bc = ti.Vector([0,0,0])`，
在 `bc_is_convective_rho` 入口预声明 `u_conv_rho = conv_speed[face]`。

### 5. LBM_ax `_slbm.py:55,219` — SLBM kernel 缺 solid-skip (CRITICAL)

**症状**: `Ax SLBM`（BGK+MRT）全部 NaN：rho_mean→0（1e-12 floor），vmax=NaN，
一步内 rho 从 1.0 爆炸到 1e3。

**根因**: `_step_bgk_kernel` / `_step_mrt_kernel` 只跳过边界格（i/j 边缘），
未跳过固体内部格。固体格 `eps=0 → scale=1e6` 放大 feq 速度二次项
（与 SPLIT kernel solid-skip bug 同根因，见 CONTRIBUTING.md），
非守恒分布流进流体 → NaN。

**修复**: 两个 kernel 顶部加 `if lbm.solid[i, j] >= 1: continue`（BGK+MRT）。

**验证**: 修复后 rho 稳定 1.0~1.03，vmax=0.04~0.05（≈ inlet 速度）。

## 测试结果

### LBM2D (80×40, 20 steps) — 12/12 PASS

| 模式 | BGK dense | BGK sparse | MRT dense | MRT sparse |
|------|-----------|------------|-----------|------------|
| SPLIT | 1.0107 / 0.036 | 1.0112 / 0.037 | 1.0103 / 0.036 | 1.0105 / 0.035 |
| AA | 1.0067 / 0.050 | 1.0067 / 0.050 | 1.0115 / 0.050 | 1.0115 / 0.050 |
| SLBM | 1.0157 / 0.050 | 1.0157 / 0.050 | 1.0153 / 0.050 | 1.0153 / 0.050 |

格式: rho_mean / vmax。SPLIT BGK dense vs sparse 速度场一致（差异 <1%）。

### LBM3D (24×12×4 或 32×16×4, 3-5 steps) — 12/12 PASS ✅ 完整矩阵闭合

| 模式 | BGK dense | BGK sparse | MRT dense | MRT sparse |
|------|-----------|------------|-----------|------------|
| SPLIT | 1.0086 / 0.050 | 1.0086 / 0.050 | 1.0084 / 0.050 | 1.0065 / 0.050 |
| AA | 1.0033 / 0.050 | 1.0060 / 0.050 | 1.0060 / 0.050 | 1.0060 / 0.050 |
| SLBM | 1.0000 / 0.050 | 1.0000 / 0.050 | 1.0000 / 0.050 | 1.0000 / 0.050 |

- SPLIT BGK dense/sparse 完全一致（bit-identical 级别：1.0086/1.0086）
- AA 修复后 BGK dense PASS（1.0033）；后续补跑 AA BGK sparse / MRT dense / MRT sparse
  全部 PASS（rho_mean 1.0060，三者一致）→ 3D 矩阵 12/12 闭合
- **最终验证（ 收尾）**: `_verify_final.py` 6/6 PASS（2D SLBM sparse BGK/MRT、
  Ax SLBM BGK/MRT、3D SPLIT/AA BGK），覆盖全部 3 个修改文件关键路径；Ruff clean

### LBM_ax (16×32, 20 steps) — 12/12 PASS

| 模式 | BGK dense | BGK sparse | MRT dense | MRT sparse |
|------|-----------|------------|-----------|------------|
| SPLIT | 1.0000 / 2.0e-8 | 1.0000 / 2.0e-8 | 1.0000 / 2.3e-7 | 1.0000 / 2.3e-7 |
| AA | 1.0000 / 3.6e-8 | 1.0000 / 3.6e-8 | 1.0000 / 1.6e-7 | 1.0000 / 1.6e-7 |
| SLBM | 1.0312 / 0.040 | 1.0312 / 0.040 | 1.0313 / 0.039 | 1.0313 / 0.039 |

- sparse/dense 完全一致（所有组合）
- SPLIT/AA vmax≈0：LBM_ax 的 SPLIT/AA 无 inlet BC 应用（已知：CONTRIBUTING.md
  "LBM_ax SPLIT has NO inlet/outlet flow BC — only SLBM applies macro-level inlet/outlet"）
  → 流场未被驱动，ρ=1.0 v≈0 是正确行为（纯流场稳定性验证通过）。
- SLBM 修复后正常流动。

## 重要发现 / 遗留事项

1. **LBM3D JIT 极慢**: 单组合编译可达 300-900s+（MRT + 大网格）。完整 12 组合矩阵
   需分小批次跑（24×12×4 × 3steps，约 30min 全程）。**✅ 已全部跑完闭合**。

2. **LBM2D 无 collision_model 构造参数**: 构造后需手动
   `s.collision_model = ...` 并重调 `s._allocate_fields()` 才有 `s_mrt`。
   （`make_lbm2d` 中通过 `LBM2DSolver.__new__` + 手动 init 处理）

3. **LBM_ax nr = int(Lx/dx)+1**: `AxialLBM(Lx=...)` 的实际 nr 比 Lx/dx 多 1。
   构造时用 `Lx=(nr-1)*dx` 得到精确 nr。

4. **LBM_ax bc_v 用 Python list**: `s.bc_v[0] = [0.05, 0.0, 0.0]`（不是 ti.Vector），
   与 LBM2D/LBM3D 的 `v_BC` 不同。

5. **已清理**: 所有临时调试/分批脚本（`_debug_*`、`_run_*`、`_quick_smoke`、
   `_verify_final`）已删除。仅保留主测试矩阵 `tests/flow/test_complex_geometry_sparse.py`。

6. **未做（超出本次范围）**: 
   - 大网格（80×40 3D）长期步进（数百步）的稳态收敛验证——本次为 3-20 步稳定性检查
   - sparse 内存占用测量（skill 记录 2D 71% 节省，未在本次复杂几何上复测）
   - 3D 更大 nz（如 8）的网格

## 最终验证（ 收尾）

`tests/flow/_verify_final.py` — 覆盖 3 个修改文件关键路径的合并验证，6/6 PASS：

| 用例 | 覆盖文件 | rho_mean | vmax |
|------|---------|----------|------|
| 2D SLBM BGK sparse | LBM2D/_initialize.py | 1.0078 | 0.050 |
| 2D SLBM MRT sparse | LBM2D/_initialize.py | 1.0076 | 0.050 |
| Ax SLBM BGK dense | LBM_ax/_slbm.py | 1.0145 | 0.033 |
| Ax SLBM MRT dense | LBM_ax/_slbm.py | 1.0104 | 0.031 |
| 3D SPLIT BGK dense | LBM3D/_bchandler.py | 1.0066 | 0.050 |
| 3D AA BGK dense | LBM3D/_bchandler.py | 1.0060 | 0.050 |

辅助验证：`ruff check src/LBM/` clean（exit 0）；`pytest tests/core/test_flags.py test_constants.py test_math.py` → 29 passed, 2 xfailed（3.4s，纯 Python 无 JIT）。

## 修改文件清单

| 文件 | 改动 |
|------|------|
| `src/LBM/LBM2D/_initialize.py` | `_activate_fluid_blocks` SLBM guard (+31/-26) |
| `src/LBM/LBM3D/_bchandler.py` | `_face_axis_3d` 去 @ti.func；3 处 convective BC 内联 axis；预声明 v_bc/u_conv_rho |
| `src/LBM/LBM_ax/_slbm.py` | BGK+MRT kernel 加 solid-skip (+8) |

验证: `ruff check src/LBM/` clean（对修改的 3 文件）。
