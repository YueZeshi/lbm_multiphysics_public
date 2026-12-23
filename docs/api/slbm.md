# SlbmSolver2D API

> 本文档自动提取自 [`API.md`](../API.md)。以下各节对应独立 API 模块。


## SlbmSolver2D（简化流场 composition）

**文件**：`src/LBM/LBM2D/_flow.py`

`SlbmSolver2D` 是 SLBM 简化求解器的 composition 类，通过 `self.slbm` 嵌入 `LBM2DSolver`。**不存储分布函数**，仅存 ρ,u（4 floats/格点）。由 `streaming_model = STREAMING_MODEL.SLBM` 激活。

```python
class SlbmSolver2D:
    # 通过 self.LBM.collision_model 选择 BGK 或 MRT
```

### 核心方法

| 方法 | 说明 |
|------|------|
| `step_bgk` / `step_mrt` | **Python 编排器**：BC → 内核(BGK/MRT) → 标量 BC → 时间推进。根据 `LBM.collision_model` 分派 |
| `_slbm_step_bgk` / `_slbm_step_mrt` | **单 @ti.kernel**：内部格点(1..nx-2, 1..ny-2)流场 + 标量遍历。BGK/MRT 变体由 call site 选择 |
| `_slbm_flow_point_BGK(idx, solid_local)` | **单格点 BGK 流场**：从邻居 ρ,u 重建 feq → (1-ω)·feq(nb) + ω·feq(local) → ρ,u 累加 → 密度源项注入 → 多孔修正 |
| `_slbm_flow_point_MRT(idx, solid_local)` | **单格点 MRT 流场**：将邻居和本地 feq 变换到矩空间 → omega_slbm 松弛 → 反变换 → ρ,u 累加 → 源项+多孔修正 |
| `_slbm_porous_correction(idx)` | 多孔介质速度修正（SPHERICAL / DARCY / DARCYFORCHHEIMER） |
| `_slbm_bc_point(face, idx, nb)` | **单格点边界**：BC_FLOW 枚举调度（inlet/wall/outlet/convective/symmetric/periodic），编译期 face 派发 |
| `_slbm_apply_bc` | **边界遍历**：所有 4 个面 + 角点 → 委托 `_slbm_bc_point`，周期性边界做直接拷贝 |
| `_slbm_apply_scalar_bc` | 标量边界条件（species + temperature），委托 `_apply_scalar_AA_bc` |
| `_slbm_setup_mrt` | MRT 松弛率初始化（所有非守恒矩使用 omega_slbm = 1/max(tau, 1.05)） |
| `init_slbm` | SLBM BC 字段 + 格子粘度初始化，`init_slbm_bc` 后调用 |
| `init_slbm_bc` | 从标准 LBM BC 配置设置 `bc[]` / `v_BC[]` / `rho_BC[]` 字段（已统一，不再使用独立的 _slbm_bc_type/_slbm_bc_val） |

### BGK 碰撞公式

```python
f_total = feq_nb - ω·(feq_nb - feq_local)
       = (1-ω)·feq(nb) + ω·feq(local)
```

推导：代入 f(x,t) ≈ f^eq(x-e,t) 到标准 BGK collide-then-stream。

### MRT 碰撞

将邻居和本地的平衡分布向量变换到矩空间，应用 `omega_slbm` 松弛后反变换。守恒矩（ρ, jx, jy）不松弛（s=0），剪切矩和幽灵矩均使用 `omega_slbm = 1 / max(τ, 1.05)`（标准 MRT s=0/s_magic 方案在 SLBM 中会产生密度反馈循环发散，详见 `_slbm_setup_mrt` 注释）。

### 激活方式

| 方式 | 说明 |
|------|------|
| config `basic.solver_type: slbm` | 配置驱动（推荐） |
| CLI `--solver slbm` | CLI 覆盖 |

### 局限

- 标量输运共享 AA（偶奇交换）D2Q5（`_aa_scalar_point` @ti.func 内联于 `step_AA_kernel`），复用 `_scalarField.py` / `_thermal.py` / `_chemical.py`。D2Q5 碰撞强制为 BGK（MRT AA 方向序不兼容）
- 辐射通过共享 `_aa_scalar_point` 中的 `RADIATION` 分支支持（SURFACE_UNIFORM 模型）

---


