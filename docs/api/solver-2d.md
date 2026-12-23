# LBM2DBase API

> 本文档自动提取自 [`API.md`](../API.md)。以下各节对应独立 API 模块。


## LBM2DBase（2D核心基类）

`LBM2DBase` 是 2D LBM 求解器的核心基类，管理 D2Q9 格子、物理场和碰撞模型。**项目实际生产环境主要使用此求解器**。

> 注意：2D 求解器虽然是 D2Q9，但速度场 v 强制存储为 3 分量向量 [vx, vy, vz]，方便与 3D 代码
> 共享接口。z 分量在 2D 中始终为 0。

**文件**：`src/LBM/LBM2D/_core.py`

### 构造函数

```python
LBM2DBase(X, Y, Z, dx=0.001, dt=0.001, name="LBM",
           isThermal=False, isChemical=False, isPoro=False,
           isRadiation=False,
           collision_model=COLLISION_MODEL.BGK)
```

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `X` | float | — | 物理域 X 方向长度 (m) |
| `Y` | float | — | 物理域 Y 方向长度 (m) |
| `Z` | float | — | 物理域 Z 方向长度 (m) — 二维中代表"厚度" |
| `dx` | float | 0.001 | 空间步长 (m) |
| `dt` | float | 0.001 | 时间步长 (s) |
| `name` | str | "LBM" | 求解器名称 |
| `isThermal` | bool | False | 启用温度/热传导模块 |
| `isChemical` | bool | False | 启用化学反应/物种输运模块 |
| `isPoro` | bool | False | 启用多孔介质模型 |
| `isRadiation` | bool | False | 启用辐射模型 |
| `collision_model` | COLLISION_MODEL | BGK | 碰撞模型（BGK/MRT） |

### 关键字段

| 字段 | 维度 | 说明 |
|------|------|------|
| `f` | ti.Vector.field(9) | D2Q9 分布函数 |
| `F` | ti.Vector.field(9) | 后碰撞分布函数 |
| `rho` | ti.field(float) | 宏观密度场 |
| `v` | ti.Vector.field(3) | 宏观速度场 |
| `solid` | ti.field(float) | 固体标志场 |
| `e9` | 9×2 | D2Q9 离散速度方向向量 |
| `w9` | 9 | D2Q9 权重系数 |
| `LR` | 9 | 对称方向索引映射 |
| `e5` | 5×2 | D2Q5 离散速度方向向量（标量输运） |
| `w5` | 5 | D2Q5 权重系数 |
| `collision_model` | COLLISION_MODEL | 当前碰撞模型 |
| `s_mrt` | 9 | MRT 松弛率（仅 MRT 模式） |
| `tau_mrt` | 9 | MRT 松弛时间（仅 MRT 模式） |
| `s_mrt_q5` | 5 | D2Q5 MRT 松弛率（仅 MRT 模式） |
| `tau_mrt_q5` | 5 | D2Q5 MRT 松弛时间（仅 MRT 模式） |

### 相关方法

| 方法 | 说明 |
|------|------|
| `setup_mrt_rates(tau, tau_bulk, s_magic)` | 设置 MRT 松弛率（仅 MRT 模式可用） |

---



## LBM2DSolver（2D组合求解器类）

`LBM2DSolver` 通过多继承组合了所有 2D 功能模块，是用户使用 2D 求解器的统一入口。

**文件**：`src/LBM/LBM2D/__init_.py`

```python
class LBM2DSolver(LBM2DEvolution, LBM2DBoundary, LBM2DInput, LBM2DOutput,
                  LBM2DInitialization, LBM2DInfo, LBM2DBase):
```

### 构造函数

```python
LBM2DSolver(X, Y, Z, dx=1, dt=1, name="default_LBM",
            isThermal=False, isChemical=False, isPoro=False,
            isRadiation=False,
            collision_model=COLLISION_MODEL.BGK,
            streaming_model=None)
```

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `X` | float | — | 物理域 X 方向长度 (m) |
| `Y` | float | — | 物理域 Y 方向长度 (m) |
| `Z` | float | — | 物理域 Z 方向长度 (m) — 二维中为"厚度" |
| `dx` | float | 1 | 空间步长 (m) |
| `dt` | float | 1 | 时间步长 (s) |
| `name` | str | `"default_LBM"` | 求解器名称，用于输出文件 |
| `isThermal` | bool | False | 启用温度/热传导模块 |
| `isChemical` | bool | False | 启用化学反应/物种输运模块 |
| `isPoro` | bool | False | 启用多孔介质模型 |
| `isRadiation` | bool | False | 启用辐射模型（需同时启用 isThermal） |
| `collision_model` | COLLISION_MODEL | BGK | 碰撞模型（BGK / MRT） |
| `streaming_model` | STREAMING_MODEL | None | 流模式（AB / AA / SLBM，默认自动选择） |

### 主要属性

| 属性 | 类型 | 说明 |
|------|------|------|
| `flow` | FlowSolver2D | 流场求解器实例（独立组合器） |
| `TF` | TemperatureFluid | 流体温度场（需 isThermal） |
| `TS` | TemperatureSolid | 固体温度场（需 isThermal） |
| `species` | list[Specie] | 化学物种列表（需 isChemical） |
| `reactions` | Reactions | 化学反应管理（需 isChemical） |

### 主要方法

| 方法 | 说明 |
|------|------|
| `step` | 执行一个时间步（边界→碰撞→流场→标量→同步） |
| `init_simulation` | 初始化仿真（根据宏观量初始化分布函数） |
| `export_VTK_pyvista` | 导出当前时刻 VTK/VTS/PVD 数据 |
| `description` | 返回求解器多行描述字符串 |
| `log_info` | 返回当前时刻日志信息（时间步、MLUPS、最值） |
| `check_valid` | 检查求解器配置有效性 |

### 关键字段（继承自 LBM2DBase）

| 字段 | 维度 | 说明 |
|------|------|------|
| `f` | ti.Vector.field(9) | D2Q9 分布函数 |
| `F` | ti.Vector.field(9) | 后碰撞分布函数 |
| `rho` | ti.field(float) | 宏观密度场 |
| `v` | ti.Vector.field(3) | 宏观速度场（3 分量，z=0） |
| `solid` | ti.field(float) | 固体标记场（0=流体, 1=固体） |
| `rhos` | ti.field(float) | 固体密度场（热解用） |
| `e9` | 9×2 | D2Q9 离散速度方向 |
| `w9` | 9 | D2Q9 权重系数 |
| `e5` | 5×2 | D2Q5 离散速度方向（标量输运） |
| `w5` | 5 | D2Q5 权重系数 |
| `collision_model` | COLLISION_MODEL | 当前碰撞模型 |
| `streaming_model` | STREAMING_MODEL | 当前流模式 |

### 流模式说明

统一命名：`AB`=双缓冲，`AA`=单阵列交替，`SLBM`=无分布函数。

| 模式 | 值 | 说明 |
|------|----|------|
| AB | 0 | 碰撞→流→宏量（3 kernel, 更稳定） |
| AA | 1 | 单阵列交替模式单 kernel 遍历（更快, CPU 偶见 NaN） |
| ET | 2 | 临时单数组模式 |
| SLBM | 3 | 无分布函数 (ρ,u only) |

---



## FlowSolver2D（D2Q9 流场内核模块）

**文件**：`src/LBM/LBM2D/_flow.py`

`FlowSolver2D` 是 D2Q9 流场求解的独立组合器，封装了 BGK/MRT 碰撞、AB/AA 双流模式、粘度和体力，被 `LBM2DSolver.flow` 引用。

```python
class FlowSolver2D:
    def __init__(self, lb):  # lb = LBM2DSolver 实例
```

### 核心方法

| 方法 | 说明 |
|------|------|
| `feq9_no_poro(s, rho, i, j, k)` | D2Q9 平衡分布 — 委托 collision.feq9_D2Q9（无多孔修正） |
| `tau(i)` | 流场松弛时间 τ = 3ν + 0.5 (LU)，ν 取 `kinetic_viscosity` |
| `viscosity(i)` | **运动**粘度 ν (LU)：CONSTANT/SUTHERLAND/MIXTURE 三档都以 m²/s 记录，再经 `dt/dx²` 转 LU |
| `kinetic_viscosity(i)` | 运动粘度 ν (LU) —— `tau` 的**唯一**来源；只有 `viscosity.basis: dynamic` 那一档才除 ρ_g |
| `force(i)` | 总力 = 均匀体积力 + 热压 + DPM + IBM + EOS + 多孔阻力（**阻力最后加**，隐式 lane 要读完整非阻力力） |
| `volume_force` | 均匀体积力（默认零，子类重写） |
| `darcy_force(i, F_ext)` | 多孔介质达西/Ergun/Forchheimer/隐式 darcy-high 阻力；`F_ext` 只被 `DARCY_HIGH` 用（梯形中点 `v + F_ext/2`） |
| `_ab_collide_mrt(f, rho, ux, uy, tau, eps, drho)` | MRT 碰撞核委托 |
| `step_split_fluid_bgk` / `step_split_fluid_mrt` | **AB kernel 1**：碰撞 + Guo 力 + drho 源 → 流式到 F 缓冲（BGK/MRT 变体） |
| `ab_macro_flow` | **AB kernel 3**：F→f 复制 + rho/v 恢复（四档多孔模型**都无**阻力修正）+ dS 复位 |
| `step_AA_flow_point(idx)` | AA 单格点流场：读 → 宏量 → 多孔 → 碰撞 → 写 |

### 粘度和碰撞模型

粘度和碰撞模型由 `self.LBM.viscosity_model` 和 `self.LBM.collision_model` 驱动，所有 `@ti.func` 方法以 `ti.static` 条件分支在编译期优化。AB 模式支持 `COMPRESSIBLE` 密度源项（drho -> feq9 累加，与 AA 路径一致）。

---


