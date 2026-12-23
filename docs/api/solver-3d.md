# LBM3DBase API

> 本文档自动提取自 [`API.md`](../API.md)。以下各节对应独立 API 模块。


## LBM3DBase（核心基类）

`LBM3DBase` 是 3D LBM 求解器的核心基类，管理物理场、格子参数和模块开关。

**文件**：`src/LBM/LBM3D/_core.py`

### 构造函数

```python
LBM3DBase(X, Y, Z, dx=0.001, dt=0.001, name="LBM",
           isThermal=False, isChemical=False, isPoro=False, isRadiation=False)
```

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `X` | float | — | 物理域 X 方向长度 (m) |
| `Y` | float | — | 物理域 Y 方向长度 (m) |
| `Z` | float | — | 物理域 Z 方向长度 (m) |
| `dx` | float | 0.001 | 空间步长 (m) |
| `dt` | float | 0.001 | 时间步长 (s) |
| `name` | str | "LBM" | 求解器名称，用于输出文件 |
| `isThermal` | bool | False | 启用温度/热传导模块 |
| `isChemical` | bool | False | 启用化学反应/物种输运模块 |
| `isPoro` | bool | False | 启用多孔介质模型 |
| `isRadiation` | bool | False | 启用辐射模型（需同时启用 isThermal） |

### 主要属性

| 属性 | 类型 | 说明 |
|------|------|------|
| `nx, ny, nz` | int | 各方向格子数 |
| `dx` | float | 空间步长 |
| `dt` | float | 时间步长 |
| `rho` | ti.field(float, (nx,ny,nz)) | 流体密度场 |
| `v` | ti.Vector.field(3,float, (nx,ny,nz)) | 流体速度场 |
| `solid` | ti.field(float, (nx,ny,nz)) | 固体区域标识（0=纯流体, 1=纯固体） |
| `rhos` | ti.field(float, (nx,ny,nz)) | 固体密度场 |
| `f` | ti.Vector.field(19,float, (nx,ny,nz)) | D3Q19 分布函数 |
| `F` | ti.Vector.field(19,float, (nx,ny,nz)) | 后碰撞分布函数 |
| `viscosity_model` | VISCOSITY_MODEL | 粘度模型（CONSTANT / SUTHERLAND / MIXTURE） |
| `boundary_condition_model` | BC_MODEL | 边界条件方案（NEE / NEBB / ES） |
| `EOS` | FLUID_STATE_EQUATION | 状态方程（COMPRESSIBLE / INCOMPRESSIBLE） |
| `poro_model` | PORO_MODEL | 多孔介质模型 |
| `TF` | TemperatureFluid | 流体温度场（需 isThermal） |
| `TS` | TemperatureSolid | 固体温度场（需 isThermal） |
| `species` | list[Specie] | 化学物种列表（需 isChemical） |
| `reactions` | Reactions | 化学反应管理（需 isChemical） |
| `tLattice` | int | 当前时间步数 |
| `bc` | list[BC_FLOW] | 6 个面的流场边界条件类型 |
| `even_step` | ti.i32 | ET 单数组奇偶步标记（0=偶, 1=奇） |

### 关键字段说明

| 字段 | 维度 | 说明 |
|------|------|------|
| `e19` | 19×3 | D3Q19 离散速度方向向量 |
| `w19` | 19 | D3Q19 权重系数 |
| `LR` | 19 | 对称方向索引映射 |
| `e7` | 7×3 | D3Q7 离散速度方向向量（标量输运） |
| `w7` | 7 | D3Q7 权重系数 |
| `ext_f` | 3 | 外部体积力 |
| `bc` | 6 | 6 个面的复合边界条件 (BC_FLOW) |
| `bc_v` | 6 | 6 个面的速度边界类型 (BC) |
| `bc_rho` | 6 | 6 个面的密度边界类型 (BC) |
| `v_BC` | 6×3 | 6 个面的指定速度值 |
| `rho_BC` | 6 | 6 个面的指定密度值 |
| `flow_BC` | 6 | 6 个面的指定质量流量值 |

---



## LBM3DSolver（组合求解器类）

`LBM3DSolver` 通过多继承组合了所有功能模块，是用户使用 3D 求解器的统一入口。

**文件**：`src/LBM/LBM3D/__init_.py`

```python
class LBM3DSolver(LBM3DEvolution, LBM3DBoundary,
                  LBM3DInput, LBM3DOutput,
                  LBM3DInitialization, LBM3DInfo,
                  LBM3DBase):
```

### 主要方法

| 方法 | 说明 |
|------|------|
| `step` | 执行一个时间步（边界→演化→同步） |
| `init_simulation` | 初始化仿真（根据宏观量初始化分布函数） |
| `export_VTK_pyvista` | 导出当前时刻 VTK 数据 |
| `description` | 返回求解器多行描述字符串 |
| `log_info` | 返回当前时刻日志信息 |
| `check_valid` | 检查求解器配置有效性 |

---


