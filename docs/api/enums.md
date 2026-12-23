# 枚举类型 API

> 本文档自动提取自 [`API.md`](../API.md)。以下各节对应独立 API 模块。


## 枚举类型

**文件**：`src/LBM/util/flag.py`

### BC_FLOW —— 流场复合边界条件

| 值 | 说明 |
|----|------|
| `periodic` (0) | 周期边界 |
| `inlet` (1) | 速度入口（指定速度 + 零梯度密度） |
| `outlet` (2) | 压力出口（指定密度 + 零梯度速度） |
| `wall` (3) | 无滑移壁面（反弹边界） |
| `symmetric` (4) | 对称边界 |
| `inlet_flow` (5) | 质量流量入口（指定质量流量） |
| `outlet_convective` (6) | 对流出口（Orlanski 型） |

### BC —— 通用标量场边界条件

| 值 | 说明 |
|----|------|
| `periodic` (0) | 周期边界 |
| `zeroGradient` (1) | 零梯度（Neumann） |
| `fixedValue` (2) | 固定值（Dirichlet） |

### BC_MODEL —— 边界条件算法方案

| 值 | 说明 |
|----|------|
| `NONE` (0) | 无 |
| `NEE` (1) | 非平衡外推（Non-Equilibrium Extrapolation） |
| `NEBB` (2) | 非平衡反弹（Non-Equilibrium Bounce-Back） |
| `ES` (3) | 平衡态方案（Equilibrium Scheme） |

### PORO_MODEL —— 多孔介质模型

| 值 | 说明 |
|----|------|
| `SPHERICAL` (0) | 球堆积模型（基于渗透率 Carman-Kozeny） |
| `DARCY` (1) | 线性 Darcy 阻力 |
| `DARCYFORCHHEIMER` (2) | Darcy-Forchheimer 非线性阻力 |
| `DARCY_HIGH` (3) | 隐式大 Darcy 阻力（`darcy-high`，2D/3D AB 专属）：阻力只经 Guo 力通道在梯形中点速度 `u* = v + F_ext/2` 处注入，`F_drag = −rate·u*/(1 + rate/2)`，`rate = ε·ν·coefDarcy`；放大因子 `(1−rate/2)/(1+rate/2) ≤ 1` 任意 `coefDarcy` 无条件稳定，稳态 `u = F_ext/rate` 精确。准入：2D 的 AB/AA/ET（只有 SLBM 被拒，它没有分布函数力通道）；3D 目前只有 AB |
| `ERGUN` (4) | Ergun 方程 |

### VISCOSITY_MODEL —— 粘度模型

| 值 | 说明 |
|----|------|
| `CONSTANT` (1) | 常值粘度 |
| `SUTHERLAND` (2) | Sutherland 公式：μ = As·T¹·⁵/(T+Ts) |
| `MIXTURE` (3) | 混合物粘度（按质量分数加权） |

### THERMO_MODEL —— 热物性模型

| 值 | 说明 |
|----|------|
| `CONSTANT` (1) | 常值 |
| `POLYNOMIAL` (2) | 多项式（最多 5 阶） |
| `NASA7` (3) | NASA7 多项式（双温度区间） |
| `MIXTURE` (4) | 混合物（按组分质量分数加权） |

### THERMAL_DIFF_MODEL —— 热扩散模型

| 值 | 说明 |
|----|------|
| `CONSTANT` (1) | 常值热扩散系数 |
| `DERIVED` (2) | 由热导率+热容推导 |
| `PRANDTL` (3) | 通过 Prandtl 数推导 |

### CONDUCTIVITY_MODEL —— 热导率模型

| 值 | 说明 |
|----|------|
| `CONSTANT` (1) | 常值 |
| `POLYNOMIAL` (2) | 多项式（最多 5 阶） |
| `MIXTURE` (3) | 混合物（按组分质量分数加权） |

### DIFF_MODEL —— 物种扩散模型

| 值 | 说明 |
|----|------|
| `CONSTANT` (1) | 常值扩散系数 |
| `SCHMIDT` (2) | 通过 Schmidt 数推导 |

### FLUID_STATE_EQUATION —— 流体状态方程

| 值 | 说明 |
|----|------|
| `COMPRESSIBLE` (0) | 可压缩（密度变化，平衡态乘 ρ、恢复态 v 除 ρ；物理图景是等温弱可压缩理想气体 ρ = p/(R·T)）。**黏度不随 EOS 变**：记录值就是运动 ν，`tau` 不再除 ρ（2026-11-26 审计） |
| `INCOMPRESSIBLE` (1) | 不可压缩（密度不变） |

`IDEAL_GAS`（旧名， 前）保留为 `COMPRESSIBLE` 的 **IntEnum 别名**（同一成员、数值 0 未变）；
YAML 里 `eos: ideal_gas` / `weakly_compressible` 仍可加载，加载器每进程一次性告警点名新拼写。

### RADIATION_MODEL —— 辐射模型

| 值 | 说明 |
|----|------|
| `NONE` (0) | 无辐射 |
| `SURFACE_UNIFORM` (1) | 表面均匀环境温度辐射（SB 按 S/V 折算体积源；S/V 来自 `radiationProperties.surfaceSV`（默认取 solid 的 `exchangeSurface`）、`surfaceAreaMode: analyticSphere/strictGeometry` 或 `absorptionCoeff` Beer-Lambert 路径） |
| `REAL_RADIATION` (2) | 烘焙辐射（**未实现**，`set_radiation` 选中即抛 `NotImplementedError`） |
| `P1_APPROACH` (3) | P1 近似（**未实现**，纯占位） |
| `ROSSELAND` (4) | Rosseland 辐射导热（光学厚体积近似）：λ_rad = 32σ·dp·T³/(9(1−ε)) 并入固体导热率；配置 `radiationProperties: {type: rosseland, dp: <颗粒直径 m>}` 或 `set_radiation(ROSSELAND, dp)`。与 SURFACE_UNIFORM 经同一 `radiation_model` 字段互斥（设 ROSSELAND 会关闭 SB 表面源） |

### UNIT —— 物理量单位

| 值 | 说明 |
|----|------|
| `MASS` (1) | 质量基（per kg） |
| `MOLE` (2) | 摩尔基（per mol） |
| `NONE` (0) | 无单位 |

### COLLISION_MODEL —— 碰撞模型

| 值 | 说明 |
|----|------|
| `BGK` (0) | 单松弛时间 Bhatnagar-Gross-Krook 模型 |
| `MRT` (1) | 多松弛时间模型（需调用 setup_mrt_rates 设置松弛率） |

---


