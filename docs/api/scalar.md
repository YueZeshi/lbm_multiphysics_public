# TemperatureFluid API

> 本文档自动提取自 [`API.md`](../API.md)。以下各节对应独立 API 模块。


## TemperatureFluid（流体温度场）

**文件**：`src/LBM/LBM2D/_thermal.py`（LBM3D 同理）

```python
TemperatureFluid(name, lb3d, FIX=False)
```

继承自 `ScalarField`，使用 D3Q7 格子求解流体温度输运方程。

### 属性

| 属性 | 类型 | 说明 |
|------|------|------|
| `thermal_diff_model` | THERMAL_DIFF_MODEL | 热扩散模型（CONSTANT / PRANDTL / DERIVED） |
| `Pr` | float | 普朗特数（默认 0.71） |
| `thermal_diff` | float | 常值热扩散系数 |
| `conductivity_model` | CONDUCTIVITY_MODEL | 热导率模型 |
| `cond` | float | 常值热导率 |
| `cond_poly` | list[5] | 多项式热导率系数 |
| `capacity_model` | THERMO_MODEL | 热容模型 |
| `cm` | float | 常值质量热容 |
| `cm_poly` | list[5] | 多项式热容系数 |
| `Trange` | list[3] | NASA7 温度范围 [Tmin, Tmid, Tmax] |
| `NASA_coef` | (2,7) | NASA7 多项式系数 |

### 热扩散模型说明

| 模型 | 说明 |
|------|------|
| CONSTANT | 使用固定热扩散系数 |
| PRANDTL | 通过运动粘度 / Pr 计算：`α = ν / Pr` |
| DERIVED | 通过热导率、密度、热容计算：`α = k / (ρ·cp)` |

---



## TemperatureSolid（固体温度场）

**文件**：`src/LBM/LBM2D/_thermal.py`（LBM3D 同理）

```python
TemperatureSolid(name, lb3d, FIX=False, isRadiation=False)
```

继承自 `ScalarField`，使用 D3Q7 格子求解固体温度输运方程。支持辐射表面属性。

### 辐射相关属性

| 属性 | 类型 | 说明 |
|------|------|------|
| `radiation_surface` | ti.field | 辐射 S/V（存无量纲 `(S/V)·dx`，用时除 `dx`；由 `set_radiation_surface(mask, sv, emis[, abs_coeff, dist])` 写入） |
| `emissivity` | ti.field | 表面发射率 |
| `radiation_model` | RADIATION_MODEL | 辐射模型类型（SURFACE_UNIFORM 与 ROSSELAND 互斥，共用此标志） |
| `Tambient` | float | 环境温度 (K)，仅 SURFACE_UNIFORM 使用 |
| `rosseland_model` | bool | Rosseland 辐射导热开关（`set_radiation(ROSSELAND, dp)` 置位） |
| `rosseland_particle_dp` | float | Rosseland 颗粒直径 (m) |

配置侧 `radiationProperties.surfaceSV` 只覆盖辐射项的 S/V，固体区
`exchangeSurface` 仍单独控制气固换热——两者解耦（见 docs/config/thermal.md §6）。

---



## ScalarField（标量场基类）

**文件**：`src/LBM/LBM2D/_scalarField.py`（LBM3D 同理：`src/LBM/LBM3D/_scalarField.py`）

所有标量场（温度、物种）的抽象基类，提供格子玻尔兹曼标量输运的通用接口。

**格子差异：** LBM2D 使用 D2Q5（5 方向），LBM3D 使用 D3Q7（7 方向）。以下以 3D 为例，2D 同理。

| 属性 | 类型 | 说明 |
|------|------|------|
| `name` | str | 标量场名称 |
| `LBM` | LBM2DBase / LBM3DBase | 所属求解器引用 |
| `FIX` | bool | 是否为固定相 |
| `S` | ti.field(float, (nx,ny,nz)) | 标量值场 |
| `g` | ti.Vector.field(5/7,float, (nx,ny,nz)) | 分布函数（2D: D2Q5, 3D: D3Q7） |
| `nx, ny, nz` | int | 网格维度 |

---


