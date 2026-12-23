# Specie API

> 本文档自动提取自 [`API.md`](../API.md)。以下各节对应独立 API 模块。


## Specie（化学物种）

**文件**：`src/LBM/LBM2D/_chemical.py`（与 LBM3D 共享相同接口）

```python
Specie(name, lb3d, FIX=False, Mmass=1.0, unit=UNIT.MOLE)
```

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `name` | str | — | 物种名称 |
| `lb3d` | LBM2DBase / LBM3DBase | — | 所属 LBM 实例 |
| `FIX` | bool | False | True=固相物种，False=流相物种 |
| `Mmass` | float | 1.0 | 摩尔质量 (g/mol) |
| `unit` | UNIT | UNIT.MOLE | 热物性单位 (MOLE / MASS) |

### 属性

| 属性 | 类型 | 说明 |
|------|------|------|
| `molemass` | float | 摩尔质量 (kg/mol) |
| `viscosity_type` | VISCOSITY_MODEL | 粘度模型（仅流相） |
| `visco` | float | 常值粘度 |
| `coefSutherland` | list[2] | Sutherland 系数 [As, Ts] |
| `diff_model` | DIFF_MODEL | 扩散模型（CONSTANT / SCHMIDT） |
| `diff` | float | 常值扩散系数 |
| `isInert` | bool | 是否为惰性组分（不参与扩散） |
| `thermo_model` | THERMO_MODEL | 热力学模型 |
| `enthalpy` | float | 常值焓 |
| `capa` | float | 常值热容 |
| `NASAcoef` | list[2,7] | NASA7 多项式系数 |
| `capa_poly` | list[5] | 多项式热容系数 |
| `cond_model` | CONDUCTIVITY_MODEL | 热导率模型 |
| `cond` | float | 常值热导率 |

---



## Reaction（化学反应）

**文件**：`src/LBM/LBM3D/_chemical.py`

单个化学反应由反应方程式和 Arrhenius 速率常数定义。

```python
Reaction(equation, A, Ea, b, name="", fixDH=False, deltaH=0.0, unit=UNIT.NONE)
```

| 参数 | 类型 | 说明 |
|------|------|------|
| `equation` | str | 反应方程式，如 `"wood <=> tar + syngas"` |
| `A` | float | Arrhenius 指前因子 |
| `Ea` | float | 活化能 (J/mol) |
| `b` | float | 温度指数 |
| `name` | str | 反应名称 |
| `fixDH` | bool | 是否使用固定反应热 |
| `deltaH` | float | 固定反应热 (J/kg 或 J/mol) |
| `unit` | UNIT | 反应速率单位 (MASS / MOLE / NONE) |

### 速率公式

\[
k = A \cdot T^b \cdot \exp\left(-\frac{E_a}{RT}\right)
\]

产物分布根据反应方程式中各组分的化学计量系数自动计算。

---



## Reactions（反应集合）

**文件**：`src/LBM/LBM3D/_chemical.py`

管理所有化学反应的集合类，负责计算各反应对物种质量分数的贡献。

```python
Reactions(lb3d)  # 自动读取 lb3d.species 和 lb3d.reactions 列表
```

---


