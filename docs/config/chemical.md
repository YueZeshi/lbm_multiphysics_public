# 7. chemicalProperties — 配置参考

> 本文档自动提取自 [`CONFIG.md`](../CONFIG.md)。

## 7. chemicalProperties —— 化学属性

```yaml
chemicalProperties:
  type: input                # 化学机理来源
  delay: 10                  # 化学反应延迟启动步数
  species:                   # 物种定义
    ...
  reactions:                 # 反应定义
    ...
```

| 字段 | 类型 | 必需 | 说明 |
|------|------|------|------|
| `type` | str | 是 | 机理来源：`input`（YAML 内定义）或 `cantera`（加载 Cantera .yaml 文件） |
| `delay` | int | 否 | 化学反应延迟步数（默认 0） |
| `species` | dict | 仅 input | 物种定义（见 7.1） |
| `reactions` | list | 仅 input | 反应定义（见 7.2） |

**当 type = cantera 时：**

| 字段 | 类型 | 说明 |
|------|------|------|
| `path` | str | Cantera YAML 机理文件路径 |

### 7.1 species —— 物种定义

每个物种是一个键值对，键名为物种名称。

```yaml
species:
  tar:                       # 物种名
    molemass: 28             # 摩尔质量 (g/mol)
    state: fluid             # 物态：fluid（气相）或 solid（固相）
    viscosity:               # 粘度（仅 fluid）
      type: constant
      value: 3e-5
    thermodynamic:           # 热力学属性
      type: polynomial
      data: [-110, 4.4, -1.57e-3, 0, 0]
      unit: mass-based
    diffusitivity:           # 扩散系数（仅 fluid）
      type: constant
      value: 1e-5
    conductivity:            # 热导率
      type: constant
      value: 0.0258
```

#### fluid 态物种字段

| 字段 | 类型 | 必需 | 说明 |
|------|------|------|------|
| `molemass` | float | 否 | 摩尔质量 (g/mol)。如果指定了 composition，则自动计算 |
| `composition` | dict | 否 | 元素组成，如 `{N: 2}` 表示 N₂。键名为元素符号（大写） |
| `state` | str | 是 | `fluid` |
| `viscosity` | dict | 是 | 粘度模型：`type` 支持 `constant` 或 `sutherland` |
| `thermodynamic` | dict | 是 | 热力学属性（见下方） |
| `diffusitivity` | dict | 是 | 扩散模型：`type` 支持 `constant` 或 `Schmidt` |
| `conductivity` | dict | 是 | 热导率模型：`type` 支持 `constant` 或 `polynomial` |

#### solid 态物种字段

| 字段 | 类型 | 必需 | 说明 |
|------|------|------|------|
| `molemass` | float | 否 | 摩尔质量 |
| `state` | str | 是 | `solid` |
| `thermodynamic` | dict | 是 | 热力学属性 |
| `conductivity` | dict | 是 | 热导率模型 |

#### 热力学属性 (thermodynamic)

| 字段 | 类型 | 必需 | 说明 |
|------|------|------|------|
| `type` | str | 是 | 模型：`constant` / `polynomial` / `NASA7` |
| `unit` | str | 否 | 单位：`mole-based` 或 `mass-based`（仅 constant/polynomial） |

**constant 类型附加字段：**

| 字段 | 说明 |
|------|------|
| `enthalpy` | 生成焓 |
| `capacity` | 热容 |

**polynomial 类型附加字段：**

| 字段 | 说明 |
|------|------|
| `data` | 5 阶多项式系数 [c0,c1,c2,c3,c4] |

**NASA7 类型附加字段：**

| 字段 | 说明 |
|------|------|
| `Trange` | [Tmin, Tmid, Tmax] |
| `data` | 双区间 7 系数数组 |

#### 扩散属性 (diffusitivity)

仅 fluid 物种需要：

| 字段 | 类型 | 说明 |
|------|------|------|
| `type` | str | `constant` 或 `Schmidt` |

**constant：** `value` (float) — 扩散系数

**Schmidt：** `Sc` (float) — Schmidt 数

---

**重要说明：**

- 如果未显式设置惰性组分（`isInert`），系统自动将最后一个 fluid 物种设为惰性组分。
- 惰性组分的质量分数由归一化约束自动计算，不参与扩散方程求解。
- 如果指定了 `composition` 字段（如 `{N: 2}`），则摩尔质量自动从元素摩尔质量表计算。

### 7.2 reactions —— 反应定义

```yaml
reactions:
  - name: tar formation               # 反应名称
    equation: wood <=> tar            # 反应方程式
    rate-constant: {A: 1.08e10, b: 0.0, Ea: 148000.0}  # Arrhenius 参数
    deltaH: 8000                      # 固定反应热
    unit: mass-based                  # 单位制
```

| 字段 | 类型 | 必需 | 说明 |
|------|------|------|------|
| `name` | str | 是 | 反应名称（用于日志） |
| `equation` | str | 是 | 反应方程式。格式：`反应物 <=> 产物`。支持多物种：`A + B <=> C + D` |
| `rate-constant` | dict | 是 | Arrhenius 速率常数 |
| `rate-constant.A` | float | 是 | 指前因子 |
| `rate-constant.b` | float | 是 | 温度指数 |
| `rate-constant.Ea` | float | 是 | 活化能 (J/mol) |
| `deltaH` | float | 否 | 固定反应热。如果不指定，则根据生成焓自动计算 |
| `unit` | str | 否 | `mass-based`（质量基）或 `mole-based`（摩尔基） |

**反应速率公式：** k = A × T^b × exp(-Ea/RT)

> **注意：** 反应方程式中的物种名必须与 species 中定义的名称完全一致。`<=>` 符号表示不可逆反应（产物不参与逆反应）。

---

