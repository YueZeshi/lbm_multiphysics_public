# 9. boundaryCondition — 配置参考

> 本文档自动提取自 [`CONFIG.md`](../CONFIG.md)。

## 9. boundaryCondition —— 边界条件

```yaml
boundaryCondition:
  left:                      # 面名称
    flow:                    # 流场边界条件
      type: inlet
      velocity: [0.01, 0, 0]
    thermalFluid:            # 流体温度边界条件（需 temperature=true）
      type: fixedValue
      value: 683
    thermalSolid:            # 固体温度边界条件（需 temperature=true）
      type: none
    chemical:                # 化学物种边界条件（需 chemistry=true）
      type: fixedValue
      N2: 1.0                # 各物种的边界值
```

### 面名称

| 2D 名称 | 3D 名称 | 对应方向 |
|---------|---------|----------|
| `left` | `left` | X-（左） |
| `right` | `right` | X+（右） |
| `down` | `down` | Y-（下） |
| `up` | `up` | Y+（上） |
| — | `forward` | Z-（前） |
| — | `back` | Z+（后） |

### flow —— 流场边界条件

| 字段 | 类型 | 必需 | 说明 |
|------|------|------|------|
| `type` | str | 是 | `inlet` / `outlet` / `wall` / `inlet_flowrate` |

**inlet（速度入口）：**

| 字段 | 类型 | 说明 |
|------|------|------|
| `velocity` | list[3] | 入口速度向量 [vx,vy,vz] (m/s) |
| `velocityProfile` | str/dict/list/float | 可选，非均匀入口剖面（见下） |
| `rho` | float | 入口密度（可选，用于压力计算） |

**velocityProfile（非均匀入口，可选，仅 `type: inlet` 可用）：**

入口速度按切向网格逐格变化（缝/射流型入口无需几何打孔）。实际入口速度 =
乘子 × `velocity`：

| 形式 | 示例 | 说明 |
|------|------|------|
| 内置名 | `parabolic` / `uniform` / `plug` | 泊肃叶型（均值归一，声明速度 = 体积速度）/ 平头 |
| 顶帽窗 | `{type: window, center: 0.5, width: 0.1333, edge: 0.0}` | 缝射流：窗内全速、窗外零速（字面乘子，`mean(m)=width`） |
| 显式列表 | `[1.0, 1.0, 0.5, 0.0]` | 沿切向 dim 0 的逐格乘子 |
| 裸数 | `0.5` | 全面常数乘子 |

- `parabolic` 的形式随求解器几何：2D/3D 笛卡尔面 = 平行板 6t(1-t)（零点锚在
  两端墙节点，full-way 无滑移）；轴对称 = 圆管 1−(r/R)²（环权重均值归一）。
- `center`/`width`/`edge` 是切向范围的分数；`edge` 为余弦过渡带宽（0 = 硬边）。
- 规约、锚定约定与已知陷阱见 CONTRIBUTING.md「velocityProfile」节。

**outlet（压力出口）：**

| 字段 | 类型 | 说明 |
|------|------|------|
| `rho` | float | 出口密度 |

**wall（壁面）：**

无额外参数。

**inlet_flowrate（质量流量入口）：**

| 字段 | 类型 | 说明 |
|------|------|------|
| `flowrate` | float | 质量流量 (kg/s) |
| `rho` | float | 入口密度（可选） |

### thermalFluid / thermalSolid —— 温度边界条件

| 字段 | 类型 | 必需 | 说明 |
|------|------|------|------|
| `type` | str | 是 | `fixedValue` / `zeroGradient` / `periodic` / `none` |
| `value` | float | 仅 fixedValue | 边界面温度 (K) |

- `none`：仅用于 thermalSolid，表示该面不与固体区域接触，跳过边界处理

### chemical —— 化学边界条件

| 字段 | 类型 | 必需 | 说明 |
|------|------|------|------|
| `type` | str | 是 | `fixedValue` / `zeroGradient` / `periodic` |

**当 type = fixedValue 时：**

需要为每个参与输运的物种指定边界值（质量分数）：

```yaml
chemical:
  type: fixedValue
  tar: 0.0                  # 物种名: 边界质量分数
  syngas: 0.0
  N2: 1.0
```

---

