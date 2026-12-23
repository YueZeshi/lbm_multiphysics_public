# 12. initialCondition — 配置参考

> 本文档自动提取自 [`CONFIG.md`](../CONFIG.md)。

## 12. initialCondition —— 初始条件

```yaml
initialCondition:
  solid:                     # 固体区域定义
    solid1:
      zone: zone1            # 引用的几何区域
      type: poro             # 固体类型
      rho: 400               # 固相密度 (kg/m³)
      porosity: 0.4          # 孔隙率（仅 poro）
      porousModel: darcy     # 多孔介质模型（仅 poro）
      darcy: 2.5e9           # Darcy 系数（仅 darcy）
      exchangeSurface: 1000  # 热交换比表面积 (m²/m³)
      exchangeCoef: 10       # 热交换系数 (W/(m²·K))
      emissivity: 0.6        # 表面发射率（仅 radiation=true）
  flow:                      # 流动初始条件
    rho: 1                   # 初始密度
    velocity: [0, 0, 0]      # 初始速度
  thermal:                   # 温度初始条件
    T: 200                   # 统一初始温度 (K)
    TS: 300                  # 固体初始温度 (K)（可选，覆盖 T）
    TF: 300                  # 流体初始温度 (K)（可选，覆盖 T）
  chemical:                  # 化学初始条件
    N2:
      zone: ALL              # 区域：ALL / zone 名称 / [zone1, zone2]
      value: 1.0             # 初始质量分数
    wood:
      zone: zone1
      value: 630             # 初始质量分数（可 > 1，为绝对质量）
```

### solid —— 固体区域

| 字段 | 类型 | 必需 | 说明 |
|------|------|------|------|
| `zone` | str/list | 是 | 引用的几何区域名、`ALL` 或名称列表 |
| `type` | str | 是 | `poro`（多孔）/ `concrete`（密实固体）/ `substract`（挖空） |
| `rho` | float | 否 | 固相表观密度 (kg/m³) |
| `porosity` | float | 仅 poro | 孔隙率 (0~1) |
| `porousModel` | str | 仅 poro | 多孔介质模型：`darcy` / `darcy-high` / `darcyforchheimer` / `ergun`（`darcy-high` = 隐式大 Darcy，仅 2D/3D `streaming: ab`；任意 `darcy` 系数无条件稳定，适合真实木材 K ≈ 1e-13 量级） |
| `darcy` | float | 仅 darcy | Darcy 阻力系数 |
| `forchheimer` | float | 仅 darcyforchheimer | Forchheimer 阻力系数 |
| `exchangeSurface` | float | 仅 poro+thermal | 热交换比表面积 (m²/m³) |
| `exchangeCoef` | float | 仅 poro+thermal | 热交换系数 (W/(m²·K)) |
| `emissivity` | float | 仅 poro+radiation | 表面发射率 (0~1) |

### flow —— 流动初始条件

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `rho` | float | 1.0 | 初始密度 |
| `velocity` | list | [0,0,0] | 初始速度向量 |

### thermal —— 温度初始条件

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `T` | float | — | 统一初始温度 (K) |
| `TF` | float | T 的值 | 流体初始温度（覆盖 T） |
| `TS` | float | T 的值 | 固体初始温度（覆盖 T） |

### chemical —— 化学初始条件

每个条目以物种名为键：

| 字段 | 类型 | 必需 | 说明 |
|------|------|------|------|
| `zone` | str/list | 是 | `ALL` / zone 名称 / 名称列表 |
| `value` | float | 是 | 该区域内的初始质量分数 |

> 注意：solid 物种可以设置 `value` > 1，表示绝对质量而非质量分数。

---

