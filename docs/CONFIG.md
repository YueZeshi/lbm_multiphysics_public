# 配置参考

LBM 使用 YAML 配置文件驱动仿真。详细的配置项已拆分为独立子页面。

---

## 配置节导航

| 配置节 | 文档 | 说明 |
|--------|------|------|
| `basic`, `module`, `spaceControl`, `timeControl` | [`config/basic.md`](config/basic.md) | 维度、流模式、模块开关、网格时间 |
| `flowProperties` | [`config/flow.md`](config/flow.md) | 状态方程、黏度模型 |
| `thermalPropertiesFluid`, `thermalPropertiesSolid`, `radiationProperties` | [`config/thermal.md`](config/thermal.md) | 热物性与辐射 |
| `chemicalProperties` | [`config/chemical.md`](config/chemical.md) | 物种定义、反应、热力学 |
| `geometry` | [`config/geometry.md`](config/geometry.md) | 几何区域定义 |
| `boundaryCondition` | [`config/bc.md`](config/bc.md) | 边界条件 |
| `initialCondition` | [`config/ic.md`](config/ic.md) | 初始场 |
| `outputControl`, `debugSetting` | [`config/output.md`](config/output.md) | 输出与调试 |
| 最小配置模板 | [`config/minimal.md`](config/minimal.md) | 完整可运行模板 |

---

## 快速示例

```yaml
basic:
  dimension: 2
  arch: cpu
  streaming: ab               # 流模式: ab(双缓冲) / aa(单阵列交替) / slbm
module:
  temperature: true
  chemical: true
spaceControl:
  geometry: [0.1, 0.1]    # X, Y (m)
  DX: 0.001
timeControl:
  DT: 0.001
  endTime: 1.0
```

> 全部配置项参考 → 点击上面各链接。\
> **API 参考** → [`API.md`](API.md) \
> **项目概述** → [`PROJECT.md`](../PROJECT.md)
