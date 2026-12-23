# 3. flowProperties — 配置参考

> 本文档自动提取自 [`CONFIG.md`](../CONFIG.md)。

## 3. flowProperties —— 流体属性

```yaml
flowProperties:
  viscosity:
    type: sutherland         # 粘度模型类型
    As: 1.6e-6               # Sutherland 系数 As
    Ts: 170                  # Sutherland 温度 Ts (K)
```

### viscosity

| 字段 | 类型 | 必需 | 说明 |
|------|------|------|------|
| `type` | str | 是 | 粘度模型：`constant` / `sutherland` / `mixture` |

**当 type = constant 时：**

| 字段 | 类型 | 说明 |
|------|------|------|
| `value` | float | 运动粘度 (m²/s) |

**当 type = sutherland 时：**

| 字段 | 类型 | 说明 |
|------|------|------|
| `As` | float | Sutherland 系数 As (kg/(m·s·K^0.5)) |
| `Ts` | float | Sutherland 温度 Ts (K) |

公式：μ = As × T^1.5 / (T + Ts)

**当 type = mixture 时：**

无需额外参数，根据各物种粘度按质量分数混合。

---

