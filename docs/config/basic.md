# 1. basic — 配置参考

> 本文档自动提取自 [`CONFIG.md`](../CONFIG.md)。

## 1. basic —— 基本信息

```yaml
basic:
  name: pyrolysis_test       # 仿真案例名称（用于输出文件命名）
  author: Sylvain            # 作者（可选）
  date:           # 日期（可选）
  dimension: 3               # 维度：2 或 3
  arch: gpu                  # 计算后端：cpu / gpu / vulkan / cuda
  type: configuration        # 文件类型：configuration（配置文件）/ snapshot（快照恢复）
  collisionModel: BGK        # 碰撞模型：BGK（默认）/ MRT
  solver_type: lbm            # 求解器类型：lbm / slbm（可选，默认 lbm）
```

| 字段 | 类型 | 必需 | 默认值 | 说明 |
|------|------|------|--------|------|
| `name` | str | 是 | — | 仿真案例名称 |
| `author` | str | 否 | — | 作者名 |
| `date` | str | 否 | — | 日期 |
| `dimension` | int | 是 | — | 2=二维, 3=三维 |
| `arch` | str | 是 | cpu | 计算架构：cpu/gpu/vulkan/cuda |
| `type` | str | 否 | configuration | 文件类型 |
|| `collisionModel` | str | 否 | BGK | 碰撞模型：`BGK` 或 `MRT`。BGK 为单松弛时间模型，MRT 为多松弛时间模型（更高数值稳定性） |
|| `solver_type` | str | 否 | `lbm` | 求解器类型：`lbm`（全功能，含化学/热/多孔介质）或 `slbm`（简化无分布函数，仅流场+标量输运，GPU ~10-15× 加速） |

---

## 2. module —— 物理模块开关

```yaml
module:
  flow: true                 # 流体求解（必须启用）
  porous_media: true         # 多孔介质模型
  temperature: true          # 温度/热传导
  chemistry: true            # 化学反应/物种输运
  radiation: true            # 辐射传热（需要 temperature=true）
```

| 字段 | 类型 | 必需 | 说明 |
|------|------|------|------|
| `flow` | bool | 是 | 流体求解模块（目前必须为 true） |
| `porous_media` | bool | 否 | 多孔介质阻力模型 |
| `temperature` | bool | 否 | 温度输运（流体+固体双温度场） |
| `chemistry` | bool | 否 | 化学反应 + 多组分输运 |
| `radiation` | bool | 否 | 辐射传热（需同时启用 temperature） |

---

## 10. spaceControl —— 空间控制

```yaml
spaceControl:
  geometry: [0.1, 0.1, 0.1]  # 物理域尺寸 [X, Y, Z] (m)
  DX: 0.001                   # 空间步长 (m)
```

| 字段 | 类型 | 必需 | 说明 |
|------|------|------|------|
| `geometry` | list | 是 | 物理域尺寸 (m)。2D 为 [X,Y]，3D 为 [X,Y,Z] |
| `DX` | float | 是 | 格子空间步长 (m)。格子数 = geometry / DX |

---

## 11. timeControl —— 时间控制

```yaml
timeControl:
  startTime: 0               # 起始时间 (s)
  endTime: 1000              # 结束时间 (s)
  DT: 0.001                  # 时间步长 (s)
```

| 字段 | 类型 | 必需 | 默认值 | 说明 |
|------|------|------|--------|------|
| `startTime` | float | 否 | 0 | 仿真起始物理时间 (s) |
| `endTime` | float | 是 | — | 仿真结束物理时间 (s) |
| `DT` | float | 是 | — | 时间步长 (s) |

---

