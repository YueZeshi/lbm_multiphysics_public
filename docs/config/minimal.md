# 最小配置模板 — 配置参考

> 本文档自动提取自 [`CONFIG.md`](../CONFIG.md)。

## 最小配置模板

最简单的二维 lid-driven cavity 配置：

```yaml
basic:
  name: cavity
  dimension: 2
  arch: gpu

module:
  flow: true
  porous_media: false
  temperature: false
  chemistry: false
  radiation: false

flowProperties:
  viscosity:
    type: constant
    value: 1e-5

spaceControl:
  geometry: [0.1, 0.1]
  DX: 0.002

timeControl:
  startTime: 0
  endTime: 10
  DT: 0.001

boundaryCondition:
  left:   { flow: { type: wall } }
  right:  { flow: { type: wall } }
  down:   { flow: { type: wall } }
  up:     { flow: { type: wall, velocity: [0.1, 0] } }

initialCondition:
  flow:
    rho: 1.0
    velocity: [0, 0]

outputControl:
  vtk:      { interval: 0.5, path: vtk, clear: true }
  log:      { interval: 0.1 }
  snapshot: { interval: 5, path: snapshot }
```

