# 8. geometry — 配置参考

> 本文档自动提取自 [`CONFIG.md`](../CONFIG.md)。

## 8. geometry —— 几何区域定义

```yaml
geometry:
  zone1:                     # 区域名称
    type: sphere             # 几何类型
    center: [0.05, 0.05, 0.05]  # 中心坐标 (m)
    radius: 0.02             # 半径 (m)
```

### 支持的几何类型

| 类型 | 必需字段 | 可选字段 | 说明 |
|------|----------|----------|------|
| `sphere` | `center`, `radius` | — | 球体 |
| `cylinder` | `center`, `radius`, `height` | `axis`（默认 [0,0,1]） | 圆柱体 |
| `box` | `center`, `size` | `rotate` | 长方体 |
| `cone` | `center`, `radius`, `height` | `axis` | 圆锥体 |
| `stl` | `path` | `scale`, `translate`, `rotate` | STL 文件导入 |

**坐标说明：**

- 所有坐标单位为米 (m)
- 2D 仿真中 center 为 [x, y]，会自动补 0
- zone 名称可自定义，用于后续初始条件和固体区域引用

**STL 导入说明：**

- `path`：STL 文件路径（绝对或相对）
- `scale`：缩放因子或 [sx,sy,sz]；如果是单个数字，三方向等比缩放
- `translate`：[dx,dy,dz] 平移向量 (m)
- `rotate`：[rx,ry,rz] 旋转角度 (度)

### 严格体积分数与界面面积（跨格式）

对闭合几何区域可设置：

```yaml
geometry:
  particle:
    type: sphere
    center: [0.008, 0.008, 0.008]
    radius: 0.003
    volumeFraction: true

radiationProperties:
  surfaceAreaMode: strictGeometry
```

- `volumeFraction: true` 在 **LBM2D、LBM_ax、LBM3D** 均启用基于 PLIC 的逐单元体积分数 `alpha ∈ [0,1]`，替代二值体素占据。要求几何为闭合 manifold STL；`sphere` 在 LBM_ax/LBM3D 另有解析体积积分路径，其他闭合 `box`、`cylinder`、`cone`、`stl` 使用通用 PLIC 路径。
- 同一 PLIC 界面同时生成每格真实界面面积：2D 为单位深度下的界面长度，LBM_ax 为绕轴回转面积，LBM3D 为立方单元内界面多边形面积。
- `surfaceAreaMode: strictGeometry` 将这些面积转换为各格式对应的 `S/V`，保证 `Σ(S/V × cell_volume)` 等于真实界面面积。必须同时在目标 geometry zone 开启 `volumeFraction: true`；多 zone 界面重叠会报错。
- LBM_ax 的 STL 约定是将 `(r, z, 0)` 剖面绕 `r=0` 回转；输入必须代表轴对称剖面，非轴对称 STL 不应直接用于该格式。
- 对 `cylinder` 和 `cone`，`axis` 定义目标轴向；普通 3D 默认轴为 Z，LBM_ax 默认轴为 Y（`(r,z,0)` 剖面绕轴向回转）。内置单位 `cylinder.stl` 与 `cone.stl` 的局部轴都是 **Z**，加载器按 `[直径, 直径, 高度]` 缩放后把局部 Z 轴旋转到 `axis`；`axis` 的角度由 `seq="xyz"` 的 Euler 角生成，与 `voxel_stl` 的 `(rx, ry, rz)` 应用顺序一致，修正了此前 `zyx` 顺序导致的错向。
- 网格对齐的 box 等几何没有 cut cell 时，系统使用 full/empty 邻接面的 staircase 面积回退。
- 变换顺序固定为：局部缩放 → `Rz(rotate[2])` → `Ry(rotate[1])` → `Rx(rotate[0])` → 平移；严格模式拒绝非有限平移/旋转和非正缩放。
- 对常规形状（`box`/`cylinder`/`cone`），严格模式使用解析体积/面积作为守恒目标（圆柱 `πr²h`、圆锥 `πr²h/3`、长方体 `xyz`，面积为对应解析表面积）；直接导入的 `stl` 仍以三角网格自身的体积/面积为目标。
- 2D 的界面面积按单位 `1 m` 厚度解释；LBM_ax 单元体积为 `2πr_c·dx²`；LBM3D 单元体积为 `dx³`。

`geometryMetrics: true` 只请求几何度量，不会自动生成界面面积；若使用 `strictGeometry`，必须开启 `volumeFraction`。

### 定温壁水库：`fixedWall`（LBM2D / LBM_ax / LBM3D）

`geometry` 条目上的 `fixedWall` 把该 zone 内**真正落在域内的固相格**（`solid>=1` 且不是域边界 BC 层）
钉在给定开尔文温度，作为无限容量热库：

```yaml
geometry:
  tube:
    type: cylinder
    center: [0.05, 0.05, 0.02]
    radius: 0.0138
    height: 0.30
    fixedWall: 783.0     # K；正有限值。缺省不设 = 该 zone 不钉温度
```

- 三种格式统一契约：要求 `module.temperature` 打开；`fixedWall` 值必须是正有限 Kelvin；
  命中 0 格（zone 不覆盖 `solid>=1` 的域内格）报 `ValueError`；多 zone 同温度取并集，
  不同温度报错。
- 语义：被钉住的格不参与固相能量方程（热容视为无限），每宏量步最后一步重新盖章温度与
  标量分布；相邻气格按共享面数注入解析水库通量（`analytic_wall_heat`，只写气格自己的
  `dS`），固/气两侧的界面面通道对墙格对**排除**以避免双计。
- 空间支撑：稀疏模式下只有「贴着气体或域边界」的墙格被激活；深埋在纯固区内部的格没有
  温度存储，不会被盖章（三种格式一致；需要深部恒温时把该 zone 拆成贴气薄层）。
- 2D/ax 的固壁⇄气格面通道与 3D 的 B1 同一算术（`h=2*k_g/dx`，`series` 开关见
  `docs/design/interface_heat_series_resistance.md`）。

---

### PSC / IMB 动边界体（psc: true）

geometry 条目带 psc: true 时声明一个 PSC（partially saturated cells / immersed moving boundary）浸入体：
它旁路 STL/固体管线、不写进 solid，由 asic.psc: true 统一启用（编译期，须在首步前定）。
ibm 与 psc 互斥，不能在同一配置里混用。

`yaml
basic:
  psc: true
geometry:
  body:
    type: sphere
    center: [0.032, 0.032]
    radius: 0.006
    psc: true
    moving: false        # 缺省固定；true 时必须给 mass
    # moving: true 时还可给 inertia / velocity / omega
`

- 目前只支持 	ype: sphere；center / 
adius 单位 m，内部按 dx 换成格子单位。
- mass / inertia 与 IBM enable_particle 同一口径；elocity / omega 直接写进求解器字段（格子单位）。
- LBM_ax 要求球心在轴上（r = 0）。

