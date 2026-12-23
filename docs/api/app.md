# 应用入口 API

## 应用入口 (`app.py`)

`lbm` 命令入口点 (`src/LBM/app.py`)，负责：

1. 解析 YAML 配置文件
2. 构造 LBM2DSolver / LBM3DSolver
3. 调用 `load_boundary_conditions` 设置边界条件
4. 调用 `load_geometry` 加载几何
5. 进入主仿真循环

### 边界条件加载

`load_boundary_conditions(config, lb, dim, isThermal, isChemical, logger)` → `ramps`

内部委托给 3 个模块级函数：

- `_load_flow_bc(i, bc_flow, lb)` — 单面流场 BC
- `_load_thermal_bc(i, bc, lb, logger, ramps)` — 单面温度 BC
- `_load_chemical_bc(i, bc, lb, logger)` — 单面化学 BC

## 配置驱动脚手架（测试/案例首选）

CONTRIBUTING.md 约定：测试与新算例**优先声明式**——用 config dict 表达算例，走与
CLI 相同的 `SimulationRunner` 路径；仅在 config 无法表达时才写命令式脚本。

### `build_case(**kwargs) → dict`（`LBM.config._case_factory`）

从少量高层参数构建完整、validator-clean 的配置 dict（纯 Python，无 Taichi）。
常用参数：

| 参数 | 默认 | 说明 |
|------|------|------|
| `dim/nx/ny/nz/dx/dt` | 2, 200×50, 1e-3, 1e-5 | 网格按**格数**给定，物理尺寸 = 格数×dx |
| `streaming/collision` | `"ab"` / `"bgk"` | `"ab"\|"aa"\|"slbm"` / `"bgk"\|"mrt"` |
| `axisym` | `False` | 2D 轴对称求解器（`basic.axisym`），几何保持 [Lr, Lz] 两项 |
| `viscosity` | 1e-5 | 运动粘度 [m²/s] |
| `temperature/chemistry/porous_media/radiation` | `False` | 模块开关（热学/化学默认段自动生成） |
| `radiation_properties` | `None` | `radiation=True` 时输出的 `radiationProperties` 段；缺省给 `{"type": "mean_temp", "Tambient": 300}`，可传 `{"Tambient": 879, "surfaceSV": 13}` 或 `{"type": "rosseland", "dp": 2e-3}`。`radiation=False` 时给定 → `ValueError`（死键拒绝） |
| `steady_state` | `None` | 顶层 `steadyState` 段（`enabled/checkInterval/velocityTolerance/temperatureTolerance`），收敛即提前停 |
| `bc` | `None` | `{面名: BC 类型}` 覆盖（缺省 inlet/outlet/wall/wall）；类型须在 `FLOW_BC_TYPES` |
| `inlet_velocity` / `flowrate` / `uconv` / `body_force` | `None` | 入口速度 / `inlet_flowrate` 体积流量 / `outlet_convective` 速度 / Guo 体积力 |
| `geometry` | `None` | `{zone: {type, center, radius, ...}}` 固体区域（`porous_media` 开时自动生成 poro IC，否则按 concrete 墙处理，避免几何装载却不盖章） |
| `initial_conditions` | `None` | 预构建的 `initialCondition` 段整体替换 |
| `steps` | 1000 | 格步数（`timeControl.endTime = steps·dt`） |

### `write_case(config, path) → str`

序列化 config dict 为 YAML（自动建父目录），往返无损。

### `run_case(config, steps=None, *, mode="verify", ...) → solver`（`LBM.app`）

把 config 走 `SimulationRunner` 跑一遍并**返回求解器**供断言（`runner.lb`）。
`steps=` 覆盖 verify 模式步数（注入 `timeControl.steps`，verify 上限 10000）；
`mode`: `"verify" | "production" | "restart"`。

```python
from LBM.config._case_factory import build_case
from LBM.app import run_case

cfg = build_case(dim=2, nx=60, ny=30, viscosity=1e-4,
                 temperature=True, radiation=True,
                 radiation_properties={"type": "mean_temp", "Tambient": 873},
                 steady_state={"enabled": True, "checkInterval": 0.1},
                 steps=2000)
lb = run_case(cfg)             # verify 模式跑完，返回求解器
assert np.all(np.isfinite(lb.TS.S.to_numpy))   # 标量场数据在 .S 下
```

采样（`sampling` 段）不在 build_case 参数内——需要时直接
`cfg["sampling"] = {...}` 后再 `run_case`（见 [`sampling.md`](sampling.md)）。

## CLI 命令

CLI 命令详见 [`cli.md`](cli.md)。

## 架构概述

详见 [`../dev/architecture.md`](../dev/architecture.md)。

## 配置文件 YAML 结构

详见 [`../config/`](../config/)。

---

> **导航**: [`solver-2d.md`](solver-2d.md) · [`solver-3d.md`](solver-3d.md) · [`enums.md`](enums.md) · [`cli.md`](cli.md)
