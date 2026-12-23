# API 参考

LBM Python API 文档。详细的类级文档已拆分为独立子页面。

---

## API 模块导航

| 模块 | 文档 | 核心类 |
|------|------|--------|
| **2D 求解器** | [`api/solver-2d.md`](api/solver-2d.md) | LBM2DSolver, LBM2DBase, FlowSolver2D |
| **3D 求解器** | [`api/solver-3d.md`](api/solver-3d.md) | LBM3DSolver, LBM3DBase |
| **简化 LBM** | [`api/slbm.md`](api/slbm.md) | SlbmSolver2D |
| **标量场** | [`api/scalar.md`](api/scalar.md) | ScalarField, TemperatureFluid, TemperatureSolid |
| **化学** | [`api/chemistry.md`](api/chemistry.md) | Specie, Reaction, Reactions |
| **枚举** | [`api/enums.md`](api/enums.md) | ForceModel, BC_FLOW, COLLISION_MODEL 等 |
| **采样** | [`api/sampling.md`](api/sampling.md) | 采样与输出系统 |
| **应用入口** | [`api/app.md`](api/app.md) | 应用编排器 |
| **CLI** | [`api/cli.md`](api/cli.md) | 命令行参考 |

---

## API 变更记录 

| 新 API | 说明 |
|--------|------|
| `solver.add_species(name, *, fixed=False, molar_mass=1.0)` | 注册单个物种（推荐用法） |
| `from LBM.util.flag import ForceModel` | 外力模型枚举 (PascalCase) |
| `src/LBM/common/_shared_io.py` | 2D/3D 共享 IO Mixin (65 方法) |

旧 API（`set_specie`, `FORCE_TERM`）保留别名，仍可继续使用。

---

> **配置参考** → [`CONFIG.md`](CONFIG.md) \
> **项目概述** → [`PROJECT.md`](../PROJECT.md) \
> **架构设计** → [`DESIGN.md`](../DESIGN.md)
