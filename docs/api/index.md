# API 参考

LBM Python API 分为求解器、物理场、枚举三大类。每个子系统有独立文档。

---

## 快速导航

| 文档 | 内容 |
|------|------|
| [`api/solver-2d.md`](solver-2d.md) | LBM2DSolver、LBM2DBase、FlowSolver2D 完整 API |
| [`api/solver-3d.md`](solver-3d.md) | LBM3DSolver、LBM3DBase 完整 API |
| [`api/slbm.md`](slbm.md) | SlbmSolver2D 简化 LBM API |
| [`api/scalar.md`](scalar.md) | ScalarField、TemperatureFluid、TemperatureSolid |
| [`api/chemistry.md`](chemistry.md) | Specie、Reaction、Reactions |
| [`api/sampling.md`](sampling.md) | 采样与输出系统 |
| [`api/app.md`](app.md) | 应用入口 |
| [`api/cli.md`](cli.md) | CLI 命令参考 |
| [`api/enums.md`](enums.md) | 所有枚举类型定义（BC_FLOW、COLLISION_MODEL、ForceModel 等） |

---

## API 变更记录 

| 新 API | 说明 | 取代旧 API |
|--------|------|-----------|
| `solver.add_species(name, *, fixed=False, molar_mass=1.0)` | 注册单个物种（推荐） | `set_specie(name, Fix, molemass)` |
| `from LBM.util.flag import ForceModel` | 外力模型枚举 (PascalCase) | `FORCE_TERM` (别名保留) |

旧 API 继续可用但标记为 deprecated。

## 新模块

| 文件 | 说明 |
|------|------|
| `src/LBM/common/_shared_io.py` | 2D/3D 共享 IO Mixin (65 方法) |

---

> 详细用法见 [`../CONFIG.md`](../CONFIG.md)（YAML 配置）和 [`../../PROJECT.md`](../../PROJECT.md)（项目概述）。
