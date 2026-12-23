# PROJECT.zh.md — LBM 用户概述

> **本文为中文摘要，完整内容见英文版 [`PROJECT.md`](PROJECT.md)。**

LBM 是一个基于 Taichi 的 Lattice Boltzmann Method 多物理场仿真框架，专注于**生物质热解模拟**。它通过 YAML 配置文件驱动，支持 2D/3D、GPU/CPU，耦合了流体流动、传热、多孔介质和化学反应。

## 快速开始

```bash
git clone <仓库> && cd lbm_multiphysics
uv sync                           # 一条命令：创建 .venv 并装齐求解器 + Web 后端 + dev 工具
lbm -c config.yaml -v 1           # 2D 完整 LBM 求解器
lbm -c config.yaml --slbm         # 简化 SLBM 求解器（GPU 带宽受限时收益最大）
lbm -c config_3d.yaml -v 1        # 3D 求解器
```

三种流模式：**AB**（双缓冲，适合 CPU）、**AA**（单缓冲交替，GPU 优化）、**SLBM**（不存分布函数，带宽受限 GPU 上收益最大）。

## CLI 命令

| 命令 | 用途 |
|------|------|
| `lbm` | 运行仿真 (`-c config.yaml [-v 1] [--slbm] [-k]`) |
| `paraLbm` | ParaView 可视化 |
| `pvLbm` | 内置 PyVista 浏览器 |
| `pllbm` | CSV 采样曲线绘图 |
| `clrlbm` | 清理缓存/输出 |
| `ck2yaml` / `cti2yaml` / `ctml2yaml` | 化学机理文件转换 |

## 测试

```bash
make test-all                        # 全量（含 slow，串行 runner）
pytest -m "flow" -v                  # 仅流场
pytest -m "scalar" -v                # 仅标量输运
pytest -m "slbm" -v                  # 仅 SLBM
pytest -m "regression" -v            # 回归测试
```

标记：`flow`, `scalar`, `slbm`, `regression`, `slow`。用例数量随树变化，不在此处写死——用
`pytest --collect-only -q` 现取（`CONTRIBUTING.md` R72）。

## 基准用例

| # | 用例 | 物理场 |
|---|------|--------|
| 1 | Poiseuille 流 (BGK/MRT) | flow |
| 2 | Lid-driven cavity (BGK/MRT) | flow |
| 3 | 热通道耦合 | flow + temperature |
| 4 | 多孔介质流动 | flow + porous |
| 5 | 热解（全耦合） | flow + porous + temperature + chemistry |

这些用例是否通过取决于测试道次，见 `tests/` 与 `CONTRIBUTING.md` §7；本页不记门次/读数。
驱动方式见 `examples/benchmark/run_benchmark.py` 和 `docs/`。

## 文档

| 文档 | 内容 |
|------|------|
| `CONTRIBUTING.md` | AI Agent 架构指引 |
| `DESIGN.md` | 算法与优化设计决策 |
| `docs/API.md` | Python API 参考 |
| `docs/CONFIG.md` | YAML 配置参考 |

## 许可证

MIT。详见 `LICENSE`。
