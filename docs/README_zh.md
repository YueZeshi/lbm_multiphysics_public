# LBM —— 基于 Taichi 的多物理场格子玻尔兹曼仿真框架

LBM 是一个基于 [Taichi](https://www.taichi-lang.org/) 的格子玻尔兹曼方法（Lattice Boltzmann Method）多物理场仿真框架，专注于**生物质热解模拟**，支持流体流动、热传导、多组分化学反应、多孔介质和辐射传热的耦合求解。

---

## 开发状态与稳定性说明

- **集成分支**：`develop`。2D/3D 求解器（热 + 化学 + 多孔耦合）与轴对称求解器走同一套配置加载、初始化顺序与测试道次；发表用读数见 `docs/audit/` 与 `tests/docs/experiments/`。
- **当前分支处于活跃开发中**（分支名单与合并模型见 `docs/dev/branch-management.zh.md`），以下特性尚未稳定，可能在任意提交间变更或损坏：
  - 严格轴对称 LBM：轴心伪通量修复、统一柱面标量算子（`_cyl_laplacian_source_correction`）、只有一种流格式（strict 变换 Guo 2009）与一种标量闭合（逐链接交换）；配置键 `flowFormat` / `scalarStreamMode` 已删除，出现即报错。已有专项测试套件验证，但生产热解路径迁移仍在进行；物种柱面 CE 修正经实测否决，保持关闭（实验钩子）。
  - 几何角色系统：`materialRole`（不可渗透壁 vs 多孔）、共享 `wall_mask`/`porous_fraction` 内核路径、严格 STL 切割单元度量 + PLIC、Darcy/Forchheimer 系数合并语义。旧默认行为保持不变，但相关内核路径为全新代码。
  - 网格无关性检验与跨格式（薄层、多孔球 ax/3D）对比工具。结论按研究逐项给出并记录在 `docs/audit/` 与 `tests/docs/experiments/` 下，本文不携带其读数。
  - `TI_ADV_OPT` Taichi 高级优化开关：实验性性能选项（默认开启；设 `TI_ADV_OPT=0` 关闭）。
- 稳定契约以当前测试道次（`make test-fast` / `make test-slow`）与 `CONTRIBUTING.md` 的规则为准；特性晋升按发布流程进行。

---

## 核心功能

| 功能模块 | 描述 |
|----------|------|
| **流体求解** | D2Q9（2D）/ D3Q19（3D），支持 BGK（单松弛）/ **MRT（多松弛）** 碰撞模型，Sutherland 变粘度、理想气体状态方程 |
| **热输运** | D2Q5/D3Q7 标量输运模型，流体/固体双温度场，支持常值/多项式/NASA7/混合物热物性 |
| **化学反应** | 多步有限速率 Arrhenius 动力学，支持质量基/摩尔基反应，可加载 Cantera 机理文件 |
| **多孔介质** | 球堆积(Spherical/Ergun)、Darcy、Darcy-Forchheimer 阻力模型 |
| **辐射传热** | 表面均匀温度辐射模型 |
| **边界条件** | NEE（非平衡外推）、NEBB（非平衡反弹）、周期/入口/出口/壁面/对称 |
| **可视化** | 内置 VTK/PVD 输出 + ParaView 启动器 + 内建 PyVista 浏览器 |
| **AI 加速** | surrogate-pyrolysis 独立仓库（基于 PyTorch 的深度学习代理模型） |

---

## 技术栈

- **Python 3.12**（`requires-python` 固定为 `==3.12.*`；无需预装，`uv sync` 会自动获取）
- **Taichi** —— GPU 加速并行计算后端（支持 CUDA/Vulkan/CPU）
- **Cantera** —— 化学热力学数据库（NASA7 多项式 + 机理文件）
- **PyVista / VTK** —— 可视化与数据导出
- **cadquery** —— STL 几何建模（球/圆柱/盒/圆锥 + 布尔运算）
- **meshio / rtree** —— 已移除（全项目零导入）
- **click** —— CLI 命令行入口
- **ruamel.yaml** —— YAML 配置解析

> PyTorch 不在本仓库依赖内（surrogate-pyrolysis 深度学习代理模型为独立仓库）。

---

## 安装

### 环境要求

- Python 3.12（`pyproject.toml` 已钉在 `==3.12.*`；本机即使只有 3.13/3.14 也不用管，`uv` 会自动获取）
- [`uv`](https://docs.astral.sh/uv/)（唯一的依赖管理器）

### 从源码安装（在仓库根目录执行，Windows / Linux 一致）：

```bash
make setup
```

一条命令即可。`make setup` 执行 `uv sync` 并随后做依赖自检：创建 `.venv`、按 `uv.lock` 精确安装
求解器栈 + Web 控制台后端（`frontend` 组）+ 开发工具（`dev` 组），并以可编辑模式装入本项目。

- 只要求解器环境（不要 Web 控制台/开发工具）：`uv sync --no-default-groups`
- 安装后自检：`make test-fast`（默认快道，即 `pytest -m "not slow"`）。
- 不需要先手动 `uv venv`，也不需要 `pip install -e .` 或激活脚本。

这将注册以下 CLI 命令：

| 命令 | 作用 |
|------|------|
| `lbm` | 运行仿真 |
| `paraLbm` | 使用系统 ParaView 打开结果 |
| `pvLbm` | 使用内置 PyVista 浏览器查看结果 |
| `ck2yaml` | Cantera CK 格式转 YAML |
| `cti2yaml` | Cantera CTI 格式转 YAML |
| `ctml2yaml` | Cantera CTML 格式转 YAML |

### 依赖列表

以三个锚点库优先：**taichi / cadquery / pyvista**，其余版本由它们反推。
完整版本矩阵与约束链见 [`docs/dev/dependency-envelope.md`](dev/dependency-envelope.md)。

```
运行时： click, numpy, taichi, scipy, matplotlib, pyevtk, ruamel-yaml,
        ruamel-yaml-clib, cantera, pyvista, cadquery, vtk, pandas, typing-extensions
开发：   pytest, pytest-timeout, ipykernel, ruff, mypy, radon, vulture, pre-commit
控制台： 见 [dependency-groups] frontend（fastapi / uvicorn / pydantic /
        python-multipart 等）
```

> 项目**不依赖 torch / torchvision**（已从依赖中移除）。
> `meshio` / `rtree` / `pydantic-settings` 也已移除（全量导入扫描确认零使用）。

---

## 快速开始

### 1. 编写配置文件 `config.yaml`

最小二维修正示例（lid-driven cavity）：

```yaml
basic:
  name: lid_driven
  dimension: 2
  arch: gpu
  collisionModel: BGK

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
  DX: 0.001

timeControl:
  startTime: 0
  endTime: 10
  DT: 0.001

boundaryCondition:
  left:
    flow: { type: wall }
  right:
    flow: { type: wall }
  down:
    flow: { type: wall }
  up:
    flow: { type: wall, velocity: [0.01, 0] }

initialCondition:
  flow:
    rho: 1.0
    velocity: [0, 0]

outputControl:
  vtk: { interval: 1, path: vtk, clear: true }
  log: { interval: 1 }
  snapshot: { interval: 10, path: snapshot }
```

### 2. 运行仿真

```bash
lbm -c config.yaml -v 1
```

### 3. 查看结果

```bash
# 使用内置 PyVista 浏览器
pvLbm -d vtk

# 或使用系统 ParaView
paraLbm -d vtk
```

### 4. Web 控制台（前端可视化）

图形化配置算例、实时监控、后处理与采样曲线。仓库根目录下：

```bash
# 1) 启动后端 API —— http://127.0.0.1:8000
cd frontend
../.venv/Scripts/python.exe -m uvicorn server.main:app --host 127.0.0.1 --port 8000
# Linux/macOS: ../.venv/bin/python -m uvicorn ...

# 2) 启动前端开发服务器 —— http://localhost:5173
cd frontend/web
npm install   # 仅首次需要
npm run dev
```

浏览器打开 http://localhost:5173 即可使用。前端不直接依赖 Taichi，
一切求解器交互都经后端完成；生产部署用 `npm run build` 后由后端
托管静态文件。工作区位置可用环境变量 `LBM_CONSOLE_WORKSPACE` 重定向；
连通性体检：`python frontend/check_connectivity.py`（需后端运行）、
迁移自检：`python frontend/check_migration.py`（无需服务器）。
开发详见 [`frontend/DEVELOPMENT.md`](../frontend/DEVELOPMENT.md)。

---

## CLI 命令说明

### `lbm` —— 运行仿真

```
lbm -c config.yaml [-v 0|1|2] [--clear]
```

| 选项 | 说明 |
|------|------|
| `-c, --config` | YAML 配置文件路径（默认 `config.yaml`） |
| `-v, --verbose` | 日志级别：0=warning, 1=info, 2=debug |
| `--clear` | 清除历史仿真结果文件夹 |

### `paraLbm` —— ParaView 可视化

```
paraLbm -d <数据文件夹>
```

自动查找文件夹中的 `.pvd` 文件，使用系统安装的 ParaView 打开。

### `pvLbm` —— 内置可视化

```
pvLbm -d <数据文件夹>
```

使用内建的 PyVista 浏览器直接查看结果，无需安装 ParaView。

---

## 目录结构

```
lbm/
├── src/
│   ├── cli.py                    # CLI 命令行入口
│   ├── LBM/
│   │   ├── app.py                # 应用编排（配置文件加载 → 求解器运行）
│   │   ├── common/               # 共享混入与基类（_eq/_ibm/_shared_io/_snode 等）
│   │   ├── config/               # 配置加载/校验 + 用例工厂（_case_factory、config.yaml 等）
│   │   ├── LBM2D/                # 2D LBM 求解器
│   │   │   ├── _core.py          # 核心基类（D2Q9 格子）
│   │   │   ├── _evolution.py     # 碰撞/流式传输
│   │   │   ├── _boundary.py      # 边界条件
│   │   │   ├── _thermal.py       # 热输运
│   │   │   ├── _chemical.py      # 化学反应
│   │   │   ├── _scalarField.py   # 标量场基类
│   │   │   ├── _io.py            # 输入/输出
│   │   │   ├── _info.py          # 信息/日志
│   │   │   ├── _initialize.py    # 初始化
│   │   │   └── __init__.py       # LBM2DSolver 组合类
│   │   ├── LBM3D/                # 3D LBM 求解器（D3Q19 + D3Q7）
│   │   ├── LBM_ax/               # 轴对称求解器（D2Q9）
│   │   ├── run/                  # SimulationRunner
│   │   ├── util/
│   │   │   ├── flag.py           # 枚举/标志定义
│   │   │   ├── constant.py       # 物理常数 + 元素摩尔质量
│   │   │   └── math.py           # 数学工具
│   │   └── GEO/
│   │       └── STL.py            # STL 几何生成器
│   ├── cantera_tool/
│   └── visualization_tool/
│       ├── PVD.py                # PVD/VTK 导出器
│       └── PvViewer.py           # PyVista 内建浏览器
├── examples/
│   ├── benchmark/                # Benchmark 算例（验证集）
│   │   └── BENCHMARK_REFERENCE.md# 📖 Benchmark 配置参考（含已知陷阱）
│   ├── 2D/                       # 2D 仿真示例
│   ├── 3D/                       # 3D 仿真示例（含完整热解案例）
│   └── DPM/                      # 离散颗粒法（DPM）示例
├── tests/                        # 单元测试
├── scripts/                      # 开发/验证/CI 脚本（Makefile 入口）
├── frontend/                     # Web 控制台（前后端分离，不参与求解器运行时）
│   ├── server/                   # 后端 FastAPI（routers 薄 / services 厚）
│   ├── web/                      # 前端 React + Vite + TypeScript（源码在 src/）
│   ├── workspace/                # 运行时状态：cases / runs / stl（不入 git）
│   ├── check_connectivity.py     # 连通性体检（需后端运行）
│   ├── check_migration.py        # 迁移自愈体检（无需服务器）
│   └── DEVELOPMENT.md            # 控制台开发指南（数据契约 / 踩坑）
├── docs/                         # 文档
│   ├── API.md                    # API 参考 → [`api/`](api/) (分模块)
│   ├── CONFIG.md                 # 配置 → [`config/`](config/) (分节)
│   ├── audit/                    # 理论、求解器与当前工作树审计
│   ├── archive/                  # 历史上下文与旧计划快照
│   ├── reference/                # 参考笔记（论文 PDF 本地保存，不入库）
│   ├── dev/                      # 架构、专题与开发交接文档
│   └── INDEX.md                  # 文档索引
├── tests/docs/experiments/       # 可复现验证与实验报告
├── data/
│   └── reference/                # 参考数据（Park 2010 热解产率）
├── Makefile                      # 求解器侧命令入口（test / lint / typecheck）
├── pyproject.toml                # 项目配置
├── CONTRIBUTING.md                     # 开发者指南与架构约定（中文主版，.zh.md 为摘要）
└── README.md                     # 英文项目入口
```

> 控制台的代码地图（哪个文件管什么、改一处要连带动哪几处）见
> [`frontend/DEVELOPMENT.md`](../frontend/DEVELOPMENT.md)。

---

## 引用

如果您在研究中使用了本项目，请引用它。机器可读的引用元数据维护在仓库根目录的
[`CITATION.cff`](../CITATION.cff)（GitHub / Gitee 会渲染为「Cite this repository」）：

```bibtex
@software{LBM2026,
  author = {Yue, Zeshi},
  title = {LBM: Multi-Physics Lattice Boltzmann Framework for Biomass Pyrolysis},
  version = {0.2.0},
  year = {2026},
  url = {https://gitee.com/yuezeshi/lbm_multiphysics}
}
```

**作者**：Zeshi Yue（岳泽世）<br>
**邮箱**：609190542@qq.com<br>
**许可证**：MIT
