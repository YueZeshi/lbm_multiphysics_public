# 依赖版本包络（Dependency Envelope）

> 维护者：Sylvain (ZeshiYUE)
> 事实来源：`pyproject.toml` + `uv.lock`（本文件解释「为什么是这些版本」，不重复 lock 内容）
> 安装：**`uv sync`**——一条命令，见 §5。

## 1. 锚点库（Anchor Libraries）

本项目的工作环境以三个库为锚，其余依赖的版本区间由它们的声明反推：

| 锚点 | 版本 | 它在项目里做什么 |
|------|------|------------------|
| **taichi** | 1.7.4 | 全部求解器内核（LBM2D / LBM3D / LBM_ax / SLBM）JIT |
| **cadquery** | 2.8.0 | `src/LBM/GEO/STL.py` 生成球/圆柱/盒/圆锥 STL 几何 |
| **pyvista** | 0.49.0 | STL 读取与体素化、VTK 输出与读回（`*_io.py` / `GEO/STL.py`） |

**锚点库一律取当前最新稳定版**，其余库在其允许区间内取最新稳定版。

## 2. 版本矩阵（以 `uv.lock` 解析结果为准）

| 包 | 采用版本 | 区间约束 | 上限/下限的真实来源 |
|----|----------|----------|--------------------|
| taichi | 1.7.4 | `>=1.7.4,<2.0` | 锚点；1.7.4 即当前最新稳定版 |
| cadquery | 2.8.0 | `>=2.8,<3.0` | 锚点 |
| cadquery-ocp | 7.9.3.1.1 | （由 cadquery 决定） | cadquery 2.8 要求 `>=7.9.3.1,<8.0` |
| pyvista | 0.49.0 | `>=0.49,<0.50` | 锚点 |
| **numpy** | **2.5.3** | **`>=2.3,<2.6`** | **上限 = cadquery → numba 0.67 的 `numpy<2.6`** |
| numba | 0.67.0 | （cadquery 传递依赖） | 新增于 cadquery 2.8；是 numpy 上限的决定者 |
| vtk | 9.6.2 | `>=9.3.1,<9.8` | pyvista 0.49 要求 `vtk>=9.3.1,<9.8` 且 `!=9.4.0/9.4.1` |
| scipy | 1.18.1 | `>=1.17,<2.0` | cadquery 无约束；scipy 自身要求 `numpy<2.8,>=2.0.0` |
| pandas | 3.0.5 | `>=3.0.5,<4.0` | 项目已在 3.x；上限防 4.x API 破裂 |
| matplotlib | 3.11.1 | `>=3.10,<4.0` | pyvista 要求 `>=3.0.1`；上限防 4.x API 破裂 |
| cantera | 3.2.0 | `>=3.2.0,<4.0` | 化学机理；自身要求 `numpy<3` |
| pyevtk | 1.7.0 | `>=1.6.0` | VTK 传统导出路径 |
| ruamel-yaml | 0.19.1 | `>=0.18.16` | config 往返保序 |
| click | 8.5.0 | `>=8.3` | CLI |
| typing-extensions | 4.16.0 | `>=4.15.0` | `cantera_tool/ctml2yaml.py` 用 `Required`；pyvista 要求 `>=4.10` |
| pytest | 9.1.1 | `>=8.0` | dev |
| pytest-timeout | 2.4.0 | `>=2.4` | dev（显式化，此前为隐式安装） |
| ruff | 0.16.6 | `>=0.16.6` | dev，lint 门禁 |
| mypy | 2.3.1 | `>=2.3.1` | dev，类型门禁（config/run/util/GEO） |
| ipykernel / radon / vulture / pre-commit | 7.2.0 / 6.0.1 / 2.16 / 4.6.2 | 见 pyproject | dev |
| fastapi / uvicorn / pydantic / python-multipart | 0.141.1 / 0.52.4 / 2.13.5 / 0.0.32 | 见 pyproject | `frontend` 组（原 pip 侧） |
| ruamel-yaml-clib | 0.2.15 | `>=0.2.15` | ruamel-yaml 的 C 加速（配置解析热路径） |

### 依赖分组

| 组 | 内容 | 安装方式 |
|----|------|----------|
| `[project].dependencies` | 求解器核心栈 | 随项目一起装 |
| `frontend` | Web 控制台后端（原 pip 侧） | 在 `[tool.uv] default-groups` |
| `dev` | pytest/ruff/mypy/radon/vulture/pre-commit/ipykernel | 在 `[tool.uv] default-groups` |

> **一条命令装齐**：`dev` 与 `frontend` 都列入了 `[tool.uv] default-groups`，
> 因此 `uv sync` 单独一条即可得到完整环境——无需 `--all-groups`，也无需
> `--inexact` 兜底。只要求解器栈时用 `uv sync --no-default-groups`。
>
> `frontend` 组被列入 `default-groups` 是有意的：否则裸 `uv sync` 会卸载
> fastapi/uvicorn 等 16 个包，重现 `frontend/DEVELOPMENT.md` #12 的 venv 清残
> 事故。`frontend/requirements.txt` 已降级为 pip 兜底通道，不再是事实来源。

### 为什么 `requires-python` 钉在 `==3.12.*`

这是**让「一条命令安装」成立**的前提，不是保守：

- `numpy>=2.3,<2.6` 的下限本身就要求 Python ≥3.12（numpy 2.5.3 声明
  `Requires-Python: >=3.12`），`scipy 1.18` 同样要求 `>=3.12`。
- 上界 3.13/3.14 尚未验证：升到 3.13 会换一整套 wheel（taichi 1.7.4 确有
  `cp313` wheel，但 cadquery 链的 `cadquery-ocp`/`numba` 变体未做端到端复核）。
  一旦放开，`uv.lock` 的解析结果与 §3 的验证记录都需要重跑。
- 钉死 3.12 后 `uv sync` 是自足的：本机即使只有 3.13/3.14，uv 也会自动获取
  3.12 解释器，用户不需要预装 `python3.12`。

故当前保持 `==3.12.*`。若将来要放开，改动点是同一条：放宽 `requires-python`、
重跑 `uv lock --upgrade`、重跑 §5 全流程，并更新本节与 §2。

### 约束链条（为什么 numpy 停在 2.5.3）

```
cadquery 2.8.0 ──> numba 0.67.0 ──> numpy < 2.6        ← 紧约束（决定 2.5.3）
                └─> scipy（无约束）──> numpy < 2.8
pyvista 0.49.0 ─> numpy >= 1.21
cantera 3.2.0  ─> numpy < 3
                                    ⟹ 交集上界 = 2.6（含），取 2.5.3
```

> **历史约束更正**：此前 `pyproject.toml` 写 `numpy>=2.0,<2.2`，`frontend/requirements.txt`
> 写「numpy 2.5 下 f32 算例 NaN，不可放宽」。该归因是**误判**：真实原因是速度单位
> 约定分裂（见 `frontend/DEVELOPMENT.md` 第 13 条，YAML 的 m/s 被当 LU 使用 → Ma 2.4
> → 发散）。按 §3 的验证流程在 numpy 2.5.3 上复核，f32 算例稳定。

## 3. 验证方法（升级后照此复核）

环境：Windows / CPython 3.12 / `uv`（版本以 `uv --version` 现场为准）。

**本节给的是「方法 + 通过条件」，不是历史读数**：升级后重跑这张表，读数写进当次 devlog，
不回写本节。

| 验证项 | 方法 | 通过条件 |
|--------|------|----------|
| 版本导入 | 全部运行时依赖 import + 版本打印 | 无 ImportError，版本与 `uv.lock` 一致 |
| taichi ↔ numpy | `ti.field` / `ti.ndarray` 的 f32+f64 `from_numpy`/`to_numpy` 往返 | 往返数据一致 |
| cadquery | 球/圆柱/盒/圆锥 STL 由零生成 + union/cut 布尔运算 | 几何生成无异常 |
| pyvista | `pv.read` STL、`DataSetFilters.voxelize`、ImageData 存读往返 | 读回成功、体素数非零 |
| **taichi 真实算例** | 取 `configs/` 下任一算例跑若干步（STL 几何经 pyvista 体素化） | f32 无 NaN、`vmax` 有限 |
| VTK 输出链路 | `export_VTK_pyvista` → `pv.read` 读回 | 点与场齐全 |
| CLI + config 接口 | `python -m cli -c <yaml> --check-config` 批量 + `--verify` | 失败项全部归因到已知契约问题（§4），不是 Import/版本故障 |
| 静态检查 | `make lint`（语法 + `ruff check src/ tests/`）；`make typecheck`（mypy 门禁范围） | 只在门禁范围内报既有错误，本次不新增 |
| 冷装复现 | 把 `pyproject.toml`+`uv.lock`+`src/` 复制到隔离目录，从零 `uv sync` | 与主环境逐一同版本 |

## 4. 已知与依赖无关的问题

复核期间发现以下问题，**均已用 A/B 对照确认与依赖版本无关**，另行跟踪：

1. **部分 config 未通过 `--check-config`**：失败**全部**是同一契约
   `chemicalProperties.diffusionForm=mass_fraction requires 2D AB BGK`
   （见 `docs/audit/2d_ab_bgk_mass_fraction_diffusion.md`）。这些算例尚未迁移到该契约。
2. **`--verify` 报 `mass_fraction species transport invalid (flags=32)`**：在升级前后的
   numpy 版本下复现完全相同的失败，确认为算例侧问题，不是依赖引入。
3. **`pytest tests/core` 长跑不稳定**（段错误 / IO 卡死）：升级前的基线运行时同样卡死
   （卡在 `export_checkpoint` 的 `os.makedirs`），只是卡点随 numpy 版本漂移；
   单独运行各测试文件均通过。属本机测试基础设施问题，非依赖引入。
4. **`init_field3` 多通道分支必然越界**：`common/_io.py` 对 3 维数组执行
   `np.concatenate(arrays, axis=3)`，任何 numpy 版本都会 `AxisError`。改用
   `init_field(field, stacked_ndarray)` 直接传 `(nx, ny, nz, N)` 数组。
5. **`import cadquery` 在解释器退出时段错误**（Windows 退出码非零，POSIX 下表现为
   127/SIGSEGV）。A/B 已确认是既有问题：新旧环境的 `cadquery-ocp` / `cadquery`
   完全一致，两者退出行为相同。崩溃发生在**解释器关闭析构阶段**——业务代码与断言
   全部正确执行（`verify_anchor_libraries.py` 打印 `RESULT: ALL OK`），把退出改成
   `os._exit(0)` 可绕过。属 OCP 原生库的静态析构顺序问题，**不要因此回退 cadquery**；
   正常脚本运行不受影响（失败发生在所有输出之后）。
6. **`scripts/` 仍有既有 `ruff` 告警**（`F841` / `I001`，全在分析/probe 脚本里）：
   `make lint` 的门禁范围是 `src/ tests/`，这些不在门禁范围内，也不随依赖升级变化。

### 已移除的包（环境清理）
原 venv 里有 **37 个 lock 外的「编外包」**（pip 手工安装、uv 不可见、随时可能被
`uv sync` 清掉）。清理后归零：

| 类别 | 包 | 处置 |
|------|-----|------|
| 深度学习 | `torch` 2.9.1、`torchvision` 0.24.1 | **卸载**。项目不集成 torch；`pyproject.toml` 早已移除该声明，残留的是孤儿包。同时删掉 `system.py` 的 `torch_installed` 探测字段与前端两处类型声明、README 依赖清单里的 torch/torchvision |
| 文档 | sphinx + 7 个 sphinxcontrib + snowballstemmer + roman-numerals + docutils | 卸载。仓库内无任何 `conf.py` / `.rst`，Makefile 无 docs 目标，属早期遗留 |
| 残留 | sympy / pytz / decorator / path / typish / pymupdf / nest-asyncio / setuptools | 卸载。全项目零导入 |
| 保留并纳入 lock | ruamel-yaml-clib | 配置解析的 C 加速，声明进 `[project].dependencies` |

### 已移除的包（声明了但零使用）

对 `src/ tests/ scripts/ frontend/ examples/` 做了逐包导入扫描，
发现 **3 个声明在 `pyproject.toml` 却从未被导入**的依赖，已从声明与 lock 中移除：

| 包 | 原声明位置 | 判定依据 |
|----|-----------|----------|
| `meshio` 5.3.5 | `[project].dependencies` | 全项目零导入。唯一的牵连是 `pyvista` 的 `io` extra，而**我们没装那个 extra**，且 pyvista 里 `import meshio` 全部在 `if TYPE_CHECKING:` 块内，运行时不需要 |
| `rtree` 1.4.1 | `[project].dependencies` | 全项目零导入，也不是任何已装包的依赖（`trimesh` 才是主用户，项目未用） |
| `pydantic-settings` 2.15.0 | `frontend` 组 | 全项目零导入。`frontend/server/settings.py` 用的是 `os.environ` + `pathlib.Path`，不是 `BaseSettings` |

**保留判定（看似未用、实为必需）**：

- `python-multipart`：代码里不出现这个字样，但它提供 `multipart` 模块。
  `frontend/server/routers/geometry.py` 用 `UploadFile`/`File` 做 STL 上传，
  **FastAPI 在缺包时会直接抛 "Form data requires python-multipart" 安装错误**。
  （`python-multipart` 的导入名是 `multipart`，这类「包名 ≠ 导入名」是误判高发区。）
- `ruamel.yaml.clib`：库自身被 `ruamel.yaml` 在 `try: import` 中按需加载，属于
  「被依赖包内部消费」，源码里搜不到。
- `typing-extensions`：`cantera_tool/ctml2yaml.py` 用 `Required`、
  `_types.py` 用 `TypeForm`，且 pyvista 也声明依赖它。
- `uvicorn[standard]` 带来的 `websockets`：`routers/runs.py` 有 `@router.websocket`；
  其余 extra（`httptools`/`watchfiles`/`python-dotenv` 等）在实际请求路径上用不到，
  属可选加速与热重载，保留 extra 是为了 `uvicorn --reload` 的开发体验。

移除后重新 `uv lock` + `uv sync`，
三个验证脚本重跑全绿（详见 §3）。

## 5. 复核流程（下次升级照此执行）

日常/首次安装只需一条命令：

```bash
uv sync            # 创建 .venv + 按 uv.lock 装齐求解器 / frontend / dev
```

版本升级时的完整复核：

```bash
# 1. 解析最新版本（只改 uv.lock，不动 .venv）
uv lock --upgrade

# 2. 检查解析出的关键版本是否符合锚点约束
#    （尤其 numba 的 numpy 上限、pyvista 的 vtk 上限）

# 3. 同步环境（dev 与 frontend 都在 default-groups，无需任何额外 flag）
uv sync

# 4. 跑锚点验证（三个脚本都在 scripts/ 下，可重复使用）
.venv/Scripts/python.exe scripts/verify_dependency_env.py     # 库级导入/API
.venv/Scripts/python.exe scripts/verify_anchor_libraries.py   # 端到端算例级
.venv/Scripts/python.exe scripts/verify_console_backend.py    # Web 后端真实端点

# 5. 跑 config 接口（项目的主要验证入口，不是 examples/）
.venv/Scripts/python.exe -m cli -c configs/<case>.yaml --verify

# 6. 工具链门禁
make lint
```

**注意**：不要用 `uv run` 跑临时工具（会精确同步 .venv，且服务器进程若锁着 DLL
会导致同步半途中断、venv 半残）——临时工具用 `uvx <tool>`。唯一的例外是
`make setup` 末尾的校验步骤，它用 `uv run --no-sync`（不同步、只解析解释器），
因为 Makefile 的 `$(PYTHON)` 在解析期就展开了，那时 `.venv` 还没被 `uv sync` 创建。

**升级天花板提示**：numpy 上限由 numba 决定。当 numba 声明放宽到 `numpy>=2.6`
（或 cadquery 去掉 numba 依赖）时，方可上调 `numpy` 的上限；届时同步修改
`pyproject.toml`、`frontend/requirements.txt` 与本文件的 §2 表格。
`uv.lock` 更新后需同步 `frontend/requirements.txt`，两处上界必须一致。
