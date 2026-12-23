# src 求解器内部结构重构方案

制定日期： · 基线：`develop @ 41ff4ed5` · 本文行号均绑该 commit
状态：P0 已执行（）；P1 部分执行、P1.5 校验层进行中；P2–P4 待执行。
范围：`src/LBM`（102 个文件 / 66,673 行）及其外围 `src/cantera_tool`、`src/visualization_tool`

本文只回答三件事：**现在乱在哪（实测）**、**目标结构是什么**、**按什么顺序搬、每步用什么门**。
不写事故史（进 `docs/devlog/`），不写物理结论（进 `tests/docs/experiments/`）。

---

## 1. 基线读数

| 指标 | 读数 | 取法 |
|---|---|---|
| `src/LBM` 文件 / 行 | 102 / 66,673 | `git ls-files 'src/**/*.py' \| xargs wc -l` |
| 三格式行数 | 2D 12,239（15 模块）· 3D 12,107（15）· ax 14,886（11） | 同上，按目录汇总 |
| `common` / `config` / `run` | 4,660（12） / 5,003（8） / 1,371（3） | 同上 |
| 超 R18（500 行）文件 | **36 个**；最大 5,024 行（`LBM_ax/_io.py`） | `wc -l` 过滤 >500 |
| `hasattr(` 调用 | **191 处** | `grep -rn 'hasattr(' src` |
| 跨格式逐字重复函数体 | **50 组 / 15,318 字符**（2D↔3D 为主） | AST 函数体归一化后 sha1 分组 |
| 三格式各定义一份的方法名 | **53 个** | 同上，按目录取交集 |
| 字段分配门控 | 仅 2D 有 `_FIELD_REGISTRY`（6 组 lambda + hasattr/delattr） | `LBM2D/_core.py:164-171` |
| vendored 代码 | `cantera_tool` 7,342 行 · `visualization_tool` 1,093 行 | `wc -l` |

> 这些是**结构计数**，不是物理读数；按 R72 不写进 AGENTS 正文。

---

## 2. 结构问题（按修复顺序）

### S1 三个格式的模块切分互不对应

同一角色落在不同文件，读一处必须开三个目录：

| 角色 | 2D | 3D | ax |
|---|---|---|---|
| 流/碰撞/演化 | `_flow.py` 1,920 + `_collision.py` 555 + `_evolution.py` 1,275 | `_evolution.py` 2,340 + `_collision.py` 1,344 | `_flow.py` 2,630 + `_evolution.py` 835 + `_collision.py` 399 |
| 边界 | `_bchandler.py` 2,350 + `_boundary.py` 815 + `_bchandler_scalar.py` 260 | `_bchandler.py` 1,710 + `_boundary.py` 1,322 | 无独立文件（散在 `_flow/_io`） |
| 标量源 | `_step_sources.py` 869 | `_step_sources.py` 371 | `_step_sources.py` 2,599 |

后果：R13 的「改一处看三处」只能靠人肉记忆；新增一个角色没有落点。

### S2 36 个文件超 R18，且集中在少数 god class

`LBM_ax/_io.py`（5,024 行）里 `AxialInput` 一个类 4,159 行 / 82 个 `set_*`；
`_config_loader.py` 2,689 行 / 40 个模块级函数；`app.py` 2,410 行 / 49 个函数。
这些文件不是「长」，是**一个文件承担了 7–8 个角色**：配置解析、单位换算、setter、校验、落盘、日志。

### S3 字段分配门控只存在于 2D

`LBM2D/_core.py:164-171` 用 6 条 `(gate, create, discard)` 声明式分配，3D/ax 没有对应物，
改为散落的 `if not hasattr(self, 'TF')`。同一件事三种写法，且 191 处 `hasattr` 里大部分是
「这个格式有没有这个能力」的隐式协议——正是 R16 要求响亮的那些分支。

### S4 跨格式复制仍是主要复用方式

50 组逐字相同（归一化后 sha1 相同）的函数体，集中在 2D/3D `_io.py`：
`set_TF_temperature_profile`（841 字符 ×2）、`set_TS_temperature_profile`（×2）、
`load_cantera`（728 ×2）、`set_radiation`（383 ×2）等。`SharedIOMixin` 已存在，
但这些 setter 没搬进去——说明「共享层」只覆盖了最早那批方法，后续新增仍走复制。

### S5 死代码与反向依赖

- `common/_reaction_base.py:201-302`：`Reaction.reaction` / `reaction_with_kr` 自述 **DEAD**
  （显式 Euler 遗留路径，带 ±36× 换算缺陷），仓库内无活性调用方。
- `common/_shared_io.py`：`init_field2`、`set_species` 无调用方。
- 反向依赖：`config/_config_loader.py:2264,2272` 仍在调 deprecated 的 `set_specie`，
  而不是 `add_species`——「新 API 已加、旧 API 没删、调用点没迁」的典型残留。
- 与 `src/LBM/DPM/` 并存的 兼容 shim（顶层 ``DPM`` 包，3 个文件 / 6 行）
  **已按用户裁决直接删除**（老代码，不做墓碑）。

### S6 vendored 工具混在 `src/` 顶层

`src/cantera_tool`（7,342 行，Cantera 转换器）与 `src/visualization_tool`（1,093 行）被
`src/__init_.py` 当作一等包导出，和求解器共享打包/命名空间，但没有一个 LBM 模块 import 它们
（除自身）。它们不是求解器结构的一部分。

---

## 3. 目标结构

原则：**kernel 按格式保留（Taichi 编译期特化是特性，不是重复）；Python 面按角色收敛到一处。**

```text
src/
  LBM/
    core/                  # 格式无关：协议、字段规格、共享基类（无 @ti.kernel）
      protocols.py         # 现有 common/_protocols.py
      fields.py            # 新增：FieldSpec + 三格式共用的分配器
      io_base.py           # 现有 common/_shared_io.py
      reaction_base.py     # 现有 common/_reaction_base.py
      thermal_base.py      # 现有 common/_thermal_base.py
      ...
    LBM2D/ LBM3D/ LBM_ax/  # 每格式同样的角色文件，允许缺失但要显式声明
      _core.py _initialize.py _collision.py _streaming.py
      _boundary.py _sources.py _io.py _info.py
    config/                # 按配置节拆：basic/flow/thermal/chemical/units
    run/
    app/                   # 用例装配：case/geometry/boundary/run
    sampling.py aot.py
vendor/                    # cantera_tool、visualization_tool（可选 extra）
```

硬约束：

1. 每个文件 ≤ 500 行（R18），超出按角色拆，不按行数硬切。
2. `core/` 不出现 `@ti.kernel`；格式目录不出现重复的纯 Python setter（进 `core/io_base.py`）。
3. 字段分配只有一份声明（`core/fields.py`），三格式只提供各自的 `place` 回调。
4. 删公共 API 必须留墓碑（R16），不得静默消失。

---

## 4. 分阶段

### P0 死表面清理（已执行）
删 `Reaction.reaction` / `reaction_with_kr`（102 行）、`SharedIOMixin.init_field2` / `set_species`（10 行）；
`_config_loader` 的 `set_specie` 调用改 `add_species`；ax 的 `add_species` / `set_specie` 主从关系对调
（三格式现在都是 `add_species` 为实现、`set_specie` 为 deprecated 转发）；删 egg-info 构建产物。
**门**：`compileall src` + `ruff check src` + 83 passed（LMH + species 配置 + ax species 两条腿）。

### P1 拆 god 文件（纯搬移，不改行为）

**2D/3D 第一刀（已执行）**：
- `LBM2D/_io.py` 1,480 → 557 + `_io_output.py` 759；`LBM3D/_io.py` 1,388 → 510 + `_io_output.py` 721；
  `_io.py` 保留 facade 重导出，`__init_.py` 与调用方不变。
- 7 个逐字相同的 setter（TF/TS 温度 profile、`load_cantera`、`set_radiation`、3 个物种物性）
  上移到 `SharedIOMixin`，2D/3D 各删一份（共 182 行）。
- `LBM2D/_io.py` 546 → 473、`LBM3D/_io.py` 已 495：靠压缩 docstring（NEE 两个开关、
  Guo 力注入、标量 TRT、vdW、shapeFactor）与合并「shared via SharedIOMixin」清单回到 R18
  以内；AST（剔除 docstring）与父提交逐节点相同。
- 下一刀：`LBM2D/_bchandler.py` 按 BC 族拆、`LBM3D/_evolution.py` 按流送模式拆；两文件
  均超 R18 四倍以上，属 P3「重复 Python 面」的前置。

其余顺序按「纯 Python → 无 Taichi → 有 Taichi」：
1. `config/_config_loader.py` → `_loader_basic/_loader_flow/_loader_thermal/_loader_chemical/_loader_units`，
   原文件降为 facade；2. `app.py` → `app/{case,geometry,boundary,run}.py`，原文件降为 facade；
3. `LBM_ax/_io.py` → `_io_input_{flow,scalar,chem,geom}.py` + `_io_output.py`，`AxialInput` 改 mixin 组合。
**门**：每步 `compileall` + `ruff` + 对应 `tests/core`（配置）/ `tests/axisym`（ax）/ `tests/flow`（2D/3D）；
import 冒烟：每个新模块可单独 import，facade 的公开名集合不变（`__all__` 对照）。

### P1.5 校验层收口（进行中）

目标：把散在各函数里的「缺键 / 非数 / 非枚举」检查收进共享层，主路径只留一行调用。

- 新增 `src/LBM/util/validation.py`：`require_path`（点分路径，报最深的缺键）、
  `require_number`（拒 bool / NaN / inf，可选 positive）、`require_choice`（点名合法集合）、
  `require_bool`、`require_mapping`。
- `config/_config_loader.py`：`basic`、`spaceControl.geometry`、`DX`、`timeControl.DT`、
  `module`、`flowProperties.viscosity` 共 9 处「`logger.error` + 同一句话 raise」收成一次调用；
  `load_space_config` / `load_time_config` 的 docstring 去掉 fuzz 叙事。
- `LBM_ax/_io.py`：`As` / `Ts` 走 `require_number(..., positive=True)`；两处重复的
  「SUTHERLAND 需要 temperature 模块」合成 `require_temperature_module(solver)`。
- 段式温度曲线：5 处 `set_*_temperature_profile_segments`（2D/3D/ax×2/共享）的
  「空表 / 时间不递增 / 超过 16 段」三连检查合成 `require_temperature_segments`；2D/3D 原先只查 16 段，
  空表会在下游 `segments[0]` 炸成 IndexError，现在三格式同一判决。
- 场级守卫：`require_unit_interval`（整场落在 [0,1]）与 `require_fraction_on_active`
  （全场有限、仅活跃格 (0,1]）——替换 2D/3D `_io` 各 `set_poro_*` 里的 5 处 s∈[0,1] 复制，
  与 2D/3D `_core` 里 4 处 eps 三连条件（固相格豁免）。
- **门**：新增 `tests/misc/test_validation_helpers.py`（消息形状契约，6 个测试，含 loader 断言的四条
  子串与「固相格免检」腿）；改动面 170 passed（`test_validation_helpers` + `test_config_loader` +
  `test_config_robustness` + `test_config_validator`）+ 62 passed（porous/darcy 相关 `tests/flow`）。
  `tests/axisym/test_ax_mu_of_temperature.py` 全为 slow 腿，单跑超时，未计入本轮读数（下次在 slow 道补）。
- **多孔传输校验收成一处**：新增 `src/LBM/common/_porous_transport.py`——
  `resolve_porous_transport_fields`（eps/rho_g/q 归一化、活跃格检查、low-Mach 界；界值与格式名由调用方给，
  报错点名 `D2Q5` `<1/3>` 或 `D3Q7` `<1/2>`）、`require_static_porous_flux`（离散 div(rho_g·q)=0 +
  Nyquist 0.9 两条）、`require_porous_diffusion_basis`（pore/bulk + 编译期冻结）。2D、3D `_core.py` 的
  `set_porous_transport_fields` 里逐句相同的约 50 行校验块各换成 3 次调用（字段分配仍留在各格式）。
  **门**：新增 `tests/misc/test_porous_transport_helpers.py`（6 条：默认 1-solid / 零 q、q_z 拒绝、
  两格式界值文案、固相格免检、div 与 Nyquist 两腿、diffusion_basis 冻结）。
  慢道读数（`-m ''`，，develop 工作树）：`tests/scalar/test_ab_bgk_porous_3d.py` +
  `test_ab_bgk_porous_default.py` = **28 passed, 1 xfailed, 2 failed**（178.9 s）；两条 failed 是
  `porousModel: ergun` 在 config 路径上的既有拒绝（R44），在干净 HEAD worktree 上复现同样的 2 failed ⇒
  与本次抽取消无关。严格化一条：q 的分量数超过格式维度时，多出来的非零分量现在响亮拒绝（此前 3D 静默截断）。
- 下一批：`app.py`（66 raise）、loader 其余 raise（112）、`transport/porous_scalar.py`（21）、
  `common/_shared_io.py`（20）、`LBM2D/_core.py`（余 21）、`LBM3D/_core.py`（余 26）。

### P2 字段分配单一来源
`core/fields.py` 定义 `FieldSpec(name, gate, factory, place)`，三格式各自注册；替换
`_FIELD_REGISTRY` 的 lambda 与散落 `hasattr`。**门**：字段布局/放置顺序不变的位级 A/B（R69）；
`tests/core/test_solver_protocol.py` + 各格式 `_core` 夹具。风险：Taichi snode 放置顺序敏感，
必须逐字段比对 `place` 顺序。

### P3 收敛重复的 Python 面
把 50 组逐字重复函数搬进 `core/io_base.py` / `core/initialize.py`；目标：重复组 50 → 0，
三格式同名方法只保留语义确有差异的部分（差异必须写进 docstring）。
**门**：`extract_kernel_formulas.py shapes`（三格式角色矩阵）+ 代表算例位级 A/B + `make test-fast`。

### P4 vendored 移出 src
`cantera_tool` / `visualization_tool` → `vendor/`（或 `pyproject` optional extra），
`src/__init_.py` 不再导出。
**DPM 一条已结案（裁决，不走墓碑）**：顶层 ``DPM`` 兼容 shim 包直接删除，调用方改为
`from LBM.DPM import DPM2D` / `DPM3D`（`examples/DPM/` 5 个示例与
`scripts/experiments/dpm_twoway_conservation_probe.py` 已迁移）。删前核对：加载器
`src/LBM/config/_dpm_loader.py` 与 `tests/dpm/` 走的是 `LBM.DPM`，与旧包无关（R16 调用点普查）。
**门**：`make setup` 后 `import LBM` 不拉 cantera；打包清单不含 vendor 以外的副本；
`git grep "from DPM\."` 结果为 0。

---

## 5. 不做什么

- **不合并三个 kernel**：AB/AA/ET/SLBM × 2D/3D/ax 是编译期特化（R10/R11），合并会把
  `ti.static` 变成运行时分支并破坏每步单 kernel 的约束。
- **不为统一而统一物理分支**：三格式确有语义差异（如 ax 环体积加权 R23、2D/3D 几何 R29）；
  差异写进 docstring 与门，不硬塞进共享函数。
- **不动已裁定的限制**（L01–L12）：重构只搬结构，不顺手「修」物理。

---

## 6. 验证矩阵

| 阶段 | 静态 | 快道 | 专项 | 位级 |
|---|---|---|---|---|
| P0 | compileall + ruff | — | LMH + species 配置 | — |
| P1 | compileall + ruff + import 冒烟 | `make test-fast` | 对应目录 | 纯搬移不需要 |
| P2 | 同上 | 同上 | `tests/core` 字段/协议 | 必须（放置顺序） |
| P3 | 同上 | 同上 | 三格式 shapes 矩阵 | 必须（代表算例） |
| P4 | 打包清单 | — | `import LBM` 冒烟 | — |

每阶段结束在 `docs/devlog//-2x.md` 追加一行读数（R71/R76），
不把过程写回本文。
