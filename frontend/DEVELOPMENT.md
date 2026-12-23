# LBM Console 开发指南（frontend）

> 面向在本目录开发 / 维护 LBM Console 的工程师。总结自 v0.8.0-beta.1 的第一轮
> 完整开发（架构、数据契约、踩坑记录、验证流程）。改完代码**必须**跑
> [连通性测试](#六连通性测试)。

## 〇、快速启动（仓库根目录）

```bash
# 后端 API —— http://127.0.0.1:8000（Windows 路径换 .venv\Scripts\python.exe）
cd frontend && ../.venv/Scripts/python.exe -m uvicorn server.main:app --host 127.0.0.1 --port 8000

# 前端开发服务器 —— http://localhost:5173
cd frontend/web && npm install && npm run dev

# 生产构建（产物由 FastAPI 托管）
cd frontend/web && npm run build
```

环境变量：`LBM_CONSOLE_WORKSPACE`（工作区重定向）、`LBM_CONSOLE_LAUNCH`
（solver 启动方式 module/console）、`LBM_CONSOLE_SOLVER_ARGS`（附加 CLI 参数，
默认 `--skip-preflight`）。

## 一、架构总览

```
浏览器 (React/Vite, :5173)
   │  /api 代理（Vite dev）或同源静态托管（生产）
   ▼
FastAPI (:8000)  frontend/server/
   ├── routers/      HTTP 层（薄）
   ├── services/     业务层：bridge / case_store / run_manager /
   │                 vtk_reader / geometry / doc_index
   └── schemas.py    pydantic 模型（与 src/web lib/types.ts 一一对应）
   │
   ├── 子进程: python -m cli -c <yaml>   ← 求解器永远不在本进程内运行
   └── 文件系统: workspace/{cases,runs,stl}、REPO_ROOT/output_*/（VTK 帧）
```

**硬规则**：`frontend/` 内只有 `services/bridge.py` 允许 import `LBM`，
其余一律通过 CLI 子进程或文件契约交互。求解器崩溃不能带崩 Web 服务。

> **逐文件职责、数据流、以及「改一处要连带动哪几处」的速查表**，见
> [`../docs/dev/console-architecture.md`](../docs/dev/console-architecture.md)
> （代码地图）。本文件负责**契约与踩坑**，那份负责**结构与落点**。

## 二、关键数据契约（冻结，勿轻改）

| 契约 | 内容 | 定义处 |
|---|---|---|
| VTK 帧点数据 | Fortran 序 `(nx,ny,nz)`；`velocity` 3 分量；`Tf/Ts` 已是 K，其余 LU | `_shared_io.get_data_pyvista/pyevtk` |
| 进度钩子 | 日志行 `__LBM_PROGRESS__ {"step","t","total","mlups","vmax","tmax"}`，mlups 在 JIT 结束前省略 | `runner._emit_progress` |
| 阶段日志 | `Simulation initializing` / `first step will take long time` / `JIT compilation:X s` → run_manager 解析为 phase / compile_s | 同上 |
| solid 条目 | `initialCondition.solid.<名>: {zone, type: concrete\|poro\|substract\|invert, ...}`，**按 YAML 顺序执行**；`invert` 可交错在序列任意位置（先反选、后加几何体）。`invert` 同步翻转 `solid` 与 `wall_mask`（推进判据读 `wall_mask≥1 or solid≥1`） | `app._load_solid_ic`、`_shared_io.invert_solid` |
| 入口/初始速度 | **YAML 存 LU（×dt/dx 后的格子速度）**——求解器原值盖章，`docs/config/bc.md` 写的 m/s 与代码不符。表单/模板用物理 m/s，`bridge` 写 YAML 前 ×dt/dx、读回 ÷dt/dx | `bridge._velocities_to_lattice` |
| 边界数值（按面） | 请求 `bc_values: {face: {velocity: [m/s]} \| {rho: LU}}`；bridge 在生成 cfg 后按面覆盖（速度换算、ρ 直写）。弱可压下 Δp=(ρ−1)/3（LU 压强）。YAML→kwargs 反向重建于 `_config_to_kwargs` | `bridge._apply_bc_values` |
| 运行模式 | 表单 `run_mode: transient\|steady`；steady 时 bridge 注入 YAML `steadyState: {enabled, checkInterval(s), velocityTolerance(LU), temperatureTolerance(K)}`，runner 达容差提前 break。进度钩子带 `du`/`dT`（最近一次检查增量）→ Monitor 收敛曲线（log10） | `bridge.build_config`、`runner._check_steady_state` |
| 采样类型 | point / global_integral / inlet_flux / outlet_flux / **source_integral（UI 名「组分产率」）**：dS 全域积分 → rate (kg/s) + cumulative (kg)。边界数值与采样页域图用解析后三相掩码（`/geometry/mask`，流体透明/固体/多孔） | `app.setup_sampling`、`routers/geometry.py` |
| sampling CSV | `{output_dir}/{name}_{type}.csv`；首行 `#` 元信息，二行列头；type ∈ point/global_integral/inlet_flux/outlet_flux/source_integral | `app.setup_sampling` |
| Setup 表单往返 | `GET /cases/{id}/form`（YAML→kwargs）与 `POST /cases/{id}/rebuild`（kwargs→YAML），键集 = `build_case` 签名 | `bridge.config_to_kwargs` |
| 装配序列 | 请求携带有序 `assembly: [{kind:"zone",key}\|{kind:"invert"}]`；bridge 按序生成 solid 条目（invert 条目插在对应位置）。**不要把 invert 塞进 `geometry` 字典**——求解器 `load_geometry` 对未知 type 直接 raise | `bridge._apply_zone_roles` |

## 三、踩坑记录（都是真实发生过的 bug）

1. **`python -m cli` 静默空跑**：cli.py 缺 `if __name__ == "__main__"` 守卫，
   子进程导入模块即退出（exit 0、零输出），控制台「启动」看似成功实则什么都没跑。
   **教训**：`-m` 调用的模块必须有入口守卫；「exit 0 但无输出」本身就是报警信号。
2. **pyyaml 把 `1e-05` 读成字符串**（YAML 1.1 无小数点不算 float），PATCH 配置
   往返后毒化 YAML，求解器 `set_viscosity` 崩溃。**已改用 ruamel**（与求解器
   同一解析器）。新代码读算例 YAML 一律走 `case_store.read_config`，勿直接
   `yaml.safe_load`。
3. **单位不一致**：几何预览体素化曾用 `dx=1.0`（格子单位）而几何参数是米，
   solid 统计永远为 0。凡几何/网格混算，先确认两侧单位。
4. **build_case 入口速度只写 left 面**：ax/轴向入口直接丢 velocity。
   已改为任意 inlet 面都写。新增面相关逻辑时自查"是否隐含 left/right"。
5. **solid 条目被静默忽略**：多孔模块关闭时 `type: poro` 条目不生效，
   几何加载了却什么都没施加。现在 build_case 在多孔关闭时生成 `concrete`。
6. **substract 需要"先有固体"**：它从 solid 场做减法，前面没有 concrete 立起
   固体就会减出负数报错。圆管配方 = 外壳 concrete + 内腔 substract。
7. **双语复合标题是 i18n 反模式**（「进度 Progress」）：中文模式永远夹英文。
   一律 `t("中文键")`，en/fr 词典给译文；`useLang` 必须在**顶层组件**订阅
   （只订阅在按钮组件里会导致切语言不刷新）。
8. **zone 命名撞车**：`zone${数量+1}` 在删除后再添加会覆盖已有 zone。
   取现有最大编号 +1，且在函数式 setState 里计算。
9. **workspace 可能不在仓库内**（`LBM_CONSOLE_WORKSPACE` 可指到任意盘）：
   一切 `relative_to(REPO_ROOT)` 都要有绝对路径回退。
10. **matplotlib contour 坐标是 (x=列, y=行)**：与 numpy `(row, col)` 直觉
    相反，转分数坐标时先想清楚轴序（我们因此在等值线上栽过一次）。
11. **反选是序列操作，不是全局开关**：最初的「全局反选」复选框把 invert
    固定追加在 solid 序列末尾——「反选 → 再加几何体」表达不出来（新几何体
    会被一起反转）。改为装配序列 `assembly`（zone/invert 交错、可排序），
    UI 删除几何体/改名时同步维护序列引用。`config_to_kwargs` 从有序 solid
    条目反向重建 assembly，旧算例（尾部 invert）往返后 YAML 不变。
12. **web 依赖已纳入 uv 管理（ 起，风险已消除）**：fastapi/uvicorn/
    pydantic 等现在是根 `pyproject.toml` 的 `[dependency-groups] frontend`，
    且该组已在 `[tool.uv] default-groups` 里 —— 因此**裸 `uv sync` 不会再
    删掉它们**（这正是本条历史事故的成因）。 起 `dev` 组也进了
    `default-groups`，所以**安装就是裸 `uv sync` 一条命令**，`--all-groups` /
    `--inexact` 都已无必要。只要求解器栈时用 `uv sync --no-default-groups`。
    历史教训依然成立：`uv run` 会按 pyproject 精确同步 .venv，若服务器进程
    还锁着 DLL，同步半途中断、venv 半残（click 被删、uvicorn 起不来）——
    **临时工具一律 `uvx <tool>`（隔离环境）；跑项目代码用
    `.venv/Scripts/python.exe -m`**（唯一的例外是 `make setup` 末尾的校验，
    那里用 `uv run --no-sync`，因为 Makefile 的 `$(PYTHON)` 在 `.venv` 建好前
    就已展开）。`frontend/requirements.txt` 降级为 pip 兜底，不再是事实来源。
13. **速度单位约定分裂（「流场不动」事故）**：求解器把 YAML 入口/初始
    速度**原值当 LU 盖章**，文档却写 m/s，模板按文档写 0.5 → 0.5 LU
    （Ma 0.87）→ 内部加速到 Ma 2.4 → 200 步 NaN；同场剧另一版本是流场
    恒等于入口值纹丝不动。修法 = 控制台统一换算（表单 m/s、YAML LU）+
    Setup 加 u_lu/Ma 实时提示。**任何进 YAML 的物理量先查求解器读法**。
14. **`invert_solid` 必须同步翻 `wall_mask`**：推进/激活判据是
    `wall_mask≥1 or solid≥1`，只翻 solid 会让旧几何残留在 wall_mask 里
    ——表现为反选后的通道完全不动（B/C 对照复现，fix 后抛物线剖面正常）。
15. **数值包上限以求解器 pyproject 为准**（ 复核更正）：
    requirements.txt 与求解器共用 `numpy<2.6`。原文「numpy 2.5 下 f32 算例
    200 步 NaN」为**误判**——那次 200 步 NaN 的真实原因是速度单位约定分裂
    （见第 13 条），与 numpy 版本无关。 实测 numpy 2.5.3 +
    taichi 1.7.4：f32 圆柱绕流 300 步无 NaN、field/ndarray 的 f32+f64 往返
    正常、CLI 算例以 108 steps/s 推进。上限 <2.6 的真实来源是 cadquery →
    numba 0.67 声明的 `numpy<2.6`，不是 taichi。详见
    `docs/dev/dependency-envelope.md`。
16. **MLUPS 显示为墙钟 1 秒滑动窗口**（runner 循环内独立计时，与
    print_int 解耦）；进度行也改为 ~1s 时间驱动，log.interval=DT 的算例
    不再每步做 GPU 读回。
17. **solver 子进程必须杀树**：.venv 的 python.exe 在 uv 管理下可能是
    转发 stub，真身是其子进程——只 terminate 会留孤儿继续烧 CPU/内存
    （T_tube 600 万格双实例叠加因此在 VTK 导出峰值崩溃）。Windows 用
    `taskkill /PID <pid> /T /F`；后端 lifespan 退出时清理全部受管树；
    同算例启动新 run 前自动 stop 旧 run（单实例）。
18. **ETA 只信 solver 钩子**：console 曾用「Execution time/Total」当每步
    毫秒数算 ETA，偏差百倍且每行日志覆盖 solver 的正确值。ETA 由 runner
    全程累计平均速率外推（对 VTK 导出等周期停顿鲁棒），console 不再
    自算。
19. **`flow_format: legacy` 让控制台每次建算例都静默绕开求解器工厂**
    （ 鲁棒性轮抓出，最严重的一条）：求解器 删除 legacy
    流格式后，`_case_factory._check_build_axes` 只认 `strict|guo2009|None`；而
    控制台三处仍在写 legacy —— `schemas.CaseCreateRequest.flow_format` 缺省、
    `bridge.build_config` 对**非 axisym** 算例强制 `"legacy"`、Setup 的
    「流格式」选择器。后果不是报错而是 `log.exception` + `_fallback_build`：
    **每一次**建算例都换成本地拼装器，于是 `_build_boundary_section` 的 BC 类型
    白名单、`2D 必须 nz=1` 这类工厂护栏全部失效，UI 接受求解器跑不了的配置。
    修法：非 axisym 一律传 `None`（该键不属于 2D/3D）；缺省 `strict`；UI 摘掉
    legacy 选项（归档 YAML 里残留的值仍回显并标「已废弃」，不悄悄改写）；
    `_fallback_build` 只保留给「求解器包 import 不了」，`build_case` 的真实
    `ValueError` 冒成 `bridge.BuildError` → HTTP 422。
    **规矩：任何「调用求解器 API 失败就本地兜底」的写法，都要先问这次失败是不是
    在报真实约束——是就必须响亮上抛。** 判据门 =
    `test_api_robustness.py::test_build_payloads_are_rejected_not_silently_fallback`
    （`dim=2, nz=3` 在旧行为下是 200）。
20. **三条「看着正常」的口子（同一轮抓出）**：
    ①`POST /geometry/zone?filename=` 曾直接 `STL_DIR / filename` —— 传绝对路径
    实测返回 201 并把该文件的 STL 包围盒算回来 = 任意文件读取；现按
    `services/geometry.resolve_uploaded` 只认单层文件名 + 解析后父目录必须
    等于 STL_DIR（与 `fields.sampling_raw` 原有的白名单同构）。
    ②`workspaces/add` 的「必须绝对路径」守卫写在 `Path(p).resolve` **之后**，
    于是恒不触发：传 `"relative/path"` 在仓库根建了目录、传 `""` 把仓库根注册成
    工作区。现先 `os.path.isabs(原串)` 再 resolve。
    ③生产构建的 SPA catch-all 把未匹配的 `/api/*` 答成 **200** +
    `{"detail":"not found"}` —— 前端 `res.ok` 恒真，「路由写错」与「真的没数据」
    在 UI 上不可区分。现 404。
21. **畸形输入变 500 的四类根因**（162 请求黑盒探测，16 条 5xx，已全部归零）：
    `int/float` 裸吃 YAML 字段（`basic.dimension: "abc"`、`timeControl.DT: abc`）、
    `null`/标量节段当 dict 用（`basic: 7` ⇒ `.get` AttributeError）、
    持久化 JSON 顶层类型不校验（index.json 是列表 ⇒ `/cases` 与
    `/system/workspaces` 全崩）、深层嵌套结构递归爆栈（400 层 `[` 把 `/cases/parse`
    打穿）。落点：`case_store.CaseDataError` / `bridge.BuildError` 两个领域异常 +
    `main.py` 的 exception handler 统一映射 422；`bridge.load_yaml` 加深度 40 /
    节点 20 万上限（迭代式检查，检查自身不受嵌套影响）；`schemas.py` 给
    nx/ny/nz/dx/dt/viscosity/steps/dim 加范围约束，并把 pydantic 的 422 折叠成
    前端认的 `{message, errors[]}` 形状。
    顺带：`/cases/{id}/rename` 与建算例的名字现在拒路径分隔符与控制字符
    （名字会被拼进输出目录与采样 CSV 名），`/fields/*/slice|overlay` 的
    `normal=abc|0,0,0|1,2` 与越界 `index` 从 500/静默外钳改成 422。
22. **断言不是门**：`rename`/`rebuild` 里的 `assert updated is not None` 把并发
    删除变成 500（AssertionError 不是 HTTPException）；改成显式 404。
23. **前端请求必须有超时**：`lib/api.ts` 旧 `request` 没有 abort，后端挂起时
    UI 永远转圈，「点了没反应」与「正在算」不可区分。现默认 60s、重计算端点
    （slice/overlay/mask/aot check/STL 上传）300s，网络层失败与超时分别报
    「无法连接后端」/「请求超时」。**同时 `openRunSocket` 要挂 onopen/onclose/
    onerror**：旧版只挂 onmessage，掉线后监控页停在最后一条进度上看起来像在算
    （Monitor 现用 `wsDown` 显示「实时连接已断开」）。服务端配套：终态 run 的
    `run_manager.stream` 发完 snapshot 即收流，不再吊一个永不返回的 generator。

## 三½、路径与迁移（换电脑可用性）

**移植性规则**（ 迁移审计后确立）：

- 源码零硬编码路径：`settings.REPO_ROOT` 及全部目录从 `__file__` 推导；
  工作区可用 `LBM_CONSOLE_WORKSPACE` 指到任意盘。
- `frontend/workspace/`（算例/运行记录/STL/注册表）是**运行时状态，不入
  git**（.gitignore）。迁移 = 拷整个仓库目录（workspace 随拷或另指）。
- 持久化 JSON（index.json / runs/*.json / STL zone path / 注册表）里存的
  绝对路径**允许失效**，读取端必须自愈：
  - `case_store.resolve_config_path`：stored 不存在 → 派生
    `workspace/cases/<id>/config.yaml`；
  - `run_manager._run_from_record`：config_path/output_dir 失效 → 同上回退；
  - `bridge._heal_stl_paths`：STL 旧绝对路径 → 按文件名在当前 STL_DIR 找回
    （找不到时保留原值，让求解器报真实缺失）；
  - 注册表失效条目：启动时已有 `exists` 回退默认工作区；列表 API 加
    `missing` 字段，Setup 项目列表显示 ⚠。

新增持久化路径字段时先问：**换台机器这个字段还指得到吗？指不到读端怎么救？**

## 四、i18n 指南

- 词条在 `src/lib/i18n.ts`：`EN` / `FR` 两本词典，键 = 中文原文。
- **新代码**：直接写 `t("中文")`；未收录键 EN/FR 模式下回退显示中文，不会坏。
- **加语言**：`Lang` 联合类型加码 → 加一本词典 → `LANGUAGES` 注册表加一项。
  阿拉伯语等 RTL 语言还需在 App 层切 `dir="rtl"`（预留，未做）。
- 词典**严禁重复键**（TS 只报 warning 级错误，但会静默覆盖）。
- **加词条后跑审计**：`cd frontend/web/src && python ../../tools/i18n_audit.py` —— 校验所有
  `t` 键在 EN/FR 词典全覆盖、扫描未包裹 t 的硬编码中文（应恒为 0）。
  注意 t 键**不要带前后空格**（词典按精确字符串匹配，带空格会静默回退中文）。

## 五、工作区系统

- 多工作区注册表：`workspace/workspaces.json`（固定锚点，切走后重启仍能找到）。
- `settings.set_workspace` 原地切换 CASES/RUNS/STL 指针；所有引用方必须
  通过 `settings.XXX` **属性访问**（case_store 的 index 路径因此是函数）。
- 运行记录持久化在 `workspace/runs/<run_id>.json`，重启自动恢复；
  重启时仍处于 running 的记录会被标记为 failed（子进程已随宿主消亡）。

## 六、连通性测试

改完前后端后执行（后端 :8000 需在运行）：

```bash
.venv/Scripts/python.exe frontend/check_connectivity.py   # 15 项功能检查
.venv/Scripts/python.exe frontend/check_migration.py      # 8 项迁移自愈检查
.venv/Scripts/python.exe -m pytest frontend/server/tests  # 含鲁棒性门（见下）
```

连通性覆盖：健康/求解器可用/系统探测/工作区/算例列表与配置/表单回显/YAML/
字段目录/帧索引/运行列表/创建→回显→rebuild→删除往返/装配序列往返/采样序列。
迁移检查（无需服务器、全程临时目录）：index/runs 旧绝对路径自愈、STL 路径
找回、注册表 missing 标注、未知 STL 不静默替换。退出码非 0 即有失败。
前端另跑 `npx tsc --noEmit`、`node tools/check-i18n.mjs`（t 键的 EN/FR 覆盖）
与 `node tools/check-i18n-bare.mjs`（反向：**没包 t 的中文原文**，ERROR 应恒为 0）；
后端跑 `pytest frontend/server/tests`。

**鲁棒性门 = `server/tests/test_api_robustness.py`**（黑盒 TestClient，
`raise_server_exceptions=False` 让 5xx 以状态码回来，失败信息指得到是哪条请求）。
改任何 router/service 后必须跑，判据口径有三条（都是 那轮 162 请求
探测换来的）：

- **不只断言「没 500」**：还要断言状态码 + 消息里出现的词（例如 legacy 拒绝必须
  同时点名 `legacy` 与 `strict`）。只断言不崩的门，在修复退化成
  `try: … except: pass` 时照样绿。
- **每条拒绝腿配一条同夹具的接受腿**（仓规）：越界 index 422 ↔ 合法 index 200、
  畸形 `normal` 422 ↔ `normal="1,1,0"` 200、垃圾 STL 拒绝 ↔ 真上传 201。
- **「回退路径」要有正向指纹**：`test_build_payloads_are_rejected_not_silently_fallback`
  用 `dim=2, nz=3`（真实工厂明确 raise 的组合）当探针 —— 它给 200 就意味着 bridge
  又在静默本地拼装，UI 看着正常而求解器跑不了。

## 七、已知限制 / 待办

- **后端错误消息只有中文**（ 记录）：`BuildError`/`CaseDataError`/
  `HTTPException` 的文案、以及 pydantic 校验折叠出来的 `errors[]` 都直接是中文，
  于是在 en/fr 界面里会出现「英文引导语 + 中文原因」的混排（实测：
  `Config preview did not update …: 请求参数不符合约束 · name: …名称不能包含…`）。
  正解 = 消息走 key + 服务端按 `X-Console-Lang` 取词条（前端已经在带这个头），
  属独立一轮改造，不在鲁棒性轮顺手做。写新错误时**保持中文单语**即可，
  别在 f-string 里手拼两种语言。
- **ax 流格式 / 标量闭合不再可配**（2026-11 起；`basic.flowFormat` 与
  `basic.scalarStreamMode` 已从求解器删除，出现即 raise）：选择器与回显逻辑
  一并从 UI 移除；归档 YAML 里残留的 `flowFormat: legacy` / `flowFormat: plain`
  不再回显（加载器会点名「键已删除」），旧前端载荷带 `flow_format` 则由
  `bridge` 响亮拒绝（422，点名 `basic.flowFormat` 已删除），不静默忽略。
- ** ax 同步（前后端）**：粘度改为记录型
  （`{"type":"constant","value":ν}` / `{"type":"sutherland","As","Ts"}` /
  `{"type":"mixture"}`），UI 与 schema 原样透传、不再压平标量（否则 sutherland 算例
  「打开→保存」静默退化成 constant）；EOS 开关 `ideal_gas` 改名 `compressible`（配对
  `incompressible` / `vanderwaals`）；新增 `basic.pressureEvolution` 压力台账（ax 专有，
  导出 `p_abs` / `rho_g` / `div_u` 真实场，单位见 `frontend/server/services/vtk_reader.py`
  的 `FIELD_UNITS`）；`eos` / `pressure_evolution` / `pressure_source_momentum` /
  `fluid_capacity_volumetric` / `fluid_conductivity` / `radiation_properties` 在
  `schemas.CaseCreateRequest` 与 bridge 往返里必须全程保留（pydantic `model_dump` 会静默
  丢弃未声明字段）。回显读数修三处静默改写事故（读 `basic.collision` 而非
  `collisionModel`、读 `basic.streaming` 而非 `flowProperties.streaming`、黏度记录整块
  回传而非压平），覆盖测试见 `frontend/server/tests/test_bridge_config_echo.py`。
- **Docker 化可行性已调研（）**：CPU 容器低风险可行（依赖锁
  manylinux 覆盖已核验、代码双平台分支就位），GPU 容器 Linux 宿主可行、
  Windows 宿主需上机验证；结论与镜像草案见
  [`../docs/dev/docker-feasibility.md`](../docs/dev/docker-feasibility.md)。
- **AX 轴对称界面已支持（，feat/frontend）**：维度卡片第三选项
  「轴对称」（dim=2 + axisym），配套「轴对称设置」卡（流格式与标量闭合已不可配：
  `flowFormat` / `scalarStreamMode` 两键已从求解器删除，见踩坑 #19；
  卡内只剩 dragSeedCompensation / wallMassProjection 开关）。语义：域为 r-z 半平面，
  left=轴线 r=0、right=外缘 R、down/up=轴向端面，`spaceControl.geometry[0]=径向、
  [1]=轴向`。支撑性求解器改动 = LBM_ax `export_VTK_pyvista` 升级为 LBM2D 同款
  全字段 `.vts` + PVD（帧 `(nr, nz, 1)` 与 2D 帧同构，console 可视化零特判；
  旧 ASCII `.vtk` 仅 rho+velocity，console 帧发现不认），以及 `read_pvd_times`
  对 PVD 标准 `timestep` 属性的解析（此前误读 `time`，帧时间全部静默 0.0）。
  待办：ax 模板（thick_particle 配方）一键建算例；采样类型对 ax 的
  inlet_flux/outlet_flux 面语义复核。
- **AOT 工件已接入控制台（）**：Monitor 侧栏「AOT 工件」卡 =
  编译并导出（arch 选择 CPU/GPU/CUDA，走 run_manager 子进程
  `cli --export-aot workspace/cases/<id>/aot/`，运行列表 kind=aot 徽标、
  不改算例状态）+ 清单摘要（kernels/fields/excluded/taichi/arch/指纹）+
  「校验当前配置」（子进程 `cli --check-aot`，指纹比对，BC 类型等编译期
  冻结项不一致逐条列差异）。算例有活动仿真时导出被 409 拒绝（不被单实例
  语义顺手杀）。修复了 develop 上 `--export-aot` 的既有阻塞 bug：函数名
  `export_aot` 遮蔽点击参数（目录），首次调用即 TypeError——该模式此前
  从未端到端可用。运行期可调项（BC 数值/IC/endTime/UDF 公式）不进指纹；
  工件目录随算例走，但工件本身是平台相关产物（换机器/换 arch 需重导出）。
- 等值面/流线/矢量仅在切片平面实现，无 3D 体渲染（等值面可考虑服务端
  pyvista 离屏渲染出图）。
- substract 只作用于实体墙场；「多孔管壁 + 中心开放流道」需用
  `materialRole: impermeable_wall` 的流道 zone 配合（bridge 的
  flow_channel 角色因语义反了已撤）。
- 语言下拉已预留 ja/ko/es/de/ru/pt/ar 注册位；ar 需 RTL。
